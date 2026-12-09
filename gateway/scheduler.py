"""Gateway-side queue: per-backend concurrency caps, priority by key tier, overflow, cache affinity.

Without it every request went straight to the first healthy backend and queued *inside* vLLM, which is
first-come-first-served, so one busy caller made the others wait even while a second server was idle.
Here:

* each backend may declare `max_concurrency` (requests the gateway keeps in flight to it; unset = no cap,
  the old behaviour);
* a request takes a slot on the first candidate (priority order) that has one; when the preferred backend
  is full it overflows to the next — except to backends with `accept_overflow: false` (e.g. a slow
  fallback), which only take work while every better candidate is down or drained;
* when no candidate has a free slot it waits in one queue ordered by key tier (service < test < dev),
  then arrival; a freed slot goes to the best waiter that can use that backend (no head-of-line blocking);
* quality first: the best priority level with a free slot always wins, so a caller is never moved to a
  lower one (e.g. a 4-bit build) while a better one is free. Among backends of the *same* priority the
  one a (key, client cache salt) pair last used is preferred, else the least loaded, so a user's repeated
  long prefix keeps hitting the same vLLM prefix cache. The cache salt itself is per key on every backend, so
  placement only affects speed, never isolation.

Caps are per gateway process (one replica in production).
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from . import metrics
from .config import BackendCfg
from .health import HealthMonitor
from .router import Candidate

from .storage import TIERS


def tier_rank(tier: str | None) -> int:
    return TIERS.index(tier) if tier in TIERS else len(TIERS) - 1


class QueueTimeout(Exception):
    pass


class NoBackend(Exception):
    """Every candidate went down or was drained while the request waited."""


@dataclass(order=True)
class _Waiter:
    rank: int
    seq: int
    cands: list[Candidate] = field(compare=False)
    prefer: str | None = field(compare=False)
    tier: str = field(compare=False)
    fut: asyncio.Future = field(compare=False)


class Scheduler:
    def __init__(self, backends: list[BackendCfg], health: HealthMonitor, affinity_ttl_seconds: float = 600.0,
                 affinity_max_entries: int = 10000):
        self._health = health
        self._caps: dict[str, int | None] = {}
        self._overflow: dict[str, bool] = {}
        self._used: dict[str, int] = {}
        self._heap: list[_Waiter] = []
        self._seq = itertools.count()
        self._affinity: OrderedDict[tuple, tuple[str, float]] = OrderedDict()
        self._affinity_ttl = affinity_ttl_seconds
        self._affinity_max = affinity_max_entries
        self.update_backends(backends)

    # ---- config ------------------------------------------------------------

    def update_backends(self, backends: list[BackendCfg], affinity_ttl_seconds: float | None = None) -> None:
        self._caps = {b.name: b.max_concurrency for b in backends}
        self._overflow = {b.name: b.accept_overflow for b in backends}
        for b in backends:
            self._used.setdefault(b.name, 0)
            metrics.BACKEND_CAPACITY.labels(backend=b.name).set(b.max_concurrency or 0)
        if affinity_ttl_seconds is not None:
            self._affinity_ttl = affinity_ttl_seconds
        self.dispatch()  # a raised cap or a new backend may serve waiters right away

    # ---- state ---------------------------------------------------------------

    def snapshot(self) -> dict:
        waiting = {t: 0 for t in TIERS}
        for w in self._heap:
            if not w.fut.done():
                waiting[w.tier] += 1
        return {"waiting": waiting,
                "backends": {n: {"in_use": self._used.get(n, 0), "max_concurrency": c} for n, c in self._caps.items()}}

    def _has_slot(self, name: str) -> bool:
        cap = self._caps.get(name)
        return cap is None or self._used.get(name, 0) < cap

    def _pick(self, cands: list[Candidate], prefer: str | None) -> Candidate | None:
        open_ = [c for c in cands if self._health.is_available(c.backend.name)]  # priority order
        # A backend with accept_overflow=false only counts while it is the best one still up.
        eligible = [c for i, c in enumerate(open_) if self._has_slot(c.backend.name)
                    and (i == 0 or self._overflow.get(c.backend.name, True))]
        if not eligible:
            return None
        # Quality first: the best priority with a free slot wins; a lower one only gets overflow. Within
        # one priority level (interchangeable servers) keep the caller where its prefix cache is, else
        # send it to the least loaded one.
        best = min(c.backend.priority for c in eligible)
        group = [c for c in eligible if c.backend.priority == best]
        if prefer is not None:
            for c in group:
                if c.backend.name == prefer:
                    return c
        return min(group, key=lambda c: self._load(c.backend.name))

    def _load(self, name: str) -> float:
        cap = self._caps.get(name)
        return self._used.get(name, 0) / cap if cap else float(self._used.get(name, 0))

    def _take(self, c: Candidate) -> Candidate:
        n = c.backend.name
        self._used[n] = self._used.get(n, 0) + 1
        metrics.BACKEND_IN_USE.labels(backend=n).set(self._used[n])
        return c

    def release(self, name: str) -> None:
        self._used[name] = max(0, self._used.get(name, 0) - 1)
        metrics.BACKEND_IN_USE.labels(backend=name).set(self._used[name])
        self.dispatch()

    def dispatch(self) -> None:
        """Give free slots to waiters, best tier first. Also fails waiters whose every candidate is gone
        (down or drained) instead of letting them sit until the queue timeout. Called on every release,
        reload and health tick."""
        keep: list[_Waiter] = []
        while self._heap:
            w = heapq.heappop(self._heap)
            if w.fut.done():
                continue
            if not any(self._health.is_available(c.backend.name) for c in w.cands):
                w.fut.set_exception(NoBackend())
                continue
            c = self._pick(w.cands, w.prefer)
            if c is None:
                keep.append(w)
                continue
            w.fut.set_result(self._take(c))
        for w in keep:
            heapq.heappush(self._heap, w)
        self._set_waiting_metric()

    def _set_waiting_metric(self) -> None:
        for t, n in self.snapshot()["waiting"].items():
            metrics.QUEUE_WAITING.labels(tier=t).set(n)

    # ---- affinity ------------------------------------------------------------

    def preferred(self, sticky: tuple | None) -> str | None:
        if sticky is None:
            return None
        hit = self._affinity.get(sticky)
        if hit is None:
            return None
        name, ts = hit
        if time.monotonic() - ts > self._affinity_ttl:
            self._affinity.pop(sticky, None)
            return None
        return name

    def remember(self, sticky: tuple | None, name: str) -> None:
        if sticky is None:
            return
        self._affinity[sticky] = (name, time.monotonic())
        self._affinity.move_to_end(sticky)
        while len(self._affinity) > self._affinity_max:
            self._affinity.popitem(last=False)

    # ---- acquire ---------------------------------------------------------------

    async def acquire(self, cands: list[Candidate], tier: str, timeout: float,
                      sticky: tuple | None = None) -> tuple[Candidate, float]:
        """Take a slot on one of `cands` (priority order). Returns (candidate, seconds waited). The caller
        must `release(candidate.backend.name)` when the upstream call ends — stream end included."""
        prefer = self.preferred(sticky)
        # Serve the queue first: then a slot still free now is one no earlier waiter can use, so taking
        # it does not jump the queue (waiters of another tier or pinned elsewhere are not blocked).
        self.dispatch()
        c = self._pick(cands, prefer)
        if c is not None:
            return self._take(c), 0.0
        if not any(self._health.is_available(x.backend.name) for x in cands):
            raise NoBackend()
        t0 = time.monotonic()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, _Waiter(tier_rank(tier), next(self._seq), cands, prefer, tier, fut))
        self._set_waiting_metric()
        try:
            got = await asyncio.wait_for(asyncio.shield(fut), max(0.0, timeout))
        except asyncio.TimeoutError:
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                got = fut.result()  # granted at the last moment: keep it
            else:
                fut.cancel()
                self._set_waiting_metric()
                metrics.QUEUE_TIMEOUTS.labels(tier=tier).inc()
                raise QueueTimeout() from None
        except BaseException:  # client went away while waiting: give back a slot granted meanwhile
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                self.release(fut.result().backend.name)
            else:
                fut.cancel()
            self._set_waiting_metric()
            raise
        waited = time.monotonic() - t0
        metrics.QUEUE_WAIT.labels(tier=tier).observe(waited)
        return got, waited
