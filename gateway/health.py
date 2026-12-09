"""Background backend health monitor.

Probes GET {base_url}/models every `interval_seconds`. A backend is unhealthy after
`unhealthy_after` consecutive failures; a single success restores it. The proxy also
reports failures directly so fallback happens faster than the probe interval.

Backends with `probe_generate: true` are also probed with a 1-token chat completion every
`generate_interval_seconds`. For them failures are tracked on the generation side: proxied
request failures and failed generation probes count, and only a successful generation (probe or
proxied request) clears them. A GET /models success then only proves the HTTP layer is up — on
2026-10-18 an MLX server kept answering /models while its generation thread was dead, so the old
rule restored it every 5 s and requests hung for the full 1800 s timeout.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx

from .config import BackendCfg, HealthCfg
from . import metrics


# A backend that rejects the gateway's own credentials is misconfigured, not "up": every proxied
# request would fail the same way. (Before 2026-12-10 any status < 500 counted as healthy, so a
# key-protected vLLM answering 401 looked fine and callers got a 401 they could not fix.)
UPSTREAM_AUTH_FAILED = (401, 403)


def probe_ok(status: int) -> bool:
    return status < 500 and status not in UPSTREAM_AUTH_FAILED


def status_error(status: int, where: str) -> str:
    s = f"HTTP {status} on {where}"
    return s + " (backend rejects the gateway's key)" if status in UPSTREAM_AUTH_FAILED else s


def _auth_headers(b: BackendCfg) -> dict[str, str]:
    return {"authorization": f"Bearer {b.api_key}"} if b.api_key else {}


class HealthMonitor:
    def __init__(self, backends: list[BackendCfg], cfg: HealthCfg, client: httpx.AsyncClient,
                 drain_source: Callable[[], dict[str, dict]] | None = None):
        self._backends = {b.name: b for b in backends}
        self._cfg = cfg
        self._client = client
        self._failures: dict[str, int] = {b.name: 0 for b in backends}       # GET /models side
        self._gen_failures: dict[str, int] = {b.name: 0 for b in backends}   # generation side
        self._inflight: dict[str, int] = {b.name: 0 for b in backends}       # requests proxied right now
        self._healthy: dict[str, bool] = {b.name: True for b in backends}  # optimistic until first probe
        self._last_probe: dict[str, float] = {}
        self._last_gen_probe: dict[str, float] = {}
        self._task: asyncio.Task | None = None
        self._gen_task: asyncio.Task | None = None
        # Drained = taken out of routing on purpose (maintenance, training on its GPU). Separate from
        # health: probes keep running, so `healthy` stays truthful, and alerts can tell the two apart.
        self._drain_source = drain_source
        self._drained: dict[str, dict] = {}
        # Why the last check or request failed, so an alert can be explained without reading logs.
        self._last_error: dict[str, dict] = {}
        self.on_tick: Callable[[], None] | None = None  # set by the app: let the queue re-check backends

    # ---- state ------------------------------------------------------------

    def is_healthy(self, name: str) -> bool:
        return self._healthy.get(name, False)

    def is_drained(self, name: str) -> bool:
        return name in self._drained

    def is_available(self, name: str) -> bool:
        """May receive new requests: healthy and not drained."""
        return self.is_healthy(name) and not self.is_drained(name)

    def refresh_drained(self) -> None:
        """Re-read the drain list (called every probe tick, so a CLI drain takes effect within one interval)."""
        if self._drain_source is None:
            return
        try:
            drained = self._drain_source()
        except Exception:  # ledger briefly locked/unreadable: keep the last known state
            return
        self._drained = {n: v for n, v in drained.items() if n in self._backends}
        for n in self._backends:
            metrics.BACKEND_DRAINED.labels(backend=n).set(1 if n in self._drained else 0)

    def snapshot(self) -> dict[str, dict]:
        out = {}
        for n, b in self._backends.items():
            d = self._drained.get(n)
            out[n] = {"healthy": self._healthy.get(n, False), "drained": d is not None,
                      "inflight": self._inflight.get(n, 0),
                      "consecutive_failures": self._failures.get(n, 0), "last_probe": self._last_probe.get(n)}
            if d is not None:
                out[n]["drain_reason"], out[n]["drained_since"] = d.get("reason"), d.get("since")
            e = self._last_error.get(n)
            if e is not None:
                out[n]["last_error"], out[n]["last_error_at"] = e["what"], e["at"]
            if b.probe_generate:
                out[n]["consecutive_generate_failures"] = self._gen_failures.get(n, 0)
                out[n]["last_generate_probe"] = self._last_gen_probe.get(n)
        return out

    def note_error(self, name: str, what: str, status: int | None = None) -> None:
        if name not in self._backends:
            return
        self._last_error[name] = {"what": what[:300], "at": time.time()}
        if status in UPSTREAM_AUTH_FAILED:
            metrics.UPSTREAM_AUTH_FAILED.labels(backend=name).inc()

    def report_failure(self, name: str, what: str | None = None, status: int | None = None) -> None:
        """A proxied request to `name` failed (connection error, timeout, 5xx or 401/403)."""
        if what:
            self.note_error(name, what, status)
        b = self._backends.get(name)
        side = self._gen_failures if b is not None and b.probe_generate else self._failures
        side[name] = side.get(name, 0) + 1
        self._update(name)

    def report_success(self, name: str) -> None:
        """A proxied request to `name` got a response — generation works, so clear both sides."""
        self._failures[name] = 0
        self._gen_failures[name] = 0
        self._update(name)

    def request_started(self, name: str) -> None:
        self._inflight[name] = self._inflight.get(name, 0) + 1
        metrics.INFLIGHT.labels(backend=name).inc()

    def request_finished(self, name: str) -> None:
        self._inflight[name] = max(0, self._inflight.get(name, 0) - 1)
        metrics.INFLIGHT.labels(backend=name).dec()

    def update_backends(self, backends: list[BackendCfg]) -> None:
        """Config reload: adopt a new backend list. Kept backends keep their state (and get the new
        settings); added ones start unhealthy until probed (the reload probes at once); removed ones
        leave the health metrics. Requests already running on a removed backend finish normally."""
        new = {b.name: b for b in backends}
        for n in [n for n in self._backends if n not in new]:
            for d in (self._failures, self._gen_failures, self._healthy, self._last_probe,
                      self._last_gen_probe, self._drained, self._last_error):
                d.pop(n, None)
            for g in (metrics.BACKEND_HEALTHY, metrics.BACKEND_DRAINED):
                try:
                    g.remove(n)
                except KeyError:
                    pass
        for n in new:
            if n not in self._backends:
                self._failures[n] = self._gen_failures[n] = 0
                self._inflight.setdefault(n, 0)
                self._healthy[n] = False
                metrics.BACKEND_HEALTHY.labels(backend=n).set(0)
        self._backends = new

    def _update(self, name: str) -> None:
        if name not in self._backends:  # removed by a reload while a request on it was running
            return
        n = self._cfg.unhealthy_after
        ok = self._failures.get(name, 0) < n and self._gen_failures.get(name, 0) < n
        self._healthy[name] = ok
        metrics.BACKEND_HEALTHY.labels(backend=name).set(1 if ok else 0)

    # ---- probing ----------------------------------------------------------

    async def _probe_models(self) -> None:
        async def one(b: BackendCfg) -> None:
            self._last_probe[b.name] = time.time()
            try:
                r = await self._client.get(f"{b.base_url.rstrip('/')}/models", headers=_auth_headers(b),
                                           timeout=self._cfg.timeout_seconds)
                ok = probe_ok(r.status_code)
                if not ok:
                    self.note_error(b.name, status_error(r.status_code, "GET /models"), r.status_code)
            except (httpx.HTTPError, OSError) as e:
                ok = False
                self.note_error(b.name, f"GET /models failed: {type(e).__name__} {e}".strip())
            self._failures[b.name] = 0 if ok else self._failures.get(b.name, 0) + 1
            self._update(b.name)

        await asyncio.gather(*(one(b) for b in list(self._backends.values())))

    async def _probe_generate(self, only_due: bool) -> None:
        now = time.time()

        async def one(b: BackendCfg) -> None:
            self._last_gen_probe[b.name] = time.time()
            body = {"model": b.models[0], "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1, "temperature": 0, "stream": False}
            headers = _auth_headers(b)
            t = self._cfg.generate_timeout_seconds
            try:
                # wait_for bounds the whole call: httpx's read timeout restarts per chunk.
                r = await asyncio.wait_for(self._client.post(
                    f"{b.base_url.rstrip('/')}/chat/completions", json=body, headers=headers, timeout=t), t)
                ok = probe_ok(r.status_code)
                if not ok:
                    self.note_error(b.name, status_error(r.status_code, "1-token probe"), r.status_code)
            except (httpx.HTTPError, OSError, asyncio.TimeoutError) as e:
                ok = False
                self.note_error(b.name, f"1-token probe failed: {type(e).__name__} {e}".strip())
            self._gen_failures[b.name] = 0 if ok else self._gen_failures.get(b.name, 0) + 1
            self._update(b.name)

        # Skip a backend while it serves a proxied request: an MLX server answers nothing until the
        # running prompt's prefill ends (measured 2026-10-19: a 1-token probe waited 70.5 s behind a
        # ~9k-char prompt), so a probe would mark a busy-but-fine backend down. That request's own
        # outcome is reported instead (report_success / report_failure).
        due = [b for b in self._backends.values() if b.probe_generate and b.models
               and self._inflight.get(b.name, 0) == 0 and (
                   not only_due or now - self._last_gen_probe.get(b.name, 0.0) >= self._cfg.generate_interval_seconds)]
        await asyncio.gather(*(one(b) for b in due))

    async def probe_once(self) -> None:
        """Probe everything now (startup, tests): /models for all, generation for opted-in backends."""
        self.refresh_drained()
        await self._probe_models()
        await self._probe_generate(only_due=False)
        if self.on_tick is not None:
            self.on_tick()

    async def _loop(self) -> None:
        while True:
            self.refresh_drained()
            await self._probe_models()
            if self.on_tick is not None:
                self.on_tick()
            # Generation probes can take up to generate_timeout_seconds; run them beside the loop so a
            # hung backend never delays the 5 s /models probes of the others.
            if self._gen_task is None or self._gen_task.done():
                self._gen_task = asyncio.create_task(self._probe_generate(only_due=True))
            await asyncio.sleep(self._cfg.interval_seconds)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        for t in (self._task, self._gen_task):
            if t is not None:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        self._task = self._gen_task = None
