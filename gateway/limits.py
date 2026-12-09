"""Per-key limits beyond requests/minute: concurrent requests, tokens per minute, tokens per day and month.

All are optional per key (unset = no limit) and read from the key's row on every request, so a change made
with `mmaas keys set-limits` applies to the next request without a reload. Expiry is checked with the key
itself (auth.py).

* Concurrent requests: counted from admission to the end of the response (queue wait and stream included).
  Over the limit -> 429 `concurrency_limited`. A key cannot occupy every slot of a backend this way.
* Tokens per minute: prompt + completion tokens of requests that *finished* in the last 60 s. A request is
  admitted while that sum is under the limit, so one large request can overshoot once; the next waits.
* Tokens per day / month: same rule, totals since local midnight / the 1st (UTC offset from config, KST by
  default). Loaded from the usage ledger the first time a key is seen in a period, then kept in memory
  and added to as requests finish — a restart loses nothing.

Tokens are counted as the ledger counts them (the backend's `usage`, or the flagged estimate).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

from . import metrics
from .storage import KeyRecord, Storage


class LimitExceeded(Exception):
    def __init__(self, kind: str, message: str, retry_after: float):
        super().__init__(message)
        self.kind, self.message, self.retry_after = kind, message, retry_after


class KeyLimits:
    def __init__(self, storage: Storage, utc_offset_hours: float = 9.0, clock=time.time):
        self._storage = storage
        self._tz = timezone(timedelta(hours=utc_offset_hours))
        self._clock = clock
        self._lock = threading.Lock()
        self._inflight: dict[int, int] = {}
        self._minute: dict[int, deque[tuple[float, int]]] = {}
        self._period: dict[tuple[int, str], tuple[float, int]] = {}  # (key, "day"|"month") -> (start, tokens)

    # ---- periods -------------------------------------------------------------

    def _starts(self, now: float) -> dict[str, tuple[float, float]]:
        """{"day": (start, next_start), "month": (...)} as epoch seconds in the configured time zone."""
        local = datetime.fromtimestamp(now, self._tz)
        day = local.replace(hour=0, minute=0, second=0, microsecond=0)
        month = day.replace(day=1)
        next_month = (month + timedelta(days=32)).replace(day=1)
        return {"day": (day.timestamp(), (day + timedelta(days=1)).timestamp()),
                "month": (month.timestamp(), next_month.timestamp())}

    def _used(self, key_id: int, period: str, start: float) -> int:
        hit = self._period.get((key_id, period))
        if hit is None or hit[0] != start:
            hit = (start, self._storage.tokens_since(key_id, start))
            self._period[(key_id, period)] = hit
        return hit[1]

    def usage(self, key_id: int) -> dict[str, int]:
        """Tokens used this minute / day / month (for `keys show` and the admin view)."""
        now = self._clock()
        with self._lock:
            starts = self._starts(now)
            return {"minute": self._minute_sum(key_id, now),
                    "day": self._used(key_id, "day", starts["day"][0]),
                    "month": self._used(key_id, "month", starts["month"][0]),
                    "inflight": self._inflight.get(key_id, 0)}

    def _minute_sum(self, key_id: int, now: float) -> int:
        q = self._minute.get(key_id)
        if not q:
            return 0
        while q and q[0][0] <= now - 60:
            q.popleft()
        return sum(t for _, t in q)

    # ---- admission -----------------------------------------------------------

    def admit(self, key: KeyRecord) -> None:
        """Take one concurrent-request place for `key` or raise LimitExceeded. Pair with leave()."""
        now = self._clock()
        with self._lock:
            if key.max_concurrent and self._inflight.get(key.id, 0) >= key.max_concurrent:
                self._deny(key, "concurrency_limited",
                           f"this key may have {key.max_concurrent} requests in flight at a time", 5)
            if key.tokens_per_minute:
                used = self._minute_sum(key.id, now)
                if used >= key.tokens_per_minute:
                    oldest = self._minute[key.id][0][0]
                    self._deny(key, "tokens_rate_limited",
                               f"token limit of {key.tokens_per_minute}/min reached ({used} used)", oldest + 60 - now)
            starts = self._starts(now)
            for period, limit in (("day", key.daily_tokens), ("month", key.monthly_tokens)):
                if not limit:
                    continue
                start, reset = starts[period]
                used = self._used(key.id, period, start)
                if used >= limit:
                    when = datetime.fromtimestamp(reset, self._tz).strftime("%Y-%m-%d %H:%M %z")
                    self._deny(key, "quota_exceeded",
                               f"{'daily' if period == 'day' else 'monthly'} token quota of {limit} reached "
                               f"({used} used); resets {when}", reset - now)
            self._inflight[key.id] = self._inflight.get(key.id, 0) + 1

    def leave(self, key_id: int) -> None:
        with self._lock:
            self._inflight[key_id] = max(0, self._inflight.get(key_id, 0) - 1)

    def add_tokens(self, key_id: int, tokens: int) -> None:
        """Called when a request's usage is recorded."""
        if tokens <= 0:
            return
        now = self._clock()
        with self._lock:
            self._minute.setdefault(key_id, deque()).append((now, tokens))
            starts = self._starts(now)
            for period in ("day", "month"):
                hit = self._period.get((key_id, period))
                if hit is not None and hit[0] == starts[period][0]:
                    self._period[(key_id, period)] = (hit[0], hit[1] + tokens)
                # else: loaded from the ledger (which already has this row) the next time it is needed

    @staticmethod
    def _deny(key: KeyRecord, kind: str, message: str, retry_after: float):
        metrics.KEY_LIMITED.labels(key=key.name, reason=kind).inc()
        raise LimitExceeded(kind, message, max(1, math.ceil(retry_after)))
