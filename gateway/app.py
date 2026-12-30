"""FastAPI application: OpenAI-compatible proxy with auth, metering, routing, fallback, metrics."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import signal
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics
from .admin_api import build_admin_router
from .auth import require_key
from .backend_admin import effective_backends
from .config import GatewayConfig, load_config
from .health import UPSTREAM_AUTH_FAILED, HealthMonitor, status_error
from .limits import KeyLimits, LimitExceeded
from .ratelimit import TokenBucketLimiter
from .reqlog import RequestLogger
from .router import (
    Candidate,
    RouteError,
    Router,
    estimate_request_tokens,
    estimate_tokens,
    raise_output_limit,
    requested_output_tokens,
)
from .scheduler import NoBackend, QueueTimeout, Scheduler
from .storage import KeyRecord, Storage, UsageRow
from .tokencount import count_tokens

log = logging.getLogger("uvicorn.error")  # same stream and format as the server's own messages

# Sections a reload applies live; the rest (listen, auth, storage, logging, health) need a restart.
_LIVE_SECTIONS = ("routing", "tools", "ratelimit")

_HOP_HEADERS = {"host", "authorization", "content-length", "connection", "transfer-encoding",
                "keep-alive", "accept-encoding"}


class _Lease:
    """One backend slot plus its upstream response, held by one request. close() frees both exactly once,
    whichever way the request ends: answered, failed over, cancelled, or the client gone before or during
    a stream. Without it a client that left before the first byte (Starlette never starts the body
    generator then, so its `finally` never runs) kept the slot forever; with a cap of 1 that blocks the
    backend until restart."""

    def __init__(self, sched: Scheduler, health: HealthMonitor, name: str):
        self._sched, self._health, self.name = sched, health, name
        self.resp: httpx.Response | None = None
        self.on_abandon: Callable[[], None] | None = None  # ledger row for a stream that never started
        self._open = True
        health.request_started(name)

    async def close(self) -> None:
        if not self._open:
            return
        self._open = False
        try:
            if self.on_abandon is not None:
                self.on_abandon()
            if self.resp is not None:
                await self.resp.aclose()
        finally:  # synchronous, so it also runs when the await above is cancelled
            self._health.request_finished(self.name)
            self._sched.release(self.name)


class _LeasedStream(StreamingResponse):
    def __init__(self, content, lease: _Lease, **kw):
        super().__init__(content, **kw)
        self._lease = lease
        self.after_close: list[Callable[[], None]] = []

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self._lease.close()
            finally:
                for fn in self.after_close:
                    fn()


@dataclass
class GatewayState:
    cfg: GatewayConfig
    storage: Storage
    limiter: TokenBucketLimiter
    client: httpx.AsyncClient
    health: HealthMonitor
    router: Router
    log: RequestLogger
    scheduler: Scheduler
    limits: KeyLimits


def _error(status: int, message: str, kind: str, rid: str, **headers: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status,
                        headers={"X-Request-ID": rid, **headers})


def _usage_from(obj) -> tuple[int, int] | None:
    u = obj.get("usage") if isinstance(obj, dict) else None
    if not isinstance(u, dict):
        return None
    try:
        return int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
    except (TypeError, ValueError):
        return None


def _cache_salt(key: KeyRecord, client_salt: str | None) -> str:
    """Prefix-cache salt sent to `cache_salt` backends: unique per key, and per client salt within a key.

    Seeded by the key's SHA-256, which only the gateway holds, so it is identical on every replica and
    across restarts (cache reuse survives load balancing) yet no client can compute another key's salt.
    A client's own salt (e.g. a chat app's per-user value) splits its key's cache further."""
    raw = f"mmaas-cache-salt/v1\0{key.key_hash}\0{client_salt or ''}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _completion_text(obj) -> str:
    out = []
    for ch in (obj.get("choices") or []) if isinstance(obj, dict) else []:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message") or ch.get("delta") or {}
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            out.append(msg["content"])
        elif isinstance(ch.get("text"), str):
            out.append(ch["text"])
    return "".join(out)


def load_static_keys(cfg: GatewayConfig, storage: Storage) -> int:
    """Load keys from auth.static_keys_file (if set and present). Returns how many were loaded."""
    path = cfg.auth.static_keys_file
    if not path:
        return 0
    from pathlib import Path

    import yaml
    p = Path(path)
    if not p.exists():
        return 0
    entries = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    for e in entries:
        storage.ensure_static_key(e["name"], str(e["sha256"]).lower(), e.get("rate_per_minute"),
                                  e.get("backends"), e.get("ip_allow"), e.get("tier"))
    return len(entries)


def create_app(cfg: GatewayConfig, *, client: httpx.AsyncClient | None = None,
               storage: Storage | None = None, run_health_loop: bool = True,
               config_path: str | None = None) -> FastAPI:
    client = client or httpx.AsyncClient(timeout=None)
    storage = storage or Storage(cfg.storage.sqlite_path)
    load_static_keys(cfg, storage)
    cfg.routing.backends = effective_backends(cfg.routing, storage, log)
    health = HealthMonitor(cfg.routing.backends, cfg.health, client, drain_source=storage.drained_backends)
    for b in cfg.routing.backends:
        metrics.BACKEND_HEALTHY.labels(backend=b.name).set(1)
    health.refresh_drained()
    state = GatewayState(
        cfg=cfg, storage=storage, limiter=TokenBucketLimiter(), client=client, health=health,
        router=Router(cfg.routing, health), log=RequestLogger(cfg.logging.meta_log, cfg.logging.body_log),
        scheduler=Scheduler(cfg.routing.backends, health, cfg.routing.affinity_ttl_seconds),
        limits=KeyLimits(storage, cfg.ratelimit.quota_utc_offset_hours),
    )
    health.on_tick = state.scheduler.dispatch  # a backend that recovers or is undrained serves waiters
    recent: deque[dict] = deque()  # last finished requests for GET /recent (logging.recent_requests)

    def reload_config() -> dict:
        """Re-read the config file and apply backends, tools and rate limits without a restart (requests
        in flight are not touched). An invalid file raises and changes nothing."""
        if not config_path:
            raise RuntimeError("started without a config path; nothing to reload")
        new = load_config(config_path)
        yaml_names = [b.name for b in new.routing.backends]
        new.routing.backends = effective_backends(new.routing, storage, log)
        needs_restart = [k for k in type(cfg).model_fields if k not in _LIVE_SECTIONS
                         and getattr(new, k) != getattr(cfg, k)]
        before = {b.name for b in cfg.routing.backends}
        for k in _LIVE_SECTIONS:
            setattr(cfg, k, getattr(new, k))
        state.router.update(cfg.routing)
        health.update_backends(cfg.routing.backends)
        health.refresh_drained()
        state.scheduler.update_backends(cfg.routing.backends, cfg.routing.affinity_ttl_seconds)
        after = [b.name for b in cfg.routing.backends]
        return {"backends": after, "added": [n for n in after if n not in before],
                "removed": sorted(before - set(after)), "tools": [t.name for t in cfg.tools],
                "needs_restart": needs_restart, "backends_store": cfg.routing.backends_store,
                **({"yaml_backends_ignored": yaml_names} if cfg.routing.backends_store == "db"
                   and sorted(yaml_names) != sorted(after) else {})}

    async def reload_and_probe() -> None:
        try:
            info = reload_config()
        except Exception as e:  # keep serving with the running config
            log.error("config reload FAILED, running config unchanged: %s", e)
            return
        await health.probe_once()
        log.warning("config reloaded from %s: %s", config_path, json.dumps(info, ensure_ascii=False))

    reload_tasks: set[asyncio.Task] = set()

    def on_sighup() -> None:
        t = asyncio.ensure_future(reload_and_probe())
        reload_tasks.add(t)
        t.add_done_callback(reload_tasks.discard)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if run_health_loop:
            await health.probe_once()
            health.start()
        hup = getattr(signal, "SIGHUP", None)  # `mmaas reload` / `docker kill -s HUP` (not on Windows)
        if hup is not None and config_path:
            try:
                asyncio.get_running_loop().add_signal_handler(hup, on_sighup)
            except (NotImplementedError, RuntimeError):
                pass
        try:
            yield
        finally:
            await health.stop()
            await client.aclose()
            state.log.close()
            storage.close()

    app = FastAPI(title="mini-maas gateway", lifespan=lifespan)
    app.state.gw = state
    app.state.reload_config = reload_config

    def refresh_backends():
        """After an admin change in the DB: apply the backend list now (no file re-read). Returns a probe
        to await so a new backend is checked at once instead of at the next health tick."""
        cfg.routing.backends = effective_backends(cfg.routing, storage, log)
        state.router.update(cfg.routing)
        health.update_backends(cfg.routing.backends)
        health.refresh_drained()
        state.scheduler.update_backends(cfg.routing.backends, cfg.routing.affinity_ttl_seconds)
        return health.probe_once()

    app.include_router(build_admin_router(state, refresh_backends))

    # ---- plumbing ---------------------------------------------------------

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/readyz")
    async def readyz():
        snap = health.snapshot()
        q = state.scheduler.snapshot()
        for n, s in q["backends"].items():
            if n in snap:
                snap[n].update(s)
        if any(v["healthy"] and not v["drained"] for v in snap.values()):
            return {"ready": True, "backends": snap, "queue": q["waiting"]}
        return JSONResponse({"ready": False, "backends": snap, "queue": q["waiting"]}, status_code=503)

    @app.get("/metrics")
    async def prom():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/recent")
    async def recent_requests(backend: str | None = None, since: float = 0.0, limit: int = 200):
        # Unauthenticated like /metrics, and off unless logging.recent_requests is set: who (key name) sent
        # what size of request to which backend, for a dashboard next to the model server. It carries no
        # client address and no content. `since` (a `ts` or `now` from an earlier answer) returns newer rows.
        if not cfg.logging.recent_requests:
            raise HTTPException(404, {"error": {"message": "recent requests are off (logging.recent_requests)",
                                                "type": "not_enabled"}})
        rows = [r for r in recent if r["ts"] > since and (backend is None or r["backend"] == backend)]
        return {"now": round(time.time(), 3), "requests": rows[-max(1, min(limit, 1000)):]}

    @app.get("/admin/backends")
    async def backends(_: KeyRecord = Depends(require_key)):
        return health.snapshot()

    @app.get("/v1/models")
    async def models():
        # Unauthenticated on purpose: OpenAI clients (and health probes written for a bare vLLM,
        # e.g. `urlopen(base + "/models")`) call this without a key. The list is not secret on an
        # internal network, and it carries no usage. Completions still require a key.
        return {"object": "list", "data": state.router.served_models()}

    # ---- LLM proxy --------------------------------------------------------

    def finalize(*, rid: str, key: KeyRecord, path: str, model_req: str | None, cand: Candidate | None,
                 status: int, stream: bool, usage: tuple[int, int] | None, est_prompt: int,
                 completion_text: str, t0: float, ttft: float | None, fallback_from: str | None,
                 req_body: dict | None, client_ip: str, queue_ms: float | None = None) -> None:
        latency_ms = (time.perf_counter() - t0) * 1000
        backend = cand.backend.name if cand else None
        model_act = cand.model if cand else None
        if usage is not None:
            p_tok, c_tok, estimated = usage[0], usage[1], False
        elif backend is None or (status >= 400 and status != 499):
            # Failed or unrouted requests are not metered: no tokens, and not flagged as an estimate.
            # 499 (client left mid-stream) is still estimated: the backend did generate those tokens.
            p_tok, c_tok, estimated = 0, 0, False
        else:
            p_tok, c_tok, estimated = est_prompt, estimate_tokens(completion_text), True
            metrics.TOKENS_ESTIMATED.labels(backend=backend).inc()
        storage.record_usage(UsageRow(
            request_id=rid, key_id=key.id, path=path, model_requested=model_req, model_actual=model_act,
            backend=backend, status=status, stream=stream, prompt_tokens=p_tok, completion_tokens=c_tok,
            usage_estimated=estimated, latency_ms=latency_ms, ttft_ms=ttft * 1000 if ttft else None,
            fallback_from=fallback_from, queue_ms=round(queue_ms, 1) if queue_ms else None,
        ))
        state.limits.add_tokens(key.id, p_tok + c_tok)
        lb, lm = backend or "none", model_act or (model_req or "none")
        metrics.REQUESTS.labels(path=path, backend=lb, model=lm, status=str(status)).inc()
        metrics.LATENCY.labels(backend=lb, model=lm).observe(latency_ms / 1000)
        if ttft is not None:
            metrics.TTFT.labels(backend=lb, model=lm).observe(ttft)
        metrics.KEY_REQUESTS.labels(key=key.name, backend=lb, result="ok" if status < 400 else "error").inc()
        if status < 400:
            metrics.TOKENS.labels(backend=lb, model=lm, kind="prompt").inc(p_tok)
            metrics.TOKENS.labels(backend=lb, model=lm, kind="completion").inc(c_tok)
            metrics.KEY_TOKENS.labels(key=key.name, backend=lb, kind="prompt").inc(p_tok)
            metrics.KEY_TOKENS.labels(key=key.name, backend=lb, kind="completion").inc(c_tok)
        if cfg.logging.recent_requests:
            recent.append({"ts": round(time.time(), 3), "key": key.name, "backend": backend, "model": model_req,
                           "status": status, "prompt_tokens": p_tok, "completion_tokens": c_tok,
                           "latency_ms": round(latency_ms, 1)})
            while len(recent) > cfg.logging.recent_requests:
                recent.popleft()
        state.log.meta({
            "request_id": rid, "key": key.name, "ip": client_ip, "path": path,
            "model_requested": model_req, "model_actual": model_act, "backend": backend,
            "status": status, "stream": stream, "prompt_tokens": p_tok, "completion_tokens": c_tok,
            "usage_estimated": estimated, "latency_ms": round(latency_ms, 1),
            "ttft_ms": round(ttft * 1000, 1) if ttft else None, "fallback_from": fallback_from,
            "tier": key.tier, "queue_ms": round(queue_ms, 1) if queue_ms else None,
        })
        if state.log.body_enabled and req_body is not None:
            state.log.body({"request_id": rid, "request": req_body, "completion": completion_text})

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def llm_proxy(request: Request, key: KeyRecord = Depends(require_key)):
        """Per-key limits (concurrency, tokens/min, day/month quota) around the proxy. The concurrency place
        is held until the response is over: for a stream, until the stream ends."""
        try:
            state.limits.admit(key)
        except LimitExceeded as e:
            rid = request.headers.get("x-request-id") or uuid.uuid4().hex
            return _error(429, e.message, e.kind, rid, **{"Retry-After": str(e.retry_after)})
        try:
            resp = await _llm_proxy(request, key)
        except BaseException:
            state.limits.leave(key.id)
            raise
        if isinstance(resp, _LeasedStream):
            resp.after_close.append(lambda: state.limits.leave(key.id))
        else:
            state.limits.leave(key.id)
        return resp

    async def _exact_sizes(model_req: str, body: dict, est_prompt: int, out_tokens: int,
                           allowed: tuple[str, ...] | None) -> dict[str, int]:
        """Exact prompt sizes from the tokenizers of `exact_fit` backends the estimate would pass by."""
        targets = state.router.exact_fit_targets(model_req, est_prompt, allowed, out_tokens)
        if not targets:
            return {}
        counts = await asyncio.gather(*(count_tokens(client, c.backend, c.model, body) for c in targets))
        out: dict[str, int] = {}
        for c, n in zip(targets, counts):
            if n is None:
                result = "error"
            else:
                out[c.backend.name] = n
                result = "fits" if n <= c.backend.max_input_tokens else "too_long"
            metrics.EXACT_FIT.labels(backend=c.backend.name, result=result).inc()
        return out

    async def _llm_proxy(request: Request, key: KeyRecord):
        t0 = time.perf_counter()
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        path = request.url.path
        ip = request.state.client_ip
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return _error(400, "request body must be a JSON object", "invalid_request", rid)
        model_req = body.get("model")
        if not isinstance(model_req, str) or not model_req:
            return _error(400, "'model' is required", "invalid_request", rid)
        client_salt = body.get("cache_salt")
        if client_salt is not None and (not isinstance(client_salt, str) or not client_salt):
            return _error(400, "'cache_salt' must be a non-empty string", "invalid_request", rid)
        stream = bool(body.get("stream"))
        est_prompt = estimate_request_tokens(body)
        out_tokens = requested_output_tokens(body)
        exact = await _exact_sizes(model_req, body, est_prompt, out_tokens, key.backends)
        try:
            cands = state.router.candidates(model_req, est_prompt, key.backends,
                                            output_tokens=out_tokens, exact=exact)
        except RouteError as e:
            finalize(rid=rid, key=key, path=path, model_req=model_req, cand=None, status=e.status,
                     stream=stream, usage=None, est_prompt=est_prompt, completion_text="", t0=t0,
                     ttft=None, fallback_from=None, req_body=None, client_ip=ip)
            return _error(e.status, e.message, "routing", rid)
        if stream:
            so = body.get("stream_options")
            body["stream_options"] = {**(so if isinstance(so, dict) else {}), "include_usage": True}
        fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS}
        fwd_headers["x-request-id"] = rid

        fallback_from: str | None = None
        sched = state.scheduler
        sticky = (key.id, client_salt)            # same caller + salt -> same backend (prefix cache)
        deadline = time.monotonic() + cfg.routing.queue_timeout_seconds
        pool = list(cands)
        queue_ms = 0.0

        while pool:
            try:
                cand, waited = await sched.acquire(pool, key.tier, deadline - time.monotonic(), sticky)
            except QueueTimeout:
                finalize(rid=rid, key=key, path=path, model_req=model_req, cand=None, status=503, stream=stream,
                         usage=None, est_prompt=est_prompt, completion_text="", t0=t0, ttft=None,
                         fallback_from=fallback_from, req_body=None, client_ip=ip,
                         queue_ms=(time.perf_counter() - t0) * 1000)
                return _error(503, f"no free backend for '{model_req}' within "
                                   f"{cfg.routing.queue_timeout_seconds:g} s (queue)", "queue_timeout", rid,
                              **{"Retry-After": "30"})
            except NoBackend:
                break
            queue_ms += waited * 1000
            b = cand.backend
            lease = _Lease(sched, health, b.name)  # freed exactly once, on every path below
            handed_off = False
            try:
                upstream = dict(body, model=cand.model)
                if b.cache_salt:
                    upstream["cache_salt"] = _cache_salt(key, client_salt)
                if raise_output_limit(upstream, b.min_output_tokens):
                    metrics.OUTPUT_LIMIT_RAISED.labels(backend=b.name).inc()
                headers = dict(fwd_headers)
                if b.api_key:
                    headers["authorization"] = f"Bearer {b.api_key}"
                url = b.base_url.rstrip("/") + path.removeprefix("/v1")
                resp = None
                err: BaseException | None = None
                # Defensive: a connection that dies before any response (e.g. a pooled keep-alive socket to
                # a backend that restarted) gets one immediate retry on a fresh connection before we fall
                # back. Not observed in the compose verification (the fallback seen there was a backend
                # still loading its model, which is correct); counted in mmaas_connection_retries_total so
                # it can be checked in production. Timeouts and 5xx are not retried here.
                for attempt in (1, 2):
                    req = client.build_request("POST", url, json=upstream, headers=headers,
                                               timeout=b.timeout_seconds)
                    try:
                        resp = await client.send(req, stream=True)
                        break
                    except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError) as e:
                        err = e
                        if attempt == 1:
                            metrics.CONN_RETRIES.labels(backend=b.name).inc()
                            continue
                        resp = None
                    except (httpx.HTTPError, OSError) as e:
                        err = e
                        resp = None
                        break
                if resp is None:
                    health.report_failure(b.name, f"{path} failed: {type(err).__name__} {err}".strip())
                    fallback_from = fallback_from or b.name
                    pool = [c for c in pool if c.backend.name != b.name]
                    continue
                lease.resp = resp
                if resp.status_code >= 500 or resp.status_code in UPSTREAM_AUTH_FAILED:
                    # 401/403 here is the backend refusing the gateway's key, never the caller's fault
                    # (the caller's own key is checked above and not forwarded): fall back, answer 502.
                    health.report_failure(b.name, status_error(resp.status_code, path), resp.status_code)
                    fallback_from = fallback_from or b.name
                    pool = [c for c in pool if c.backend.name != b.name]
                    continue
                health.report_success(b.name)
                sched.remember(sticky, b.name)
                if fallback_from:
                    metrics.FALLBACKS.labels(from_backend=fallback_from, to_backend=b.name).inc()
                out_headers = {"X-Request-ID": rid, "X-MMaaS-Backend": b.name, "X-MMaaS-Model": cand.model}
                ctype = resp.headers.get("content-type", "application/json")

                if stream and resp.status_code == 200:
                    def abandoned(cand=cand):  # client left before the first byte was sent
                        finalize(rid=rid, key=key, path=path, model_req=model_req, cand=cand, status=499,
                                 stream=True, usage=None, est_prompt=est_prompt, completion_text="", t0=t0,
                                 ttft=None, fallback_from=fallback_from, req_body=body, client_ip=ip,
                                 queue_ms=queue_ms)
                    lease.on_abandon = abandoned

                    async def gen(resp=resp, lease=lease, cand=cand):
                        lease.on_abandon = None
                        ttft: float | None = None
                        usage: tuple[int, int] | None = None
                        text: list[str] = []
                        buf = ""
                        status = 200
                        try:
                            async for chunk in resp.aiter_bytes():
                                if ttft is None:
                                    ttft = time.perf_counter() - t0
                                yield chunk
                                buf += chunk.decode("utf-8", "replace")
                                while "\n" in buf:
                                    line, buf = buf.split("\n", 1)
                                    line = line.strip()
                                    if not line.startswith("data:"):
                                        continue
                                    payload = line[5:].strip()
                                    if not payload or payload == "[DONE]":
                                        continue
                                    try:
                                        obj = json.loads(payload)
                                    except ValueError:
                                        continue
                                    usage = _usage_from(obj) or usage
                                    text.append(_completion_text(obj))
                        except BaseException:
                            status = 499  # client went away or upstream broke mid-stream
                            raise
                        finally:
                            finalize(rid=rid, key=key, path=path, model_req=model_req, cand=cand,
                                     status=status, stream=True, usage=usage, est_prompt=est_prompt,
                                     completion_text="".join(text), t0=t0, ttft=ttft,
                                     fallback_from=fallback_from, req_body=body, client_ip=ip, queue_ms=queue_ms)
                            await lease.close()
                    handed_off = True
                    return _LeasedStream(gen(), lease, status_code=200, media_type=ctype, headers=out_headers)

                raw = await resp.aread()
            finally:
                if not handed_off:
                    await lease.close()
            usage, text = None, ""
            if resp.status_code == 200:
                try:
                    obj = json.loads(raw)
                    usage, text = _usage_from(obj), _completion_text(obj)
                except ValueError:
                    pass
            finalize(rid=rid, key=key, path=path, model_req=model_req, cand=cand, status=resp.status_code,
                     stream=False, usage=usage, est_prompt=est_prompt, completion_text=text, t0=t0,
                     ttft=None, fallback_from=fallback_from, req_body=body, client_ip=ip, queue_ms=queue_ms)
            return Response(content=raw, status_code=resp.status_code, media_type=ctype, headers=out_headers)

        status, msg, kind = ((502, f"all backends serving '{model_req}' failed", "upstream") if fallback_from
                             else (503, f"no healthy backend for '{model_req}'", "routing"))
        finalize(rid=rid, key=key, path=path, model_req=model_req, cand=None, status=status, stream=stream,
                 usage=None, est_prompt=est_prompt, completion_text="", t0=t0, ttft=None,
                 fallback_from=fallback_from, req_body=None, client_ip=ip, queue_ms=queue_ms)
        return _error(status, msg, kind, rid)

    # ---- tool proxy (non-LLM services behind the same keys/limits) ----------

    @app.api_route("/tools/{tool}/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def tool_proxy(tool: str, rest: str, request: Request, key: KeyRecord = Depends(require_key)):
        t0 = time.perf_counter()
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        target = next((t for t in cfg.tools if t.name == tool), None)
        if target is None:
            raise HTTPException(404, detail={"error": {"message": f"unknown tool '{tool}'", "type": "routing"}})
        url = target.base_url.rstrip("/") + "/" + rest
        if request.url.query:
            url += "?" + request.url.query
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS}
        headers["x-request-id"] = rid
        content = await request.body()
        try:
            resp = await client.request(request.method, url, content=content, headers=headers, timeout=60)
            status, raw = resp.status_code, resp.content
            ctype = resp.headers.get("content-type", "application/octet-stream")
        except (httpx.HTTPError, OSError) as e:
            status, ctype = 502, "application/json"
            raw = json.dumps({"error": {"message": str(e), "type": "upstream"}}).encode()
        latency_ms = (time.perf_counter() - t0) * 1000
        storage.record_usage(UsageRow(
            request_id=rid, key_id=key.id, path=f"/tools/{tool}", model_requested=None, model_actual=None,
            backend=tool, status=status, stream=False, prompt_tokens=0, completion_tokens=0,
            usage_estimated=False, latency_ms=latency_ms, ttft_ms=None,
        ))
        metrics.REQUESTS.labels(path=f"/tools/{tool}", backend=tool, model="none", status=str(status)).inc()
        metrics.LATENCY.labels(backend=tool, model="none").observe(latency_ms / 1000)
        state.log.meta({"request_id": rid, "key": key.name, "ip": request.state.client_ip,
                        "path": f"/tools/{tool}/{rest}", "backend": tool, "status": status,
                        "latency_ms": round(latency_ms, 1)})
        return Response(content=raw, status_code=status, media_type=ctype,
                        headers={"X-Request-ID": rid, "X-MMaaS-Backend": tool})

    return app
