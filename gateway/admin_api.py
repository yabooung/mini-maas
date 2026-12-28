"""Admin page and its JSON API under /admin (keys, limits, backends, usage, request log, audit).

Only keys created with `mmaas keys create --admin` get in; the page itself holds no secret and asks for that
key. Every change is written to the audit table as `admin:<key name>`. Backend keys and API key hashes are
never sent to the browser; a new API key's plaintext is returned once, at creation.

The page and its fonts are served by the gateway itself (no CDN), so it looks the same on the tailnet and
offline. It is only as reachable as the gateway port (private network address only in production).
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import backend_admin
from .auth import require_key
from .storage import TIERS, KeyRecord

STATIC = Path(__file__).parent / "admin" / "static"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


async def require_admin(request: Request) -> KeyRecord:
    rec = await require_key(request)  # same checks as any key: hash, revoked, expired, IP, rate limit
    if not rec.admin:
        raise HTTPException(403, {"error": {"message": "this key is not an admin key", "type": "not_admin"}})
    return rec


def _actor(rec: KeyRecord) -> str:
    return f"admin:{rec.name}"


class KeyIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    tier: str | None = None
    backends: list[str] | None = None          # [] = unrestricted
    ip_allow: list[str] | None = None
    rate_per_minute: int | None = Field(default=None, ge=0)
    max_concurrent: int | None = Field(default=None, ge=0)
    tokens_per_minute: int | None = Field(default=None, ge=0)
    daily_tokens: int | None = Field(default=None, ge=0)
    monthly_tokens: int | None = Field(default=None, ge=0)
    expires: str | None = None                  # YYYY-MM-DD, or "never"
    admin: bool = False


class BackendIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)   # stored in the DB, never returned
    api_key_env: str | None = None
    models: list[str] | None = None
    aliases: dict[str, str] | None = None
    priority: int | None = None
    name_priority: dict[str, int] | None = None   # replaces the whole map; {} clears it
    max_input_tokens: int | None = Field(default=None, ge=1)
    max_concurrency: int | None = Field(default=None, ge=0)  # 0 = no cap
    accept_overflow: bool | None = None
    cache_salt: bool | None = None
    probe_generate: bool | None = None
    exact_fit: bool | None = None
    min_output_tokens: int | None = Field(default=None, ge=0)  # 0 = unset
    timeout_seconds: float | None = Field(default=None, gt=0)
    drained: bool = False
    dry_run: bool = False


def build_admin_router(state, refresh_backends) -> APIRouter:
    """`state` is the gateway state; `refresh_backends()` re-reads the backend list from the DB and applies it
    (router, health, queue) and returns an awaitable probe so a new backend is checked right away."""
    r = APIRouter()
    st = state.storage
    tz = timezone(timedelta(hours=state.cfg.ratelimit.quota_utc_offset_hours))

    def expiry(spec: str | None) -> float | None:
        if spec is None or spec.strip().lower() in ("", "never", "none"):
            return None
        try:
            day = datetime.strptime(spec.strip(), "%Y-%m-%d").replace(tzinfo=tz)
        except ValueError:
            raise HTTPException(400, {"error": {"message": "expires must be YYYY-MM-DD or never",
                                                "type": "invalid_request"}}) from None
        return (day + timedelta(days=1)).timestamp()

    def key_view(k: KeyRecord) -> dict:
        u = state.limits.usage(k.id)
        now = time.time()
        return {"id": k.id, "name": k.name, "prefix": k.prefix, "tier": k.tier, "admin": k.admin,
                "status": "revoked" if k.revoked else ("expired" if k.expires_at and now >= k.expires_at else "active"),
                "backends": list(k.backends or []), "ip_allow": list(k.ip_allow or []),
                "rate_per_minute": k.rate_per_minute, "default_rate_per_minute": state.cfg.ratelimit.default_per_minute,
                "max_concurrent": k.max_concurrent, "tokens_per_minute": k.tokens_per_minute,
                "daily_tokens": k.daily_tokens, "monthly_tokens": k.monthly_tokens, "expires_at": k.expires_at,
                "created_at": k.created_at, "revoked_at": k.revoked_at, "used": u}

    def live_backends() -> dict:
        snap = state.health.snapshot()
        q = state.scheduler.snapshot()
        for n, s in q["backends"].items():
            if n in snap:
                snap[n].update(s)
        return {"backends": snap, "queue": q["waiting"]}

    def backend_view(b, live: dict) -> dict:
        spec, stored = backend_admin.spec_of(b)
        spec.pop("api_key_env", None)
        return {**spec, "key": ("env " + b.api_key_env) if b.api_key_env else ("stored" if stored else "none"),
                "live": live.get(b.name)}

    def no_db_store():
        if state.cfg.routing.backends_store != "db":
            raise HTTPException(409, {"error": {"message": "backends are listed in the YAML (routing.backends_store: "
                                                           "yaml); edit the file and run `mmaas reload`",
                                                "type": "backends_in_yaml"}})

    # ---- page ------------------------------------------------------------------------------------

    @r.get("/admin", include_in_schema=False)
    @r.get("/admin/", include_in_schema=False)
    async def page():
        return FileResponse(STATIC / "index.html", headers={"Content-Security-Policy": CSP,
                                                            "Cache-Control": "no-store"})

    @r.get("/admin/static/{path:path}", include_in_schema=False)
    async def static(path: str):
        f = (STATIC / path).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():
            raise HTTPException(404)
        return FileResponse(f, headers={"Cache-Control": "max-age=86400" if path.startswith("fonts/") else "no-cache"})

    # ---- overview --------------------------------------------------------------------------------

    @r.get("/admin/api/overview")
    async def overview(admin: KeyRecord = Depends(require_admin)):
        now = time.time()
        day0 = datetime.fromtimestamp(now, tz).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        live = live_backends()
        by_backend = st.usage_report(day0, "backend")
        return {"now": now, "utc_offset_hours": state.cfg.ratelimit.quota_utc_offset_hours,
                "backends_store": state.cfg.routing.backends_store, "you": admin.name,
                "backends": [backend_view(b, live["backends"]) for b in
                             sorted(state.cfg.routing.backends, key=lambda b: (b.priority, b.name))],
                "queue": live["queue"], "today_by_backend": by_backend,
                "today": {"requests": sum(x["requests"] for x in by_backend),
                          "errors": sum(x["errors"] for x in by_backend),
                          "tokens": sum((x["prompt_tokens"] or 0) + (x["completion_tokens"] or 0) for x in by_backend)}}

    # ---- keys ------------------------------------------------------------------------------------

    @r.get("/admin/api/keys")
    async def keys(_: KeyRecord = Depends(require_admin)):
        return {"tiers": list(TIERS), "keys": [key_view(k) for k in st.list_keys()]}

    def apply_key_fields(key_id: int, body: KeyIn, fields: set[str]) -> None:
        lim = {f: getattr(body, f) for f in ("rate_per_minute", "max_concurrent", "tokens_per_minute", "daily_tokens",
                                             "monthly_tokens") if f in fields}
        if "expires" in fields:
            lim["expires_at"] = expiry(body.expires)
        if lim:
            st.set_limits(key_id, **lim)
        if "tier" in fields and body.tier:
            st.set_tier(key_id, body.tier)
        if "backends" in fields:
            unknown = [n for n in body.backends or [] if n not in {b.name for b in state.cfg.routing.backends}]
            if unknown:
                raise HTTPException(400, {"error": {"message": f"unknown backend(s): {', '.join(unknown)}",
                                                    "type": "invalid_request"}})
            st.set_backends(key_id, body.backends or None)

    @r.post("/admin/api/keys")
    async def create_key(body: KeyIn, admin: KeyRecord = Depends(require_admin)):
        if not body.name:
            raise HTTPException(400, {"error": {"message": "name is required", "type": "invalid_request"}})
        if body.tier and body.tier not in TIERS:
            raise HTTPException(400, {"error": {"message": f"tier must be one of {', '.join(TIERS)}",
                                                "type": "invalid_request"}})
        plain, rec = st.create_key(body.name, body.ip_allow or None, None, None, body.tier, admin=body.admin)
        apply_key_fields(rec.id, body, body.model_fields_set - {"name", "tier", "ip_allow", "admin"})
        st.audit(_actor(admin), "keys.create", body.name, body.model_dump(exclude_unset=True))
        return {"key": plain, "record": key_view(st.get_key(rec.id))}

    @r.patch("/admin/api/keys/{key_id}")
    async def update_key(key_id: int, body: KeyIn, admin: KeyRecord = Depends(require_admin)):
        rec = st.get_key(key_id)
        if rec is None:
            raise HTTPException(404, {"error": {"message": "no key with that id", "type": "not_found"}})
        if body.tier is not None and body.tier not in TIERS:
            raise HTTPException(400, {"error": {"message": f"tier must be one of {', '.join(TIERS)}",
                                                "type": "invalid_request"}})
        apply_key_fields(key_id, body, body.model_fields_set - {"name", "ip_allow", "admin"})
        st.audit(_actor(admin), "keys.update", rec.name, body.model_dump(exclude_unset=True))
        return key_view(st.get_key(key_id))

    @r.post("/admin/api/keys/{key_id}/revoke")
    async def revoke_key(key_id: int, admin: KeyRecord = Depends(require_admin)):
        rec = st.get_key(key_id)
        if rec is None:
            raise HTTPException(404, {"error": {"message": "no key with that id", "type": "not_found"}})
        if rec.id == admin.id:
            raise HTTPException(400, {"error": {"message": "an admin key cannot revoke itself",
                                                "type": "invalid_request"}})
        st.revoke_key(key_id)
        st.audit(_actor(admin), "keys.revoke", rec.name, None)
        return key_view(st.get_key(key_id))

    # ---- backends --------------------------------------------------------------------------------

    @r.get("/admin/api/backends")
    async def backends(_: KeyRecord = Depends(require_admin)):
        live = live_backends()
        return {"store": state.cfg.routing.backends_store, "queue": live["queue"],
                "backends": [backend_view(b, live["backends"]) for b in
                             sorted(state.cfg.routing.backends, key=lambda b: (b.priority, b.name))]}

    async def check_and_store(body: BackendIn, admin: KeyRecord, action: str, old=None) -> JSONResponse | dict:
        fields = backend_admin.spec_of(old)[0] if old else {"name": body.name, "models": []}
        key = None
        if body.api_key:
            key, fields["api_key_env"] = body.api_key.strip(), None
        elif body.api_key_env:
            fields["api_key_env"] = body.api_key_env
        elif old is not None and not old.api_key_env:
            key = old.api_key
        for f in ("base_url", "models", "aliases", "priority", "name_priority", "max_input_tokens", "accept_overflow",
                  "cache_salt", "probe_generate", "exact_fit", "timeout_seconds"):
            v = getattr(body, f)
            if v is not None:
                fields[f] = v
        if body.max_concurrency is not None:
            fields["max_concurrency"] = body.max_concurrency or None
        if body.min_output_tokens is not None:
            fields["min_output_tokens"] = body.min_output_tokens or None
        if not fields.get("base_url"):
            raise HTTPException(400, {"error": {"message": "base_url is required", "type": "invalid_request"}})
        try:
            b, report = await backend_admin.prepare(state.client, fields, key)
        except (backend_admin.AdminError, ValueError) as e:
            return JSONResponse({"error": {"message": str(e), "type": "backend_check_failed"}}, status_code=422)
        spec, stored = backend_admin.spec_of(b)
        if body.dry_run:
            shown = "stored" if stored else ("env " + b.api_key_env if b.api_key_env else "none")
            return {"dry_run": True, "report": report, "backend": {**spec, "key": shown}}
        if action == "backends.add" and body.drained:
            st.drain_backend(b.name, "added drained")
        st.put_backend(spec, stored, _actor(admin), action)
        probe = refresh_backends()
        await probe
        return {"report": report, "backend": backend_view(b, live_backends()["backends"])}

    @r.post("/admin/api/backends")
    async def add_backend(body: BackendIn, admin: KeyRecord = Depends(require_admin)):
        no_db_store()
        if not body.name:
            raise HTTPException(400, {"error": {"message": "name is required", "type": "invalid_request"}})
        if any(b.name == body.name for b in state.cfg.routing.backends):
            raise HTTPException(409, {"error": {"message": f"backend '{body.name}' exists", "type": "exists"}})
        return await check_and_store(body, admin, "backends.add")

    def find(name: str):
        b = next((b for b in state.cfg.routing.backends if b.name == name), None)
        if b is None:
            raise HTTPException(404, {"error": {"message": f"unknown backend '{name}'", "type": "not_found"}})
        return b

    @r.patch("/admin/api/backends/{name}")
    async def update_backend(name: str, body: BackendIn, admin: KeyRecord = Depends(require_admin)):
        no_db_store()
        old = find(name)
        body.name = name
        return await check_and_store(body, admin, "backends.set", old)

    @r.post("/admin/api/backends/{name}/drain")
    async def drain(name: str, request: Request, admin: KeyRecord = Depends(require_admin)):
        find(name)
        try:
            reason = (await request.json() or {}).get("reason")
        except ValueError:
            reason = None
        st.drain_backend(name, reason or None)
        state.health.refresh_drained()
        st.audit(_actor(admin), "backends.drain", name, {"reason": reason})
        return live_backends()["backends"].get(name)

    @r.post("/admin/api/backends/{name}/undrain")
    async def undrain(name: str, admin: KeyRecord = Depends(require_admin)):
        find(name)
        st.undrain_backend(name)
        state.health.refresh_drained()
        state.scheduler.dispatch()
        st.audit(_actor(admin), "backends.undrain", name, None)
        return live_backends()["backends"].get(name)

    removing: dict[str, asyncio.Task] = {}

    @r.delete("/admin/api/backends/{name}")
    async def remove_backend(name: str, force: bool = False, wait_seconds: float = 1800,
                             admin: KeyRecord = Depends(require_admin)):
        """Drain now; delete once 0 requests are in flight (in the background). 202 while waiting."""
        no_db_store()
        find(name)
        orphans = backend_admin.orphaned_names(state.cfg.routing.backends, name)
        if orphans and not force:
            return JSONResponse({"error": {"message": f"only {name} serves {', '.join(orphans)}; those requests would "
                                                      "fail. Add another backend for them first, or force.",
                                           "type": "would_orphan", "names": orphans}}, status_code=409)
        st.drain_backend(name, "being removed")
        state.health.refresh_drained()
        st.audit(_actor(admin), "backends.remove_requested", name, {"force": force})

        async def finish():
            deadline = time.monotonic() + wait_seconds
            while state.health.snapshot().get(name, {}).get("inflight", 0) > 0 and time.monotonic() < deadline:
                await asyncio.sleep(1)
            if state.health.snapshot().get(name, {}).get("inflight", 0) > 0:
                st.audit("gateway", "backends.remove_timed_out", name, {"left_drained": True})
                return
            st.delete_backend(name, _actor(admin))
            await refresh_backends()
        if name not in removing or removing[name].done():
            removing[name] = asyncio.create_task(finish())
        if state.health.snapshot().get(name, {}).get("inflight", 0) == 0:
            await removing[name]
            return {"removed": name}
        return JSONResponse({"removing": name, "inflight": state.health.snapshot()[name]["inflight"]}, status_code=202)

    # ---- usage, requests, audit ------------------------------------------------------------------

    @r.get("/admin/api/usage")
    async def usage(since: str = "24h", by: str = "key", _: KeyRecord = Depends(require_admin)):
        from .cli import _since
        if by not in ("key", "model", "backend", "day"):
            raise HTTPException(400, {"error": {"message": "by must be key, model, backend or day",
                                                "type": "invalid_request"}})
        try:
            t0 = _since(since)
        except (ValueError, SystemExit):
            raise HTTPException(400, {"error": {"message": "since like 24h, 7d, 30d",
                                                "type": "invalid_request"}}) from None
        return {"since": t0, "by": by, "rows": st.usage_report(t0, by, state.cfg.ratelimit.quota_utc_offset_hours)}

    def local_day(spec: str, name: str) -> float:
        """'YYYY-MM-DD' -> that day's local midnight (quota time zone, KST by default) as a Unix time."""
        try:
            return datetime.strptime(spec.strip(), "%Y-%m-%d").replace(tzinfo=tz).timestamp()
        except ValueError:
            raise HTTPException(400, {"error": {"message": f"{name} must be YYYY-MM-DD",
                                                "type": "invalid_request"}}) from None

    @r.get("/admin/api/requests")
    async def requests_(limit: int = 200, key_id: int | None = None, errors_only: bool = False,
                        before_id: int | None = None, date_from: str | None = None, date_to: str | None = None,
                        _: KeyRecord = Depends(require_admin)):
        """Request log, newest first. `before_id` = the `next_before` of the previous page ("more"); `date_from` and
        `date_to` are local days, both included. `next_before` is null when there is nothing older."""
        limit = max(1, min(limit, 1000))
        since = local_day(date_from, "date_from") if date_from else None
        until = local_day(date_to, "date_to") + 86400 if date_to else None   # through the end of that day
        rows = st.recent_requests(limit, key_id, errors_only, before_id=before_id, since_ts=since, until_ts=until)
        return {"rows": rows, "next_before": rows[-1]["id"] if len(rows) == limit else None}

    @r.get("/admin/api/audit")
    async def audit(limit: int = 100, _: KeyRecord = Depends(require_admin)):
        return {"rows": st.audit_rows(max(1, min(limit, 1000)))}

    return r
