"""Admin page and API: access control, keys and limits, backends (db store), nothing secret sent back."""

import copy

import httpx
import pytest

from gateway.app import create_app
from gateway.config import GatewayConfig
from gateway.storage import Storage
from tests.conftest import CONFIG, UpstreamState, auth, make_upstream


@pytest.fixture
def upstream_state():
    s = UpstreamState()
    s.model_cards["gpu-b"] = [{"id": "qwen-x", "max_model_len": 32768}]
    return s


async def make(upstream_state, tmp_path, store="db"):
    raw = copy.deepcopy(CONFIG)
    raw["storage"]["sqlite_path"] = str(tmp_path / "gw.db")
    raw["routing"]["backends_store"] = store
    up = httpx.AsyncClient(transport=httpx.ASGITransport(app=make_upstream(upstream_state)))
    st = Storage(raw["storage"]["sqlite_path"])
    app = create_app(GatewayConfig.model_validate(raw), client=up, storage=st, run_health_loop=False)
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw", timeout=30)
    admin, _ = st.create_key("ops", admin=True)
    return c, app.state.gw, up, st, auth(admin)


async def done(c, up, st):
    await c.aclose()
    await up.aclose()
    st.close()


async def test_page_fonts_and_access_control(upstream_state, tmp_path):
    c, gws, up, st, A = await make(upstream_state, tmp_path)
    r = await c.get("/admin")
    assert r.status_code == 200 and "mini-maas 관리" in r.text
    assert "script-src 'self'" in r.headers["content-security-policy"] and "cdn" not in r.text.lower()
    for f in ("admin.js", "admin.css", "fonts/Pretendard-Regular.woff2", "fonts/IBMPlexMono-Regular.woff2"):
        assert (await c.get(f"/admin/static/{f}")).status_code == 200, f
    assert (await c.get("/admin/static/../admin_api.py")).status_code == 404
    assert (await c.get("/admin/static/%2e%2e/admin_api.py")).status_code == 404
    assert (await c.get("/admin/api/overview")).status_code == 401
    user, _ = st.create_key("dev")
    r = await c.get("/admin/api/overview", headers=auth(user))
    assert r.status_code == 403 and r.json()["detail"]["error"]["type"] == "not_admin"
    r = await c.get("/admin/api/overview", headers=A)
    assert r.status_code == 200 and r.json()["you"] == "ops"
    assert {b["name"] for b in r.json()["backends"]} == {"llama-small", "llama-medium"}
    await done(c, up, st)


async def test_keys_create_once_update_limits_revoke_and_audit(upstream_state, tmp_path):
    c, gws, up, st, A = await make(upstream_state, tmp_path)
    r = await c.post("/admin/api/keys", headers=A, json={
        "name": "team-dev", "tier": "test", "backends": ["llama-medium"], "max_concurrent": 2,
        "daily_tokens": 1000, "expires": "2099-12-31"})
    assert r.status_code == 200
    plain, rec = r.json()["key"], r.json()["record"]
    assert plain.startswith("mm-") and rec["tier"] == "test" and rec["backends"] == ["llama-medium"]
    assert rec["max_concurrent"] == 2 and rec["daily_tokens"] == 1000 and rec["status"] == "active"
    listed = (await c.get("/admin/api/keys", headers=A)).text
    assert plain not in listed and "key_hash" not in listed
    # the new key works, within its pin
    r = await c.post("/v1/chat/completions", headers=auth(plain),
                     json={"model": "default", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    r = await c.patch(f"/admin/api/keys/{rec['id']}", headers=A,
                      json={"tier": "service", "daily_tokens": 0, "tokens_per_minute": 500, "expires": "never"})
    k = r.json()
    assert (k["tier"], k["daily_tokens"], k["tokens_per_minute"], k["expires_at"]) == ("service", None, 500, None)
    bad = await c.patch(f"/admin/api/keys/{rec['id']}", headers=A, json={"backends": ["nope"]})
    assert bad.status_code == 400
    assert (await c.post(f"/admin/api/keys/{rec['id']}/revoke", headers=A)).json()["status"] == "revoked"
    r = await c.post("/v1/chat/completions", headers=auth(plain),
                     json={"model": "default", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 401
    me = [k for k in (await c.get("/admin/api/keys", headers=A)).json()["keys"] if k["name"] == "ops"][0]
    assert (await c.post(f"/admin/api/keys/{me['id']}/revoke", headers=A)).status_code == 400
    acts = [(x["actor"], x["action"], x["target"]) for x in (await c.get("/admin/api/audit", headers=A)).json()["rows"]]
    assert ("admin:ops", "keys.create", "team-dev") in acts and ("admin:ops", "keys.revoke", "team-dev") in acts
    await done(c, up, st)


async def test_backends_add_dry_run_update_drain_remove(upstream_state, tmp_path):
    c, gws, up, st, A = await make(upstream_state, tmp_path)
    new = {"name": "gpu-b", "base_url": "http://gpu-b/v1", "api_key": "k-gpu-b-secret", "priority": 15,
           "max_concurrency": 16, "aliases": {"chat": "qwen-x"}, "cache_salt": True}
    upstream_state.require_key["gpu-b"] = "k-gpu-b-secret"
    r = await c.post("/admin/api/backends", headers=A, json={**new, "dry_run": True})
    assert r.status_code == 200 and r.json()["dry_run"] and r.json()["backend"]["max_input_tokens"] == 27852
    assert "gpu-b" not in {b.name for b in gws.cfg.routing.backends}
    r = await c.post("/admin/api/backends", headers=A, json={**new, "api_key": "wrong"})
    assert r.status_code == 422 and "rejects this key" in r.json()["error"]["message"]
    r = await c.post("/admin/api/backends", headers=A, json=new)
    assert r.status_code == 200 and r.json()["backend"]["live"]["healthy"] is True   # probed right away
    listed = (await c.get("/admin/api/backends", headers=A)).text
    assert "k-gpu-b-secret" not in listed and '"key":"stored"' in listed.replace(" ", "")
    dev, _ = st.create_key("dev")
    r = await c.post("/v1/chat/completions", headers=auth(dev), json={"model": "chat", "messages": [{"role": "user",
                                                                                                    "content": "x"}]})
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "gpu-b"
    r = await c.patch("/admin/api/backends/gpu-b", headers=A, json={"priority": 5, "max_concurrency": 0})
    b = r.json()["backend"]
    assert (b["priority"], b["max_concurrency"], b["key"]) == (5, None, "stored")     # stored key kept
    r = await c.post("/admin/api/backends/gpu-b/drain", headers=A, json={"reason": "학습"})
    assert r.json()["drained"] and r.json()["drain_reason"] == "학습"
    r = await c.post("/v1/chat/completions", headers=auth(dev), json={"model": "chat", "messages": [{"role": "user",
                                                                                                    "content": "x"}]})
    assert r.status_code == 503
    await c.post("/admin/api/backends/gpu-b/undrain", headers=A)
    r = await c.delete("/admin/api/backends/gpu-b", headers=A)
    assert r.status_code == 409 and r.json()["error"]["names"] == ["chat", "qwen-x"]
    r = await c.delete("/admin/api/backends/gpu-b?force=true", headers=A)
    assert r.status_code == 200 and r.json() == {"removed": "gpu-b"}
    assert "gpu-b" not in {b.name for b in gws.cfg.routing.backends}
    acts = [x["action"] for x in (await c.get("/admin/api/audit", headers=A)).json()["rows"]]
    assert {"backends.add", "backends.set", "backends.drain", "backends.undrain", "backends.remove"} <= set(acts)
    await done(c, up, st)


async def test_yaml_store_allows_drain_but_not_edits(upstream_state, tmp_path):
    c, gws, up, st, A = await make(upstream_state, tmp_path, store="yaml")
    r = await c.post("/admin/api/backends", headers=A, json={"name": "gpu-b", "base_url": "http://gpu-b/v1"})
    assert r.status_code == 409 and r.json()["detail"]["error"]["type"] == "backends_in_yaml"
    assert (await c.post("/admin/api/backends/llama-small/drain", headers=A)).status_code == 200
    usage = await c.get("/admin/api/usage?since=7d&by=day", headers=A)
    reqs = await c.get("/admin/api/requests?errors_only=true", headers=A)
    assert usage.status_code == 200 and reqs.status_code == 200
    assert (await c.get("/admin/api/usage?since=forever", headers=A)).status_code == 400
    await done(c, up, st)
