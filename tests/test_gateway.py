import json

import pytest

from gateway.router import estimate_tokens
from tests.conftest import auth

CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


# ---- auth --------------------------------------------------------------------

async def test_missing_key_401(gw):
    c, _ = gw
    r = await c.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 401


async def test_invalid_and_revoked_key_401(gw, key):
    c, state = gw
    plain, rec = key
    assert (await c.post("/v1/chat/completions", json=CHAT, headers=auth("mm-nope"))).status_code == 401
    assert state.storage.revoke_key(rec.id)
    assert (await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))).status_code == 401


async def test_ip_allowlist_403(gw):
    c, state = gw
    plain, _ = state.storage.create_key("locked", ip_allow=["10.0.0.0/8"])
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 403
    plain2, _ = state.storage.create_key("open", ip_allow=["127.0.0.1"])
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain2))
    assert r.status_code == 200


# ---- rate limit --------------------------------------------------------------

async def test_rate_limit_429_with_retry_after(gw):
    c, state = gw
    plain, _ = state.storage.create_key("slow", rate_per_minute=2)
    codes = [(await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


# ---- routing + fallback ------------------------------------------------------

async def test_alias_routes_to_highest_priority_backend(gw, key, upstream_state):
    c, _ = gw
    plain, _ = key
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200
    assert r.headers["X-MMaaS-Backend"] == "llama-small"
    assert r.headers["X-MMaaS-Model"] == "qwen2.5-0.5b"
    assert upstream_state.calls[-1]["body"]["model"] == "qwen2.5-0.5b"  # alias rewritten upstream


async def test_long_input_skips_small_context_backend(gw, key, upstream_state):
    c, _ = gw
    plain, _ = key
    body = {"model": "fast", "messages": [{"role": "user", "content": "x " * 200}]}  # ~100 tokens > 64
    r = await c.post("/v1/chat/completions", json=body, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"


async def test_large_requested_output_prefers_backend_with_room(gw, key, upstream_state):
    # vLLM refuses input + max_tokens over its context with a 400 that is not retried elsewhere, so a
    # request asking for more output than the small backend has room for goes to the bigger one
    c, _ = gw
    plain, _ = key
    for field in ("max_tokens", "max_completion_tokens"):
        r = await c.post("/v1/chat/completions", json={**CHAT, field: 100}, headers=auth(plain))
        assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium", field
    r = await c.post("/v1/chat/completions", json={**CHAT, "max_tokens": 32}, headers=auth(plain))
    assert r.headers["X-MMaaS-Backend"] == "llama-small"  # room enough: unchanged


async def test_large_output_still_routed_when_no_backend_has_room(gw, key, upstream_state):
    # only a preference: with no backend roomy enough, route as before instead of refusing
    c, _ = gw
    plain, _ = key
    r = await c.post("/v1/chat/completions", json={**CHAT, "max_tokens": 100_000}, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"


async def test_fallback_on_5xx_and_backend_marked_unhealthy(gw, key, upstream_state):
    c, state = gw
    plain, rec = key
    upstream_state.down.add("llama-small")
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    rows = state.storage.usage_rows(0, rec.id)
    assert rows[-1]["backend"] == "llama-medium" and rows[-1]["fallback_from"] == "llama-small"
    assert state.health.is_healthy("llama-small") is False  # unhealthy_after=1
    # next request goes straight to medium without touching small
    n = len(upstream_state.calls)
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert [x["host"] for x in upstream_state.calls[n:]] == ["llama-medium"]
    # recovery: probe sees it up again
    upstream_state.down.clear()
    await state.health.probe_once()
    assert state.health.is_healthy("llama-small") is True


@pytest.fixture
async def gw_probe(upstream_state):
    """Gateway whose llama-small has the generation probe on (short probe timeout)."""
    import copy

    import httpx as _httpx

    from gateway.app import create_app
    from gateway.config import GatewayConfig
    from gateway.storage import Storage
    from tests.conftest import CONFIG, make_upstream
    raw = copy.deepcopy(CONFIG)
    raw["health"]["generate_timeout_seconds"] = 0.2
    raw["routing"]["backends"][0]["probe_generate"] = True
    cfg = GatewayConfig.model_validate(raw)
    up = _httpx.AsyncClient(transport=_httpx.ASGITransport(app=make_upstream(upstream_state)))
    st = Storage(":memory:")
    app = create_app(cfg, client=up, storage=st, run_health_loop=False)
    async with _httpx.AsyncClient(transport=_httpx.ASGITransport(app=app), base_url="http://gw") as c:
        yield c, app.state.gw
    await up.aclose()
    st.close()


async def test_generate_probe_catches_dead_generation_behind_live_models(gw_probe, upstream_state):
    """2026-10-18: /models answered 200 while every completion failed. The /models probe alone must
    not mark such a backend healthy again; only a working generation does."""
    c, state = gw_probe
    plain, _ = state.storage.create_key("service")
    upstream_state.gen_broken.add("llama-small")
    await state.health.probe_once()
    assert state.health.is_healthy("llama-small") is False
    snap = state.health.snapshot()["llama-small"]
    assert snap["consecutive_failures"] == 0 and snap["consecutive_generate_failures"] >= 1
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    # repeated /models successes do not restore it
    for _ in range(3):
        await state.health._probe_models()
    assert state.health.is_healthy("llama-small") is False
    # generation works again -> restored
    upstream_state.gen_broken.clear()
    await state.health.probe_once()
    assert state.health.is_healthy("llama-small") is True


async def test_generate_probe_times_out_on_hung_generation(gw_probe, upstream_state):
    _, state = gw_probe
    upstream_state.gen_hang.add("llama-small")
    await state.health.probe_once()  # bounded by generate_timeout_seconds=0.2, not the 30 s hang
    assert state.health.is_healthy("llama-small") is False
    assert state.health.is_healthy("llama-medium") is True  # not opted in: /models probe only


async def test_generate_probe_skipped_while_backend_serves_a_request(gw_probe, upstream_state):
    """A busy MLX server answers nothing until the running prefill ends; the probe must not call
    that a failure. The in-flight request's own outcome decides instead."""
    _, state = gw_probe
    upstream_state.gen_hang.add("llama-small")
    state.health.request_started("llama-small")
    n = len(upstream_state.calls)
    await state.health.probe_once()
    assert state.health.is_healthy("llama-small") is True
    assert not [x for x in upstream_state.calls[n:] if x["host"] == "llama-small"]  # not probed
    state.health.request_finished("llama-small")
    await state.health.probe_once()
    assert state.health.is_healthy("llama-small") is False


async def test_request_failure_on_probed_backend_not_cleared_by_models_probe(gw_probe, upstream_state):
    c, state = gw_probe
    plain, _ = state.storage.create_key("service")
    upstream_state.gen_broken.add("llama-small")
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert state.health.is_healthy("llama-small") is False
    await state.health._probe_models()  # the old rule restored it here
    assert state.health.is_healthy("llama-small") is False


async def test_pinned_key_never_falls_back(gw, upstream_state):
    c, state = gw
    plain, rec = state.storage.create_key("experiment", backends=["llama-small"])
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    upstream_state.down.add("llama-small")
    n = len(upstream_state.calls)
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 502  # tried its only backend, failed; medium never contacted
    assert all(x["host"] == "llama-small" for x in upstream_state.calls[n:])
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 503  # now marked unhealthy -> no candidate for this key
    # an unpinned key still falls back
    plain2, _ = state.storage.create_key("service")
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain2))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    # pinning can be lifted
    assert state.storage.set_backends(rec.id, None)
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"


async def test_static_keys_shared_across_replicas(tmp_path, upstream_state):
    """Two gateway replicas with separate ledgers accept the same key when it comes from a static keys file."""
    import hashlib

    import httpx as _httpx

    from gateway.app import create_app, load_static_keys
    from gateway.config import GatewayConfig
    from gateway.storage import Storage
    from tests.conftest import CONFIG, make_upstream
    plain = "mm-" + "ab" * 24
    kf = tmp_path / "keys.yaml"
    kf.write_text(f"- {{name: shared, sha256: {hashlib.sha256(plain.encode()).hexdigest()}, "
                  f"backends: [llama-small]}}\n", encoding="utf-8")
    cfg = GatewayConfig.model_validate({**CONFIG, "auth": {"static_keys_file": str(kf)}})
    for _ in range(2):  # two independent replicas
        st = Storage(":memory:")
        up = _httpx.AsyncClient(transport=_httpx.ASGITransport(app=make_upstream(upstream_state)))
        app = create_app(cfg, client=up, storage=st, run_health_loop=False)
        async with _httpx.AsyncClient(transport=_httpx.ASGITransport(app=app), base_url="http://gw") as c:
            r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
            assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
        assert load_static_keys(cfg, st) == 1  # idempotent reload
        assert len([k for k in st.list_keys() if k.name == "shared"]) == 1
        await up.aclose()
        st.close()


async def test_cache_salt_isolates_keys_and_is_stable_across_replicas(tmp_path, upstream_state):
    """`cache_salt` backends get a salt the gateway derives per key (+ client salt): keys never share it,
    a client cannot choose it, and every replica computes the same one so cache reuse survives load balancing."""
    import hashlib

    import httpx as _httpx

    from gateway.app import create_app, load_static_keys
    from gateway.config import GatewayConfig
    from gateway.storage import Storage
    from tests.conftest import CONFIG, make_upstream
    keys = {"a": "mm-" + "aa" * 24, "b": "mm-" + "bb" * 24}
    kf = tmp_path / "keys.yaml"
    kf.write_text("".join(f"- {{name: {n}, sha256: {hashlib.sha256(p.encode()).hexdigest()}}}\n"
                          for n, p in keys.items()), encoding="utf-8")
    backends = [dict(b, cache_salt=(b["name"] == "llama-small")) for b in CONFIG["routing"]["backends"]]
    cfg = GatewayConfig.model_validate({**CONFIG, "auth": {"static_keys_file": str(kf)},
                                        "routing": {**CONFIG["routing"], "backends": backends}})

    async def salt_on(c, who, client_salt=None):
        body = dict(CHAT) if client_salt is None else dict(CHAT, cache_salt=client_salt)
        r = await c.post("/v1/chat/completions", json=body, headers=auth(keys[who]))
        assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
        return upstream_state.calls[-1]["body"]["cache_salt"]

    seen = []
    for _ in range(2):  # two independent replicas
        st = Storage(":memory:")
        up = _httpx.AsyncClient(transport=_httpx.ASGITransport(app=make_upstream(upstream_state)))
        app = create_app(cfg, client=up, storage=st, run_health_loop=False)
        async with _httpx.AsyncClient(transport=_httpx.ASGITransport(app=app), base_url="http://gw") as c:
            a, b = await salt_on(c, "a"), await salt_on(c, "b")
            assert a != b and await salt_on(c, "a") == a                      # per key, stable
            a_u1 = await salt_on(c, "a", "user-1")
            assert a_u1 not in (a, await salt_on(c, "a", "user-2"))           # client salt splits a key
            assert await salt_on(c, "a", "user-1") == a_u1                    # same user/job -> same salt
            assert await salt_on(c, "b", "user-1") != a_u1                    # same client salt, other key
            assert await salt_on(c, "b", a) != a                              # cannot submit another key's salt
            r = await c.post("/v1/chat/completions", json=dict(CHAT, cache_salt=""), headers=auth(keys["a"]))
            assert r.status_code == 400
            # a backend without cache_salt support gets the body untouched
            upstream_state.down.add("llama-small")
            r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(keys["a"]))
            assert r.headers["X-MMaaS-Backend"] == "llama-medium"
            assert "cache_salt" not in upstream_state.calls[-1]["body"]
            upstream_state.down.discard("llama-small")
        seen.append((a, b, a_u1))
        assert load_static_keys(cfg, st) == 2
        await up.aclose()
        st.close()
    assert seen[0] == seen[1]


def test_keys_gen_output_loads_as_static_keys_file(capsys, tmp_path):
    """The printed entry must be valid YAML that the gateway can load (a block-mapping line with commas
    crashed every gateway pod in the kind verification — this test parses it for real)."""
    import hashlib

    import yaml

    from gateway.app import load_static_keys
    from gateway.cli import main
    from gateway.config import GatewayConfig
    from gateway.storage import Storage
    assert main(["keys", "gen", "--name", "svc", "--rate", "30", "--backends", "a,b"]) == 0
    out = capsys.readouterr().out.splitlines()
    plain = out[0].split("=", 1)[1]
    assert plain not in out[1]
    entries = yaml.safe_load(out[1])
    assert entries == [{"name": "svc", "sha256": hashlib.sha256(plain.encode()).hexdigest(),
                        "rate_per_minute": 30, "backends": ["a", "b"]}]
    kf = tmp_path / "keys.yaml"
    kf.write_text(out[1] + "\n", encoding="utf-8")
    st = Storage(":memory:")
    assert load_static_keys(GatewayConfig.model_validate({"auth": {"static_keys_file": str(kf)}}), st) == 1
    rec = st.verify_key(plain)
    assert rec is not None and rec.name == "svc" and rec.backends == ("a", "b") and rec.rate_per_minute == 30
    st.close()


def test_storage_migrates_old_ledger(tmp_path):
    import sqlite3
    from gateway.storage import Storage
    p = tmp_path / "old.db"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE api_keys (id INTEGER PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL,"
                      " prefix TEXT NOT NULL, name TEXT NOT NULL, ip_allow TEXT, rate_per_minute INTEGER,"
                      " created_at REAL NOT NULL, revoked_at REAL);"
                      " INSERT INTO api_keys VALUES (1,'h','mm-x','old',NULL,NULL,0,NULL);")
    con.commit()
    con.close()
    st = Storage(p)
    assert st.get_key(1).backends is None
    assert st.set_backends(1, ["gpu-a"]) and st.get_key(1).backends == ("gpu-a",)
    st.close()


async def test_backend_rejecting_gateway_key_is_down_not_a_401_for_the_caller(gw, key, upstream_state):
    """A key-protected backend (vLLM --api-key) that refuses the gateway's key: the caller's own key is
    fine, so it must not see 401. The gateway falls back, then marks the backend down."""
    c, state = gw
    plain, _ = key
    from gateway import metrics

    def auth_failures() -> float:
        return metrics.UPSTREAM_AUTH_FAILED.labels(backend="llama-small")._value.get()

    upstream_state.require_key["llama-small"] = "right-key"   # gateway config has no key for it
    n0 = auth_failures()
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert state.health.is_healthy("llama-small") is False
    assert auth_failures() == n0 + 1
    # the /models probe alone must not bring it back while the key is still wrong — and it says why
    await state.health.probe_once()
    assert state.health.is_healthy("llama-small") is False
    assert auth_failures() == n0 + 2                       # probes count too: the alert can fire
    snap = (await c.get("/readyz")).json()["backends"]["llama-small"]
    assert snap["last_error"] == "HTTP 401 on GET /models (backend rejects the gateway's key)"
    # every backend refuses the gateway -> 502 (gateway problem), never 401
    upstream_state.require_key["llama-medium"] = "other"
    state.health.report_success("llama-small")
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 502


async def test_probes_and_requests_send_the_backend_key(upstream_state):
    import copy

    import httpx as _httpx

    from gateway.app import create_app
    from gateway.config import GatewayConfig
    from gateway.storage import Storage
    from tests.conftest import CONFIG, make_upstream
    raw = copy.deepcopy(CONFIG)
    raw["routing"]["backends"][0]["api_key"] = "k-small"
    raw["routing"]["backends"][0]["probe_generate"] = True
    upstream_state.require_key["llama-small"] = "k-small"
    cfg = GatewayConfig.model_validate(raw)
    assert "k-small" not in repr(cfg)  # never printed with the config
    up = _httpx.AsyncClient(transport=_httpx.ASGITransport(app=make_upstream(upstream_state)))
    st = Storage(":memory:")
    app = create_app(cfg, client=up, storage=st, run_health_loop=False)
    gws = app.state.gw
    await gws.health.probe_once()
    assert gws.health.is_healthy("llama-small") is True
    seen = {a for h, a in upstream_state.auth_seen if h == "llama-small"}
    assert seen == {"Bearer k-small"}                 # /models and generation probes both carried it
    plain, _ = st.create_key("svc")
    async with _httpx.AsyncClient(transport=_httpx.ASGITransport(app=app), base_url="http://gw") as c:
        r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    assert upstream_state.auth_seen[-1] == ("llama-small", "Bearer k-small")  # not the caller's key
    await up.aclose()
    st.close()


def test_backend_key_from_environment(monkeypatch):
    import copy

    from gateway.config import GatewayConfig
    from tests.conftest import CONFIG
    raw = copy.deepcopy(CONFIG)
    raw["routing"]["backends"][0]["api_key_env"] = "MMAAS_TEST_SMALL_KEY"
    monkeypatch.setenv("MMAAS_TEST_SMALL_KEY", "from-env")
    assert GatewayConfig.model_validate(raw).routing.backends[0].api_key == "from-env"
    monkeypatch.delenv("MMAAS_TEST_SMALL_KEY")
    with pytest.raises(ValueError, match="MMAAS_TEST_SMALL_KEY"):
        GatewayConfig.model_validate(raw)  # fail at startup, not with 401s later


# ---- drain (maintenance) -----------------------------------------------------

async def test_drained_backend_gets_no_new_requests_but_keeps_being_probed(gw, key, upstream_state):
    c, state = gw
    plain, _ = key
    pinned, _ = state.storage.create_key("experiment", backends=["llama-small"])
    state.storage.drain_backend("llama-small", "training")
    state.health.refresh_drained()                       # the probe loop does this every tick
    n = len(upstream_state.calls)
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert all(x["host"] != "llama-small" for x in upstream_state.calls[n:])
    assert r.headers.get("X-MMaaS-Backend") and not state.storage.usage_rows(0)[-1]["fallback_from"]
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(pinned))
    assert r.status_code == 503 and "drained" in r.json()["error"]["message"]
    ids = {m["id"] for m in (await c.get("/v1/models")).json()["data"]}
    assert "qwen2.5-0.5b" not in ids and "fast" in ids
    snap = (await c.get("/readyz")).json()["backends"]["llama-small"]
    assert snap["drained"] is True and snap["drain_reason"] == "training" and snap["healthy"] is True
    body = (await c.get("/metrics")).text
    assert 'mmaas_backend_drained{backend="llama-small"} 1.0' in body
    assert 'mmaas_backend_healthy{backend="llama-small"} 1.0' in body  # health stays truthful
    assert state.storage.undrain_backend("llama-small")
    state.health.refresh_drained()
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(pinned))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"


async def test_readyz_503_when_every_backend_is_drained(gw):
    c, state = gw
    for n in ("llama-small", "llama-medium"):
        state.storage.drain_backend(n)
    state.health.refresh_drained()
    assert (await c.get("/readyz")).status_code == 503


def test_cli_backends_drain_list_undrain(tmp_path, capsys):
    import copy

    import yaml

    from gateway.cli import main
    from gateway.storage import Storage
    from tests.conftest import CONFIG
    raw = copy.deepcopy(CONFIG)
    raw["storage"]["sqlite_path"] = str(tmp_path / "gw.db")
    cfgp = tmp_path / "gateway.yaml"
    cfgp.write_text(yaml.safe_dump(raw), encoding="utf-8")
    off = ["--url", "http://127.0.0.1:9"]                # no gateway running: list still works
    assert main(["--config", str(cfgp), "backends", "drain", "llama-small", "--reason", "training"]) == 0
    st = Storage(tmp_path / "gw.db")
    assert st.drained_backends()["llama-small"]["reason"] == "training"
    st.close()
    capsys.readouterr()
    assert main(["--config", str(cfgp), "backends", "list", *off]) == 0
    out = capsys.readouterr().out
    assert "llama-small" in out and "DRAINED" in out and "(training)" in out
    assert main(["--config", str(cfgp), "backends", "drain", "llama-small", "--wait", "0.5", *off]) == 1
    with pytest.raises(SystemExit, match="unknown backend"):
        main(["--config", str(cfgp), "backends", "drain", "nope"])
    assert main(["--config", str(cfgp), "backends", "undrain", "llama-small"]) == 0
    st = Storage(tmp_path / "gw.db")
    assert st.drained_backends() == {}
    st.close()


# ---- config reload -------------------------------------------------------------

async def test_reload_swaps_backends_without_restart(tmp_path, upstream_state):
    import copy

    import httpx as _httpx
    import yaml

    from gateway.app import create_app
    from gateway.config import load_config
    from gateway.storage import Storage
    from tests.conftest import CONFIG, make_upstream
    raw = copy.deepcopy(CONFIG)
    small, medium = raw["routing"]["backends"]
    raw["routing"]["backends"] = [small]
    p = tmp_path / "gateway.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    up = _httpx.AsyncClient(transport=_httpx.ASGITransport(app=make_upstream(upstream_state)))
    st = Storage(":memory:")
    app = create_app(load_config(p), client=up, storage=st, run_health_loop=False, config_path=str(p))
    gws = app.state.gw
    plain, _ = st.create_key("svc")
    async with _httpx.AsyncClient(transport=_httpx.ASGITransport(app=app), base_url="http://gw") as c:
        r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
        assert r.headers["X-MMaaS-Backend"] == "llama-small"
        # swap: small out, medium in, rate limit changed
        raw["routing"]["backends"] = [medium]
        raw["ratelimit"]["default_per_minute"] = 7
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        info = app.state.reload_config()
        assert info["added"] == ["llama-medium"] and info["removed"] == ["llama-small"]
        assert info["needs_restart"] == []
        assert gws.health.is_healthy("llama-medium") is False     # unknown until probed
        await gws.health.probe_once()
        r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
        assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
        assert {m["id"] for m in (await c.get("/v1/models")).json()["data"]} == {"qwen2.5-1.5b", "fast", "default"}
        assert gws.cfg.ratelimit.default_per_minute == 7
        assert 'mmaas_backend_healthy{backend="llama-small"}' not in (await c.get("/metrics")).text
        # an invalid file changes nothing
        p.write_text("routing: {backends: [{name: broken}]}", encoding="utf-8")
        with pytest.raises(Exception):
            app.state.reload_config()
        r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
        assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
        # sections that cannot change live are reported, not silently ignored
        raw["listen"] = {"port": 9999}
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert app.state.reload_config()["needs_restart"] == ["listen"]
    await up.aclose()
    st.close()


def test_cli_wait_idle_and_reload_validation(tmp_path):
    import yaml

    from gateway.cli import main
    from tests.conftest import CONFIG
    good = tmp_path / "gateway.yaml"
    good.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    assert main(["--config", str(good), "wait-idle", "--url", "http://127.0.0.1:9", "--timeout", "1"]) == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("routing: {backends: [{name: broken}]}", encoding="utf-8")
    with pytest.raises(Exception):
        main(["--config", str(bad), "reload", "--pid", "999999"])  # rejected before any signal is sent


async def test_all_backends_down_502_and_readyz_503(gw, key, upstream_state):
    c, state = gw
    plain, _ = key
    upstream_state.down.update({"llama-small", "llama-medium"})
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 502
    assert (await c.get("/readyz")).status_code == 503


async def test_stale_connection_retried_on_same_backend(gw, key, upstream_state, monkeypatch):
    """A connection that dies before any response (e.g. pooled socket to a restarted backend) is retried once
    on the same backend instead of falling back. Defensive — simulated here, not observed in the Mac run."""
    import httpx as _httpx
    c, state = gw
    plain, rec = key
    real_send = state.client.send
    calls = {"n": 0}

    async def flaky_send(req, **kw):
        if "llama-small" in str(req.url) and req.url.path.endswith("/chat/completions") and calls["n"] == 0:
            calls["n"] += 1
            raise _httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return await real_send(req, **kw)

    monkeypatch.setattr(state.client, "send", flaky_send)
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert row["fallback_from"] is None and calls["n"] == 1
    assert state.health.is_healthy("llama-small")


async def test_failed_requests_are_not_metered(gw, key, upstream_state):
    c, state = gw
    plain, rec = key
    await c.post("/v1/chat/completions", json={**CHAT, "model": "nope"}, headers=auth(plain))
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert (row["status"], row["prompt_tokens"], row["completion_tokens"], row["usage_estimated"]) == (404, 0, 0, 0)
    upstream_state.down.update({"llama-small", "llama-medium"})
    await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert (row["status"], row["prompt_tokens"], row["usage_estimated"]) == (502, 0, 0)


async def test_unknown_model_404_and_hard_limit_413(gw, key):
    c, _ = gw
    plain, _ = key
    r = await c.post("/v1/chat/completions", json={**CHAT, "model": "nope"}, headers=auth(plain))
    assert r.status_code == 404
    huge = {"model": "default", "messages": [{"role": "user", "content": "가" * 20000}]}
    r = await c.post("/v1/chat/completions", json=huge, headers=auth(plain))
    assert r.status_code == 413


async def test_models_lists_only_healthy_backends(gw, key, upstream_state):
    c, state = gw
    plain, _ = key
    r = await c.get("/v1/models")  # no key: probes written for bare vLLM must keep working
    assert r.status_code == 200
    ids = {m["id"] for m in r.json()["data"]}
    assert ids == {"qwen2.5-0.5b", "qwen2.5-1.5b", "fast", "default"}
    state.health.report_failure("llama-medium")
    r = await c.get("/v1/models", headers=auth(plain))
    assert {m["id"] for m in r.json()["data"]} == {"qwen2.5-0.5b", "fast"}


# ---- metering ----------------------------------------------------------------

async def test_usage_recorded_from_backend_counts(gw, key):
    c, state = gw
    plain, rec = key
    r = await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert r.json()["choices"][0]["message"]["content"] == "Hello world"
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert (row["prompt_tokens"], row["completion_tokens"], row["usage_estimated"]) == (7, 3, 0)
    assert row["stream"] == 0 and row["status"] == 200 and row["latency_ms"] > 0


async def test_streaming_passthrough_and_usage_from_final_chunk(gw, key, upstream_state):
    c, state = gw
    plain, rec = key
    async with c.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}, headers=auth(plain)) as r:
        assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
        text = (await r.aread()).decode()
    pieces = [json.loads(ln[5:]) for ln in text.splitlines() if ln.startswith("data:") and "[DONE]" not in ln]
    assert "".join(_c(p) for p in pieces) == "Hello world"
    assert upstream_state.calls[-1]["body"]["stream_options"] == {"include_usage": True}
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert (row["prompt_tokens"], row["completion_tokens"], row["usage_estimated"], row["stream"]) == (7, 3, 0, 1)
    assert row["ttft_ms"] is not None and row["ttft_ms"] > 0


async def test_usage_estimated_when_backend_sends_none(gw, key, upstream_state):
    c, state = gw
    plain, rec = key
    upstream_state.send_usage = False
    await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert row["usage_estimated"] == 1
    assert row["completion_tokens"] == estimate_tokens("Hello world") > 0
    async with c.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}, headers=auth(plain)) as r:
        await r.aread()
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert row["usage_estimated"] == 1 and row["completion_tokens"] == estimate_tokens("Hello world")


async def test_usage_report_groups(gw, key):
    c, state = gw
    plain, _ = key
    for _ in range(3):
        await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    rep = state.storage.usage_report(0, "key")
    assert rep[0]["grp"] == "test" and rep[0]["requests"] == 3 and rep[0]["prompt_tokens"] == 21
    rep = state.storage.usage_report(0, "backend")
    assert rep[0]["grp"] == "llama-small"


# ---- tools proxy -------------------------------------------------------------

async def test_tool_proxy_requires_key_and_forwards(gw, key, upstream_state):
    c, state = gw
    plain, rec = key
    assert (await c.get("/tools/jlawcite/search?q=x")).status_code == 401
    r = await c.post("/tools/jlawcite/search?q=x", content=b"{}", headers=auth(plain))
    assert r.status_code == 200
    assert r.json() == {"host": "jlawcite", "method": "POST", "path": "search", "query": "q=x", "body": "{}"}
    assert (await c.get("/tools/nope/x", headers=auth(plain))).status_code == 404
    row = state.storage.usage_rows(0, rec.id)[-1]
    assert row["path"] == "/tools/jlawcite" and row["backend"] == "jlawcite"


# ---- metrics -----------------------------------------------------------------

async def test_metrics_endpoint_exposes_counters(gw, key):
    c, _ = gw
    plain, _ = key
    await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    body = (await c.get("/metrics")).text
    assert "mmaas_requests_total" in body and "mmaas_tokens_total" in body and "mmaas_backend_healthy" in body


async def test_metrics_count_requests_and_tokens_per_key(gw, key):
    from gateway import metrics

    def total(counter, **want):
        return sum(s.value for m in counter.collect() for s in m.samples
                   if s.name.endswith("_total") and all(s.labels.get(k) == v for k, v in want.items()))

    c, _ = gw
    plain, rec = key
    n0 = total(metrics.KEY_REQUESTS, key=rec.name, result="ok")
    t0 = total(metrics.KEY_TOKENS, key=rec.name)
    assert (await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))).status_code == 200
    assert total(metrics.KEY_REQUESTS, key=rec.name, result="ok") == n0 + 1
    assert total(metrics.KEY_TOKENS, key=rec.name) > t0
    body = (await c.get("/metrics")).text
    assert any(ln.startswith("mmaas_key_requests_total{") and f'key="{rec.name}"' in ln for ln in body.splitlines())


async def test_recent_requests_is_off_by_default_and_lists_finished_requests_when_on(gw, key):
    c, state = gw
    plain, rec = key
    await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))
    assert (await c.get("/recent")).status_code == 404          # off: nothing is kept or served

    state.cfg.logging.recent_requests = 2
    for _ in range(3):
        assert (await c.post("/v1/chat/completions", json=CHAT, headers=auth(plain))).status_code == 200
    body = (await c.get("/recent")).json()
    rows = body["requests"]
    assert len(rows) == 2                                        # only the last N are kept
    row = rows[-1]
    assert row["key"] == rec.name and row["status"] == 200 and row["model"] == CHAT["model"]
    assert row["backend"] and row["prompt_tokens"] > 0 and row["completion_tokens"] > 0
    assert set(row) == {"ts", "key", "backend", "model", "status", "prompt_tokens", "completion_tokens",
                        "latency_ms"}                            # no client address, no content
    assert (await c.get("/recent", params={"backend": "no-such-server"})).json()["requests"] == []
    assert (await c.get("/recent", params={"since": body["now"]})).json()["requests"] == []
    assert len((await c.get("/recent", params={"limit": 1})).json()["requests"]) == 1


def _c(p):
    ch = p.get("choices") or []
    return ch[0]["delta"].get("content", "") if ch else ""


@pytest.mark.parametrize("text,lo,hi", [("hello world", 2, 4), ("가나다라마", 5, 5), ("", 0, 0)])
def test_estimate_tokens(text, lo, hi):
    assert lo <= estimate_tokens(text) <= hi
