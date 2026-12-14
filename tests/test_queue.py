"""Gateway queue: concurrency caps, overflow order, tier priority, timeouts, slot release, affinity."""

import asyncio
import copy

import httpx
import pytest

from gateway.app import create_app
from gateway.config import GatewayConfig
from gateway.storage import Storage
from tests.conftest import CONFIG, auth, make_upstream

M = "m"


def body(text: str, salt: str | None = None, stream: bool = False) -> dict:
    b = {"model": M, "messages": [{"role": "user", "content": text}], "stream": stream}
    if salt:
        b["cache_salt"] = salt
    return b


def cfg_three(**routing) -> dict:
    """gpu-a (best, 1 slot) -> gpu-b (overflow, 2 slots) -> mac (last resort, no overflow)."""
    raw = copy.deepcopy(CONFIG)
    raw["routing"] = {
        "backends": [
            {"name": "gpu-a", "base_url": "http://gpu-a/v1", "models": [M], "max_input_tokens": 8192,
             "priority": 10, "max_concurrency": 1},
            {"name": "gpu-b", "base_url": "http://gpu-b/v1", "models": [M], "max_input_tokens": 8192,
             "priority": 15, "max_concurrency": 2},
            {"name": "mac", "base_url": "http://mac/v1", "models": [M], "max_input_tokens": 8192,
             "priority": 20, "max_concurrency": 1, "accept_overflow": False},
        ],
        "max_input_tokens_hard": 16384, "queue_timeout_seconds": 5, **routing,
    }
    return raw


@pytest.fixture
def upstream_state():
    from tests.conftest import UpstreamState
    return UpstreamState()


async def make_gw(raw: dict, upstream_state):
    cfg = GatewayConfig.model_validate(raw)
    up = httpx.AsyncClient(transport=httpx.ASGITransport(app=make_upstream(upstream_state)))
    st = Storage(":memory:")
    app = create_app(cfg, client=up, storage=st, run_health_loop=False)
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw", timeout=30)
    return c, app.state.gw, up, st


async def settle():
    for _ in range(20):
        await asyncio.sleep(0.01)


def hold(upstream_state, *hosts):
    for h in hosts:
        upstream_state.gates[h] = asyncio.Event()


def let_go(upstream_state, *hosts):
    for h in hosts:
        upstream_state.gates[h].set()


async def test_cap_then_overflow_then_wait_and_last_resort_never_takes_overflow(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    plain, _ = st.create_key("dev")
    hold(upstream_state, "gpu-a", "gpu-b", "mac")
    tasks = [asyncio.create_task(c.post("/v1/chat/completions", json=body(f"q{i}"), headers=auth(plain)))
             for i in range(4)]
    await settle()
    assert upstream_state.active == {"gpu-a": 1, "gpu-b": 2}       # mac idle although it has a free slot
    assert gws.scheduler.snapshot()["waiting"]["dev"] == 1
    snap = (await c.get("/readyz")).json()
    assert snap["queue"]["dev"] == 1 and snap["backends"]["gpu-a"]["in_use"] == 1
    let_go(upstream_state, "gpu-a", "gpu-b", "mac")
    rs = await asyncio.gather(*tasks)
    assert [r.status_code for r in rs] == [200] * 4
    assert {r.headers["X-MMaaS-Backend"] for r in rs} <= {"gpu-a", "gpu-b"}
    assert gws.scheduler.snapshot()["backends"]["gpu-a"]["in_use"] == 0
    rows = st.usage_rows(0)
    assert sum(1 for r in rows if (r["queue_ms"] or 0) > 0) == 1     # the one that waited is on record
    await c.aclose()
    await up.aclose()
    st.close()


async def test_service_tier_is_served_before_dev_waiting_longer(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    dev, _ = st.create_key("dev", backends=["gpu-a"])
    svc, _ = st.create_key("svc", backends=["gpu-a"], tier="service")
    hold(upstream_state, "gpu-a")
    first = asyncio.create_task(c.post("/v1/chat/completions", json=body("busy"), headers=auth(dev)))
    await settle()
    dev_wait = asyncio.create_task(c.post("/v1/chat/completions", json=body("dev-waiting"), headers=auth(dev)))
    await settle()
    svc_wait = asyncio.create_task(c.post("/v1/chat/completions", json=body("service"), headers=auth(svc)))
    await settle()
    assert gws.scheduler.snapshot()["waiting"] == {"service": 1, "test": 0, "dev": 1}
    let_go(upstream_state, "gpu-a")
    await asyncio.gather(first, dev_wait, svc_wait)
    order = [x["body"]["messages"][0]["content"] for x in upstream_state.calls if x["host"] == "gpu-a"]
    assert order == ["busy", "service", "dev-waiting"]
    await c.aclose()
    await up.aclose()
    st.close()


async def test_queue_timeout_answers_503_with_retry_after(upstream_state):
    from gateway import metrics
    c, gws, up, st = await make_gw(cfg_three(queue_timeout_seconds=0.3), upstream_state)
    k, _ = st.create_key("dev", backends=["gpu-a"])
    hold(upstream_state, "gpu-a")
    busy = asyncio.create_task(c.post("/v1/chat/completions", json=body("busy"), headers=auth(k)))
    await settle()
    n0 = metrics.QUEUE_TIMEOUTS.labels(tier="dev")._value.get()
    r = await c.post("/v1/chat/completions", json=body("late"), headers=auth(k))
    assert r.status_code == 503 and r.json()["error"]["type"] == "queue_timeout" and r.headers["Retry-After"]
    assert metrics.QUEUE_TIMEOUTS.labels(tier="dev")._value.get() == n0 + 1
    assert gws.scheduler.snapshot()["waiting"]["dev"] == 0
    let_go(upstream_state, "gpu-a")
    assert (await busy).status_code == 200
    await c.aclose()
    await up.aclose()
    st.close()


async def test_last_resort_serves_when_better_backends_are_down(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    k, _ = st.create_key("svc", tier="service")
    for n in ("gpu-a", "gpu-b"):
        upstream_state.down.add(n)
        gws.health.report_failure(n)
    r = await c.post("/v1/chat/completions", json=body("x"), headers=auth(k))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "mac"
    await c.aclose()
    await up.aclose()
    st.close()


async def test_slots_freed_after_failure_fallback_and_after_stream_end(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    k, _ = st.create_key("dev")
    upstream_state.down.add("gpu-a")                 # health not told yet: the request itself finds out
    r = await c.post("/v1/chat/completions", json=body("x"), headers=auth(k))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "gpu-b"
    upstream_state.down.clear()
    gws.health.report_success("gpu-a")
    async with c.stream("POST", "/v1/chat/completions", json=body("s", stream=True), headers=auth(k)) as s:
        assert s.headers["X-MMaaS-Backend"] == "gpu-a"
        assert "".join([x async for x in s.aiter_text()]).count("data:") >= 3
    assert all(v["in_use"] == 0 for v in gws.scheduler.snapshot()["backends"].values())
    await c.aclose()
    await up.aclose()
    st.close()


async def test_quality_first_and_affinity_only_among_equal_backends(upstream_state):
    raw = cfg_three()
    raw["routing"]["backends"][1]["priority"] = 10   # gpu-b now equal to gpu-a: interchangeable pair
    raw["routing"]["backends"][0]["max_concurrency"] = 2
    c, gws, up, st = await make_gw(raw, upstream_state)
    k, _ = st.create_key("dev")
    r = await c.post("/v1/chat/completions", json=body("a", salt="user-1"), headers=auth(k))
    home = r.headers["X-MMaaS-Backend"]
    hold(upstream_state, home)                     # someone else keeps the home server half busy
    other_key, _ = st.create_key("other", backends=[home])
    busy = asyncio.create_task(c.post("/v1/chat/completions", json=body("busy"), headers=auth(other_key)))
    await settle()
    let_go(upstream_state, home)
    r2 = await c.post("/v1/chat/completions", json=body("b", salt="user-1"), headers=auth(k))
    assert r2.headers["X-MMaaS-Backend"] == home   # back to its prefix cache, not the emptier server
    await busy
    # with distinct priorities a remembered lower server never beats a free better one
    c2, gws2, up2, st2 = await make_gw(cfg_three(), upstream_state)
    k2, _ = st2.create_key("dev")
    gws2.scheduler.remember((1, "user-2"), "gpu-b")
    r3 = await c2.post("/v1/chat/completions", json=body("c", salt="user-2"), headers=auth(k2))
    assert r3.headers["X-MMaaS-Backend"] == "gpu-a"
    for x in (c, up, c2, up2):
        await x.aclose()
    st.close()
    st2.close()


async def test_waiter_that_goes_away_takes_no_slot(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    k, _ = st.create_key("dev", backends=["gpu-a"])
    hold(upstream_state, "gpu-a")
    busy = asyncio.create_task(c.post("/v1/chat/completions", json=body("busy"), headers=auth(k)))
    await settle()
    gone = asyncio.create_task(gws.scheduler.acquire(gws.router.candidates(M, 1, ("gpu-a",)), "dev", 5))
    await settle()
    gone.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gone
    let_go(upstream_state, "gpu-a")
    assert (await busy).status_code == 200
    assert gws.scheduler.snapshot()["backends"]["gpu-a"]["in_use"] == 0
    assert gws.scheduler.snapshot()["waiting"]["dev"] == 0
    await c.aclose()
    await up.aclose()
    st.close()


def test_key_tier_storage_and_cli(tmp_path, capsys):
    import yaml

    from gateway.cli import main
    raw = copy.deepcopy(CONFIG)
    raw["storage"]["sqlite_path"] = str(tmp_path / "gw.db")
    p = tmp_path / "gateway.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["--config", str(p), "keys", "create", "--name", "web", "--tier", "service"]) == 0
    assert main(["--config", str(p), "keys", "create", "--name", "lab"]) == 0
    capsys.readouterr()
    assert main(["--config", str(p), "keys", "list"]) == 0
    out = capsys.readouterr().out
    assert "web\tactive\ttier=service" in out and "lab\tactive\ttier=dev" in out
    st = Storage(tmp_path / "gw.db")
    lab = [r for r in st.list_keys() if r.name == "lab"][0]
    assert st.set_tier(lab.id, "test") and st.get_key(lab.id).tier == "test"
    with pytest.raises(ValueError):
        st.set_tier(lab.id, "vip")
    st.close()
    # every key change made from the CLI is audited, like the admin page's
    i = str(lab.id)
    for argv in (["set-tier", "--id", i, "--tier", "service"], ["set-limits", "--id", i, "--tpm", "500"],
                 ["set-backends", "--id", i, "--backends", "x"], ["revoke", "--id", i]):
        assert main(["--config", str(p), "keys", *argv]) == 0
    st = Storage(tmp_path / "gw.db")
    rows = st.audit_rows()
    st.close()
    acts = [(r["action"], r["target"]) for r in rows]
    assert acts[:4] == [("keys.revoke", "lab"), ("keys.update", "lab"), ("keys.update", "lab"), ("keys.update", "lab")]
    assert ("keys.create", "web") in acts and ("keys.create", "lab") in acts
    assert all(r["actor"].startswith("cli:") for r in rows)


async def test_client_gone_before_first_byte_frees_slot_and_is_recorded(upstream_state):
    """Starlette never starts the body generator when sending the headers fails; the lease must still free
    the slot (else a cap-1 backend is blocked until restart) and leave a 499 row in the ledger."""
    import json as _json

    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    k, rec = st.create_key("dev", backends=["gpu-a"])
    app = c._transport.app
    payload = _json.dumps(body("bye", stream=True)).encode()
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "query_string": b"", "root_path": "", "client": ("127.0.0.1", 5555), "server": ("gw", 80),
             "headers": [(b"host", b"gw"), (b"content-type", b"application/json"),
                         (b"authorization", f"Bearer {k}".encode())]}
    sent = iter([{"type": "http.request", "body": payload, "more_body": False}])

    async def receive():
        return next(sent, {"type": "http.disconnect"})

    async def send(msg):
        if msg["type"] == "http.response.start" and msg["status"] == 200:
            raise OSError("client went away")

    try:
        await app(scope, receive, send)
    except Exception:
        pass
    assert gws.scheduler.snapshot()["backends"]["gpu-a"]["in_use"] == 0
    assert gws.health.snapshot()["gpu-a"]["inflight"] == 0
    rows = [r for r in st.usage_rows(0) if r["key_id"] == rec.id]
    assert [r["status"] for r in rows] == [499]
    r = await c.post("/v1/chat/completions", json=body("next"), headers=auth(k))   # the slot is usable again
    assert r.status_code == 200
    await c.aclose()
    await up.aclose()
    st.close()


def cfg_name_priority() -> dict:
    """A fast small-context server first for everything, a long-context server first only for `report-writer`.

    big: 1 slot, long context; small: 2 slots, short context. Both serve `m` and `report-writer`.
    """
    raw = copy.deepcopy(CONFIG)
    raw["routing"] = {
        "backends": [
            {"name": "big", "base_url": "http://big/v1", "models": [M], "aliases": {"report-writer": M},
             "max_input_tokens": 8192, "priority": 10, "max_concurrency": 1, "name_priority": {"report-writer": 1}},
            {"name": "small", "base_url": "http://small/v1", "models": [M], "aliases": {"report-writer": M},
             "max_input_tokens": 1000, "priority": 5, "max_concurrency": 2},
        ],
        "max_input_tokens_hard": 16384, "queue_timeout_seconds": 5,
    }
    return raw


async def test_name_priority_default_to_small_reports_to_big_first(upstream_state):
    c, gws, up, st = await make_gw(cfg_name_priority(), upstream_state)
    k, _ = st.create_key("svc", tier="service")
    r = await c.post("/v1/chat/completions", json=body("chat"), headers=auth(k))
    assert r.headers["X-MMaaS-Backend"] == "small"                    # default: the small one first
    rep = {"model": "report-writer", "messages": [{"role": "user", "content": "short report"}]}
    r = await c.post("/v1/chat/completions", json=rep, headers=auth(k))
    assert r.headers["X-MMaaS-Backend"] == "big"                       # report name: the big one first
    # big busy: a short report overflows to small, a long one waits for big (does not fit small)
    hold(upstream_state, "big")
    busy = asyncio.create_task(c.post("/v1/chat/completions", json=rep, headers=auth(k)))
    await settle()
    r = await c.post("/v1/chat/completions", json=rep, headers=auth(k))
    assert r.headers["X-MMaaS-Backend"] == "small"
    long_rep = {"model": "report-writer", "messages": [{"role": "user", "content": "가" * 3000}]}
    waiting = asyncio.create_task(c.post("/v1/chat/completions", json=long_rep, headers=auth(k)))
    await settle()
    assert gws.scheduler.snapshot()["waiting"]["service"] == 1
    let_go(upstream_state, "big")
    assert (await busy).headers["X-MMaaS-Backend"] == "big"
    assert (await waiting).headers["X-MMaaS-Backend"] == "big"
    await c.aclose()
    await up.aclose()
    st.close()


def test_name_priority_cli_parsing():
    from gateway.cli import _name_priorities
    assert _name_priorities(["report-writer=1", "chat = 3"]) == {"report-writer": 1, "chat": 3}
    assert _name_priorities(["report-writer="]) == {}
    with pytest.raises(SystemExit):
        _name_priorities(["report-writer"])
    with pytest.raises(SystemExit):
        _name_priorities(["report-writer=x"])
