"""Per-key limits: concurrent requests, tokens/minute, daily/monthly quota, expiry."""

import asyncio
import json
import time

import pytest

from gateway.limits import KeyLimits
from gateway.storage import UsageRow
from tests.conftest import auth
from tests.test_queue import body, cfg_three, hold, let_go, make_gw, settle


@pytest.fixture
def upstream_state():
    from tests.conftest import UpstreamState
    return UpstreamState()


def asgi_scope(key: str) -> dict:
    return {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
            "query_string": b"", "root_path": "", "client": ("127.0.0.1", 5555), "server": ("gw", 80),
            "headers": [(b"host", b"gw"), (b"content-type", b"application/json"),
                        (b"authorization", f"Bearer {key}".encode())]}


async def close(c, up, st):
    await c.aclose()
    await up.aclose()
    st.close()


async def test_concurrent_limit_429_and_place_freed_after_answer_and_stream(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    k, rec = st.create_key("dev")
    st.set_limits(rec.id, max_concurrent=1)
    hold(upstream_state, "gpu-a")
    first = asyncio.create_task(c.post("/v1/chat/completions", json=body("a"), headers=auth(k)))
    await settle()
    r = await c.post("/v1/chat/completions", json=body("b"), headers=auth(k))
    assert r.status_code == 429 and r.json()["error"]["type"] == "concurrency_limited" and r.headers["Retry-After"]
    let_go(upstream_state, "gpu-a")
    assert (await first).status_code == 200
    # A stream holds the place until its last byte. httpx's in-process transport buffers whole responses, so
    # drive the gateway's ASGI app directly with a client that stalls on the first body chunk.
    app = c._transport.app
    scope = asgi_scope(k)
    msgs = iter([{"type": "http.request", "body": json.dumps(body("s", stream=True)).encode(), "more_body": False}])
    stall, seen = asyncio.Event(), []

    async def receive():
        r = next(msgs, None)
        if r is None:
            await asyncio.Event().wait()                     # never disconnects
        return r

    async def send(m):
        seen.append(m["type"])
        if m["type"] == "http.response.body" and m.get("body"):
            await stall.wait()
    streaming = asyncio.create_task(app(scope, receive, send))
    await settle()
    assert "http.response.start" in seen and gws.limits.usage(rec.id)["inflight"] == 1
    r = await c.post("/v1/chat/completions", json=body("during stream"), headers=auth(k))
    assert r.status_code == 429                              # the stream still holds the place
    stall.set()
    await streaming
    assert (await c.post("/v1/chat/completions", json=body("c"), headers=auth(k))).status_code == 200
    assert gws.limits.usage(rec.id)["inflight"] == 0
    await close(c, up, st)


async def test_concurrent_place_freed_when_client_leaves_before_first_byte(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    k, rec = st.create_key("dev")
    st.set_limits(rec.id, max_concurrent=1)
    app = c._transport.app
    scope = asgi_scope(k)
    msgs = iter([{"type": "http.request", "body": json.dumps(body("x", stream=True)).encode(), "more_body": False}])

    async def receive():
        return next(msgs, {"type": "http.disconnect"})

    async def send(m):
        if m["type"] == "http.response.start":
            raise OSError("gone")
    try:
        await app(scope, receive, send)
    except Exception:
        pass
    assert gws.limits.usage(rec.id)["inflight"] == 0
    assert (await c.post("/v1/chat/completions", json=body("next"), headers=auth(k))).status_code == 200
    await close(c, up, st)


async def test_tokens_per_minute_then_window_slides(upstream_state):
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    now = [1_000_000.0]
    gws.limits = KeyLimits(st, 9, clock=lambda: now[0])
    k, rec = st.create_key("dev")
    st.set_limits(rec.id, tokens_per_minute=15)          # the fake backend reports 10 tokens per request
    assert (await c.post("/v1/chat/completions", json=body("1"), headers=auth(k))).status_code == 200
    assert (await c.post("/v1/chat/completions", json=body("2"), headers=auth(k))).status_code == 200  # 10 < 15
    r = await c.post("/v1/chat/completions", json=body("3"), headers=auth(k))                        # 20 >= 15
    assert r.status_code == 429 and r.json()["error"]["type"] == "tokens_rate_limited"
    assert 1 <= int(r.headers["Retry-After"]) <= 60
    now[0] += 61
    assert (await c.post("/v1/chat/completions", json=body("4"), headers=auth(k))).status_code == 200
    await close(c, up, st)


async def test_daily_quota_counts_earlier_ledger_rows_and_resets_at_local_midnight(upstream_state, tmp_path,
                                                                                   monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    kst = timezone(timedelta(hours=9))
    t_day = datetime(2026, 12, 10, 23, 0, tzinfo=kst).timestamp()
    now = [t_day]
    # The ledger stamps each row with the wall clock. Give it the same fake clock as the limits: otherwise the
    # rows the gateway writes below carry the real date, and once that is past the pretended midnight they are
    # counted in the new day when it is reloaded from the ledger (this test failed from 2026-12-11 on).
    monkeypatch.setattr("gateway.storage.time", SimpleNamespace(time=lambda: now[0]))
    raw = cfg_three()
    raw["storage"]["sqlite_path"] = str(tmp_path / "gw.db")
    c, gws, up, st = await make_gw(raw, upstream_state)
    k, rec = st.create_key("dev")
    st.set_limits(rec.id, daily_tokens=100, monthly_tokens=1000)
    # usage recorded earlier today (e.g. before a restart) and yesterday
    st.record_usage(UsageRow("old-1", rec.id, "/v1/chat/completions", "m", "m", "gpu-a", 200, False, 60, 35, False,
                             1.0, None, ts=t_day - 3600))
    st.record_usage(UsageRow("old-0", rec.id, "/v1/chat/completions", "m", "m", "gpu-a", 200, False, 500, 0, False,
                             1.0, None, ts=t_day - 86400))
    gws.limits = KeyLimits(st, 9, clock=lambda: now[0])
    assert (await c.post("/v1/chat/completions", json=body("a"), headers=auth(k))).status_code == 200  # 95 < 100
    r = await c.post("/v1/chat/completions", json=body("b"), headers=auth(k))                        # 105
    assert r.status_code == 429 and r.json()["error"]["type"] == "quota_exceeded"
    assert "daily" in r.json()["error"]["message"] and "2026-12-11 00:00 +0900" in r.json()["error"]["message"]
    assert int(r.headers["Retry-After"]) == 3600
    now[0] = t_day + 3601                                   # 00:00:01 next day: new daily quota
    assert (await c.post("/v1/chat/completions", json=body("c"), headers=auth(k))).status_code == 200
    u = gws.limits.usage(rec.id)
    assert u["day"] == 10 and u["month"] == 500 + 95 + 10 + 10
    await close(c, up, st)


async def test_expired_key_401_and_cli(upstream_state, tmp_path, capsys):
    import copy

    import yaml

    from gateway.cli import main
    from tests.conftest import CONFIG
    c, gws, up, st = await make_gw(cfg_three(), upstream_state)
    k, rec = st.create_key("dev")
    st.set_limits(rec.id, expires_at=time.time() - 1)
    r = await c.post("/v1/chat/completions", json=body("x"), headers=auth(k))
    assert r.status_code == 401 and r.json()["detail"]["error"]["type"] == "key_expired"
    st.set_limits(rec.id, expires_at=None)
    assert (await c.post("/v1/chat/completions", json=body("x"), headers=auth(k))).status_code == 200
    await close(c, up, st)

    raw = copy.deepcopy(CONFIG)
    raw["storage"]["sqlite_path"] = str(tmp_path / "gw.db")
    p = tmp_path / "gateway.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["--config", str(p), "keys", "create", "--name", "lab"]) == 0
    capsys.readouterr()
    assert main(["--config", str(p), "keys", "set-limits", "--id", "1", "--concurrent", "4", "--tpm", "200000",
                 "--daily-tokens", "5000000", "--expires", "2000-01-01"]) == 0
    out = capsys.readouterr().out
    assert "concurrent=4 tpm=200000 daily_tokens=5000000 monthly_tokens=- expires=2000-01-02 00:00" in out
    assert main(["--config", str(p), "keys", "list"]) == 0
    assert "lab\tEXPIRED" in capsys.readouterr().out
    assert main(["--config", str(p), "keys", "set-limits", "--id", "1", "--tpm", "0", "--expires", "never"]) == 0
    out = capsys.readouterr().out
    assert "concurrent=4 tpm=- " in out and "expires=never" in out
    assert main(["--config", str(p), "keys", "show", "--id", "1"]) == 0
    assert "used: day=0 month=0" in capsys.readouterr().out
    assert main(["--config", str(p), "keys", "set-limits", "--id", "99", "--tpm", "1"]) == 1
