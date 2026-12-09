"""Backends kept in the DB: seeding, add/set/remove checked against the live server, audit, export."""

import asyncio
import copy
import io

import httpx
import pytest
import yaml

from gateway import cli
from gateway.app import create_app
from gateway.config import GatewayConfig, load_config
from gateway.storage import Storage
from tests.conftest import CONFIG, UpstreamState, auth, make_upstream


@pytest.fixture
def upstream_state():
    return UpstreamState()


@pytest.fixture
def setup(tmp_path, upstream_state, monkeypatch):
    raw = copy.deepcopy(CONFIG)
    raw["storage"]["sqlite_path"] = str(tmp_path / "gw.db")
    raw["routing"]["backends_store"] = "db"
    p = tmp_path / "gateway.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    upstream_state.model_cards["gpu-b"] = [{"id": "qwen-x", "max_model_len": 32768}]
    monkeypatch.setattr(cli, "_client_factory",
                        lambda: httpx.AsyncClient(transport=httpx.ASGITransport(app=make_upstream(upstream_state))))
    return p, raw


def run(p, *args) -> int:
    return cli.main(["--config", str(p), *args])


async def arun(p, *args) -> int:
    """The CLI runs its own event loop (asyncio.run); from an async test call it in a thread."""
    return await asyncio.to_thread(run, p, *args)


def specs(raw) -> dict:
    st = Storage(raw["storage"]["sqlite_path"])
    try:
        return {s["name"]: (s, k) for s, k in st.backend_specs()}
    finally:
        st.close()


def audit(raw) -> list[str]:
    st = Storage(raw["storage"]["sqlite_path"])
    try:
        return [f"{r['action']} {r['target'] or ''}".strip() for r in st.audit_rows(100)][::-1]
    finally:
        st.close()


async def gateway(raw, upstream_state, config_path=None):
    up = httpx.AsyncClient(transport=httpx.ASGITransport(app=make_upstream(upstream_state)))
    st = Storage(raw["storage"]["sqlite_path"])
    app = create_app(GatewayConfig.model_validate(raw), client=up, storage=st, run_health_loop=False,
                     config_path=config_path)
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")
    return app, c, up, st


async def test_first_start_seeds_db_and_later_yaml_edits_are_ignored(setup, upstream_state):
    p, raw = setup
    app, c, up, st = await gateway(raw, upstream_state, config_path=str(p))
    assert set(specs(raw)) == {"llama-small", "llama-medium"}
    assert audit(raw)[0] == "backends.seed"
    edited = copy.deepcopy(raw)
    edited["routing"]["backends"] = edited["routing"]["backends"][1:]      # drop llama-small from the YAML
    p.write_text(yaml.safe_dump(edited), encoding="utf-8")
    info = app.state.reload_config()
    assert set(info["backends"]) == {"llama-small", "llama-medium"}
    assert info["yaml_backends_ignored"] == ["llama-medium"] and info["backends_store"] == "db"
    await c.aclose()
    await up.aclose()
    st.close()


async def test_add_checks_server_fills_fields_and_gateway_routes_to_it(setup, upstream_state, capsys):
    p, raw = setup
    assert await arun(p, "backends", "add", "gpu-b", "--base-url", "http://gpu-b/v1", "--priority", "15",
                      "--max-concurrency", "16", "--alias", "chat=qwen-x", "--cache-salt", "--no-reload") == 0
    out = capsys.readouterr().out
    assert "lists qwen-x" in out and "max_input_tokens 27852" in out and "max_concurrency 16" in out
    s, k = specs(raw)["gpu-b"]
    assert s["models"] == ["qwen-x"] and s["aliases"] == {"chat": "qwen-x"} and s["cache_salt"] and k is None
    assert [x["host"] for x in upstream_state.calls] == ["gpu-b"]          # the 1-token test generation
    assert "backends.add gpu-b" in audit(raw)
    app, c, up, st = await gateway(raw, upstream_state)
    k2, _ = st.create_key("dev")
    r = await c.post("/v1/chat/completions", json={"model": "chat", "messages": [{"role": "user", "content": "hi"}]},
                     headers=auth(k2))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "gpu-b"
    await c.aclose()
    await up.aclose()
    st.close()


def test_add_refused_on_wrong_key_unknown_model_or_broken_generation(setup, upstream_state, monkeypatch, capsys):
    p, raw = setup
    upstream_state.require_key["gpu-b"] = "right"
    monkeypatch.setattr("sys.stdin", io.StringIO("wrong\n"))
    assert run(p, "backends", "add", "gpu-b", "--base-url", "http://gpu-b/v1", "--key-stdin", "--no-reload") == 1
    assert "rejects this key" in capsys.readouterr().err
    monkeypatch.setattr("sys.stdin", io.StringIO("right\n"))
    assert run(p, "backends", "add", "gpu-b", "--base-url", "http://gpu-b/v1", "--key-stdin", "--models", "nope",
               "--no-reload") == 1
    assert "does not serve nope" in capsys.readouterr().err
    upstream_state.gen_broken.add("gpu-b")
    monkeypatch.setattr("sys.stdin", io.StringIO("right\n"))
    assert run(p, "backends", "add", "gpu-b", "--base-url", "http://gpu-b/v1", "--key-stdin", "--no-reload") == 1
    assert "test generation" in capsys.readouterr().err
    assert "gpu-b" not in specs(raw)


async def test_stdin_key_is_stored_used_and_never_printed(setup, upstream_state, monkeypatch, capsys):
    p, raw = setup
    upstream_state.require_key["gpu-b"] = "s3cr3t-value"
    monkeypatch.setattr("sys.stdin", io.StringIO("s3cr3t-value\n"))
    assert await arun(p, "backends", "add", "gpu-b", "--base-url", "http://gpu-b/v1", "--key-stdin",
                      "--no-reload") == 0
    assert run(p, "backends", "export") == 0
    assert run(p, "audit") == 0
    out = capsys.readouterr()
    assert "s3cr3t-value" not in out.out + out.err
    assert "<stored in the gateway DB>" in out.out and "key stored" in out.out
    app, c, up, st = await gateway(raw, upstream_state)
    k, _ = st.create_key("dev")
    r = await c.post("/v1/chat/completions", json={"model": "qwen-x", "messages": [{"role": "user", "content": "x"}]},
                     headers=auth(k))
    assert r.status_code == 200 and ("gpu-b", "Bearer s3cr3t-value") in upstream_state.auth_seen
    await c.aclose()
    await up.aclose()
    st.close()


def test_set_and_dry_run(setup, capsys):
    p, raw = setup
    assert run(p, "backends", "add", "gpu-b", "--base-url", "http://gpu-b/v1", "--no-reload") == 0
    assert run(p, "backends", "set", "gpu-b", "--priority", "5", "--dry-run") == 0
    assert specs(raw)["gpu-b"][0]["priority"] == 100
    assert run(p, "backends", "set", "gpu-b", "--priority", "5", "--max-concurrency", "4", "--no-overflow",
               "--no-reload") == 0
    s = specs(raw)["gpu-b"][0]
    assert (s["priority"], s["max_concurrency"], s["accept_overflow"]) == (5, 4, False)
    assert run(p, "backends", "set", "gpu-b", "--max-concurrency", "0", "--no-reload") == 0
    assert specs(raw)["gpu-b"][0]["max_concurrency"] is None
    with pytest.raises(SystemExit, match="unknown backend 'ghost'"):
        run(p, "backends", "set", "ghost", "--priority", "1", "--no-reload")
    assert audit(raw)[-2:] == ["backends.set gpu-b", "backends.set gpu-b"]


def test_remove_refuses_orphans_then_removes(setup, capsys):
    p, raw = setup
    url = ["--url", "http://127.0.0.1:9"]          # no gateway running: nothing in flight
    assert run(p, "backends", "remove", "llama-small", "--no-reload", *url) == 1
    assert "only llama-small serves qwen2.5-0.5b" in capsys.readouterr().err
    assert "llama-small" in specs(raw)
    st = Storage(raw["storage"]["sqlite_path"])
    st.create_key("pinned-small", backends=["llama-small"])
    st.close()
    capsys.readouterr()
    assert run(p, "backends", "remove", "llama-small", "--force", "--no-reload", *url) == 0
    assert "key 1 (pinned-small) may only use llama-small" in capsys.readouterr().err
    assert set(specs(raw)) == {"llama-medium"} and "backends.remove llama-small" in audit(raw)
    st = Storage(raw["storage"]["sqlite_path"])
    assert "llama-small" not in st.drained_backends()
    st.close()


def test_yaml_store_refuses_changes(tmp_path, capsys):
    raw = copy.deepcopy(CONFIG)
    raw["storage"]["sqlite_path"] = str(tmp_path / "gw.db")
    p = tmp_path / "gateway.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        run(p, "backends", "add", "x", "--base-url", "http://x/v1")
    assert "backends_store: yaml" in str(e.value)
    assert load_config(str(p)).routing.backends_store == "yaml"
