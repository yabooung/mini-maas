"""min_output_tokens: a backend whose model always reasons before answering gets no output limit under N.

The reasoning counts against the output limit, so a short call (max_tokens 20) comes back with an empty
answer and no error. The caller keeps asking for the answer length it wants; the gateway raises the limit
for that backend only, and a backend without the setting gets the request unchanged.
llama-small: priority 10, max_input_tokens 64. llama-medium: priority 20, 8192.
"""

import copy

import httpx
import pytest

from gateway import metrics
from gateway.app import create_app
from gateway.config import GatewayConfig
from gateway.router import output_tokens_on, raise_output_limit
from gateway.storage import Storage
from tests.conftest import CONFIG, auth, make_upstream

FLOOR = 512


def _cfg(small: int | None = None, medium: int | None = None, small_max_input: int | None = None) -> GatewayConfig:
    raw = copy.deepcopy(CONFIG)
    for b in raw["routing"]["backends"]:
        if b["name"] == "llama-small":
            if small is not None:
                b["min_output_tokens"] = small
            if small_max_input is not None:
                b["max_input_tokens"] = small_max_input
        if b["name"] == "llama-medium" and medium is not None:
            b["min_output_tokens"] = medium
    return GatewayConfig.model_validate(raw)


async def _gateway(cfg: GatewayConfig, upstream_state):
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=make_upstream(upstream_state)))
    storage = Storage(":memory:")
    app = create_app(cfg, client=upstream_client, storage=storage, run_health_loop=False)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")
    plain, _ = app.state.gw.storage.create_key("t")
    return client, upstream_client, storage, plain


@pytest.fixture
async def mgw(upstream_state, request):
    kw = getattr(request, "param", {"medium": FLOOR})
    client, upstream_client, storage, plain = await _gateway(_cfg(**kw), upstream_state)
    yield client, plain
    await client.aclose()
    await upstream_client.aclose()
    storage.close()


def _chat(model: str = "fast", **extra) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "pick one number"}], **extra}


def _raised(backend: str) -> float:
    return metrics.OUTPUT_LIMIT_RAISED.labels(backend=backend)._value.get()


def _sent(upstream_state) -> dict:
    return upstream_state.calls[-1]["body"]


def test_helpers():
    b = _cfg(small=FLOOR).backend("llama-small")
    plain = _cfg().backend("llama-small")
    assert output_tokens_on(b, 20) == FLOOR and output_tokens_on(b, 2000) == 2000 and output_tokens_on(b, 0) == 0
    assert output_tokens_on(plain, 20) == 20
    body = {"max_tokens": 20, "max_completion_tokens": 4096}
    assert raise_output_limit(body, FLOOR) is True and body == {"max_tokens": FLOOR, "max_completion_tokens": 4096}
    for untouched in ({}, {"max_tokens": FLOOR}, {"max_tokens": 9000}, {"max_tokens": None}, {"max_tokens": True},
                      {"max_tokens": 0}, {"max_tokens": -1}, {"max_tokens": "20"}):
        before = dict(untouched)
        assert raise_output_limit(untouched, FLOOR) is False and untouched == before
    assert raise_output_limit({"max_tokens": 20}, None) is False


@pytest.mark.parametrize("mgw", [{"small": FLOOR, "small_max_input": 4096}], indirect=True)
async def test_small_limit_is_raised_for_the_backend_that_has_the_setting(mgw, upstream_state):
    c, plain = mgw
    before = _raised("llama-small")
    r = await c.post("/v1/chat/completions", json=_chat(max_tokens=20), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    assert _sent(upstream_state)["max_tokens"] == FLOOR
    assert _raised("llama-small") == before + 1


@pytest.mark.parametrize("mgw", [{"small": FLOOR, "small_max_input": 4096}], indirect=True)
async def test_both_limit_fields_and_streaming(mgw, upstream_state):
    c, plain = mgw
    r = await c.post("/v1/chat/completions", json=_chat(max_completion_tokens=64, stream=True), headers=auth(plain))
    assert r.status_code == 200
    sent = _sent(upstream_state)
    assert sent["max_completion_tokens"] == FLOOR and "max_tokens" not in sent


@pytest.mark.parametrize("mgw", [{"small": FLOOR, "small_max_input": 4096}], indirect=True)
async def test_larger_or_missing_limit_is_left_alone(mgw, upstream_state):
    c, plain = mgw
    before = _raised("llama-small")
    r = await c.post("/v1/chat/completions", json=_chat(max_tokens=FLOOR), headers=auth(plain))
    assert r.status_code == 200 and _sent(upstream_state)["max_tokens"] == FLOOR
    r = await c.post("/v1/chat/completions", json=_chat(), headers=auth(plain))
    assert r.status_code == 200 and "max_tokens" not in _sent(upstream_state)
    assert _raised("llama-small") == before


async def test_backend_without_the_setting_gets_the_request_unchanged(mgw, upstream_state):
    """Default fixture: only llama-medium has the setting; the request goes to llama-small first."""
    c, plain = mgw
    before = _raised("llama-medium")
    r = await c.post("/v1/chat/completions", json=_chat(max_tokens=20), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    assert _sent(upstream_state)["max_tokens"] == 20
    assert _raised("llama-medium") == before


async def test_fallback_server_gets_its_own_limit(mgw, upstream_state):
    """The preferred server (no setting) fails; the same request reaches the next one with its floor applied."""
    c, plain = mgw
    upstream_state.down.add("llama-small")
    r = await c.post("/v1/chat/completions", json=_chat(max_tokens=20), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert _sent(upstream_state)["max_tokens"] == FLOOR


@pytest.mark.parametrize("mgw", [{"small": FLOOR, "small_max_input": 300}], indirect=True)
async def test_routing_counts_the_raised_limit(mgw, upstream_state):
    """Input + the limit this backend would be sent must fit: 20 asked fits in 300, the floor of 512 does not,
    so the roomier backend is preferred, and it gets the caller's own limit."""
    c, plain = mgw
    r = await c.post("/v1/chat/completions", json=_chat(max_tokens=20), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert _sent(upstream_state)["max_tokens"] == 20


def test_min_output_tokens_is_a_backend_field_for_cli_and_admin(capsys):
    from pydantic import ValidationError

    from gateway.admin_api import BackendIn
    from gateway.backend_admin import backend_from, spec_of
    from gateway.cli import main
    b = _cfg(small=FLOOR).backend("llama-small")
    spec, key = spec_of(b)
    assert spec["min_output_tokens"] == FLOOR and backend_from(spec, key).min_output_tokens == FLOOR
    assert _cfg().backend("llama-small").min_output_tokens is None
    assert BackendIn(min_output_tokens=0).min_output_tokens == 0     # 0 from the admin API = unset
    with pytest.raises(ValidationError):
        _cfg(small=0)
    with pytest.raises(SystemExit):
        main(["backends", "set", "--help"])
    assert "--min-output-tokens" in capsys.readouterr().out
