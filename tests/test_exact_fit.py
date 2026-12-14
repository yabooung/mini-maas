"""exact_fit: a backend's own tokenizer decides whether a request fits when the rough estimate says no.

The estimate counts a CJK character as one token (about twice too high for Korean), so a small-context
backend lost Korean requests it could take. The fake upstream's tokenizer counts 2 characters per token.
llama-small: max_input_tokens 64, priority 10. llama-medium: 8192, priority 20.
"""

import copy

import httpx
import pytest

from gateway import metrics
from gateway.app import create_app
from gateway.config import GatewayConfig
from gateway.storage import Storage
from gateway.tokencount import tokenize_body, tokenize_url
from tests.conftest import CONFIG, auth, make_upstream

KOREAN_100 = "가" * 100   # estimate 100 > 64; fake tokenizer 50 <= 64


def _cfg(exact_small: bool = True) -> GatewayConfig:
    raw = copy.deepcopy(CONFIG)
    for b in raw["routing"]["backends"]:
        if b["name"] == "llama-small":
            b["exact_fit"] = exact_small
    return GatewayConfig.model_validate(raw)


@pytest.fixture
async def egw(upstream_state, request):
    cfg = _cfg(getattr(request, "param", True))
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=make_upstream(upstream_state)))
    storage = Storage(":memory:")
    app = create_app(cfg, client=upstream_client, storage=storage, run_health_loop=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        plain, _ = app.state.gw.storage.create_key("t")
        yield c, app.state.gw, plain
    await upstream_client.aclose()
    storage.close()


def _chat(content: str, **extra) -> dict:
    return {"model": "fast", "messages": [{"role": "user", "content": content}], **extra}


def _exact_count(backend: str, result: str) -> float:
    return metrics.EXACT_FIT.labels(backend=backend, result=result)._value.get()


@pytest.mark.parametrize("egw", [False], indirect=True)
async def test_without_exact_fit_the_estimate_decides(egw, upstream_state):
    c, _, plain = egw
    r = await c.post("/v1/chat/completions", json=_chat(KOREAN_100), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert upstream_state.tokenize_calls == []


async def test_exact_count_lets_korean_request_onto_small_backend(egw, upstream_state):
    c, _, plain = egw
    before = _exact_count("llama-small", "fits")
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    body = _chat(KOREAN_100, tools=tools, chat_template_kwargs={"enable_thinking": False}, temperature=0)
    r = await c.post("/v1/chat/completions", json=body, headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    [call] = upstream_state.tokenize_calls
    assert call["host"] == "llama-small"
    sent = call["body"]
    assert sent["model"] == "qwen2.5-0.5b"                 # the backend's own model name
    assert sent["messages"] == body["messages"] and sent["tools"] == tools
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "temperature" not in sent                       # only fields that change the prompt
    assert _exact_count("llama-small", "fits") == before + 1


async def test_exact_count_too_long_goes_to_bigger_backend(egw, upstream_state):
    c, _, plain = egw
    before = _exact_count("llama-small", "too_long")
    r = await c.post("/v1/chat/completions", json=_chat("가" * 150), headers=auth(plain))  # 75 > 64
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert len(upstream_state.tokenize_calls) == 1
    assert _exact_count("llama-small", "too_long") == before + 1


async def test_no_tokenizer_call_when_the_estimate_fits(egw, upstream_state):
    c, _, plain = egw
    r = await c.post("/v1/chat/completions", json=_chat("가" * 20), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    assert upstream_state.tokenize_calls == []


async def test_no_tokenizer_call_far_over_the_limit(egw, upstream_state):
    # estimate 300 > 3 x 64: even an exact count at half the estimate cannot fit
    c, _, plain = egw
    r = await c.post("/v1/chat/completions", json=_chat("가" * 300), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert upstream_state.tokenize_calls == []


async def test_tokenizer_failure_falls_back_to_the_estimate(egw, upstream_state):
    c, _, plain = egw
    upstream_state.tokenize_broken.add("llama-small")
    before = _exact_count("llama-small", "error")
    r = await c.post("/v1/chat/completions", json=_chat(KOREAN_100), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert _exact_count("llama-small", "error") == before + 1


async def test_exact_count_makes_room_for_asked_output(egw, upstream_state):
    # estimate 40 + max_tokens 30 = 70 > 64 (no room); exact 20 + 30 = 50 -> room on the small backend
    c, _, plain = egw
    r = await c.post("/v1/chat/completions", json=_chat("가" * 40, max_tokens=30), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-small"
    assert len(upstream_state.tokenize_calls) == 1


async def test_no_tokenizer_call_for_unavailable_or_disallowed_backend(egw, upstream_state):
    c, state, plain = egw
    pinned, _ = state.storage.create_key("pinned", backends=["llama-medium"])
    r = await c.post("/v1/chat/completions", json=_chat(KOREAN_100), headers=auth(pinned))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    state.health.report_failure("llama-small", "test")
    assert not state.health.is_available("llama-small")
    r = await c.post("/v1/chat/completions", json=_chat(KOREAN_100), headers=auth(plain))
    assert r.status_code == 200 and r.headers["X-MMaaS-Backend"] == "llama-medium"
    assert upstream_state.tokenize_calls == []


def test_tokenize_request_shape():
    assert tokenize_url("http://h:8000/v1") == "http://h:8000/tokenize"
    assert tokenize_url("http://h:8000/v1/") == "http://h:8000/tokenize"
    assert tokenize_body({"prompt": "abc"}, "m") == {"model": "m", "prompt": "abc"}
    assert tokenize_body({"prompt": ["a", "b"]}, "m") is None      # batched: left to the estimate
    assert tokenize_body({"input": "x"}, "m") is None


def test_exact_fit_is_a_backend_field_for_cli_and_admin(capsys):
    from gateway.admin_api import BackendIn
    from gateway.backend_admin import backend_from, spec_of
    from gateway.cli import main
    b = _cfg().backend("llama-small")
    spec, key = spec_of(b)
    assert spec["exact_fit"] is True and backend_from(spec, key).exact_fit is True   # stored in the DB list
    assert BackendIn(exact_fit=True).exact_fit is True
    with pytest.raises(SystemExit):
        main(["backends", "set", "--help"])
    out = capsys.readouterr().out
    assert "--exact-fit" in out and "--no-exact-fit" in out
