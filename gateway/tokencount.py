"""Exact prompt size from a backend's own tokenizer (vLLM `POST /tokenize`).

The router's estimate (`router.estimate_tokens`) counts a CJK character as one token. Real tokenizers
put about two Korean characters in a token, so a backend with a small context loses Korean requests it
could take (measured 2026-12-14 with the Qwen3.8 tokenizer: 6,000 Korean characters -> 3,653 tokens).
For backends with `exact_fit: true` the gateway asks the backend itself, but only for requests the
estimate would send elsewhere (`Router.exact_fit_targets`).

vLLM serves `/tokenize` at the server root (not under /v1). For chat bodies it applies the chat template
with the same `tools` and `chat_template_kwargs` as the real request, so the count is what the backend
will see. Any failure returns None and the estimate decides, as before.
"""

from __future__ import annotations

import httpx

from .config import BackendCfg

TIMEOUT_SECONDS = 5.0

# Fields of the caller's chat body that change the rendered prompt (vLLM TokenizeChatRequest).
_CHAT_FIELDS = ("tools", "chat_template", "chat_template_kwargs", "add_generation_prompt",
                "continue_final_message", "add_special_tokens")


def tokenize_url(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1") + "/tokenize"


def tokenize_body(body: dict, model: str) -> dict | None:
    """The /tokenize request for a chat or completion body, or None when it cannot be expressed."""
    if isinstance(body.get("messages"), list):
        out = {"model": model, "messages": body["messages"]}
        for f in _CHAT_FIELDS:
            if body.get(f) is not None:
                out[f] = body[f]
        return out
    prompt = body.get("prompt")
    if isinstance(prompt, str):
        return {"model": model, "prompt": prompt}
    return None  # batched or token-id prompts: leave them to the estimate


async def count_tokens(client: httpx.AsyncClient, backend: BackendCfg, model: str, body: dict,
                       timeout: float = TIMEOUT_SECONDS) -> int | None:
    payload = tokenize_body(body, model)
    if payload is None:
        return None
    headers = {"authorization": f"Bearer {backend.api_key}"} if backend.api_key else {}
    try:
        r = await client.post(tokenize_url(backend.base_url), json=payload, headers=headers, timeout=timeout)
        if r.status_code != 200:
            return None
        n = r.json().get("count")
    except (httpx.HTTPError, OSError, ValueError, AttributeError):
        return None
    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else None
