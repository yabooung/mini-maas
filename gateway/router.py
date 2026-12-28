"""Model routing: requested model -> ordered list of candidate backends."""

from __future__ import annotations

from dataclasses import dataclass

from .config import BackendCfg, RoutingCfg
from .health import HealthMonitor


@dataclass(frozen=True)
class Candidate:
    backend: BackendCfg
    model: str  # backend's own model name (alias resolved)
    priority: int | None = None  # for the requested name (BackendCfg.name_priority); None = backend's own

    @property
    def rank(self) -> int:
        return self.backend.priority if self.priority is None else self.priority


# A backend's tokenizer is asked only when the estimate is at most this many times its input limit: the
# estimate is at most ~2x high (Korean), so beyond that the exact count cannot fit either.
EXACT_FIT_MAX_RATIO = 3


class RouteError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def estimate_tokens(text: str) -> int:
    """Cheap pre-routing estimate. CJK characters count ~1 token; other text ~4 chars/token.

    This is only used to pick a backend whose context fits; the usage ledger uses the
    backend-reported token counts whenever they are available.
    """
    cjk = 0
    other = 0
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF:
            cjk += 1
        else:
            other += 1
    return cjk + (other + 3) // 4


def estimate_request_tokens(body: dict) -> int:
    if "messages" in body:
        parts = []
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):  # multimodal content parts
                parts.extend(p.get("text", "") for p in c if isinstance(p, dict))
        return estimate_tokens("\n".join(parts))
    p = body.get("prompt", "")
    if isinstance(p, list):
        p = "\n".join(map(str, p))
    return estimate_tokens(str(p))


def requested_output_tokens(body: dict) -> int:
    """The output length the caller asked for (`max_tokens` / `max_completion_tokens`), 0 when not given."""
    n = 0
    for k in ("max_tokens", "max_completion_tokens"):
        v = body.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            n = max(n, v)
    return n


_OUTPUT_KEYS = ("max_tokens", "max_completion_tokens")


def output_tokens_on(b: BackendCfg, output_tokens: int) -> int:
    """The output limit backend `b` would be sent for a caller asking `output_tokens` (0 = none asked)."""
    if output_tokens > 0 and b.min_output_tokens:
        return max(output_tokens, b.min_output_tokens)
    return output_tokens


def raise_output_limit(body: dict, floor: int | None) -> bool:
    """Raise the output limits in `body` that are under `floor` (a backend's `min_output_tokens`), in place.
    A request that names no limit is left alone. True when something was raised."""
    raised = False
    if not floor:
        return raised
    for k in _OUTPUT_KEYS:
        v = body.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and 0 < v < floor:
            body[k] = floor
            raised = True
    return raised


class Router:
    def __init__(self, cfg: RoutingCfg, health: HealthMonitor):
        self._cfg = cfg
        self._health = health

    def update(self, cfg: RoutingCfg) -> None:
        """Config reload: route with the new backend list from the next request on."""
        self._cfg = cfg

    def exact_fit_targets(self, requested_model: str, input_tokens: int,
                          allowed: tuple[str, ...] | None = None, output_tokens: int = 0) -> list[Candidate]:
        """Backends (`exact_fit: true`) worth asking for the exact prompt size: they serve the name for this
        caller, can take work now, and the estimate alone would pass them by (too long, or no room for the
        asked output) while the exact count still could fit."""
        out = []
        for b in self._cfg.backends:
            if not b.exact_fit or (allowed is not None and b.name not in allowed):
                continue
            m = b.resolve_model(requested_model)
            if m is None or not self._health.is_available(b.name):
                continue
            if input_tokens + output_tokens_on(b, output_tokens) <= b.max_input_tokens:
                continue  # the estimate already says it fits
            if input_tokens > EXACT_FIT_MAX_RATIO * b.max_input_tokens:
                continue
            out.append(Candidate(b, m, b.priority_for(requested_model)))
        return out

    def candidates(self, requested_model: str, input_tokens: int,
                   allowed: tuple[str, ...] | None = None, output_tokens: int = 0,
                   exact: dict[str, int] | None = None) -> list[Candidate]:
        """`allowed` pins a caller to specific backends (e.g. experiments that must not silently fall back
        to a different quantization). Outside that set nothing is tried, so the caller gets 503 instead.

        `output_tokens` is the output length the caller asked for. vLLM refuses input + max_tokens over its
        context with a 400, which is the caller's answer (4xx is not retried on another backend), so
        backends with room for both are preferred. `max_input_tokens` is ~85 % of the context, which makes
        it a safe in+out budget. Only a preference: when no healthy backend has that room the request is
        routed as before rather than refused, since it may still fit.

        `exact` holds prompt sizes counted by a backend's own tokenizer (see `exact_fit_targets`); for those
        backends it replaces the estimate. A backend with `min_output_tokens` is checked for the limit it
        would actually be sent."""
        exact = exact or {}
        if input_tokens > self._cfg.max_input_tokens_hard:
            raise RouteError(413, f"input of ~{input_tokens} tokens exceeds hard limit "
                                  f"{self._cfg.max_input_tokens_hard}")
        served: list[Candidate] = []
        fits: list[Candidate] = []
        for b in sorted(self._cfg.backends, key=lambda b: b.priority_for(requested_model)):
            if allowed is not None and b.name not in allowed:
                continue
            m = b.resolve_model(requested_model)
            if m is None:
                continue
            c = Candidate(b, m, b.priority_for(requested_model))
            served.append(c)
            if exact.get(b.name, input_tokens) <= b.max_input_tokens:
                fits.append(c)
        if not served:
            raise RouteError(404, f"model '{requested_model}' is not served by any backend")
        if not fits:
            raise RouteError(413, f"input of ~{input_tokens} tokens exceeds every backend serving "
                                  f"'{requested_model}'")
        open_ = [c for c in fits if not self._health.is_drained(c.backend.name)]
        if not open_:
            names = ", ".join(sorted({c.backend.name for c in fits}))
            raise RouteError(503, f"'{requested_model}' is served only by backends drained for maintenance: {names}")
        healthy = [c for c in open_ if self._health.is_healthy(c.backend.name)]
        if not healthy:
            raise RouteError(503, f"no healthy backend for '{requested_model}'")
        if output_tokens > 0:
            roomy = [c for c in healthy
                     if exact.get(c.backend.name, input_tokens) + output_tokens_on(c.backend, output_tokens)
                     <= c.backend.max_input_tokens]
            if roomy:
                return roomy
        return healthy

    def served_models(self) -> list[dict]:
        out: dict[str, set[str]] = {}
        for b in self._cfg.backends:
            if not self._health.is_available(b.name):
                continue
            for n in b.served_names:
                out.setdefault(n, set()).add(b.name)
        return [{"id": n, "object": "model", "owned_by": "mini-maas", "backends": sorted(bs)}
                for n, bs in sorted(out.items())]
