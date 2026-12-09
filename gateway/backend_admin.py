"""Adding, changing and removing backends while the gateway runs (routing.backends_store: db).

Shared by the CLI (`mmaas backends add/set/remove/export`) and the admin API, so both take the same checks:

* add: the server must answer `GET /models` with the key we will use (a 401/403 is reported as such),
  every model we route to must be in that list, and a 1-token generation must succeed — a server that
  lists models but cannot generate (seen on 2026-10-18 with MLX) is not added. Missing fields are filled
  from the server: `models` from /models, `max_input_tokens` from vLLM's `max_model_len` (85 %, the
  margin the hand-set values had: 32768 -> 27852, 131072 -> 111411).
* remove: refused when some model name would be left with no backend at all (unless forced); otherwise
  drain, wait for 0 requests in flight, then delete — no request is cut off.
* every change lands in the `audit` table with who made it; keys are never stored in it or printed.
"""

from __future__ import annotations

import asyncio
import time

import httpx
import yaml

from .config import BackendCfg, RoutingCfg
from .storage import Storage

FILL_RATIO = 0.85


class AdminError(Exception):
    pass


def spec_of(b: BackendCfg) -> tuple[dict, str | None]:
    """(fields to store, key to store). A key read from api_key_env is not stored: the env stays its home."""
    spec = b.model_dump(exclude={"api_key"})
    return spec, (None if b.api_key_env else b.api_key)


def backend_from(spec: dict, key: str | None) -> BackendCfg:
    data = dict(spec)
    if key and not data.get("api_key_env"):
        data["api_key"] = key
    return BackendCfg.model_validate(data)


def effective_backends(routing: RoutingCfg, storage: Storage, log=None) -> list[BackendCfg]:
    """The backend list the gateway routes with. yaml store: the YAML list. db store: the DB list, seeded
    from the YAML list the first time. A DB row that no longer validates (e.g. its api_key_env vanished
    from the environment) is skipped and logged, not fatal, so one bad row cannot stop the gateway."""
    if routing.backends_store == "yaml":
        return list(routing.backends)
    if not storage.backends_seeded():
        storage.seed_backends([spec_of(b) for b in routing.backends], actor="startup")
        if log:
            log.warning("backends seeded into the DB from the YAML (%s); from now on change them with "
                        "`mmaas backends add/set/remove`", ", ".join(b.name for b in routing.backends) or "none")
    out = []
    for spec, key in storage.backend_specs():
        try:
            out.append(backend_from(spec, key))
        except ValueError as e:
            if log:
                log.error("backend '%s' in the DB is invalid and is not routed to: %s", spec.get("name"), e)
    return out


def _headers(key: str | None) -> dict:
    return {"authorization": f"Bearer {key}"} if key else {}


async def probe(client: httpx.AsyncClient, base_url: str, key: str | None, timeout: float = 10) -> dict:
    """GET {base_url}/models with the key. Returns {"models": [...], "max_model_len": {model: n}}."""
    url = base_url.rstrip("/") + "/models"
    try:
        r = await client.get(url, headers=_headers(key), timeout=timeout)
    except (httpx.HTTPError, OSError) as e:
        raise AdminError(f"{url}: cannot connect ({type(e).__name__} {e})".strip()) from None
    if r.status_code in (401, 403):
        raise AdminError(f"{url}: {r.status_code} — the server rejects this key (wrong --key-env / --key-stdin?)")
    if r.status_code != 200:
        raise AdminError(f"{url}: HTTP {r.status_code}")
    try:
        data = r.json().get("data") or []
    except ValueError:
        raise AdminError(f"{url}: not an OpenAI-style model list") from None
    models = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
    mml = {m["id"]: m["max_model_len"] for m in data
           if isinstance(m, dict) and m.get("id") and isinstance(m.get("max_model_len"), int)}
    if not models:
        raise AdminError(f"{url}: lists no models")
    return {"models": models, "max_model_len": mml}


async def test_generate(client: httpx.AsyncClient, base_url: str, key: str | None, model: str,
                        timeout: float = 120) -> float:
    """A 1-token completion, as the health probe sends it. Returns milliseconds."""
    body = {"model": model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1,
            "temperature": 0, "stream": False}
    t0 = time.perf_counter()
    try:
        r = await asyncio.wait_for(client.post(base_url.rstrip("/") + "/chat/completions", json=body,
                                               headers=_headers(key), timeout=timeout), timeout)
    except (httpx.HTTPError, OSError, asyncio.TimeoutError) as e:
        raise AdminError(f"test generation with '{model}' failed: {type(e).__name__} {e}".strip()) from None
    if r.status_code != 200:
        raise AdminError(f"test generation with '{model}': HTTP {r.status_code} {r.text[:200]}")
    return (time.perf_counter() - t0) * 1000


async def prepare(client: httpx.AsyncClient, fields: dict, key: str | None) -> tuple[BackendCfg, dict]:
    """Check a new or changed backend against the live server and fill what is missing.
    `fields` are BackendCfg fields (name, base_url, ... ; api_key_env or no key). Returns (backend, report)."""
    if key is None and fields.get("api_key_env"):
        tmp = BackendCfg.model_validate({**fields, "models": fields.get("models") or ["-"]})
        key = tmp.api_key  # read from the environment by the validator
    info = await probe(client, fields["base_url"], key)
    data = dict(fields)
    if not data.get("models"):
        data["models"] = info["models"]
    missing = [m for m in data["models"] if m not in info["models"]]
    if missing:
        raise AdminError(f"the server does not serve {', '.join(missing)} (it lists: {', '.join(info['models'])})")
    bad_alias = {a: t for a, t in (data.get("aliases") or {}).items() if t not in data["models"]}
    if bad_alias:
        raise AdminError(f"aliases point at models this backend does not serve: {bad_alias}")
    if not data.get("max_input_tokens"):
        mml = min((info["max_model_len"][m] for m in data["models"] if m in info["max_model_len"]), default=None)
        if mml is None:
            raise AdminError("the server does not report max_model_len; give --max-input-tokens")
        data["max_input_tokens"] = int(mml * FILL_RATIO)
    if key and not data.get("api_key_env"):
        data["api_key"] = key
    b = BackendCfg.model_validate(data)
    ms = await test_generate(client, b.base_url, b.api_key, b.models[0])
    return b, {"models_listed": info["models"], "max_model_len": info["max_model_len"],
               "test_generation_ms": round(ms)}


def orphaned_names(backends: list[BackendCfg], name: str) -> list[str]:
    """Model names (models and aliases) that only `name` serves: removing it would make them 404/503."""
    mine = next((b for b in backends if b.name == name), None)
    if mine is None:
        return []
    others = set()
    for b in backends:
        if b.name != name:
            others |= set(b.served_names)
    return sorted(set(mine.served_names) - others)


def export_yaml(backends: list[BackendCfg]) -> str:
    rows = []
    defaults = BackendCfg(name="-", base_url="-").model_dump()
    for b in sorted(backends, key=lambda x: (x.priority, x.name)):
        spec, key = spec_of(b)
        row = {k: v for k, v in spec.items() if k in ("name", "base_url", "models") or v != defaults.get(k)}
        if key:
            row["api_key"] = "<stored in the gateway DB>"
        rows.append(row)
    return yaml.safe_dump({"routing": {"backends": rows}}, allow_unicode=True, sort_keys=False)
