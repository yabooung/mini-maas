"""Configuration model (loaded from gateway.yaml)."""

from __future__ import annotations

import os
from typing import Literal
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class ListenCfg(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    trust_proxy: bool = False  # honor X-Forwarded-For for IP allowlists
    # On SIGTERM, stop accepting and give requests in flight this long to finish. Run the container
    # with a longer stop timeout (docker --stop-timeout), or docker kills it at 10 s regardless.
    # Long writer calls (up to 1800 s) are better protected by `mmaas wait-idle` before a restart.
    shutdown_grace_seconds: float = 60.0


class StorageCfg(BaseModel):
    sqlite_path: str = "./data/gateway.db"


class LoggingCfg(BaseModel):
    meta_log: str | None = "./data/requests.jsonl"
    body_log: str | None = None
    # Keep the last N finished requests in memory and serve them at GET /recent without a key, for a
    # dashboard on the internal network: time, key name, backend, requested model, status, token counts,
    # latency. No client address and no content. 0 = off (GET /recent answers 404).
    recent_requests: int = Field(default=0, ge=0, le=10000)


class HealthCfg(BaseModel):
    interval_seconds: float = 5.0
    timeout_seconds: float = 2.0
    unhealthy_after: int = 2
    # Generation probe for backends with `probe_generate: true`: a 1-token chat completion. Catches a
    # server whose HTTP layer still answers GET /models while its generation loop is dead (2026-10-18:
    # MLX metal::malloc crash left /models at 200 and every completion hanging until the 1800 s timeout).
    # Timeout 60 s: callers that bypass the gateway can still hold the server in a long prefill
    # (70.5 s measured behind a ~9k-char prompt), so two probes in a row must exceed it to mark it down.
    generate_interval_seconds: float = 30.0
    generate_timeout_seconds: float = 60.0


class RateLimitCfg(BaseModel):
    default_per_minute: int = 60
    quota_utc_offset_hours: float = 9.0  # daily/monthly token quotas reset at local midnight (KST by default)


class BackendCfg(BaseModel):
    name: str
    base_url: str
    models: list[str] = Field(default_factory=list)
    aliases: dict[str, str] = Field(default_factory=dict)
    max_input_tokens: int = 8192
    priority: int = 100
    api_key: str | None = Field(default=None, repr=False)  # sent upstream as Bearer if the backend requires one
    # Read the backend key from this environment variable instead of writing it into the YAML
    # (the config file is copied around; the key should live only in the gateway's env file).
    api_key_env: str | None = None
    timeout_seconds: float = 120.0
    # Backend honors vLLM's per-request `cache_salt` (prefix-cache isolation). When true the gateway
    # always sets it to a value derived from the caller's key (+ the caller's own salt, if any), so
    # different keys never share cached prefixes and a client cannot pick another key's salt.
    cache_salt: bool = False
    # Also probe with a real 1-token completion (model = models[0]). Then only a successful generation
    # (probe or proxied request) clears failures; a GET /models success alone no longer does.
    probe_generate: bool = False
    # Gateway-side cap on requests in flight to this backend (unset = no cap: everything is forwarded and
    # queues inside the server, first come first served). With a cap the gateway queues by key tier.
    max_concurrency: int | None = Field(default=None, ge=1)
    # Take overflow when better (lower priority number) backends are full. false = a last-resort backend
    # (e.g. a slow fallback) that only gets work while every better candidate is down or drained.
    accept_overflow: bool = True
    # Priority for particular requested names, overriding `priority` for them. Lets one server be first
    # for everything while another stays first for one name: server A priority 5 and server B priority 10
    # with name_priority {report-writer: 1} -> chat traffic goes to A first, report writing to B first.
    name_priority: dict[str, int] = Field(default_factory=dict)
    # When the rough size estimate says a request is too long for this backend (or leaves no room for the
    # asked output), ask the backend's own tokenizer for the exact prompt size (vLLM POST /tokenize, chat
    # template and tools included) before passing the backend by. The estimate counts a CJK character as
    # one token, which is about twice too high for Korean, so a small-context server loses requests it could
    # take. Only those requests pay the extra call; on any error the estimate decides, as before.
    exact_fit: bool = False
    # Smallest output limit (`max_tokens` / `max_completion_tokens`) this backend is sent: a caller's smaller
    # limit is raised to it, a request without a limit is left alone. For a server whose model always
    # reasons before it answers and cannot switch that off per request: the reasoning counts against the
    # output limit, so a short call ("answer with one number", max_tokens 20) spends the limit on reasoning
    # and comes back with an empty answer and no error. Callers keep asking for the answer length they
    # want and do not need to know which server replies; the answer may then be longer than asked.
    # Unset = requests pass unchanged.
    min_output_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _key_from_env(self) -> "BackendCfg":
        if self.api_key_env and not self.api_key:
            value = os.environ.get(self.api_key_env, "").strip()
            if not value:
                raise ValueError(f"backend '{self.name}': environment variable {self.api_key_env} is unset or empty")
            self.api_key = value
        return self

    def resolve_model(self, requested: str) -> str | None:
        """Return the backend's own model name for a requested name, or None if unserved."""
        if requested in self.models:
            return requested
        target = self.aliases.get(requested)
        if target is not None and target in self.models:
            return target
        return None

    def priority_for(self, requested: str) -> int:
        """Priority of this backend for a requested name (lower = preferred)."""
        return self.name_priority.get(requested, self.priority)

    @property
    def served_names(self) -> list[str]:
        return sorted(set(self.models) | set(self.aliases))


class RoutingCfg(BaseModel):
    backends: list[BackendCfg] = Field(default_factory=list)
    max_input_tokens_hard: int = 16384
    queue_timeout_seconds: float = 600.0   # waiting longer than this for a free backend -> 503 queue_timeout
    # yaml: `backends` below is the list. db: the list lives in the gateway DB and is changed with
    # `mmaas backends add/set/remove` (or the admin API); `backends` here only seeds it on first start.
    backends_store: Literal["yaml", "db"] = "yaml"
    affinity_ttl_seconds: float = 600.0    # keep a (key, cache salt) on the backend holding its prefix cache


class ToolCfg(BaseModel):
    name: str
    base_url: str


class AuthCfg(BaseModel):
    # YAML list of {name, sha256, rate_per_minute?, backends?, ip_allow?}. Loaded at startup into the
    # local ledger, so every replica accepts the same keys (mount it from a Kubernetes Secret).
    # Generate entries with `mmaas keys gen --name ...`; only the hash is stored.
    static_keys_file: str | None = None


class GatewayConfig(BaseModel):
    listen: ListenCfg = Field(default_factory=ListenCfg)
    auth: AuthCfg = Field(default_factory=AuthCfg)
    storage: StorageCfg = Field(default_factory=StorageCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)
    health: HealthCfg = Field(default_factory=HealthCfg)
    ratelimit: RateLimitCfg = Field(default_factory=RateLimitCfg)
    routing: RoutingCfg = Field(default_factory=RoutingCfg)
    tools: list[ToolCfg] = Field(default_factory=list)

    def backend(self, name: str) -> BackendCfg:
        for b in self.routing.backends:
            if b.name == name:
                return b
        raise KeyError(name)


def load_config(path: str | Path) -> GatewayConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return GatewayConfig.model_validate(raw)
