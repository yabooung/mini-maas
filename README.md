# mini-maas

[![ci](https://github.com/yabooung/mini-maas/actions/workflows/ci.yml/badge.svg)](https://github.com/yabooung/mini-maas/actions/workflows/ci.yml) · image: `ghcr.io/yabooung/mini-maas:latest`

A small, measured **LLM-as-a-Service gateway**: one OpenAI-compatible endpoint in front of several
model backends, with API keys, IP allowlists, token metering, per-key rate limits, model routing with
health-based fallback, Prometheus metrics, and Kubernetes manifests that do zero-loss rolling updates.
Plus the inference benchmarks (quantization, speculative decoding, batching) behind the routing choices.

Built as a public, reproducible reference for the serving layer I have run privately in front of
self-hosted vLLM: the health/fallback design comes from a production incident where a nightly
rebuild starved the inference server of GPU memory and left it down with the status file still
saying "running".

```
client ──Bearer key──▶ gateway ──▶ llama-small   (Qwen2.5-0.5B, priority 10)
                         │   └───▶ llama-medium  (Qwen2.5-1.5B, priority 20, fallback)
                         ├──▶ /tools/<name>/…   (non-LLM services behind the same keys)
                         └──▶ /metrics          (Prometheus) · SQLite usage ledger · JSONL request log
```

## When to use this (and when not to)

This is a small reference implementation, not a replacement for a full gateway product. If you run many providers or need an admin UI, teams, budgets and a Postgres-backed ledger, use [LiteLLM Proxy](https://github.com/BerriAI/litellm) or a managed gateway. Use this when you self-host one to three OpenAI-compatible servers and want keys, metering, fallback and metrics in ~1,500 lines you can read in an afternoon, with no database server.

Status (2026-12): in production; unit tests and `kustomize build` pass in CI. The `docker compose` quick start and the kind deployment were run end to end from a fresh clone on 2026-10-09 (Apple Silicon, Docker Desktop 27.5, kind 0.33); that run found and fixed four problems — fixed host ports colliding with local services, API keys living in a per-pod SQLite so half of the requests to a 2-replica Service got `401`, an invalid YAML line from `keys gen`, and failed requests being flagged as estimated usage. The inference benchmark scripts (`bench/run_llama_matrix.sh`) have **not** been run yet.

## What it does

| Concern | Implementation |
|---|---|
| Auth | `Authorization: Bearer mm-…`; keys stored as SHA-256; per-key IP/CIDR allowlist; revocation |
| Rate limit | token bucket per key (capacity = N/min), `429` + `Retry-After` |
| Key limits | per key, all optional, changed live with `mmaas keys set-limits` (read from the key's row on every request): requests in flight (`concurrency_limited`, held until a stream's last byte), tokens per minute (`tokens_rate_limited`), tokens per day and per month (`quota_exceeded`, `Retry-After` = until local midnight / the 1st; totals come from the ledger, so a restart forgets nothing), expiry date (`401 key_expired`); `mmaas keys show` prints limits and use |
| Metering | prompt/completion tokens from the backend's `usage` (streaming via `stream_options.include_usage`); if a backend sends none, counts are **estimated and flagged** (`usage_estimated=1`) so billing drift is visible, not silent |
| Routing | requested model/alias → candidate backends ordered by priority (optionally per requested name: `name_priority`, e.g. one server first for chat and another first for `report-writer`); backends whose context is too small for the (estimated) input are skipped — the estimate counts a CJK character as one token (about twice too high for Korean), so a backend with `exact_fit: true` (`--exact-fit`) is first asked for the exact size by its own tokenizer (vLLM `POST /tokenize`, chat template and tools included) when the estimate alone would skip it; only those requests pay the call (~40 ms), errors fall back to the estimate, counted in `mmaas_exact_fit_total{result}`; `413` above a hard limit |
| Output limit per server | `min_output_tokens: N` (`--min-output-tokens N`) on a backend raises a caller's smaller `max_tokens` / `max_completion_tokens` to N for that backend only; a request without a limit is left alone. For a server whose model always reasons before it answers: the reasoning counts against the limit, so a short "answer with one number" call (`max_tokens: 20`) returns an empty answer with no error. Callers keep asking for the answer length they want and need not know which server replies (the same request may fall back to a server without this setting, which gets it unchanged); the answer may be longer than asked. Counted in `mmaas_output_limit_raised_total{backend}` |
| Queue | per-backend `max_concurrency` (requests the gateway keeps in flight to it); when the preferred backend is full a request overflows to the next one, else waits in one queue ordered by key tier (`service` < `test` < `dev`, set per key) then arrival; `accept_overflow: false` keeps a slow last-resort backend for outages only; `503 queue_timeout` + `Retry-After` after `queue_timeout_seconds`; the slot is held until the stream ends and freed on every exit path, client gone included |
| Fallback | connect error, `5xx`, or the backend refusing the gateway's own key (`401`/`403`) before the first byte → next candidate; backend marked unhealthy after N failures and probed back to health; the last failure reason is shown per backend |
| Backend keys | `api_key`, or `api_key_env` to read it from the gateway's environment so it never sits in the YAML; health probes send it too (a wrong key reads as *down*, not as healthy) |
| Maintenance | `mmaas backends drain NAME [--wait S]` stops routing new requests to a backend (requests in flight finish; health is still probed; the unhealthy alert is suppressed), `undrain` puts it back — e.g. while its GPU runs a training job |
| Backend list | `routing.backends_store: db` keeps the list in the gateway DB (seeded once from the YAML): `mmaas backends add NAME --base-url URL [--key-env VAR \| --key-stdin]` checks the live server first — key accepted, models listed, a 1-token generation succeeds — and fills `models` and `max_input_tokens` (85 % of vLLM's `max_model_len`) from it; `backends set` changes fields; `backends remove` refuses when a model name would be left with no backend, else drains, waits for 0 in flight and deletes; every change is in `mmaas audit`; `backends export` prints the list as YAML without keys. With the default `yaml` store the YAML stays the list |
| Admin page | `/admin` (served by the gateway, fonts included, no CDN; strict CSP): overview (servers with state, slots in use / cap, last error; queue by tier; today's requests, errors, tokens), keys (create — plaintext shown once —, tier, allowed backends, every limit, expiry, revoke), servers (add with a check-only button, edit, drain/undrain, remove), usage by key / server / model / day, the latest 200 requests (no prompt text), and the audit log. Only keys created with `mmaas keys create --admin` get in; every change is audited as `admin:<name>` |
| Live config | `mmaas reload` (SIGHUP) re-reads backends, tools and rate limits without a restart; an invalid file is rejected and the running config kept; `mmaas wait-idle` waits for zero requests in flight before a restart |
| Streaming | SSE passthrough with TTFT measured at the gateway; usage captured from the final chunk |
| Logging | meta log (who/what/when/how long, no prompt text) always; body log opt-in and separate |
| Metrics | requests, latency & TTFT histograms, tokens, requests and tokens per API key name (`mmaas_key_requests_total`, `mmaas_key_tokens_total`), estimated-usage rows, fallbacks, rate-limited, auth failures, backend health, in-flight |
| Recent requests | optional (`logging.recent_requests: N`, off by default): `GET /recent` lists the last N finished requests without a key — time, key name, backend, requested model, status, token counts, latency; no client address and no content. For a dashboard next to a model server, which cannot tell who sent a request |
| Tools | `/tools/{name}/…` reverse proxy for non-LLM services (e.g. a search index) under the same keys |
| Cache isolation | for vLLM backends marked `cache_salt: true`, the gateway sets vLLM's `cache_salt` from the caller's key (mixed with the caller's own salt, e.g. per user), so prefix-cache hits — and their timing side channel — never cross keys |

## Run it

```bash
# local: gateway + two llama.cpp CPU backends + Prometheus + Grafana
docker compose up -d                 # host ports on 127.0.0.1; override e.g. GRAFANA_PORT=3001 GATEWAY_PORT=8100
docker compose exec gateway mmaas --config /app/gateway.yaml keys create --name dev --rate 120
curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer mm-…" \
  -d '{"model":"fast","messages":[{"role":"user","content":"hi"}]}' -i | grep -i x-mmaas
# X-MMaaS-Backend: llama-small   X-MMaaS-Model: qwen2.5-0.5b
docker compose exec gateway mmaas --config /app/gateway.yaml usage --since 1h --by backend
```

```bash
# kubernetes (kind): rolling updates with maxUnavailable=0, readiness on /readyz and llama's /health, HPA on the gateway
kind create cluster --name mmaas --config deploy/k8s/kind-config.yaml   # host ports 18000/19090/13000
docker build -t mini-maas/gateway:dev . && kind load docker-image mini-maas/gateway:dev --name mmaas
kubectl create namespace mmaas
# keys are shared by all gateway replicas via a Secret (only SHA-256 hashes are stored)
docker run --rm --entrypoint mmaas mini-maas/gateway:dev keys gen --name dev > /tmp/dev.key   # line 1 = key, line 2 = entry
tail -1 /tmp/dev.key > /tmp/keys.yaml && kubectl -n mmaas create secret generic gateway-keys --from-file=keys.yaml=/tmp/keys.yaml
kubectl apply -k deploy/k8s
kubectl -n mmaas rollout status deploy/llama-medium --timeout=10m   # first start downloads the GGUF
curl -s localhost:18000/v1/chat/completions -H "Authorization: Bearer $(head -1 /tmp/dev.key | cut -d= -f2)"   -d '{"model":"fast","messages":[{"role":"user","content":"hi"}]}'
```

Tests (no models needed — a fake upstream is driven in-process):

```bash
pip install -e .[dev] && pytest -q      # 63 tests: auth, IP, rate limit, admin API (access, keys, backends), backend list (add/set/remove, seed, audit), key limits (concurrency, tokens/min, day/month quota, expiry), routing, fallback, recovery, key pinning, static keys, cache salt, generation probe, backend keys, drain, live reload, queue (caps, overflow, tiers, timeout, slot release), metering, streaming, tools, metrics
```

## Measurements

> Numbers are machine-specific. Rolling-update and fallback rows: kind / docker compose on an Apple Silicon Mac mini (Docker VM with 14 CPUs, 8 GB), CPU llama.cpp backends, one run each, 2026-10-09.

### Rolling update request loss

`bench/rolling_update.sh` drives constant-rate load through the gateway while a deployment rolls, then counts non-200 responses and the longest gap between successes.

| rollout | rps | duration | requests | failed | longest success gap |
|---|---:|---:|---:|---:|---:|
| gateway `rollout restart` (2 replicas) | 5 | 90 s | 450 | 0 | 0.20 s |
| llama-small model file Q4_K_M → Q8_0, backend grace 60 s | 5 | 300 s | 1,500 | 0 | 0.21 s |
| llama-small model file Q4_K_M → Q8_0, backend grace 15 s | 5 | 180 s | 900 | 0 | 0.20 s |

With a 60 s termination grace, 2 of 1,500 requests took ~55 s: they went out on keep-alive connections still pinned to the terminating pod (kube-proxy only re-balances new connections), hung until the pod was killed, and were then retried on a fresh connection by the gateway (`mmaas_connection_retries_total` = 2, no fallback, no failure). With 15 s grace the next rollout had no stalls (max latency 1.05 s). One run each — a stall can still happen, but it is now bounded by ~10 s.

### Fallback switch time

`docker compose stop llama-small`, then one request for the `fast` alias: served by `llama-medium` in 0.17 s end to end (`fallback_from=llama-small` in the ledger). Right after the backend is started again, the probe can still show it healthy for up to one probe interval while the model loads; requests in that window are tried on it, get `503`, and fall back — expected, not an error.

### Inference: quantization, speculative decoding, batching

`bench/run_llama_matrix.sh` serves Qwen2.5-1.5B-Instruct in several configurations and runs `bench/llama_bench.py` against each.

| config | conc | agg tok/s | per-req decode tok/s p50 | TTFT p50 (s) | latency p50 (s) | latency p95 (s) | QA acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| (pending) | | | | | | | |

## CI/CD

```
push / PR ─▶ ci.yml (ubuntu-latest)                     deploy: deploy/vm/deploy.sh, run on the VM by hand
  ruff · pytest · kustomize build                           build image → validate the config with the new image
  docker build → container smoke (/healthz, /v1/models)     → wait until 0 requests in flight (mmaas_inflight_requests)
  main: push ghcr.io/<repo>:<sha>, :latest                    → stop (70 s grace) → start the new container
                                                               → /readyz + /v1/models, else roll back to the old one
```

* `ci.yml` is in this repo. The deploy script and the per-host configs (`deploy/<host>/`) are site-specific (internal addresses) and kept out of the public tree.
* New connections see a gap of a few seconds during the swap; requests already running are not cut (the script waits for them). Config-only changes need no deploy: `mmaas reload`.
* Secrets never enter GitHub: the config, backend keys and the key/usage ledger live only on the VM.
* Correction (2026-12): earlier versions of this section described a blue-green nginx swap run by a self-hosted runner. It was designed but never deployed; the section now describes what runs.

## Design notes

* **Estimate, then meter.** Token counts for *routing* are a cheap estimate (CJK ≈ 1 token/char, else ≈ 4 chars/token) because routing happens before the backend tokenizes. Token counts for the *ledger* come from the backend. The two are never mixed: estimated ledger rows are flagged and alerted on (`UsageEstimatedRatioHigh`).
* **Fallback only before the first byte.** Once a streamed response has started, the client has state; the gateway finishes or fails that stream rather than silently switching models mid-answer.
* **An upstream `401` is the gateway's fault.** The caller's key is checked at the gateway and never forwarded, so a backend that answers `401`/`403` is rejecting the gateway's own key: that backend is broken, the request falls back, and the caller gets `502`/`503` — never a `401` it cannot fix.
* **Queue at the gateway, not in the server.** A server queue is first come first served and cannot see key tiers or the other servers; the gateway can. Caps are per gateway process (one replica).
* **A backend is checked before it is added.** A server that lists models but cannot generate (seen with MLX on 2026-10-18), or rejects the key, is refused at `add` instead of being found by the first user request. Removal never cuts a request: in-flight requests hold their lease and finish even after the backend is gone from the list.
* **Token limits count finished requests.** Admission checks the tokens already used in the window, so one large request can overshoot once and the next one waits; the concurrency limit bounds how many can be in flight meanwhile. Checking an estimate up front would refuse requests the backend could have served.
* **A slot is a lease.** It is released exactly once on every exit path. Starlette never starts a streaming body when sending the headers fails, so cleanup in the body generator alone leaked the slot of a client that left before the first byte — with a cap of 1 that blocks the backend until restart (caught by a test that fails without the lease).
* **Drained is not unhealthy.** Maintenance is a decision, failure is a fact; keeping them apart lets probes stay truthful while alerts stay quiet for planned work.
* **Health is reported from the data path, not just the probe.** A `5xx`/connect failure marks the backend immediately; the probe only restores it. This keeps the fallback window at one request, not one probe interval.
* **Two log tiers.** Prompt bodies are PII-bearing; they go to a separate, opt-in file with its own retention. The always-on log has everything needed for billing and debugging except the text.
* **One replica = one bucket set.** The rate limiter is in-memory; for N replicas it either over-admits N× or moves to Redis. The ledger is SQLite for the same reason. Both are documented limits, not surprises.

## Layout

```
gateway/     app.py (proxy) · auth.py · router.py · health.py · ratelimit.py · storage.py · metrics.py · reqlog.py · cli.py
tests/       in-process fake upstream (virtual hosts, held responses) + 63 tests
deploy/      compose/ · k8s/ (kustomize, kind, grafana dashboard + provisioning) · prometheus-alerts.yml
bench/       loadgen.py · analyze_loadgen.py · rolling_update.sh · llama_bench.py · run_llama_matrix.sh · qa_small.jsonl · report.py
```

MIT.
