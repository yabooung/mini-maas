"""Prometheus metrics (process-level registry)."""

from prometheus_client import Counter, Gauge, Histogram

_LAT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)

REQUESTS = Counter("mmaas_requests_total", "Proxied requests",
                   ["path", "backend", "model", "status"])
LATENCY = Histogram("mmaas_request_latency_seconds", "End-to-end request latency",
                    ["backend", "model"], buckets=_LAT_BUCKETS)
TTFT = Histogram("mmaas_ttft_seconds", "Time to first streamed byte",
                 ["backend", "model"], buckets=_LAT_BUCKETS)
TOKENS = Counter("mmaas_tokens_total", "Tokens metered", ["backend", "model", "kind"])
TOKENS_ESTIMATED = Counter("mmaas_tokens_estimated_rows_total",
                           "Requests whose token counts were estimated (backend sent no usage)",
                           ["backend"])
KEY_REQUESTS = Counter("mmaas_key_requests_total", "Proxied requests per API key name (result: ok | error)",
                       ["key", "backend", "result"])
KEY_TOKENS = Counter("mmaas_key_tokens_total", "Tokens metered per API key name", ["key", "backend", "kind"])
KEY_LIMITED = Counter("mmaas_key_limited_total", "Requests refused by a per-key limit", ["key", "reason"])
RATELIMITED = Counter("mmaas_ratelimited_total", "Requests rejected by rate limit", ["key"])
AUTH_FAILED = Counter("mmaas_auth_failed_total", "Requests rejected by auth", ["reason"])
FALLBACKS = Counter("mmaas_fallbacks_total", "Requests re-routed after a backend failure",
                    ["from_backend", "to_backend"])
CONN_RETRIES = Counter("mmaas_connection_retries_total",
                       "Same-backend retries after a connection died before any response", ["backend"])
UPSTREAM_AUTH_FAILED = Counter("mmaas_upstream_auth_failed_total",
                               "Backend rejected the gateway's credentials (401/403): fix its api_key",
                               ["backend"])
EXACT_FIT = Counter("mmaas_exact_fit_total",
                    "Prompts counted by a backend's tokenizer because the estimate said they do not fit "
                    "(result: fits | too_long | error)", ["backend", "result"])
OUTPUT_LIMIT_RAISED = Counter("mmaas_output_limit_raised_total",
                              "Requests whose output limit was raised to the backend's min_output_tokens",
                              ["backend"])
BACKEND_HEALTHY = Gauge("mmaas_backend_healthy", "1 if backend passes health checks", ["backend"])
BACKEND_DRAINED = Gauge("mmaas_backend_drained",
                        "1 while a backend is drained for maintenance (no new requests routed to it)",
                        ["backend"])
BACKEND_CAPACITY = Gauge("mmaas_backend_max_concurrency", "Gateway-side concurrency cap (0 = no cap)", ["backend"])
BACKEND_IN_USE = Gauge("mmaas_backend_slots_in_use", "Slots taken on a backend by the gateway queue", ["backend"])
QUEUE_WAITING = Gauge("mmaas_queue_waiting", "Requests waiting in the gateway queue", ["tier"])
QUEUE_WAIT = Histogram("mmaas_queue_wait_seconds", "Time spent waiting for a free backend", ["tier"],
                       buckets=(0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600))
QUEUE_TIMEOUTS = Counter("mmaas_queue_timeouts_total", "Requests rejected after waiting too long", ["tier"])
INFLIGHT = Gauge("mmaas_inflight_requests", "Requests currently being proxied", ["backend"])
