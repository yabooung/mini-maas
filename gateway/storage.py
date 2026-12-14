"""SQLite-backed API key registry and usage ledger (stdlib sqlite3, no ORM)."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

KEY_PREFIX = "mm-"

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id          INTEGER PRIMARY KEY,
    key_hash    TEXT UNIQUE NOT NULL,
    prefix      TEXT NOT NULL,
    name        TEXT NOT NULL,
    ip_allow    TEXT,
    rate_per_minute INTEGER,
    created_at  REAL NOT NULL,
    revoked_at  REAL,
    backends    TEXT,
    tier        TEXT,
    max_concurrent INTEGER,
    tokens_per_minute INTEGER,
    daily_tokens INTEGER,
    monthly_tokens INTEGER,
    expires_at  REAL,
    admin       INTEGER
);
CREATE TABLE IF NOT EXISTS usage (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,
    request_id  TEXT NOT NULL,
    key_id      INTEGER NOT NULL,
    path        TEXT NOT NULL,
    model_requested TEXT,
    model_actual    TEXT,
    backend     TEXT,
    status      INTEGER NOT NULL,
    stream      INTEGER NOT NULL DEFAULT 0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    usage_estimated   INTEGER NOT NULL DEFAULT 0,
    latency_ms  REAL NOT NULL,
    ttft_ms     REAL,
    fallback_from TEXT,
    queue_ms    REAL
);
CREATE INDEX IF NOT EXISTS usage_ts ON usage(ts);
CREATE INDEX IF NOT EXISTS usage_key ON usage(key_id, ts);
CREATE TABLE IF NOT EXISTS backends (
    name        TEXT PRIMARY KEY,
    spec        TEXT NOT NULL,   -- BackendCfg fields as JSON, never the key itself
    api_key     TEXT,            -- only for a key given directly (not via api_key_env); never printed
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS audit (
    id      INTEGER PRIMARY KEY,
    ts      REAL NOT NULL,
    actor   TEXT NOT NULL,
    action  TEXT NOT NULL,
    target  TEXT,
    detail  TEXT
);
CREATE TABLE IF NOT EXISTS backend_drain (
    name        TEXT PRIMARY KEY,
    reason      TEXT,
    since       REAL NOT NULL
);
"""


@dataclass(frozen=True)
class KeyRecord:
    id: int
    prefix: str
    name: str
    ip_allow: tuple[str, ...] | None
    rate_per_minute: int | None
    created_at: float
    revoked_at: float | None
    backends: tuple[str, ...] | None = None  # None = any backend; else only these (no fallback outside)
    tier: str = "dev"  # queue priority: service < test < dev (unset rows read as dev)
    max_concurrent: int | None = None     # requests in flight at once (None = no limit)
    tokens_per_minute: int | None = None  # prompt+completion tokens finished in the last 60 s
    daily_tokens: int | None = None       # per local day (gateway's quota time zone)
    monthly_tokens: int | None = None     # per local calendar month
    expires_at: float | None = None       # epoch seconds; after it the key is refused (401 key_expired)
    admin: bool = False                   # may use /admin (keys, limits, backends); create with --admin
    key_hash: str = field(default="", repr=False)  # seeds the per-key prefix-cache salt; never logged

    @property
    def revoked(self) -> bool:
        return self.revoked_at is not None


@dataclass(frozen=True)
class UsageRow:
    request_id: str
    key_id: int
    path: str
    model_requested: str | None
    model_actual: str | None
    backend: str | None
    status: int
    stream: bool
    prompt_tokens: int
    completion_tokens: int
    usage_estimated: bool
    latency_ms: float
    ttft_ms: float | None
    fallback_from: str | None = None
    ts: float | None = None
    queue_ms: float | None = None


TIERS = ("service", "test", "dev")


def _check_tier(tier: str | None) -> str | None:
    if tier is not None and tier not in TIERS:
        raise ValueError(f"tier must be one of {', '.join(TIERS)} (got {tier!r})")
    return tier


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Storage:
    """Thread-safe (single connection + lock); fine for a gateway's write rate."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(api_keys)")}
        if "backends" not in cols:  # migrate ledgers created before per-key backend pinning
            self._conn.execute("ALTER TABLE api_keys ADD COLUMN backends TEXT")
            self._conn.commit()
        if "tier" not in cols:  # 2026-12-10: queue priority per key
            self._conn.execute("ALTER TABLE api_keys ADD COLUMN tier TEXT")
            self._conn.commit()
        for col, typ in (("max_concurrent", "INTEGER"), ("tokens_per_minute", "INTEGER"),
                         ("daily_tokens", "INTEGER"), ("monthly_tokens", "INTEGER"), ("expires_at", "REAL"),
                         ("admin", "INTEGER")):
            if col not in cols:  # 2026-12-10: per-key limits beyond requests/minute
                self._conn.execute(f"ALTER TABLE api_keys ADD COLUMN {col} {typ}")
                self._conn.commit()
        ucols = {r["name"] for r in self._conn.execute("PRAGMA table_info(usage)")}
        if "queue_ms" not in ucols:
            self._conn.execute("ALTER TABLE usage ADD COLUMN queue_ms REAL")
            self._conn.commit()
        self._lock = threading.Lock()

    def close(self) -> None:
        self._conn.close()

    # ---- keys -------------------------------------------------------------

    def create_key(self, name: str, ip_allow: list[str] | None = None,
                   rate_per_minute: int | None = None,
                   backends: list[str] | None = None, tier: str | None = None,
                   admin: bool = False) -> tuple[str, KeyRecord]:
        """Create a key. Returns (plaintext_key, record). Plaintext is never stored."""
        plain = KEY_PREFIX + secrets.token_hex(24)
        prefix = plain[: len(KEY_PREFIX) + 8]
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO api_keys(key_hash,prefix,name,ip_allow,rate_per_minute,created_at,backends,tier,admin)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (_hash(plain), prefix, name,
                 json.dumps(ip_allow) if ip_allow else None, rate_per_minute, time.time(),
                 json.dumps(backends) if backends else None, _check_tier(tier), 1 if admin else None),
            )
            self._conn.commit()
            rec = self.get_key(cur.lastrowid)
        assert rec is not None
        return plain, rec

    def verify_key(self, plain: str) -> KeyRecord | None:
        row = self._conn.execute(
            "SELECT * FROM api_keys WHERE key_hash=?", (_hash(plain),)).fetchone()
        return self._row_to_key(row) if row else None

    def get_key(self, key_id: int) -> KeyRecord | None:
        row = self._conn.execute("SELECT * FROM api_keys WHERE id=?", (key_id,)).fetchone()
        return self._row_to_key(row) if row else None

    def list_keys(self) -> list[KeyRecord]:
        rows = self._conn.execute("SELECT * FROM api_keys ORDER BY id").fetchall()
        return [self._row_to_key(r) for r in rows]

    def ensure_static_key(self, name: str, key_hash: str, rate_per_minute: int | None = None,
                          backends: list[str] | None = None, ip_allow: list[str] | None = None,
                          tier: str | None = None) -> KeyRecord:
        """Insert or update a key known only by its SHA-256 (from a mounted secret). Idempotent."""
        if len(key_hash) != 64 or any(c not in "0123456789abcdef" for c in key_hash):
            raise ValueError(f"static key '{name}': sha256 must be 64 lowercase hex chars")
        bj = json.dumps(backends) if backends else None
        ij = json.dumps(ip_allow) if ip_allow else None
        with self._lock:
            row = self._conn.execute("SELECT id FROM api_keys WHERE key_hash=?", (key_hash,)).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE api_keys SET name=?, rate_per_minute=?, backends=?, ip_allow=?, tier=?, revoked_at=NULL"
                    " WHERE id=?", (name, rate_per_minute, bj, ij, _check_tier(tier), row["id"]))
                key_id = row["id"]
            else:
                key_id = self._conn.execute(
                    "INSERT INTO api_keys(key_hash,prefix,name,ip_allow,rate_per_minute,created_at,backends,tier)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (key_hash, "static", name, ij, rate_per_minute, time.time(), bj, _check_tier(tier))).lastrowid
            self._conn.commit()
        rec = self.get_key(key_id)
        assert rec is not None
        return rec

    LIMIT_FIELDS = ("rate_per_minute", "max_concurrent", "tokens_per_minute", "daily_tokens", "monthly_tokens",
                    "expires_at")

    def set_limits(self, key_id: int, **limits) -> bool:
        """Set some of LIMIT_FIELDS; a value of None (or 0) removes that limit, a field not given is kept."""
        bad = set(limits) - set(self.LIMIT_FIELDS)
        if bad:
            raise ValueError(f"unknown limit(s): {', '.join(sorted(bad))}")
        for k, v in limits.items():
            if v is not None and v < 0:
                raise ValueError(f"{k} must be >= 0")
        if not limits:
            return self.get_key(key_id) is not None
        cols = ", ".join(f"{k}=?" for k in limits)
        vals = [v or None for v in limits.values()]
        with self._lock:
            cur = self._conn.execute(f"UPDATE api_keys SET {cols} WHERE id=?", (*vals, key_id))
            self._conn.commit()
        return cur.rowcount == 1

    def tokens_since(self, key_id: int, since_ts: float) -> int:
        """Prompt + completion tokens a key used since `since_ts` (indexed on key_id, ts)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) FROM usage WHERE key_id=? AND ts>=?",
                (key_id, since_ts)).fetchone()
        return int(row[0])

    # ---- backends kept in the DB (routing.backends_store: db) ----------------------------

    def backends_seeded(self) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM meta WHERE k='backends_seeded'").fetchone() is not None

    def seed_backends(self, specs: list[tuple[dict, str | None]], actor: str) -> None:
        """First start with backends_store=db: copy the YAML backends in once. Later YAML edits are ignored."""
        now = time.time()
        with self._lock:
            for spec, key in specs:
                self._conn.execute("INSERT OR IGNORE INTO backends(name,spec,api_key,created_at,updated_at)"
                                   " VALUES (?,?,?,?,?)", (spec["name"], json.dumps(spec), key, now, now))
            self._conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES ('backends_seeded', ?)", (str(now),))
            self._audit(actor, "backends.seed", None, {"from": "yaml", "names": [s["name"] for s, _ in specs]})
            self._conn.commit()

    def backend_specs(self) -> list[tuple[dict, str | None]]:
        with self._lock:
            rows = self._conn.execute("SELECT spec, api_key FROM backends ORDER BY name").fetchall()
        return [(json.loads(r["spec"]), r["api_key"]) for r in rows]

    def put_backend(self, spec: dict, api_key: str | None, actor: str, action: str,
                    keep_key: bool = False) -> None:
        """Insert or replace one backend. keep_key=True keeps a key stored earlier (edits that don't touch it)."""
        now = time.time()
        with self._lock:
            old = self._conn.execute("SELECT api_key, created_at FROM backends WHERE name=?",
                                     (spec["name"],)).fetchone()
            if keep_key and old is not None and api_key is None:
                api_key = old["api_key"]
            self._conn.execute("INSERT OR REPLACE INTO backends(name,spec,api_key,created_at,updated_at)"
                               " VALUES (?,?,?,?,?)", (spec["name"], json.dumps(spec), api_key,
                                                       old["created_at"] if old else now, now))
            self._audit(actor, action, spec["name"], {k: v for k, v in spec.items() if k != "name"})
            self._conn.commit()

    def delete_backend(self, name: str, actor: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM backends WHERE name=?", (name,))
            self._conn.execute("DELETE FROM backend_drain WHERE name=?", (name,))
            if cur.rowcount:
                self._audit(actor, "backends.remove", name, None)
            self._conn.commit()
        return cur.rowcount == 1

    def audit(self, actor: str, action: str, target: str | None, detail: dict | None) -> None:
        with self._lock:
            self._audit(actor, action, target, detail)
            self._conn.commit()

    def _audit(self, actor: str, action: str, target: str | None, detail: dict | None) -> None:
        self._conn.execute("INSERT INTO audit(ts,actor,action,target,detail) VALUES (?,?,?,?,?)",
                           (time.time(), actor, action, target,
                            json.dumps(detail, ensure_ascii=False) if detail is not None else None))

    def audit_rows(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT ts, actor, action, target, detail FROM audit ORDER BY id DESC LIMIT ?",
                                      (limit,)).fetchall()
        return [dict(r) for r in rows]

    def set_tier(self, key_id: int, tier: str) -> bool:
        """Queue priority of a key: service (first) < test < dev (last)."""
        with self._lock:
            cur = self._conn.execute("UPDATE api_keys SET tier=? WHERE id=?", (_check_tier(tier), key_id))
            self._conn.commit()
        return cur.rowcount == 1

    def set_backends(self, key_id: int, backends: list[str] | None) -> bool:
        """Pin a key to these backends (None/empty = unrestricted)."""
        with self._lock:
            cur = self._conn.execute("UPDATE api_keys SET backends=? WHERE id=?",
                                     (json.dumps(backends) if backends else None, key_id))
            self._conn.commit()
        return cur.rowcount == 1

    def revoke_key(self, key_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE api_keys SET revoked_at=? WHERE id=? AND revoked_at IS NULL",
                (time.time(), key_id))
            self._conn.commit()
        return cur.rowcount == 1

    # ---- backend maintenance (drain) ----------------------------------------

    def drain_backend(self, name: str, reason: str | None = None) -> None:
        """Take a backend out of routing (maintenance, a training run on its GPU). Kept in the ledger, so
        `mmaas backends drain` run in another process reaches the running gateway and survives restarts."""
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO backend_drain(name, reason, since) VALUES (?,?,?)",
                               (name, reason, time.time()))
            self._conn.commit()

    def undrain_backend(self, name: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM backend_drain WHERE name=?", (name,))
            self._conn.commit()
        return cur.rowcount == 1

    def drained_backends(self) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute("SELECT name, reason, since FROM backend_drain").fetchall()
        return {r["name"]: {"reason": r["reason"], "since": r["since"]} for r in rows}

    @staticmethod
    def _row_to_key(row: sqlite3.Row) -> KeyRecord:
        ip = json.loads(row["ip_allow"]) if row["ip_allow"] else None
        be = json.loads(row["backends"]) if row["backends"] else None
        return KeyRecord(
            id=row["id"], prefix=row["prefix"], name=row["name"],
            ip_allow=tuple(ip) if ip else None,
            rate_per_minute=row["rate_per_minute"],
            created_at=row["created_at"], revoked_at=row["revoked_at"],
            backends=tuple(be) if be else None,
            tier=row["tier"] or "dev",
            max_concurrent=row["max_concurrent"], tokens_per_minute=row["tokens_per_minute"],
            daily_tokens=row["daily_tokens"], monthly_tokens=row["monthly_tokens"],
            expires_at=row["expires_at"], admin=bool(row["admin"]),
            key_hash=row["key_hash"],
        )

    # ---- usage ------------------------------------------------------------

    def record_usage(self, u: UsageRow) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO usage(ts,request_id,key_id,path,model_requested,model_actual,backend,"
                "status,stream,prompt_tokens,completion_tokens,usage_estimated,latency_ms,ttft_ms,fallback_from,"
                "queue_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (u.ts or time.time(), u.request_id, u.key_id, u.path, u.model_requested,
                 u.model_actual, u.backend, u.status, int(u.stream), u.prompt_tokens,
                 u.completion_tokens, int(u.usage_estimated), u.latency_ms, u.ttft_ms,
                 u.fallback_from, u.queue_ms),
            )
            self._conn.commit()

    def usage_report(self, since_ts: float, by: str = "key", utc_offset_hours: float = 0.0) -> list[dict]:
        group = {
            "key": "k.name",
            "model": "u.model_actual",
            "backend": "u.backend",
            "day": f"date(u.ts + {int(utc_offset_hours * 3600)},'unixepoch')",  # local day
        }[by]
        rows = self._conn.execute(
            f"SELECT {group} AS grp, COUNT(*) AS requests,"
            " SUM(u.prompt_tokens) AS prompt_tokens, SUM(u.completion_tokens) AS completion_tokens,"
            " SUM(u.usage_estimated) AS estimated_rows,"
            " SUM(CASE WHEN u.status>=400 THEN 1 ELSE 0 END) AS errors,"
            " AVG(u.latency_ms) AS avg_latency_ms"
            " FROM usage u LEFT JOIN api_keys k ON k.id=u.key_id"
            " WHERE u.ts>=? GROUP BY grp ORDER BY requests DESC",
            (since_ts,),
        ).fetchall()
        return [dict(r) for r in rows]

    def recent_requests(self, limit: int = 200, key_id: int | None = None, errors_only: bool = False,
                        before_id: int | None = None, since_ts: float | None = None,
                        until_ts: float | None = None) -> list[dict]:
        """Ledger rows, newest first, with the key name (no prompt text — the ledger has none).

        Paged by row id: pass the smallest `id` of the last page as `before_id` to get the rows before it. Ids only
        grow, so a page never repeats or skips a row while new requests keep arriving. `since_ts` is inclusive,
        `until_ts` exclusive."""
        where, args = [], []
        if key_id is not None:
            where.append("u.key_id=?")
            args.append(key_id)
        if errors_only:
            where.append("u.status>=400")
        if before_id is not None:
            where.append("u.id<?")
            args.append(before_id)
        if since_ts is not None:
            where.append("u.ts>=?")
            args.append(since_ts)
        if until_ts is not None:
            where.append("u.ts<?")
            args.append(until_ts)
        sql = ("SELECT u.id, u.ts, u.request_id, k.name AS key, u.path, u.model_requested, u.model_actual, u.backend,"
               " u.status, u.stream, u.prompt_tokens, u.completion_tokens, u.usage_estimated, u.latency_ms,"
               " u.ttft_ms, u.queue_ms, u.fallback_from FROM usage u LEFT JOIN api_keys k ON k.id=u.key_id"
               + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY u.id DESC LIMIT ?")
        with self._lock:
            rows = self._conn.execute(sql, (*args, limit)).fetchall()
        return [dict(r) for r in rows]

    def usage_rows(self, since_ts: float, key_id: int | None = None) -> list[dict]:
        q = "SELECT * FROM usage WHERE ts>=?"
        args: list = [since_ts]
        if key_id is not None:
            q += " AND key_id=?"
            args.append(key_id)
        return [dict(r) for r in self._conn.execute(q + " ORDER BY ts", args).fetchall()]
