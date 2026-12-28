"""`mmaas` command line: key management, usage reports, backend drain, serve."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from .config import load_config
from .storage import Storage


def _since(spec: str) -> float:
    m = re.fullmatch(r"(\d+)([smhd])", spec)
    if not m:
        raise SystemExit(f"bad --since '{spec}' (use e.g. 30m, 24h, 7d)")
    n, unit = int(m.group(1)), m.group(2)
    return time.time() - n * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]


def _fmt_ts(ts: float, cfg) -> str:
    """Times in the gateway's quota time zone (KST by default), not the container's (UTC)."""
    from datetime import datetime, timedelta, timezone
    return datetime.fromtimestamp(ts, timezone(timedelta(hours=cfg.ratelimit.quota_utc_offset_hours))).strftime(
        "%Y-%m-%d %H:%M:%S")


def _client_factory():
    import httpx
    return httpx.AsyncClient()  # tests replace this with an in-process transport


def _actor() -> str:
    import getpass
    import os
    return "cli:" + (os.environ.get("SUDO_USER") or getpass.getuser())


def _signal_reload(pid: int) -> str:
    import os
    import signal
    try:
        os.kill(pid, signal.SIGHUP)
        return f"asked pid {pid} to reload"
    except (OSError, AttributeError) as e:
        return f"could not signal pid {pid} ({e}); run `mmaas reload` or restart the gateway"


def _aliases(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--alias needs NAME=MODEL (got {it!r})")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _name_priorities(items: list[str]) -> dict[str, int]:
    """NAME=N pairs; a bare 'NAME=' (or '=') clears the map."""
    out: dict[str, int] = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--name-priority needs NAME=N (got {it!r})")
        k, v = (s.strip() for s in it.split("=", 1))
        if not v:
            return {}
        try:
            out[k] = int(v)
        except ValueError:
            raise SystemExit(f"--name-priority: N must be an integer (got {it!r})") from None
    return out


def _parse_expiry(spec: str, utc_offset_hours: float) -> float | None:
    """'never' -> None (no expiry); 'YYYY-MM-DD' -> the end of that day in the quota time zone."""
    from datetime import datetime, timedelta, timezone
    if spec.strip().lower() in ("never", "none", "0"):
        return None
    day = datetime.strptime(spec.strip(), "%Y-%m-%d").replace(tzinfo=timezone(timedelta(hours=utc_offset_hours)))
    return (day + timedelta(days=1)).timestamp()


def _limits_line(r, default_rpm: int, utc_offset_hours: float) -> str:
    from datetime import datetime, timedelta, timezone
    exp = "never"
    if r.expires_at is not None:
        tz = timezone(timedelta(hours=utc_offset_hours))
        exp = datetime.fromtimestamp(r.expires_at, tz).strftime("%Y-%m-%d %H:%M")
    return (f"key {r.id} {r.name}: tier={r.tier} rpm={r.rate_per_minute or f'default({default_rpm})'} "
            f"concurrent={r.max_concurrent or '-'} tpm={r.tokens_per_minute or '-'} "
            f"daily_tokens={r.daily_tokens or '-'} monthly_tokens={r.monthly_tokens or '-'} expires={exp}")


def _gateway_state(url: str) -> dict | None:
    """The running gateway's /readyz snapshot (health, drain, requests in flight), or None if unreachable."""
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/readyz", timeout=5) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # 503 = nothing ready; the body still carries the snapshot
        try:
            return json.load(e)
        except ValueError:
            return None
    except (OSError, ValueError):
        return None


def _backend_change(a, cfg, st, current) -> int:
    """backends add / set / remove against the DB, then signal the running gateway."""
    import asyncio

    from .backend_admin import AdminError, orphaned_names, prepare, spec_of
    by_name = {b.name: b for b in current}
    actor = _actor()
    url = getattr(a, "url", None) or f"http://127.0.0.1:{cfg.listen.port}"

    if a.bcmd == "remove":
        if a.name not in by_name:
            raise SystemExit(f"unknown backend '{a.name}' (have: {', '.join(by_name) or 'none'})")
        orphans = orphaned_names(current, a.name)
        if orphans and not a.force:
            print(f"refused: only {a.name} serves {', '.join(orphans)} — those requests would fail. "
                  "Add another backend for them first, or use --force.", file=sys.stderr)
            return 1
        st.drain_backend(a.name, "being removed")
        print(f"{a.name}: drained; waiting for 0 requests in flight (up to {a.wait:g} s)")
        deadline = time.time() + a.wait
        while True:
            snap = _gateway_state(url)
            s = ((snap or {}).get("backends") or {}).get(a.name)
            if snap is None or s is None or (s.get("drained") and s.get("inflight", 0) == 0):
                break  # gateway not running (nothing in flight) or idle
            if time.time() > deadline:
                print(f"{a.name}: still {s.get('inflight')} in flight after {a.wait:g} s; left drained, not removed",
                      file=sys.stderr)
                return 1
            time.sleep(1)
        st.delete_backend(a.name, actor)
        print(f"{a.name}: removed" + ("" if a.no_reload else f"; {_signal_reload(1)}"))
        left = sorted(by_name)
        left.remove(a.name)
        stranded = [k for k in st.list_keys() if not k.revoked and k.backends
                    and not any(n in left for n in k.backends)]
        for k in stranded:
            print(f"warning: key {k.id} ({k.name}) may only use {', '.join(k.backends)} — it now has no backend; "
                  f"`mmaas keys set-backends --id {k.id} --backends ...`", file=sys.stderr)
        return 0

    if a.bcmd == "add" and a.name in by_name:
        raise SystemExit(f"backend '{a.name}' exists; use `mmaas backends set {a.name} ...`")
    if a.bcmd == "set" and a.name not in by_name:
        raise SystemExit(f"unknown backend '{a.name}' (have: {', '.join(by_name) or 'none'})")
    old = by_name.get(a.name)
    fields = spec_of(old)[0] if old else {"name": a.name}
    key = None
    if a.key_stdin:
        key = sys.stdin.readline().strip()
        if not key:
            raise SystemExit("--key-stdin: no key on stdin")
        fields["api_key_env"] = None
    elif a.key_env:
        fields["api_key_env"] = a.key_env
    elif old is not None and not old.api_key_env:
        key = old.api_key  # unchanged stored key
    for opt, field in (("base_url", "base_url"), ("priority", "priority"), ("max_input_tokens", "max_input_tokens"),
                       ("timeout", "timeout_seconds"), ("overflow", "accept_overflow"), ("cache_salt", "cache_salt"),
                       ("probe_generate", "probe_generate"), ("exact_fit", "exact_fit")):
        v = getattr(a, opt)
        if v is not None:
            fields[field] = v
    if a.max_concurrency is not None:
        fields["max_concurrency"] = a.max_concurrency or None
    if a.min_output_tokens is not None:
        if a.min_output_tokens < 0:
            raise SystemExit("--min-output-tokens: 0 (off) or a positive number")
        fields["min_output_tokens"] = a.min_output_tokens or None
    if a.models is not None:
        fields["models"] = [m.strip() for m in a.models.split(",") if m.strip()]
    if a.alias is not None:
        fields["aliases"] = _aliases(a.alias)
    if a.name_priority is not None:
        fields["name_priority"] = _name_priorities(a.name_priority)
    if a.bcmd == "add":
        fields.setdefault("models", [])

    async def check():
        async with _client_factory() as client:
            return await prepare(client, fields, key)
    try:
        b, report = asyncio.run(check())
    except (AdminError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    spec, stored_key = spec_of(b)
    print(f"{b.name}: server OK — lists {', '.join(report['models_listed'])}; 1-token test "
          f"{report['test_generation_ms']} ms")
    if b.name_priority:
        print("  priority by name: " + ", ".join(f"{n}={v}" for n, v in sorted(b.name_priority.items())))
    if b.exact_fit:
        print("  exact fit: asks the server's /tokenize when the estimate says a request is too long")
    if b.min_output_tokens:
        print(f"  min output tokens: a smaller max_tokens is raised to {b.min_output_tokens} for this server")
    print(f"  routes {', '.join(b.served_names)} at priority {b.priority}, max_input_tokens {b.max_input_tokens}, "
          f"max_concurrency {b.max_concurrency or 'none'}, overflow {'yes' if b.accept_overflow else 'no'}, "
          f"key {'env ' + b.api_key_env if b.api_key_env else ('stored' if stored_key else 'none')}")
    if a.dry_run:
        print("dry run: nothing changed")
        return 0
    if a.bcmd == "add" and a.drained:
        st.drain_backend(b.name, "added drained")
    st.put_backend(spec, stored_key, actor, f"backends.{a.bcmd}")
    print(f"{b.name}: {'added' if a.bcmd == 'add' else 'updated'}"
          + (" (drained — `mmaas backends undrain` to start)" if a.bcmd == "add" and a.drained else "")
          + ("" if a.no_reload else f"; {_signal_reload(1)}"))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mmaas")
    p.add_argument("--config", default="gateway.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    keys = sub.add_parser("keys").add_subparsers(dest="kcmd", required=True)
    kc = keys.add_parser("create")
    kc.add_argument("--name", required=True)
    kc.add_argument("--ip", help="comma-separated IPs/CIDRs allowed to use this key")
    kc.add_argument("--rate", type=int, help="requests per minute (default from config)")
    kc.add_argument("--backends", help="comma-separated backend names this key may use (default: any)")
    kc.add_argument("--admin", action="store_true", help="may open the admin page /admin (keys, limits, backends)")
    kc.add_argument("--tier", choices=["service", "test", "dev"], default="dev",
                    help="queue priority when backends are busy: service first, dev last (default dev)")
    keys.add_parser("list")
    kr = keys.add_parser("revoke")
    kr.add_argument("--id", type=int, required=True)
    kg = keys.add_parser("gen", help="print a new key + a static_keys_file entry (nothing is stored)")
    kg.add_argument("--name", required=True)
    kg.add_argument("--rate", type=int)
    kg.add_argument("--backends", help="comma-separated backend names")
    kl = keys.add_parser("set-limits", help="per-key limits; 0 removes a limit, an option not given is kept")
    kl.add_argument("--id", type=int, required=True)
    kl.add_argument("--rpm", type=int, help="requests per minute (0 = gateway default)")
    kl.add_argument("--concurrent", type=int, help="requests in flight at once")
    kl.add_argument("--tpm", type=int, help="prompt+completion tokens per minute")
    kl.add_argument("--daily-tokens", type=int)
    kl.add_argument("--monthly-tokens", type=int)
    kl.add_argument("--expires", help="YYYY-MM-DD (end of that day, quota time zone) or 'never'")
    ks = keys.add_parser("show", help="one key's limits and its token use this minute/day/month")
    ks.add_argument("--id", type=int, required=True)
    kt = keys.add_parser("set-tier")
    kt.add_argument("--id", type=int, required=True)
    kt.add_argument("--tier", choices=["service", "test", "dev"], required=True)
    kb = keys.add_parser("set-backends")
    kb.add_argument("--id", type=int, required=True)
    kb.add_argument("--backends", default="", help="comma-separated; empty = unrestricted")

    bk = sub.add_parser("backends", help="show backends; drain one for maintenance").add_subparsers(
        dest="bcmd", required=True)
    bl = bk.add_parser("list")
    bd = bk.add_parser("drain", help="route no new requests to a backend (requests in flight finish)")
    bd.add_argument("name")
    bd.add_argument("--reason", help="shown in `backends list` and /readyz, e.g. 'training until 18:00'")
    bd.add_argument("--wait", type=float, default=0, metavar="SECONDS",
                    help="then wait until the running gateway reports it drained with 0 requests in flight")
    bu = bk.add_parser("undrain", help="put a drained backend back into routing")
    bu.add_argument("name")
    ba = bk.add_parser("add", help="add a backend after checking it against the live server (backends_store: db)")
    bs = bk.add_parser("set", help="change a backend's fields (backends_store: db); re-checked against the server")
    for x in (ba, bs):
        x.add_argument("name")
        x.add_argument("--base-url", required=(x is ba), help="OpenAI-style base URL, e.g. http://host:8000/v1")
        x.add_argument("--models", help="comma-separated (default on add: every model the server lists)")
        x.add_argument("--alias", action="append", default=None, metavar="NAME=MODEL",
                       help="repeatable; on set, replaces all aliases")
        kx = x.add_mutually_exclusive_group()
        kx.add_argument("--key-env", help="environment variable with the server's key (gateway env file)")
        kx.add_argument("--key-stdin", action="store_true",
                        help="read the server's key from stdin; stored in the gateway DB, never printed")
        x.add_argument("--priority", type=int, default=(100 if x is ba else None), help="lower number = preferred")
        x.add_argument("--name-priority", action="append", default=None, metavar="NAME=N",
                       help="priority for one requested name, overriding --priority for it (repeatable; on set, "
                            "replaces all; NAME= alone clears all)")
        x.add_argument("--max-input-tokens", type=int, help="default on add: 85%% of the server's max_model_len")
        x.add_argument("--max-concurrency", type=int, help="gateway-side cap (0 = no cap)")
        x.add_argument("--overflow", action=argparse.BooleanOptionalAction, default=None,
                       help="take overflow from better backends (default yes); --no-overflow = last resort only")
        x.add_argument("--timeout", type=float, help="seconds per upstream call (default 120)")
        x.add_argument("--cache-salt", action=argparse.BooleanOptionalAction, default=None,
                       help="vLLM prefix-cache isolation per key")
        x.add_argument("--probe-generate", action=argparse.BooleanOptionalAction, default=None,
                       help="health probe also generates 1 token")
        x.add_argument("--exact-fit", action=argparse.BooleanOptionalAction, default=None,
                       help="when the estimate says a request is too long, ask the server's tokenizer "
                            "(vLLM /tokenize) for the exact size first (default no)")
        x.add_argument("--min-output-tokens", type=int, metavar="N",
                       help="raise a caller's smaller max_tokens to N for this server (0 = off): for a model "
                            "that always reasons before answering, so short calls do not come back empty")
        x.add_argument("--dry-run", action="store_true", help="check and show, change nothing")
        x.add_argument("--no-reload", action="store_true", help="do not signal the running gateway")
    ba.add_argument("--drained", action="store_true", help="add it drained: no traffic until `undrain`")
    br = bk.add_parser("remove", help="drain, wait for 0 requests in flight, then delete (backends_store: db)")
    br.add_argument("name")
    br.add_argument("--wait", type=float, default=1800, metavar="SECONDS")
    br.add_argument("--force", action="store_true", help="remove even if some model name is left with no backend")
    br.add_argument("--no-reload", action="store_true")
    bk.add_parser("export", help="print the current backend list as YAML (keys left out)")
    for x in (bl, bd, br):
        x.add_argument("--url", help="running gateway (default http://127.0.0.1:<listen.port>)")
    au = sub.add_parser("audit", help="recent admin changes (backends, keys) with who made them")
    au.add_argument("--limit", type=int, default=30)

    us = sub.add_parser("usage")
    us.add_argument("--since", default="24h")
    us.add_argument("--by", choices=["key", "model", "backend", "day"], default="key")
    us.add_argument("--json", action="store_true")

    rl = sub.add_parser("reload", help="check the config file, then make the running gateway re-read it")
    rl.add_argument("--pid", type=int, default=1, help="gateway process (default 1 = the container's main process)")
    wi = sub.add_parser("wait-idle", help="wait until no request is in flight on any backend (run before a restart)")
    wi.add_argument("--timeout", type=float, default=1800, metavar="SECONDS")
    wi.add_argument("--url", help="running gateway (default http://127.0.0.1:<listen.port>)")

    sv = sub.add_parser("serve")
    sv.add_argument("--host")
    sv.add_argument("--port", type=int)

    a = p.parse_args(argv)
    if a.cmd == "keys" and a.kcmd == "gen":  # needs no config or ledger
        import hashlib
        import secrets
        plain = "mm-" + secrets.token_hex(24)
        entry = {"name": a.name, "sha256": hashlib.sha256(plain.encode()).hexdigest()}
        if a.rate:
            entry["rate_per_minute"] = a.rate
        if a.backends:
            entry["backends"] = [s.strip() for s in a.backends.split(",") if s.strip()]
        print(f"key={plain}")
        print("# add to the static_keys_file (e.g. a Kubernetes Secret):", file=sys.stderr)
        line = "- {" + ", ".join(f"{k}: {json.dumps(v)}" for k, v in entry.items()) + "}"  # YAML flow map
        print(line)
        return 0
    cfg = load_config(a.config)

    if a.cmd == "serve":
        import uvicorn
        from .app import create_app
        uvicorn.run(create_app(cfg, config_path=a.config), host=a.host or cfg.listen.host,
                    port=a.port or cfg.listen.port, timeout_graceful_shutdown=cfg.listen.shutdown_grace_seconds)
        return 0

    if a.cmd == "reload":  # load_config above already rejected an invalid file
        import os
        import signal
        os.kill(a.pid, signal.SIGHUP)
        print(f"config OK ({', '.join(b.name for b in cfg.routing.backends)}); asked pid {a.pid} to reload — "
              "the gateway log shows the result, `mmaas backends list` the new state")
        return 0

    if a.cmd == "wait-idle":
        url = a.url or f"http://127.0.0.1:{cfg.listen.port}"
        deadline = time.time() + a.timeout
        while True:
            snap = _gateway_state(url)
            if snap is None:
                print(f"gateway at {url} unreachable", file=sys.stderr)
                return 2
            busy = {n: s["inflight"] for n, s in (snap.get("backends") or {}).items() if s.get("inflight")}
            if not busy:
                print("idle: 0 requests in flight")
                return 0
            if time.time() > deadline:
                print(f"still busy after {a.timeout:g} s: {busy}", file=sys.stderr)
                return 1
            time.sleep(2)

    st = Storage(cfg.storage.sqlite_path)
    try:
        if a.cmd == "keys":
            if a.kcmd == "create":
                ips = [s.strip() for s in a.ip.split(",")] if a.ip else None
                bes = [s.strip() for s in a.backends.split(",") if s.strip()] if a.backends else None
                plain, rec = st.create_key(a.name, ips, a.rate, bes, a.tier, admin=a.admin)
                print(f"id={rec.id} name={rec.name} key={plain}")
                print("store this key now; it is not recoverable later", file=sys.stderr)
                st.audit(_actor(), "keys.create", rec.name, {"tier": a.tier, "backends": bes, "rate_per_minute": a.rate,
                                                             "ip_allow": ips, "admin": a.admin})
            elif a.kcmd == "list":
                for r in st.list_keys():
                    flag = "REVOKED" if r.revoked else "active"
                    if r.expires_at is not None and not r.revoked and time.time() >= r.expires_at:
                        flag = "EXPIRED"
                    flag += "+admin" if r.admin else ""
                    print(f"{r.id}\t{r.prefix}…\t{r.name}\t{flag}\ttier={r.tier}\trate={r.rate_per_minute or 'default'}"
                          f"\tip={','.join(r.ip_allow) if r.ip_allow else 'any'}"
                          f"\tbackends={','.join(r.backends) if r.backends else 'any'}")
            elif a.kcmd == "set-limits":
                lim = {f: v for f, v in (("rate_per_minute", a.rpm), ("max_concurrent", a.concurrent),
                                         ("tokens_per_minute", a.tpm), ("daily_tokens", a.daily_tokens),
                                         ("monthly_tokens", a.monthly_tokens)) if v is not None}
                if a.expires is not None:
                    lim["expires_at"] = _parse_expiry(a.expires, cfg.ratelimit.quota_utc_offset_hours)
                if not st.set_limits(a.id, **lim):
                    print("no key with that id", file=sys.stderr)
                    return 1
                st.audit(_actor(), "keys.update", st.get_key(a.id).name, lim)
                print(_limits_line(st.get_key(a.id), cfg.ratelimit.default_per_minute,
                                   cfg.ratelimit.quota_utc_offset_hours))
            elif a.kcmd == "show":
                from .limits import KeyLimits
                r = st.get_key(a.id)
                if r is None:
                    print("no key with that id", file=sys.stderr)
                    return 1
                u = KeyLimits(st, cfg.ratelimit.quota_utc_offset_hours).usage(r.id)
                print(_limits_line(r, cfg.ratelimit.default_per_minute, cfg.ratelimit.quota_utc_offset_hours))
                print(f"used: day={u['day']} month={u['month']} tokens (ledger; per-minute and in-flight counts live"
                      " only in the gateway process)")
            elif a.kcmd == "set-tier":
                ok = st.set_tier(a.id, a.tier)
                if ok:
                    st.audit(_actor(), "keys.update", st.get_key(a.id).name, {"tier": a.tier})
                print(f"key {a.id}: tier={a.tier}" if ok else "no key with that id")
            elif a.kcmd == "set-backends":
                bes = [s.strip() for s in a.backends.split(",") if s.strip()] or None
                ok = st.set_backends(a.id, bes)
                if ok:
                    st.audit(_actor(), "keys.update", st.get_key(a.id).name, {"backends": bes})
                print(f"key {a.id}: backends={','.join(bes) if bes else 'any'}" if ok else "no key with that id")
            elif a.kcmd == "revoke":
                ok = st.revoke_key(a.id)
                if ok:
                    st.audit(_actor(), "keys.revoke", st.get_key(a.id).name, None)
                print("revoked" if ok else "no active key with that id")
        elif a.cmd == "backends":
            from .backend_admin import effective_backends
            current = effective_backends(cfg.routing, st)
            names = [b.name for b in current]
            if a.bcmd in ("add", "set", "remove"):
                if cfg.routing.backends_store != "db":
                    raise SystemExit("backends are listed in the YAML (routing.backends_store: yaml): edit it and "
                                     "run `mmaas reload`, or set backends_store: db to manage them here")
                return _backend_change(a, cfg, st, current)
            if a.bcmd == "export":
                from .backend_admin import export_yaml
                print(export_yaml(current), end="")
                return 0
            url = getattr(a, "url", None) or f"http://127.0.0.1:{cfg.listen.port}"
            if a.bcmd in ("drain", "undrain") and a.name not in names:
                raise SystemExit(f"unknown backend '{a.name}' (config has: {', '.join(names)})")
            if a.bcmd == "list":
                live = (_gateway_state(url) or {}).get("backends", {})
                drained = st.drained_backends()
                for b in sorted(current, key=lambda b: b.priority):
                    s = live.get(b.name)
                    health = ("up" if s["healthy"] else "down") if s else "?"
                    d = drained.get(b.name)
                    since = _fmt_ts(d["since"], cfg)[:16] if d else ""
                    state = f"DRAINED since {since} ({d['reason'] or '-'})" if d else "in service"
                    print(f"{b.name:<16}priority={b.priority:<5}{health:<6}"
                          f"inflight={s.get('inflight', '?') if s else '?':<5}{state}")
                    if b.name_priority:
                        print(f"{'':<16}by name: " + ", ".join(f"{n}={v}" for n, v in sorted(b.name_priority.items())))
                    if b.exact_fit:
                        print(f"{'':<16}exact fit (tokenizer) on")
                    if b.min_output_tokens:
                        print(f"{'':<16}min output tokens {b.min_output_tokens}")
                    if s and not s["healthy"] and s.get("last_error"):
                        print(f"{'':<16}last error: {s['last_error']}")
            elif a.bcmd == "drain":
                st.drain_backend(a.name, a.reason)
                print(f"{a.name}: drained — no new requests from the next health tick "
                      f"(within {cfg.health.interval_seconds:g} s); requests in flight finish")
                if a.wait:
                    deadline = time.time() + a.wait
                    while True:
                        s = ((_gateway_state(url) or {}).get("backends") or {}).get(a.name)
                        if s and s.get("drained") and s.get("inflight", 0) == 0:
                            print(f"{a.name}: 0 requests in flight — safe to stop it")
                            break
                        if time.time() > deadline:
                            left = s.get("inflight", "?") if s else "? (gateway unreachable)"
                            print(f"{a.name}: still {left} in flight after {a.wait:g} s; drain stays on",
                                  file=sys.stderr)
                            return 1
                        time.sleep(1)
            elif a.bcmd == "undrain":
                ok = st.undrain_backend(a.name)
                print(f"{a.name}: back in routing once healthy" if ok else f"{a.name} was not drained")
        elif a.cmd == "audit":
            for r in reversed(st.audit_rows(a.limit)):
                ts = _fmt_ts(r["ts"], cfg)
                print(f"{ts}\t{r['actor']}\t{r['action']}\t{r['target'] or '-'}\t{r['detail'] or ''}")
        elif a.cmd == "usage":
            rows = st.usage_report(_since(a.since), a.by, cfg.ratelimit.quota_utc_offset_hours)
            if a.json:
                print(json.dumps(rows, ensure_ascii=False, indent=1))
            else:
                print(f"{a.by:<24}{'req':>8}{'prompt':>10}{'compl':>10}{'est':>6}{'err':>6}{'avg_ms':>9}")
                for r in rows:
                    print(f"{str(r['grp']):<24}{r['requests']:>8}{r['prompt_tokens'] or 0:>10}"
                          f"{r['completion_tokens'] or 0:>10}{r['estimated_rows'] or 0:>6}{r['errors']:>6}"
                          f"{(r['avg_latency_ms'] or 0):>9.0f}")
    finally:
        st.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
