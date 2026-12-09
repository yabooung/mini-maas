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
    for x in (bl, bd):
        x.add_argument("--url", help="running gateway (default http://127.0.0.1:<listen.port>)")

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
                plain, rec = st.create_key(a.name, ips, a.rate, bes, a.tier)
                print(f"id={rec.id} name={rec.name} key={plain}")
                print("store this key now; it is not recoverable later", file=sys.stderr)
            elif a.kcmd == "list":
                for r in st.list_keys():
                    flag = "REVOKED" if r.revoked else "active"
                    if r.expires_at is not None and not r.revoked and time.time() >= r.expires_at:
                        flag = "EXPIRED"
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
                print(f"key {a.id}: tier={a.tier}" if st.set_tier(a.id, a.tier) else "no key with that id")
            elif a.kcmd == "set-backends":
                bes = [s.strip() for s in a.backends.split(",") if s.strip()] or None
                ok = st.set_backends(a.id, bes)
                print(f"key {a.id}: backends={','.join(bes) if bes else 'any'}" if ok else "no key with that id")
            elif a.kcmd == "revoke":
                print("revoked" if st.revoke_key(a.id) else "no active key with that id")
        elif a.cmd == "backends":
            names = [b.name for b in cfg.routing.backends]
            url = getattr(a, "url", None) or f"http://127.0.0.1:{cfg.listen.port}"
            if a.bcmd in ("drain", "undrain") and a.name not in names:
                raise SystemExit(f"unknown backend '{a.name}' (config has: {', '.join(names)})")
            if a.bcmd == "list":
                live = (_gateway_state(url) or {}).get("backends", {})
                drained = st.drained_backends()
                for b in sorted(cfg.routing.backends, key=lambda b: b.priority):
                    s = live.get(b.name)
                    health = ("up" if s["healthy"] else "down") if s else "?"
                    d = drained.get(b.name)
                    since = time.strftime("%Y-%m-%d %H:%M", time.localtime(d["since"])) if d else ""
                    state = f"DRAINED since {since} ({d['reason'] or '-'})" if d else "in service"
                    print(f"{b.name:<16}priority={b.priority:<5}{health:<6}"
                          f"inflight={s.get('inflight', '?') if s else '?':<5}{state}")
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
        elif a.cmd == "usage":
            rows = st.usage_report(_since(a.since), a.by)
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
