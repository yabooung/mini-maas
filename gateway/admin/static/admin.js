// mini-maas admin page. Plain DOM, no libraries; every value is put in with textContent (never innerHTML).
"use strict";

const KEY_STORE = "mmaas-admin-key";
const TIER_LABEL = { service: "상용", test: "테스트", dev: "개발" };
let refreshTimer = null;
let lastBackends = [];

// ---- small helpers -----------------------------------------------------------------------------

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, String(v));
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const $ = (id) => document.getElementById(id);
// replaceChildren(null) would insert the text "null": drop empty parts first
function fill(el, ...kids) {
  el.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
}
const num = (n) => (n === null || n === undefined ? "-" : Number(n).toLocaleString("ko-KR"));
const ms = (n) => (n === null || n === undefined ? "-" : Math.round(n).toLocaleString("ko-KR"));
function when(ts) {
  if (!ts) return "-";
  return new Date(ts * 1000).toLocaleString("ko-KR", { timeZone: "Asia/Seoul", hour12: false,
    year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
function day(ts) {
  if (!ts) return "없음";
  // expires_at is the end of the chosen day (next local midnight): show the chosen day
  const d = new Date((ts - 1) * 1000).toLocaleDateString("sv-SE", { timeZone: "Asia/Seoul" });
  return d;
}
function table(head, rows, numericCols = []) {
  return h("div", { class: "wrap" }, h("table", {},
    h("thead", {}, h("tr", {}, head.map((t, i) => h("th", { class: numericCols.includes(i) ? "num" : null }, t)))),
    h("tbody", {}, rows.length ? rows.map((r) => h("tr", {}, r.map((c, i) =>
      h("td", { class: numericCols.includes(i) ? "num" : null }, c))))
      : h("tr", {}, h("td", { colspan: head.length, class: "small" }, "없음")))));
}
function intOrNull(v) { v = String(v ?? "").trim(); return v === "" ? null : parseInt(v, 10); }

async function api(method, path, body) {
  const key = sessionStorage.getItem(KEY_STORE);
  const res = await fetch(path, {
    method, headers: { Authorization: `Bearer ${key}`, ...(body ? { "Content-Type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined, cache: "no-store",
  });
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (res.status === 401 || (res.status === 403 && data?.detail?.error?.type !== "ip_not_allowed")) {
    logout(data?.detail?.error?.message || "키가 맞지 않습니다");
    throw new Error("unauthorized");
  }
  const err = data?.error || data?.detail?.error;
  if (!res.ok && res.status !== 202) {
    const e = new Error(err?.message || `HTTP ${res.status}`);
    e.status = res.status; e.data = data;
    throw e;
  }
  return { status: res.status, data };
}

// ---- login / tabs ------------------------------------------------------------------------------

function logout(msg) {
  sessionStorage.removeItem(KEY_STORE);
  clearInterval(refreshTimer);
  $("main").hidden = true; $("tabs").hidden = true; $("login").hidden = false;
  $("who").replaceChildren();
  $("login-error").textContent = msg || "";
}

async function enter() {
  try {
    const { data } = await api("GET", "/admin/api/overview");
    $("login").hidden = true; $("tabs").hidden = false; $("main").hidden = false;
    $("who").replaceChildren(h("span", {}, `${data.you} 키로 접속`),
      h("button", { onclick: () => logout("나갔습니다") }, "나가기"));
    show("overview");
  } catch (e) {
    if (e.message !== "unauthorized") $("login-error").textContent = e.message;
  }
}

function show(tab) {
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("on", b.dataset.tab === tab);
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== `tab-${tab}`;
  clearInterval(refreshTimer);
  const draw = { overview, keys, backends, usage, requests, audit }[tab];
  draw();
  if (tab === "overview") refreshTimer = setInterval(overview, 5000);
}

// ---- 현황 ----------------------------------------------------------------------------------------

function stateCell(b) {
  const l = b.live || {};
  if (l.drained) return h("span", { class: "st off" }, `빼 둠${l.drain_reason ? ` (${l.drain_reason})` : ""}`);
  if (l.healthy) return h("span", { class: "st ok" }, "정상");
  return h("span", { class: "st bad" }, "고장");
}
function slots(b) {
  const l = b.live || {};
  return `${l.in_use ?? l.inflight ?? 0} / ${b.max_concurrency ?? "상한 없음"}`;
}

async function overview() {
  const el = $("tab-overview");
  let data;
  try { ({ data } = await api("GET", "/admin/api/overview")); } catch (e) {
    if (e.message !== "unauthorized") fill(el, h("p", { class: "error" }, e.message));
    return;
  }
  const q = data.queue || {};
  fill(el, 
    h("div", { class: "summary" },
      h("div", {}, h("b", {}, num(data.today.requests)), h("span", {}, "오늘 요청")),
      h("div", {}, h("b", {}, num(data.today.errors)), h("span", {}, "오늘 오류")),
      h("div", {}, h("b", {}, num(data.today.tokens)), h("span", {}, "오늘 토큰")),
      h("div", {}, h("b", {}, `${q.service ?? 0} · ${q.test ?? 0} · ${q.dev ?? 0}`),
        h("span", {}, "대기 중 (상용 · 테스트 · 개발)"))),
    h("h3", {}, "서버"),
    table(["이름", "상태", "처리 중 / 상한", "우선순위", "모델·별칭", "오늘 요청", "마지막 오류"],
      data.backends.map((b) => {
        const t = data.today_by_backend.find((x) => x.grp === b.name);
        const l = b.live || {};
        return [h("b", {}, b.name), stateCell(b), slots(b), b.priority,
          [...b.models, ...Object.keys(b.aliases || {})].join(", "), num(t?.requests ?? 0),
          !l.healthy && l.last_error ? h("span", { class: "small" }, `${l.last_error} (${when(l.last_error_at)})`) : ""];
      }), [3, 5]),
    h("p", { class: "small" }, `5초마다 새로 읽음 · 마지막 ${when(data.now)} · 서버 목록 저장: ${data.backends_store === "db" ? "게이트웨이 DB" : "YAML 파일"}`));
}

// ---- 키 -----------------------------------------------------------------------------------------

function limitCell(used, limit) {
  if (!limit) return used ? num(used) : "-";
  const over = used >= limit;
  return h("span", { class: over ? "st bad" : null }, `${num(used)} / ${num(limit)}`);
}

function keyForm(k, backendNames, onDone) {
  const isNew = !k;
  const v = (f) => (k && k[f] !== null && k[f] !== undefined ? k[f] : "");
  const f = h("form", { class: "grid" },
    h("label", {}, "이름", h("input", { name: "name", required: isNew, value: v("name"), disabled: !isNew })),
    h("label", {}, "등급 (줄 설 때 순서)", h("select", { name: "tier" },
      ["service", "test", "dev"].map((t) => h("option", { value: t, selected: (k ? k.tier : "dev") === t },
        `${TIER_LABEL[t]} (${t})`)))),
    h("label", {}, "분당 요청 (비우면 기본)", h("input", { name: "rate_per_minute", type: "number", min: 0,
      value: v("rate_per_minute"), placeholder: k ? `기본 ${k.default_rate_per_minute}` : "" })),
    h("label", {}, "동시 요청", h("input", { name: "max_concurrent", type: "number", min: 0, value: v("max_concurrent") })),
    h("label", {}, "분당 토큰", h("input", { name: "tokens_per_minute", type: "number", min: 0, value: v("tokens_per_minute") })),
    h("label", {}, "하루 토큰", h("input", { name: "daily_tokens", type: "number", min: 0, value: v("daily_tokens") })),
    h("label", {}, "한 달 토큰", h("input", { name: "monthly_tokens", type: "number", min: 0, value: v("monthly_tokens") })),
    h("label", {}, "만료일 (그날 끝까지)", h("input", { name: "expires", type: "date",
      value: k && k.expires_at ? day(k.expires_at) : "" })),
    h("div", { class: "full" }, h("span", { class: "small" }, "쓸 수 있는 서버 (아무것도 고르지 않으면 전부)"),
      h("div", { class: "checks" }, backendNames.map((n) => h("label", { class: "check" },
        h("input", { type: "checkbox", name: "backends", value: n, checked: k && k.backends.includes(n) }), n)))),
    isNew ? h("label", { class: "check full" }, h("input", { type: "checkbox", name: "admin" }),
      "관리자 키 (이 화면에 들어올 수 있음)") : null,
    h("p", { class: "small full" }, "숫자 칸을 비우면 한도 없음. 한도는 저장 즉시 다음 요청부터 적용된다."),
    h("div", { class: "full bar" },
      h("button", { type: "submit", class: "primary" }, isNew ? "키 만들기" : "저장"),
      h("button", { type: "button", onclick: () => f.remove() }, "취소"),
      h("span", { class: "error", id: "key-form-error" })));
  f.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fd = new FormData(f);
    const body = { tier: fd.get("tier"), backends: fd.getAll("backends"),
      expires: fd.get("expires") || "never" };
    for (const n of ["rate_per_minute", "max_concurrent", "tokens_per_minute", "daily_tokens", "monthly_tokens"])
      body[n] = intOrNull(fd.get(n)) ?? 0;
    try {
      let res;
      if (isNew) {
        body.name = fd.get("name"); body.admin = fd.get("admin") === "on";
        res = await api("POST", "/admin/api/keys", body);
      } else {
        res = await api("PATCH", `/admin/api/keys/${k.id}`, body);
      }
      onDone(res.data);
    } catch (e) { f.querySelector("#key-form-error").textContent = e.message; }
  });
  return f;
}

async function keys(reveal) {
  const el = $("tab-keys");
  const [{ data }, b] = await Promise.all([api("GET", "/admin/api/keys"), api("GET", "/admin/api/backends")]);
  const names = b.data.backends.map((x) => x.name);
  const slot = h("div", {});
  const redraw = (r) => keys(r);
  fill(el, 
    h("div", { class: "bar" }, h("button", { class: "primary", onclick: () =>
      slot.replaceChildren(keyForm(null, names, (d) => redraw(d))) }, "새 키 만들기")),
    reveal && reveal.key ? h("div", { class: "reveal" },
      h("b", {}, `새 키 "${reveal.record.name}" — 지금 한 번만 보입니다. 복사해서 그 프로젝트의 .env에 넣으세요.`),
      h("code", { id: "new-key" }, reveal.key),
      h("button", { onclick: async (ev) => { await navigator.clipboard.writeText(reveal.key);
        ev.target.textContent = "복사됨"; } }, "복사")) : null,
    slot,
    table(["이름", "상태", "등급", "쓸 수 있는 서버", "분당 요청", "동시 (지금/한도)", "분당 토큰", "오늘 토큰", "이번 달 토큰", "만료일", ""],
      data.keys.map((k) => [
        h("span", {}, h("b", {}, k.name), k.admin ? h("span", { class: "small" }, " 관리자") : null,
          h("div", { class: "small mono" }, `${k.prefix}…`)),
        h("span", { class: `st ${k.status === "active" ? "ok" : "off"}` },
          { active: "사용 중", revoked: "폐기", expired: "만료" }[k.status]),
        TIER_LABEL[k.tier] || k.tier,
        k.backends.length ? k.backends.join(", ") : "전부",
        k.rate_per_minute ?? `기본 ${k.default_rate_per_minute}`,
        limitCell(k.used.inflight, k.max_concurrent),
        limitCell(k.used.minute, k.tokens_per_minute),
        limitCell(k.used.day, k.daily_tokens),
        limitCell(k.used.month, k.monthly_tokens),
        day(k.expires_at),
        k.status === "revoked" ? "" : h("span", {},
          h("button", { onclick: () => slot.replaceChildren(keyForm(k, names, () => redraw())) }, "수정"),
          h("button", { class: "danger", onclick: async () => {
            if (!confirm(`"${k.name}" 키를 폐기할까요? 이 키로 오는 요청은 바로 401이 됩니다. 되돌릴 수 없습니다.`)) return;
            try { await api("POST", `/admin/api/keys/${k.id}/revoke`); redraw(); } catch (e) { alert(e.message); }
          } }, "폐기")),
      ]), [4]));
}

// ---- 서버 ----------------------------------------------------------------------------------------

function backendForm(b, onDone) {
  const isNew = !b;
  const v = (f) => (b && b[f] !== null && b[f] !== undefined ? b[f] : "");
  const result = h("div", {});
  const f = h("form", { class: "grid" },
    h("label", {}, "이름", h("input", { name: "name", required: isNew, value: v("name"), disabled: !isNew,
      pattern: "[A-Za-z0-9._\\-]+", placeholder: "gpu2-vllm" })),
    h("label", { class: "full" }, "주소 (OpenAI 방식 /v1)", h("input", { name: "base_url", required: isNew,
      value: v("base_url"), class: "mono", placeholder: "http://100.x.y.z:8000/v1" })),
    h("label", {}, "서버 키 (직접 입력, 저장 후 다시 안 보임)", h("input", { name: "api_key", type: "password",
      autocomplete: "new-password", placeholder: b ? `지금: ${b.key}` : "" })),
    h("label", {}, "또는 키가 든 환경변수 이름", h("input", { name: "api_key_env", class: "mono",
      placeholder: "GPU2_VLLM_KEY" })),
    h("label", {}, "모델 (쉼표, 비우면 서버 목록 그대로)", h("input", { name: "models", class: "mono",
      value: b ? b.models.join(",") : "" })),
    h("label", {}, "별칭 (한 줄에 이름=모델)", h("textarea", { name: "aliases", class: "mono" },
      b ? Object.entries(b.aliases || {}).map(([a, m]) => `${a}=${m}`).join("\n") : "")),
    h("label", {}, "우선순위 (작을수록 먼저)", h("input", { name: "priority", type: "number", value: b ? b.priority : 100 })),
    h("label", {}, "최대 입력 토큰 (비우면 서버 값의 85%)", h("input", { name: "max_input_tokens", type: "number", min: 1,
      value: v("max_input_tokens") })),
    h("label", {}, "동시 처리 상한 (비우면 없음)", h("input", { name: "max_concurrency", type: "number", min: 0,
      value: v("max_concurrency") })),
    h("label", {}, "요청 제한 시간(초)", h("input", { name: "timeout_seconds", type: "number", min: 1,
      value: b ? b.timeout_seconds : 120 })),
    h("div", { class: "full checks" },
      h("label", { class: "check" }, h("input", { type: "checkbox", name: "accept_overflow",
        checked: b ? b.accept_overflow : true }), "더 좋은 서버가 꽉 차면 넘친 요청 받기"),
      h("label", { class: "check" }, h("input", { type: "checkbox", name: "cache_salt", checked: b ? b.cache_salt : true }),
        "키별 캐시 분리 (vLLM)"),
      h("label", { class: "check" }, h("input", { type: "checkbox", name: "probe_generate",
        checked: b ? b.probe_generate : true }), "점검 때 1토큰 생성까지"),
      isNew ? h("label", { class: "check" }, h("input", { type: "checkbox", name: "drained" }),
        "빼 둔 채로 추가 (확인 뒤 '넣기')") : null),
    h("p", { class: "small full" },
      "저장 전에 실제 서버에 키·모델 목록·1토큰 생성을 확인한다. 실패하면 아무것도 바뀌지 않는다."),
    h("div", { class: "full bar" },
      h("button", { type: "submit", value: "dry", class: null }, "확인만"),
      h("button", { type: "submit", value: "save", class: "primary" }, isNew ? "추가" : "저장"),
      h("button", { type: "button", onclick: () => { f.remove(); result.remove(); } }, "취소"),
      h("span", { class: "error", id: "be-form-error" })));
  f.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const dry = ev.submitter && ev.submitter.value === "dry";
    const fd = new FormData(f);
    const aliases = {};
    for (const line of String(fd.get("aliases") || "").split("\n")) {
      const [a, m] = line.split("=").map((s) => s && s.trim());
      if (a && m) aliases[a] = m;
    }
    const body = {
      base_url: fd.get("base_url") || undefined,
      models: String(fd.get("models") || "").split(",").map((s) => s.trim()).filter(Boolean),
      aliases, priority: intOrNull(fd.get("priority")), max_input_tokens: intOrNull(fd.get("max_input_tokens")),
      max_concurrency: intOrNull(fd.get("max_concurrency")) ?? 0, timeout_seconds: intOrNull(fd.get("timeout_seconds")),
      accept_overflow: fd.get("accept_overflow") === "on", cache_salt: fd.get("cache_salt") === "on",
      probe_generate: fd.get("probe_generate") === "on", dry_run: dry,
    };
    if (fd.get("api_key")) body.api_key = fd.get("api_key");
    else if (fd.get("api_key_env")) body.api_key_env = fd.get("api_key_env");
    if (!body.models.length) delete body.models;
    if (isNew) { body.name = fd.get("name"); body.drained = fd.get("drained") === "on"; }
    const errEl = f.querySelector("#be-form-error");
    errEl.textContent = dry ? "확인 중…" : "저장 중…";
    try {
      const res = isNew ? await api("POST", "/admin/api/backends", body)
        : await api("PATCH", `/admin/api/backends/${encodeURIComponent(b.name)}`, body);
      errEl.textContent = "";
      const r = res.data.report;
      const line = `서버 확인 통과 — 모델 ${r.models_listed.join(", ")} · 1토큰 시험 ${r.test_generation_ms} ms`;
      if (dry) {
        const x = res.data.backend;
        result.replaceChildren(h("div", { class: "result" },
          `${line}\n저장하면: ${x.name} · 우선순위 ${x.priority} · 최대 입력 ${num(x.max_input_tokens)} 토큰 · ` +
          `동시 상한 ${x.max_concurrency ?? "없음"} · 키 ${x.key}\n(확인만 했고 아무것도 바뀌지 않았다)`));
        f.after(result);
      } else {
        onDone(line);
      }
    } catch (e) { errEl.textContent = e.message; }
  });
  return f;
}

async function backends(msg) {
  const el = $("tab-backends");
  const { data } = await api("GET", "/admin/api/backends");
  lastBackends = data.backends;
  const editable = data.store === "db";
  const slot = h("div", {});
  const redraw = (m) => backends(m);
  fill(el, 
    editable ? h("div", { class: "bar" }, h("button", { class: "primary", onclick: () =>
      slot.replaceChildren(backendForm(null, (m) => redraw(m))) }, "서버 추가"))
      : h("p", { class: "note" }, "서버 목록은 YAML 파일에서 관리한다 (routing.backends_store: yaml). 여기서는 보기와 빼기/넣기만 된다."),
    msg ? h("div", { class: "result" }, msg) : null,
    slot,
    table(["이름", "상태", "처리 중 / 상한", "우선순위", "넘침 받기", "모델·별칭", "키", "주소", ""],
      data.backends.map((b) => {
        const l = b.live || {};
        return [h("b", {}, b.name), stateCell(b), slots(b), b.priority, b.accept_overflow ? "받음" : "안 받음 (고장 때만)",
          h("span", { class: "mono" }, [...b.models, ...Object.entries(b.aliases || {}).map(([a, m]) => `${a}→${m}`)].join(", ")),
          b.key, h("span", { class: "mono small" }, b.base_url),
          h("span", {},
            l.drained
              ? h("button", { onclick: async () => { await api("POST", `/admin/api/backends/${encodeURIComponent(b.name)}/undrain`); redraw(); } }, "넣기")
              : h("button", { onclick: async () => {
                  const reason = prompt(`"${b.name}"에 새 요청을 보내지 않습니다 (처리 중인 것은 끝까지). 사유:`, "점검");
                  if (reason === null) return;
                  await api("POST", `/admin/api/backends/${encodeURIComponent(b.name)}/drain`, { reason }); redraw();
                } }, "빼기"),
            editable ? h("button", { onclick: () => slot.replaceChildren(backendForm(b, (m) => redraw(m))) }, "수정") : null,
            editable ? h("button", { class: "danger", onclick: () => removeBackend(b.name, false, redraw) }, "제거") : null)];
      }), [3]));
}

async function removeBackend(name, force, redraw) {
  if (!force && !confirm(`"${name}" 서버를 목록에서 뺄까요? 새 요청을 멈추고, 처리 중인 요청이 끝나면 지웁니다.`)) return;
  try {
    const res = await api("DELETE", `/admin/api/backends/${encodeURIComponent(name)}${force ? "?force=true" : ""}`);
    redraw(res.status === 202 ? `${name}: 처리 중인 요청 ${res.data.inflight}개가 끝나면 지워집니다 (지금은 빼 둔 상태)`
      : `${name}: 제거했습니다`);
  } catch (e) {
    if (e.status === 409 && e.data?.error?.type === "would_orphan") {
      if (confirm(`${e.message}\n\n그래도 제거할까요?`)) return removeBackend(name, true, redraw);
      return;
    }
    alert(e.message);
  }
}

// ---- 사용량 / 요청 기록 / 변경 기록 -------------------------------------------------------------

async function usage() {
  const el = $("tab-usage");
  const since = h("select", {}, [["24h", "24시간"], ["7d", "7일"], ["30d", "30일"]].map(([v, t]) => h("option", { value: v }, t)));
  const by = h("select", {}, [["key", "키별"], ["backend", "서버별"], ["model", "모델별"], ["day", "날짜별"]]
    .map(([v, t]) => h("option", { value: v }, t)));
  const out = h("div", {});
  async function load() {
    const { data } = await api("GET", `/admin/api/usage?since=${since.value}&by=${by.value}`);
    out.replaceChildren(table([by.selectedOptions[0].text.replace("별", ""), "요청", "입력 토큰", "출력 토큰", "추정한 행", "오류", "평균 지연(ms)"],
      data.rows.map((r) => [r.grp ?? "(없음)", num(r.requests), num(r.prompt_tokens), num(r.completion_tokens),
        num(r.estimated_rows), num(r.errors), ms(r.avg_latency_ms)]), [1, 2, 3, 4, 5, 6]));
  }
  since.onchange = load; by.onchange = load;
  fill(el, h("div", { class: "bar" }, "기간", since, "묶음", by), out,
    h("p", { class: "small" }, "추정한 행: 서버가 토큰 수를 주지 않아 게이트웨이가 어림한 요청 수. 날짜는 한국 시간 기준."));
  await load();
}

const PAGE = 200;

async function requests() {
  const el = $("tab-requests");
  const keySel = h("select", {}, h("option", { value: "" }, "모든 키"));
  const from = h("input", { type: "date" });
  const to = h("input", { type: "date" });
  const errors = h("input", { type: "checkbox" });
  const out = h("div", {});
  const status = h("span", { class: "small" });
  const more = h("button", { hidden: true }, `${PAGE}건 더 보기`);
  let rows = [], nextBefore = null, seq = 0;   // seq: a slower answer to an older filter must not overwrite

  try {
    const { data } = await api("GET", "/admin/api/keys");
    for (const k of data.keys) keySel.append(h("option", { value: k.id }, k.status === "active" ? k.name : `${k.name} (${k.status})`));
  } catch (e) { if (e.message === "unauthorized") return; }

  function draw() {
    out.replaceChildren(table(["시각", "키", "요청 모델", "서버", "상태", "입력", "출력", "대기 ms", "첫 토큰 ms", "전체 ms", "넘어온 서버"],
      rows.map((r) => [when(r.ts), r.key ?? "-", r.model_requested ?? "-", r.backend ?? "-",
        h("span", { class: `st ${r.status < 400 ? "ok" : (r.status === 429 || r.status === 499 ? "warn" : "bad")}` }, r.status),
        num(r.prompt_tokens) + (r.usage_estimated ? " (추정)" : ""), num(r.completion_tokens),
        ms(r.queue_ms), ms(r.ttft_ms), ms(r.latency_ms), r.fallback_from ?? ""]), [5, 6, 7, 8, 9]));
    more.hidden = nextBefore === null;
    status.textContent = `${num(rows.length)}건 표시${nextBefore === null ? " · 조건에 맞는 기록 끝" : ""}`;
  }
  async function load(append) {
    const q = new URLSearchParams({ limit: PAGE, errors_only: errors.checked });
    if (keySel.value) q.set("key_id", keySel.value);
    if (from.value) q.set("date_from", from.value);
    if (to.value) q.set("date_to", to.value);
    if (append && nextBefore !== null) q.set("before_id", nextBefore);
    const my = ++seq;
    more.disabled = true;
    try {
      const { data } = await api("GET", `/admin/api/requests?${q}`);
      if (my !== seq) return;
      rows = append ? rows.concat(data.rows) : data.rows;
      nextBefore = data.next_before;
      draw();
    } catch (e) {
      if (e.message !== "unauthorized") status.textContent = e.message;
    } finally { more.disabled = false; }
  }
  const reload = () => load(false);
  for (const c of [keySel, from, to, errors]) c.onchange = reload;
  more.onclick = () => load(true);
  fill(el, h("div", { class: "bar" }, "키", keySel, "날짜", from, "~", to,
    h("label", { class: "check" }, errors, "오류만"), h("button", { onclick: reload }, "새로 읽기")), out,
    h("div", { class: "bar" }, more, status),
    h("p", { class: "small" }, `새 것부터 ${PAGE}건씩. 날짜는 한국 시간, 두 날짜 모두 포함. ` +
      "질문·답변 내용은 저장하지 않으므로 여기에도 없다. 499 = 요청자가 끊음, 429 = 한도."));
  await reload();
}

async function audit() {
  const el = $("tab-audit");
  const { data } = await api("GET", "/admin/api/audit?limit=200");
  fill(el, table(["시각", "누가", "무엇", "대상", "내용"],
    data.rows.map((r) => [when(r.ts), r.actor, r.action, r.target ?? "-", h("span", { class: "mono small" }, r.detail ?? "")])),
  h("p", { class: "small" }, "키와 서버를 바꾼 기록. 명령줄(cli:)과 이 화면(admin:)이 같은 표에 남는다."));
}

// ---- start --------------------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  $("login-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    sessionStorage.setItem(KEY_STORE, $("login-key").value.trim());
    $("login-key").value = "";
    enter();
  });
  for (const b of document.querySelectorAll("#tabs button")) b.addEventListener("click", () => show(b.dataset.tab));
  if (sessionStorage.getItem(KEY_STORE)) enter(); else $("login").hidden = false;
});
