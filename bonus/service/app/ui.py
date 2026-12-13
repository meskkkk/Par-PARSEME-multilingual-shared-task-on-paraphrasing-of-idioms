"""A small demo page for people (the API itself stays unchanged). Served at "/" by main.py."""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PlainIdiom · Idiom-free rewriting</title>
<style>
  :root { --ink:#171717; --bg:#f8f8f8; --soft:#e1e1e1; --mid:#6b6b6b; --ok:#1f7a3a; --bad:#b3261e; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: "Poppins", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--ink); }
  .wrap { max-width: 980px; margin: 0 auto; padding: 28px 20px 60px; }
  nav { display:flex; align-items:center; justify-content:space-between; background:var(--soft); border-radius:999px; padding:8px 10px 8px 18px; }
  nav b { font-size:18px; }
  nav span { background:var(--ink); color:var(--bg); border-radius:999px; padding:6px 16px; font-size:13px; }
  h1 { font-size: clamp(40px, 7vw, 76px); letter-spacing:-0.04em; line-height:.95; margin:36px 0 8px; text-transform:uppercase; }
  p.lead { margin:0 0 28px; color:#444; font-size:17px; }
  .card { background:#fff; border:1px solid var(--soft); border-radius:22px; padding:22px; margin-bottom:18px; }
  label { display:block; font-weight:600; font-size:14px; margin:0 0 6px; }
  .hint { font-weight:400; color:var(--mid); font-size:13px; }
  input, textarea, select { width:100%; font:inherit; font-size:16px; padding:12px 14px; border:1px solid #cfcfcf; border-radius:14px; background:#fff; color:var(--ink); }
  textarea { resize:vertical; }
  .row { display:grid; grid-template-columns: 1fr 160px; gap:14px; margin-bottom:14px; }
  .btns { display:flex; flex-wrap:wrap; gap:10px; margin-top:16px; }
  button { font:inherit; font-size:15px; border:0; border-radius:999px; padding:12px 22px; cursor:pointer; }
  .primary { background:var(--ink); color:var(--bg); }
  .ghost { background:var(--soft); color:var(--ink); }
  button:disabled { opacity:.5; cursor:wait; }
  .out { background:var(--ink); color:var(--bg); border-radius:22px; padding:24px; margin-top:18px; display:none; }
  .out small { color:#a8a8a8; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }
  .answer { font-size: clamp(24px, 3.4vw, 34px); font-weight:700; margin:6px 0 14px; }
  .meta { color:#cfcfcf; font-size:14px; }
  ul.cands { list-style:none; padding:0; margin:14px 0 0; }
  ul.cands li { display:flex; gap:12px; align-items:center; padding:8px 12px; border-radius:12px; margin-bottom:6px; background:#262626; font-size:15px; }
  ul.cands li.best { background:#f8f8f8; color:var(--ink); font-weight:700; }
  ul.cands li .s { margin-left:auto; font-variant-numeric: tabular-nums; opacity:.8; }
  .err { color:#ffb4ab; }
  .status { font-size:13px; color:var(--mid); margin-top:10px; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; background:#aaa; margin-right:6px; vertical-align:middle; }
  footer { margin-top:30px; color:var(--mid); font-size:13px; text-align:center; }
  @media (max-width:640px){ .row { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <nav><b>PlainIdiom</b><span>Model 3 · RAG + Best-Pick</span></nav>
  <h1>Make the idiom disappear</h1>
  <p class="lead">Write a sentence with an idiom. The app finds the idiom, writes candidate rewrites, and our model picks the best idiom-free one. You can also mark the idiom yourself with <b>[[ ]]</b> or give your own candidates.</p>

  <div class="card">
    <div class="row">
      <div>
        <label for="marked">Sentence <span class="hint">· the idiom is found automatically (or mark it with [[ ]])</span></label>
        <input id="marked" placeholder="e.g. He kicked the bucket last year.">
      </div>
      <div>
        <label for="lang">Language <span class="hint">· code</span></label>
        <input id="lang" placeholder="EN" maxlength="3">
      </div>
    </div>
    <label for="cands">Candidate rewrites <span class="hint">· optional, one per line, for "Pick the best of my candidates" (the model filters them and picks the best)</span></label>
    <textarea id="cands" rows="5" placeholder="e.g.&#10;He died last year.&#10;He passed away last year.&#10;He kicked the bucket last year."></textarea>
    <div style="margin-top:14px">
      <label for="key">API key <span class="hint">· the API_KEYS value from Railway → Variables</span></label>
      <input id="key" type="password" placeholder="paste your key once" autocomplete="off">
    </div>
    <div class="btns">
      <button class="primary" id="rewrite" title="Full pipeline: idiom finder, generator, filter and scorer">Rewrite</button>
      <button class="ghost" id="pick" title="Our filter and scorer pick the best of your own candidates">Pick the best of my candidates</button>
      <button class="ghost" id="example">Fill an example</button>
    </div>
    <div class="status" id="status"><span class="dot"></span>checking the service…</div>
  </div>

  <div class="out" id="out"></div>
  <footer>AlexU NLP · SemEval-2027 Task 4 (Par-PARSEME) · Basmala Moataz · Mesk Khaled · Nada Saad · Adham Ashraf</footer>
</div>
<script>
const $ = id => document.getElementById(id);
const store = { get(k){ try { return localStorage.getItem(k) || ""; } catch(e){ return ""; } },
                set(k,v){ try { localStorage.setItem(k,v); } catch(e){} } };
$("key").value = store.get("plainidiom_key");
$("key").addEventListener("change", () => store.set("plainidiom_key", $("key").value.trim()));

const EXAMPLES = [
  ["He kicked the bucket last year.", "EN", ["He kicked the bucket last year.", "He died last year.", "He kicked a bucket with his foot last year.", "He passed away last year."]],
  ["Don't worry, the exam was a piece of cake.", "EN", ["Don't worry, the exam was a piece of cake.", "Don't worry, the exam was very easy.", "Don't worry, the exam was a slice of cake.", "Don't worry, the exam was simple."]],
  ["She finally spilled the beans about the party.", "EN", ["She finally spilled the beans about the party.", "She finally revealed the secret about the party.", "She finally dropped the beans at the party.", "She finally told everyone about the party."]],
];
let ex = -1;
$("example").onclick = () => {
  ex = (ex + 1) % EXAMPLES.length;
  const [m, l, c] = EXAMPLES[ex];
  $("marked").value = m; $("lang").value = l; $("cands").value = c.join("\n");
  $("out").style.display = "none";
};

function esc(s){ return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }

async function call(path, body){
  const t0 = performance.now();
  const r = await fetch(path, { method:"POST", headers:{ "content-type":"application/json", "X-API-Key": $("key").value.trim() }, body: JSON.stringify(body) });
  const ms = Math.round(performance.now() - t0);
  let data = {}; try { data = await r.json(); } catch(e){}
  return { ok: r.ok, status: r.status, data, ms };
}

function show(res, cands){
  const out = $("out"); out.style.display = "block";
  if (!res.ok){
    let msg = res.data.detail || ("error " + res.status);
    if (typeof msg !== "string") msg = JSON.stringify(msg);
    if (res.status === 401) msg = "Wrong or missing API key. Paste the API_KEYS value from Railway → Variables.";
    out.innerHTML = `<small>Error ${res.status}</small><div class="answer err">${esc(msg)}</div>`;
    return;
  }
  const d = res.data, list = cands || d.candidates || [];
  const modeTxt = { scorer:"trained scorer picked it", fallback_filter_first:"fallback: scorer unavailable, first candidate that passed the filter", stored_answer:"stored answer (known sentence)" }[d.mode] || d.mode;
  const idiom = d.marked ? (d.marked.match(/\[\[(.+?)\]\]/g) || []).map(x => x.slice(2, -2)).join(" … ") : "";
  let html = `<small>Idiom-free rewrite</small><div class="answer">${esc(d.answer)}</div>
              ${idiom ? `<div class="meta">idiom: <b>${esc(idiom)}</b> · ${d.idiom_marked_by === "auto" ? "found automatically" : "marked by you"}</div>` : ""}
              <div class="meta">${esc(modeTxt)} · answered in ${res.ms} ms${d.source ? " · source: " + esc(d.source) : ""}</div>`;
  if (list.length){
    html += `<ul class="cands">` + list.map((c,i) => {
      const f = d.filter && d.filter[i];
      const s = d.scores && d.scores[i] != null ? "score " + d.scores[i].toFixed(3)
              : (f && f.idiom_removed === false ? "idiom still there" : (f && f.unclean ? "filtered: " + f.unclean : "—"));
      return `<li class="${i === d.index ? "best" : ""}">${i === d.index ? "✓" : "·"} ${esc(c)}<span class="s">${s}</span></li>`;
    }).join("") + `</ul>`;
  }
  out.innerHTML = html;
}

async function run(btn, fn){
  document.querySelectorAll("button").forEach(b => b.disabled = true);
  try { await fn(); } catch(e){ $("out").style.display="block"; $("out").innerHTML = `<div class="answer err">Could not reach the service: ${esc(e.message)}</div>`; }
  document.querySelectorAll("button").forEach(b => b.disabled = false);
}

function need(fields){
  for (const [id, msg] of fields){
    if (!$(id).value.trim()){ $("out").style.display="block"; $("out").innerHTML = `<div class="answer err">${msg}</div>`; $(id).focus(); return false; }
  }
  return true;
}
$("pick").onclick = () => need([["marked","Write a sentence first."],["lang","Write the language code (e.g. EN)."],["cands","Write at least one candidate rewrite (one per line)."],["key","Paste the API key first."]]) && run(this, async () => {
  const cands = $("cands").value.split("\n").map(s => s.trim()).filter(Boolean);
  const res = await call("/v1/select", { marked: $("marked").value.trim(), lang: $("lang").value.trim(), candidates: cands });
  show(res, cands);
});
$("rewrite").onclick = () => need([["marked","Write a sentence first."],["lang","Write the language code (e.g. EN)."],["key","Paste the API key first."]]) && run(this, async () => {
  const res = await call("/v1/rewrite", { marked: $("marked").value.trim(), lang: $("lang").value.trim() });
  show(res, null);
});

fetch("/readyz").then(r => r.json()).then(d => {
  const ok = d.model === "ok";
  $("status").innerHTML = `<span class="dot" style="background:${ok ? "#1f7a3a" : "#b3261e"}"></span>service ${esc(d.status)} · model ${esc(d.model)} · generator ${esc(d.generator)} · replica ${esc(d.replica)}`;
}).catch(() => { $("status").innerHTML = `<span class="dot" style="background:#b3261e"></span>service not reachable`; });
</script>
</body>
</html>
"""
