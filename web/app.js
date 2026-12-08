"use strict";

const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const state = {conv: null, busy: false};

async function api(method, url, body) {
  const opts = {method, headers: {}};
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `HTTP ${res.status}`);
  return data;
}

// ---------- messages ----------
function bubble(cls, html) {
  $("#empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${cls}`;
  el.innerHTML = html;
  $("#log").appendChild(el);
  $("#log").scrollTop = $("#log").scrollHeight;
  return el;
}

function answerHtml(r) {
  const chips = [];
  if (r.provider) chips.push(`<span class="chip ${r.provider === "cloud" ? "cloud" : ""}" title="${esc(r.fallback_reason || "")}">${esc(r.provider)} · ${esc(r.model)}</span>`);
  if (r.fallback_reason) chips.push(`<span class="chip cloud" title="${esc(r.fallback_reason)}">fallback</span>`);
  (r.sources || []).forEach(s => chips.push(`<button type="button" class="chip" data-doc-id="${esc(s.doc_id)}" data-passage="${s.passage}" title="Inspect source · via ${esc((s.via || []).join(" + "))}">[${s.n}] ${esc(s.title)} #${s.passage}</button>`));
  if (r.context_tokens) chips.push(`<span class="chip" title="Context tokens before → after compression">ctx ${r.context_tokens.before}→${r.context_tokens.after}</span>`);
  if (r.seconds != null) chips.push(`<span class="chip">${r.seconds}s</span>`);
  chips.push(`<button type="button" class="chip" data-open-msg title="Open in content window">↗ Open</button>`);
  const steps = (r.steps || []).length ? `<details class="steps"><summary>${r.steps.length} tool step${r.steps.length > 1 ? "s" : ""}</summary><ul>${
    r.steps.map(s => `<li>${esc(s.tool)}(${esc(JSON.stringify(s.args))}) → ${esc(s.status)}: ${esc(s.result)}</li>`).join("")}</ul></details>` : "";
  const cards = (r.actions || []).map(a => `
    <div class="card" data-action="${esc(a.id)}">
      <b>PERMISSION NEEDED</b> · ${esc(a.title)}
      <ul>${(a.preview || []).map(p => `<li>${esc(p)}</li>`).join("")}</ul>
      <div class="row"><button type="button" class="btn small primary" data-allow="${esc(a.id)}">Allow</button>
      <button type="button" class="btn small" data-deny="${esc(a.id)}">Deny</button></div>
    </div>`).join("");
  const rate = r.message_id ? `<span class="rate" data-mid="${r.message_id}"><button type="button" data-rate="1" title="Good answer">👍</button>
    <button type="button" data-rate="-1" title="Wrong answer">👎</button></span>` : "";
  return `<div class="body">${esc(r.answer)}</div>${cards}${steps}<div class="meta">${chips.join("")}${rate}</div>`;
}

async function ask(question) {
  if (state.busy) return;
  state.busy = true; $("#send").disabled = true;
  bubble("user", esc(question));
  const wait = bubble("bot", `<span class="thinking">Thinking…</span>`);
  try {
    const sel = $("#model-select")?.value || "";
    const idx = sel.indexOf("::");
    const payload = {message: question, conversation_id: state.conv};
    if (idx > 0) { payload.provider = sel.slice(0, idx); payload.model = sel.slice(idx + 2); }
    const r = await api("POST", "/api/chat", payload);
    state.conv = r.conversation_id;
    wait.innerHTML = answerHtml(r);
    loadConversations();
  } catch (e) {
    wait.innerHTML = `<span class="error">${esc(e.message)}</span>`;
  } finally {
    state.busy = false; $("#send").disabled = false; $("#q").focus();
  }
}

$("#ask").addEventListener("submit", e => {
  e.preventDefault();
  const q = $("#q").value.trim();
  if (!q) return;
  $("#q").value = "";
  $("#q").style.height = "";
  ask(q);
});
$("#q").addEventListener("input", () => {
  const q = $("#q");
  q.style.height = "auto";
  q.style.height = `${Math.min(q.scrollHeight, 160)}px`;
});
$("#q").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask").requestSubmit(); }
});

// ---------- mobile drawer ----------
function setDrawer(open) {
  $("#side").classList.toggle("open", open);
  $("#scrim").hidden = !open;
  $("#menu-btn")?.setAttribute("aria-expanded", String(open));
}
$("#menu-btn")?.addEventListener("click", () => setDrawer(true));
$("#close-side")?.addEventListener("click", () => setDrawer(false));
$("#scrim")?.addEventListener("click", () => setDrawer(false));
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { setDrawer(false); closeCanvas(); }
});

// ---------- content window (ChatGPT Canvas style) ----------
function openCanvas(title, meta, htmlOrText, isHtml = false) {
  $("#canvas-title").textContent = title || "Content";
  $("#canvas-meta").textContent = meta || "";
  if (isHtml) $("#canvas-body").innerHTML = htmlOrText;
  else $("#canvas-body").textContent = htmlOrText || "";
  $("#canvas").hidden = false;
  document.body.classList.add("has-canvas");
}
function closeCanvas() {
  $("#canvas").hidden = true;
  document.body.classList.remove("has-canvas");
}
$("#canvas-close")?.addEventListener("click", closeCanvas);
$("#canvas-copy")?.addEventListener("click", async () => {
  const btn = $("#canvas-copy");
  await navigator.clipboard.writeText($("#canvas-body").innerText).catch(() => {});
  btn.textContent = "Copied ✓";
  setTimeout(() => { btn.textContent = "Copy"; }, 1400);
});
async function openDocumentInCanvas(docId, highlightPassage = null) {
  openCanvas("Loading…", "", "Fetching document…");
  try {
    const doc = await api("GET", `/api/documents/${encodeURIComponent(docId)}`);
    const html = (doc.passages || []).map(p => {
      const n = p.idx + 1;
      const active = highlightPassage === n ? " active" : "";
      return `<div class="passage-block${active}" data-p="${n}"><div class="passage-idx">Passage #${n}</div><div>${esc(p.text)}</div></div>`;
    }).join("");
    openCanvas(doc.title, `${doc.passages.length} passages · ${doc.chars.toLocaleString()} chars`, html, true);
    if (highlightPassage) {
      $("#canvas-body").querySelector(`[data-p="${highlightPassage}"]`)?.scrollIntoView({block: "center", behavior: "smooth"});
    }
  } catch (err) {
    openCanvas("Error", "", err.message);
  }
}

// Allow / Deny, and 👍 / 👎 (a 👎 asks for the right answer, which becomes a lesson)
$("#log").addEventListener("click", async e => {
  const t = e.target.closest("button");
  if (!t) return;
  if (t.dataset.allow || t.dataset.deny) {
    const id = t.dataset.allow || t.dataset.deny, card = t.closest(".card");
    card.querySelectorAll("button").forEach(b => b.disabled = true);
    try {
      const r = await api("POST", `/api/actions/${encodeURIComponent(id)}/${t.dataset.allow ? "allow" : "deny"}`);
      card.querySelector(".row").outerHTML = `<div>${t.dataset.allow ? "✓ Allowed" : "✕ Denied"}: ${esc(r.result)}</div>`;
    } catch (err) { card.insertAdjacentHTML("beforeend", `<div class="error">${esc(err.message)}</div>`); }
    return;
  }
  if (t.dataset.rate) {
    const box = t.closest(".rate"), mid = Number(box.dataset.mid), rating = Number(t.dataset.rate);
    box.querySelectorAll("button").forEach(b => b.classList.toggle("on", b === t));
    if (rating > 0) { api("POST", "/api/feedback", {message_id: mid, rating}).catch(() => {}); return; }
    if (!box.parentElement.querySelector(".correct")) {
      box.parentElement.insertAdjacentHTML("afterend", `<div class="correct"><input placeholder="What's the right answer? (optional, it becomes a lesson)">
        <button type="button" class="btn small" data-correct="${mid}">Save</button></div>`);
    }
    return;
  }
  if (t.dataset.correct) {
    const row = t.closest(".correct"), correction = row.querySelector("input").value.trim();
    await api("POST", "/api/feedback", {message_id: Number(t.dataset.correct), rating: -1, correction: correction || null}).catch(() => {});
    row.outerHTML = `<div class="meta">Thanks: ${correction ? "saved as a lesson for similar questions" : "noted"}.</div>`;
    return;
  }
  if (t.dataset.docId) {
    openDocumentInCanvas(t.dataset.docId, Number(t.dataset.passage) || null);
    return;
  }
  if ("openMsg" in t.dataset) {
    const msg = t.closest(".msg.bot");
    const body = msg?.querySelector(".body")?.textContent || "";
    const modelChip = msg?.querySelector(".meta .chip")?.textContent || "Assistant response";
    openCanvas("Assistant Response", modelChip, body);
  }
});

// ---------- conversations ----------
async function loadConversations() {
  const {conversations} = await api("GET", "/api/conversations").catch(() => ({conversations: []}));
  $("#convs").innerHTML = conversations.map(c => `<li data-conv="${esc(c.id)}" class="${c.id === state.conv ? "on" : ""}">
    <span title="${esc(c.title)}">${esc(c.title)}</span><button type="button" data-del-conv="${esc(c.id)}" title="Delete">×</button></li>`).join("");
}
$("#convs").addEventListener("click", async e => {
  const del = e.target.closest("[data-del-conv]");
  if (del) {
    try {
      await api("DELETE", `/api/conversations/${encodeURIComponent(del.dataset.delConv)}`);
      if (del.dataset.delConv === state.conv) newChat();
      return loadConversations();
    } catch (err) { alertInLog(err.message); return; }
  }
  const li = e.target.closest("[data-conv]");
  if (!li) return;
  state.conv = li.dataset.conv;
  const {messages} = await api("GET", `/api/conversations/${encodeURIComponent(state.conv)}`);
  $("#log").innerHTML = "";
  for (const m of messages) {
    if (m.role === "user") bubble("user", esc(m.content));
    else bubble("bot", answerHtml({...m.meta, actions: [], answer: m.content, message_id: m.id}));
  }
  loadConversations();
  setDrawer(false);
});
function newChat() {
  state.conv = null;
  $("#log").innerHTML = `<div id="empty" class="empty"><div class="wax-seal" aria-hidden="true">✦</div><h1>Ask about your documents</h1><p>A new conversation.</p></div>`;
  loadConversations();
  setDrawer(false);
}
$("#new-chat").addEventListener("click", newChat);

// ---------- documents ----------
async function loadDocs() {
  const {documents} = await api("GET", "/api/documents").catch(() => ({documents: []}));
  $("#docs").innerHTML = documents.map(d => `<li data-doc="${esc(d.id)}"><span title="${esc(d.title)}">${esc(d.title)} <small>· ${d.passages}</small></span>
    <button type="button" data-del-doc="${esc(d.id)}" title="Remove">×</button></li>`).join("") || `<li><span>No documents yet</span></li>`;
}
$("#docs").addEventListener("click", async e => {
  const del = e.target.closest("[data-del-doc]");
  if (del) {
    try { await api("DELETE", `/api/documents/${encodeURIComponent(del.dataset.delDoc)}`); loadDocs(); }
    catch (err) { alertInLog(err.message); }
    return;
  }
  const li = e.target.closest("[data-doc]");
  if (li) {
    setDrawer(false);
    openDocumentInCanvas(li.dataset.doc);
  }
});
$("#file").addEventListener("change", async () => {
  const f = $("#file").files[0];
  if (!f) return;
  const form = new FormData(); form.append("file", f);
  try { await api("POST", "/api/documents/upload", form); } catch (e) { alertInLog(e.message); }
  $("#file").value = ""; loadDocs(); loadStatus();
});
$("#doc-add").addEventListener("click", async () => {
  const title = $("#doc-title").value.trim(), text = $("#doc-text").value.trim();
  if (!title || !text) return;
  try { await api("POST", "/api/documents/text", {title, text}); $("#doc-title").value = ""; $("#doc-text").value = ""; }
  catch (e) { alertInLog(e.message); }
  loadDocs(); loadStatus();
});
$("#web-add").addEventListener("click", async () => {
  const url = $("#web-url").value.trim(), max_pages = Number($("#web-pages").value) || 5;
  if (!url) return;
  const btn = $("#web-add"); btn.disabled = true;
  $("#web-note").textContent = `Fetching up to ${max_pages} page${max_pages > 1 ? "s" : ""}… (this site only, robots.txt obeyed)`;
  try {
    const r = await api("POST", "/api/documents/web", {url, max_pages, depth: max_pages > 1 ? 1 : 0});
    $("#web-note").textContent = `Added ${r.pages} page${r.pages > 1 ? "s" : ""}.`;
    $("#web-url").value = "";
  } catch (e) { $("#web-note").textContent = e.message; }
  btn.disabled = false; loadDocs(); loadStatus();
});
function alertInLog(text) { bubble("bot", `<span class="error">${esc(text)}</span>`); }

// ---------- status ----------
async function loadStatus() {
  try {
    const s = await api("GET", "/api/status");
    const primary = s.providers[0], fallback = s.providers[1];
    const text = primary?.up ? `${primary.provider} ✓ ${primary.model}` : fallback?.up ? `${fallback.provider} only` : "no model";
    const cls = "status " + (primary?.up || fallback?.up ? "ok" : "bad");
    const tip = s.providers.map(p => `${p.provider}: ${p.model} ${p.up ? "up" : "down"}`).join("\n");
    for (const el of [$("#status"), $("#status-mobile")]) {
      if (!el) continue;
      el.textContent = text;
      el.className = cls;
      el.title = tip;
    }
  } catch { /* the page still works; status is informational */ }
}

async function loadModels() {
  const sel = $("#model-select");
  if (!sel) return;
  try {
    const {models} = await api("GET", "/api/models");
    if (!models.length) { sel.hidden = true; return; }
    sel.hidden = false;
    sel.innerHTML = models.map(m => {
      const val = `${m.provider}::${m.model}`;
      return `<option value="${esc(val)}">${esc(m.model)} · ${esc(m.provider)}${m.up ? "" : " (down)"}</option>`;
    }).join("");
    const saved = localStorage.getItem("ai_model");
    const def = models.find(m => m.default) || models[0];
    const target = saved && models.some(m => `${m.provider}::${m.model}` === saved) ? saved : `${def.provider}::${def.model}`;
    sel.value = target;
  } catch { /* keep existing options */ }
}
$("#model-select")?.addEventListener("change", e => localStorage.setItem("ai_model", e.target.value));

loadConversations(); loadDocs(); loadStatus(); loadModels();
setInterval(loadStatus, 60000);
