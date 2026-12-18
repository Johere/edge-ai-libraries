// SPDX-FileCopyrightText: (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Video memory dashboard (served by the service at /dashboard/). Inspector: memory list, timeline graph of one
// memory with clickable nodes, the memory as text pages, zip download, and how a question is indexed
// by the Memory Query API (units -> contract -> graph-ops). Workbench: construct, jobs (progress, cancel, resume,
// events) and memories (pin, delete, download).
"use strict";

const API = "../v1";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const dur = (s) => (s == null ? "unknown" : s >= 60 ? `${Math.floor(s / 60)} min ${(s % 60).toFixed(1)} s` : `${(+s).toFixed(1)} s`);

let memories = [];
let current = null;           // memory id shown
let state = null;             // its state (GET .../state)
let idx = null;               // lookups over the state
let highlight = null;         // {entities, events, spans} from the last query
let focus = null;             // clicked node "kind:id"
let pages = null;             // memory text pages [[path, text]]
let captions = null;          // chunk captions (GET .../captions)
const selected = new Set();   // ticked for download

async function call(method, path, body) {
  const r = await fetch(`${API}/${path}`, { method, headers: body ? { "Content-Type": "application/json" } : {},
                                             body: body ? JSON.stringify(body) : undefined });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status} ${data.detail?.details || data.detail?.error_message || JSON.stringify(data.detail || "")}`);
  return data;
}

// ------------------------------------------------------------------ sidebar
async function loadList() {
  try {
    const d = await call("GET", "memory");
    memories = d.memories.filter((m) => m.complete).sort((a, b) => (b.last_access || 0) - (a.last_access || 0));
    $("service").textContent = `CONNECTED · ${memories.length} MEMORIES`;
    $("service").classList.remove("down");
    $("list-status").textContent = memories.length ? "" :
      "No memories yet: construct one (POST /v1/memory) or import some (scripts/helpers/import_memories.py).";
  } catch (e) {
    $("service").textContent = "SERVICE UNREACHABLE";
    $("service").classList.add("down");
    $("list-status").textContent = e.message;
  }
  renderList();
}

const matches = (m) => { const q = $("filter").value.trim().toLowerCase();
  return !q || m.memory_id.toLowerCase().includes(q) || (m.video_name || "").toLowerCase().includes(q); };

function renderList() {
  const shown = memories.filter(matches);
  $("count").textContent = `${shown.length}/${memories.length}`;
  $("memories").innerHTML = shown.map((m) => {
    const b = m.bundle || {};
    const stats = [m.video_duration ? mmss(m.video_duration) : null, b.events != null ? `${b.events} events` : null,
                   b.entities != null ? `${b.entities} entities` : null].filter(Boolean).join(" · ");
    const tags = [m.source && m.source !== "construct" ? m.source : null, m.pinned ? "pinned" : null].filter(Boolean).join(" · ");
    return `<div class="memory ${m.memory_id === current ? "selected" : ""}" data-id="${esc(m.memory_id)}">
      <input type="checkbox" ${selected.has(m.memory_id) ? "checked" : ""} aria-label="select for download">
      <div><strong>${esc(m.video_name || m.memory_id)}</strong><small>${esc(m.memory_id)}</small>
      <small class="stats">${esc(stats)}${tags ? " · " + esc(tags) : ""}</small></div></div>`;
  }).join("");
  $("select-all").checked = shown.length > 0 && shown.every((m) => selected.has(m.memory_id));
  $("download-selected").disabled = selected.size === 0;
  $("download-selected").textContent = selected.size ? `Download ${selected.size} ↓` : "Download ↓";
}

function download(ids) {
  const a = document.createElement("a");
  a.href = `${API}/memory/export?` + ids.map((i) => `ids=${encodeURIComponent(i)}`).join("&");
  a.click();
}

// ------------------------------------------------------------------ one memory
async function show(memoryId) {
  current = memoryId;
  state = idx = highlight = focus = pages = captions = null;
  renderList();
  const m = memories.find((x) => x.memory_id === memoryId) || {};
  $("title").textContent = m.video_name || memoryId;
  $("path").textContent = `${memoryId}   ·   ${m.video && m.video !== "none" ? m.video : "text-only memory (no video)"}`;
  $("badge").textContent = [m.source || "construct", m.profile ? `profile ${m.profile}` : null].filter(Boolean).join(" · ");
  $("stats").innerHTML = '<span class="hint">Loading…</span>';
  $("card").hidden = true;
  $("qa-send").disabled = true;
  $("qa-steps").innerHTML = "";
  try {
    const s = await call("GET", `memory/${encodeURIComponent(memoryId)}/state`);
    if (current !== memoryId) return;
    state = s;
    idx = index(s);
    renderStats(m, s);
    renderCard(m, s);
    draw(true);
    if (!$("text-panel").hidden) showText();
    $("download-svg").disabled = $("download-one").disabled = false;
    $("qa-send").disabled = false;
    $("qa-status").textContent = "Ready.";
  } catch (e) {
    $("stats").innerHTML = `<span class="hint">${esc(e.message)}</span>`;
  }
}

function index(s) {
  const ent = Object.fromEntries(s.entities.map((e) => [e.id, e]));
  const ev = Object.fromEntries(s.events.map((e) => [e.id, e]));
  const sc = Object.fromEntries(s.scenes.map((e) => [e.id, e]));
  const ch = Object.fromEntries(s.chapters.map((e) => [e.id, e]));
  const evOf = {};                                  // entity id -> [[event id, role]]
  for (const e of s.events) for (const [role, ids] of roles(e)) for (const id of ids) (evOf[id] = evOf[id] || []).push([e.id, role]);
  const causes = {};                                // event id -> events it caused
  for (const e of s.events) for (const b of e.because || []) (causes[b] = causes[b] || []).push(e.id);
  return { ent, ev, sc, ch, evOf, causes };
}
const roles = (e) => [["who", e.who || []], ["with", e.with || []], ["where", e.where ? [e.where] : []]];

const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString() : null);

function renderCard(m, s) {
  // the video, the build that produced the memory (models, configuration, time) and its size
  const fp = m.fingerprint || {};
  const video = m.video && m.video !== "none" ? m.video : null;
  const groups = [
    ["Video", [["file", video || "none (text-only memory)"], ["duration", m.video_duration ? `${dur(m.video_duration)} (${mmss(m.video_duration)})` : null],
               ["format", fp.width ? `${fp.width}×${fp.height} · ${(+fp.fps).toFixed(2)} fps · ${fp.num_frames.toLocaleString()} frames` : null],
               ["subtitles", fp.subtitles ? `${fp.subtitles} entries` : null], ["content hash", m.video_hash]]],
    ["Memory", [["memory id", m.memory_id], ["profile", m.profile ? m.profile : null],
                ["source", { construct: "built from the video", subtitles: "built from subtitles", import: "imported" }[m.source] || m.source],
                ["chunking", Object.entries(m.chunking || {}).map(([k, v]) => `${k}=${v}`).join(" · ") || null],
                ["captions", m.stages?.caption?.chunks != null ? `${m.stages.caption.chunks} chunks` : null]]],
    ["Models", [["captions / frames (VLM)", m.models?.vlm], ["phases (LLM)", m.models?.llm],
                ["usage", m.usage?.tok_in != null ? `${m.usage.tok_in.toLocaleString()} in · ${(m.usage.tok_out || 0).toLocaleString()} out · ${m.usage.llm_calls} calls` : null]]],
    ["Time", [["created", when(m.created_at)], ["completed", when(m.completed_at)], ["build", m.build_seconds != null ? dur(m.build_seconds) : null],
              ["last used", when(m.last_access)], ["size", m.size_bytes ? `${(m.size_bytes / 1024 / 1024).toFixed(1)} MB` : null],
              ["pinned", m.pinned ? "yes" : null]]],
  ];
  $("overview").textContent = s.overview || m.overview || "No overview.";
  $("card-grid").innerHTML = groups.map(([title, rows]) => {
    const body = rows.filter(([, v]) => v != null && v !== "").map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
    return body ? `<div class="card-group"><h3>${esc(title)}</h3><dl>${body}</dl></div>` : "";
  }).join("");
  $("card").hidden = false;
}

function renderStats(m, s) {
  const st = m.stages || {}, u = m.usage || {};
  const chips = [
    [m.video_duration ? dur(m.video_duration) : "—", "video"],
    [s.chapters.length, "chapters"], [s.scenes.length, "scenes"], [s.events.length, "events"],
    [s.entities.length, "entities"], [s.relations.length, "relations"],
    [st.caption?.chunks ?? "—", m.chunking?.chunk_duration ? `captions · ${m.chunking.chunk_duration}s` : "captions"],
  ];
  $("stats").innerHTML = chips.filter(([v]) => v !== "—")       // imported memories have no build record
    .map(([v, k]) => `<span class="chip"><b>${esc(v)}</b>${esc(k)}</span>`).join("");
}

// ------------------------------------------------------------------ graph
// Chapters and scenes on a time axis, events on three staggered rows, entities in lanes by kind
// (at the median time of their events), edges event -> entity by role, because arcs between events,
// relation arcs between entities. Every node is a <g class="node" data-node="kind:id">.
const ROLE = { who: "#3b82f6", with: "#94a3b8", where: "#22c55e" };
const KIND_LANE = { person: 0, animal: 0, group: 0, place: 1 };
const KIND_COLOR = { person: "#3182ce", animal: "#3182ce", group: "#3182ce", place: "#38a169", object: "#718096",
                     vehicle: "#718096", text: "#805ad5", other: "#a0aec0" };
const PAL = ["#fde2b8", "#c9e4f5", "#d7ecd2", "#ecd5f0", "#f6d0cf", "#e9e4c8", "#cfe8e5", "#e3d9ec"];
const GOLD = "#e5a80e";

function gold() {
  // query evidence, plus the clicked node and its direct neighbours
  const g = { entities: new Set(highlight?.entities || []), events: new Set(highlight?.events || []),
              scenes: new Set(), chapters: new Set(), spans: highlight?.spans || [] };
  if (focus) {
    const [k, id] = focus.split(":");
    if (k === "entity") { g.entities.add(id); for (const [e] of idx.evOf[id] || []) g.events.add(e); }
    if (k === "event") { g.events.add(id); const e = idx.ev[id]; for (const [, ids] of roles(e)) ids.forEach((x) => g.entities.add(x));
                         (e.because || []).forEach((x) => g.events.add(x)); (idx.causes[id] || []).forEach((x) => g.events.add(x)); }
    if (k === "scene") { g.scenes.add(id); for (const e of state.events) if (e.scene === id) g.events.add(e.id); }
    if (k === "chapter") { g.chapters.add(id); const sc = state.scenes.filter((z) => z.chapter === id);
                           if (sc.length) g.band = [Math.min(...sc.map((z) => z.start)), Math.max(...sc.map((z) => z.end))]; }
    if (k === "scene") { const z = idx.sc[id]; g.band = [z.start, z.end]; }
  }
  return g;
}

function renderGraph(s, title) {
  const hl = gold();
  const T = Math.max(1, s.duration || Math.max(0, ...s.scenes.map((x) => x.end)));
  const L = 120, R = 40, W = Math.round(Math.min(4200, Math.max(1500, (T / 60) * 26))), H = 640;
  const x = (t) => L + (t / T) * (W - L - R);
  const out = [];
  const text = (tx, ty, str, attrs = "") => out.push(`<text x="${tx.toFixed(1)}" y="${ty}" ${attrs}>${esc(str)}</text>`);
  const clip = (str, px, size) => { const n = Math.floor(px / (size * 0.55)); return n < 4 ? "" : str.length <= n ? str : str.slice(0, n - 1) + "…"; };

  text(W / 2, 26, `${title} — ${s.chapters.length} chapters, ${s.scenes.length} scenes, ${s.events.length} events, ${s.entities.length} entities, ${s.relations.length} relations`,
       'text-anchor="middle" font-size="13" fill="#1f2937"');
  for (const [lab, y] of [["chapters", 62], ["scenes", 104], ["events", 182], ["people / animals", 340], ["places", 440], ["objects / text", 540]])
    text(L - 12, y, lab, 'text-anchor="end" font-size="11" font-style="italic" fill="#555"');
  // query evidence: selected clip spans as gold bands behind everything
  for (const [a, b] of hl.spans)
    out.push(`<rect x="${x(a)}" y="44" width="${Math.max(2, x(b) - x(a))}" height="${H - 60}" fill="${GOLD}" opacity=".13"/>`);
  if (hl.band)                                   // time range of the clicked chapter / scene
    out.push(`<rect x="${x(hl.band[0])}" y="44" width="${Math.max(2, x(hl.band[1]) - x(hl.band[0]))}" height="${H - 60}" fill="#3b82f6" opacity=".06"/>`);

  s.chapters.forEach((c, i) => {
    const sc = s.scenes.filter((z) => z.chapter === c.id);
    if (!sc.length) return;
    const a = Math.min(...sc.map((z) => z.start)), b = Math.max(...sc.map((z) => z.end)), on = hl.chapters.has(c.id);
    out.push(`<g class="node" data-node="chapter:${esc(c.id)}"><rect x="${x(a) + (on ? 1.5 : 0)}" y="${on ? 45.5 : 44}" width="${Math.max(1, x(b) - x(a) - (on ? 3 : 0))}" height="${on ? 31 : 34}"
      fill="${PAL[i % PAL.length]}" stroke="${on ? GOLD : "#555"}" stroke-width="${on ? 3 : .8}"/>
      <text x="${((x(a) + x(b)) / 2).toFixed(1)}" y="65" text-anchor="middle" font-size="11">${esc(clip(c.title, x(b) - x(a) - 6, 11))}</text></g>`);
  });
  [...s.scenes].sort((a, b) => a.start - b.start).forEach((z, i) => {
    const on = hl.scenes.has(z.id);
    out.push(`<g class="node" data-node="scene:${esc(z.id)}"><rect x="${x(z.start)}" y="90" width="${Math.max(1, x(z.end) - x(z.start))}" height="26"
      fill="${i % 2 ? "#f4f4f4" : "#e2e2e2"}" stroke="${on ? GOLD : "#999"}" stroke-width="${on ? 2.5 : .5}"/>
      <text x="${((x(z.start) + x(z.end)) / 2).toFixed(1)}" y="107" text-anchor="middle" font-size="8">${esc(clip(z.title, x(z.end) - x(z.start) - 4, 8))}</text></g>`);
  });
  const step = T <= 5400 ? 300 : 600;
  for (let t = 0; t <= T; t += step) {
    out.push(`<line x1="${x(t)}" x2="${x(t)}" y1="122" y2="128" stroke="#666"/>`);
    text(x(t), 140, mmss(t), 'text-anchor="middle" font-size="9" fill="#666"');
  }
  // positions
  const evs = [...s.events].sort((a, b) => a.start - b.start);
  const evXY = {};
  evs.forEach((e, i) => { evXY[e.id] = [x((e.start + e.end) / 2), 166 + 22 * (i % 3)]; });
  const times = {}, refs = {};
  for (const e of evs) for (const [, ids] of roles(e)) for (const id of ids) { (times[id] = times[id] || []).push((e.start + e.end) / 2); refs[id] = (refs[id] || 0) + 1; }
  const lanes = [[], [], []];
  for (const e of s.entities) {
    const ts = (times[e.id] || [T / 2]).sort((a, b) => a - b);
    lanes[KIND_LANE[e.kind] ?? 2].push([x(ts[Math.floor(ts.length / 2)]), e]);
  }
  const entXY = {};
  lanes.forEach((items, lane) => {
    items.sort((a, b) => a[0] - b[0]);
    // near its time, at least `gap` apart: push right, then pull back from the right edge
    const gap = Math.min(90, (W - L - R) / Math.max(1, items.length));
    const xs = items.map((it) => it[0]);
    for (let k = 1; k < xs.length; k++) xs[k] = Math.max(xs[k], xs[k - 1] + gap);
    for (let k = xs.length - 1; k >= 0; k--) xs[k] = Math.min(xs[k], k === xs.length - 1 ? W - R : xs[k + 1] - gap);
    items.forEach(([, e], k) => { entXY[e.id] = [Math.max(L, xs[k]), 340 + 100 * lane + 16 * (k % 2)]; });
  });
  // edges (emphasised when both ends are gold)
  const anyGold = hl.entities.size + hl.events.size > 0;
  for (const e of evs) for (const [role, ids] of roles(e)) for (const id of ids) if (entXY[id]) {
    const on = hl.events.has(e.id) && hl.entities.has(id);
    const [x0, y0] = evXY[e.id], [x1, y1] = entXY[id];
    out.push(`<line x1="${x0.toFixed(1)}" y1="${y0}" x2="${x1.toFixed(1)}" y2="${y1}" stroke="${ROLE[role]}" stroke-width="${on ? 1.4 : .5}" opacity="${on ? .9 : anyGold ? .12 : .35}"/>`);
  }
  for (const e of evs) for (const b of e.because || []) if (evXY[b]) {
    const [x0, y0] = evXY[b], [x1, y1] = evXY[e.id];
    out.push(`<path d="M${x0},${y0} Q${(x0 + x1) / 2},${Math.min(y0, y1) - 30 - Math.abs(x1 - x0) / 6} ${x1},${y1}" fill="none" stroke="#ea580c" stroke-width="1"/>`);
  }
  for (const r of s.relations) if (entXY[r.src] && entXY[r.dst]) {
    const [x0, y0] = entXY[r.src], [x1, y1] = entXY[r.dst], cy = Math.max(y0, y1) + 40;
    out.push(`<path d="M${x0},${y0} Q${(x0 + x1) / 2},${cy} ${x1},${y1}" fill="none" stroke="#dc2626" stroke-width="1.2" opacity="${anyGold ? .4 : 1}"/>`);
    if (s.relations.length <= 8) text((x0 + x1) / 2, (Math.max(y0, y1) + cy) / 2 + 12, r.label, 'text-anchor="middle" font-size="9" fill="#dc2626"');
  }
  // nodes
  for (const e of evs) {
    const [px, py] = evXY[e.id], on = hl.events.has(e.id);
    out.push(`<g class="node" data-node="event:${esc(e.id)}">
      <line x1="${x(e.start).toFixed(1)}" x2="${Math.max(x(e.end), x(e.start) + 1).toFixed(1)}" y1="${py}" y2="${py}" stroke="${on ? GOLD : "#d69e2e"}" stroke-width="${on ? 3 : 1.5}" opacity="${on ? 1 : .7}"/>
      <circle cx="${px.toFixed(1)}" cy="${py}" r="${on ? 5.5 : 3}" fill="${on ? "#ffca55" : "#b7791f"}" stroke="${on ? GOLD : "none"}" stroke-width="2"/>
      <circle cx="${px.toFixed(1)}" cy="${py}" r="8" fill="transparent"/></g>`);
  }
  for (const e of s.entities) {
    const [px, py] = entXY[e.id], n = refs[e.id] || 0, on = hl.entities.has(e.id);
    const r = 4 + 2.2 * Math.sqrt(Math.min(40, n));
    out.push(`<g class="node" data-node="entity:${esc(e.id)}">
      <circle cx="${px.toFixed(1)}" cy="${py}" r="${(on ? r * 1.35 : r).toFixed(1)}" fill="${KIND_COLOR[e.kind] || "#a0aec0"}"
        stroke="${on ? GOLD : "#fff"}" stroke-width="${on ? 3 : 1}"/>
      <text x="${px.toFixed(1)}" y="${py + r + 13}" text-anchor="middle" font-size="9" fill="#1f2937" font-weight="${on ? 700 : 400}">${esc(clip(e.name, 160, 9))} (${n})</text></g>`);
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Inter, system-ui, sans-serif">
    <rect width="${W}" height="${H}" fill="#fff"/>${out.join("")}</svg>`;
}

function draw(refit) {
  if (!state) return;
  $("graph").innerHTML = renderGraph(state, current);
  $("graph").hidden = false;
  $("empty").hidden = true;
  refit ? fit() : apply();
  renderDetail();
}

// ------------------------------------------------------------------ node details
const link = (k, id, label) => `<a href="#" data-node="${k}:${esc(id)}">${esc(label)}</a>`;
const entLink = (id) => idx.ent[id] ? link("entity", id, idx.ent[id].name) : esc(id);
const evLink = (id) => idx.ev[id] ? link("event", id, `${mmss(idx.ev[id].start)} ${idx.ev[id].text.slice(0, 70)}${idx.ev[id].text.length > 70 ? "…" : ""}`) : esc(id);
const row = (k, v) => (v == null || v === "" || (Array.isArray(v) && !v.length)) ? "" : `<dt>${esc(k)}</dt><dd>${Array.isArray(v) ? v.join("<br>") : v}</dd>`;

function renderDetail() {
  const box = $("detail");
  if (!focus || !idx) { box.hidden = true; return; }
  const [k, id] = focus.split(":");
  let head = "", body = "";
  if (k === "event") {
    const e = idx.ev[id];
    head = `Event ${esc(id)} · ${mmss(e.start)}–${mmss(e.end)}`;
    body = `<p>${esc(e.text)}</p><dl>${row("scene", link("scene", e.scene, idx.sc[e.scene]?.title || e.scene))}
      ${row("who", (e.who || []).map(entLink))}${row("with", (e.with || []).map(entLink))}${row("where", e.where ? entLink(e.where) : "")}
      ${row("on-screen text", (e.on_screen_text || []).map(esc))}${row("count", (e.count || []).map(esc))}
      ${row("caption words", (e.mentions || []).map((m) => `${entLink(m.id)}: “${esc(m.as)}”`))}
      ${row("because", (e.because || []).map(evLink))}${row("leads to", (idx.causes[id] || []).map(evLink))}</dl>`;
  } else if (k === "entity") {
    const e = idx.ent[id], evs = idx.evOf[id] || [];
    head = `${esc(e.name)} · ${esc(e.kind)}`;
    const rels = state.relations.filter((r) => r.src === id || r.dst === id)
      .map((r) => `${entLink(r.src)} ${esc(r.label)} ${entLink(r.dst)}`);
    body = `<dl>${row("id", esc(id))}${row("identity", esc(e.identity))}${row("name source", esc(e.name_source))}
      ${row("appearance", esc(e.appearance))}${row("role", esc(e.role))}${row("aliases", (e.aliases || []).map(esc))}
      ${row("described as", (e.descriptors || []).map((d) => `${mmss(d.start)}–${mmss(d.end)} ${esc(d.text)}`))}
      ${row("wardrobe", (e.wardrobe || []).map((d) => `${mmss(d.start)}–${mmss(d.end)} ${esc(d.text)}`))}
      ${row("relations", rels)}${row(`events (${evs.length})`, evs.slice(0, 60).map(([ev, role]) => `<span class="role">${role}</span> ${evLink(ev)}`))}</dl>`;
  } else if (k === "scene") {
    const z = idx.sc[id], evs = state.events.filter((e) => e.scene === id);
    head = `Scene ${esc(id)} · ${mmss(z.start)}–${mmss(z.end)}`;
    body = `<p><b>${esc(z.title)}</b></p><p>${esc(z.summary)}</p><dl>${row("chapter", link("chapter", z.chapter, idx.ch[z.chapter]?.title || z.chapter))}
      ${row("place", z.place ? entLink(z.place) : esc(z.place_text))}${row("present", (z.present || []).map(entLink))}
      ${row(`events (${evs.length})`, evs.map((e) => evLink(e.id)))}</dl>`;
  } else if (k === "chapter") {
    const c = idx.ch[id], sc = state.scenes.filter((z) => z.chapter === id);
    head = `Chapter ${esc(id)}`;
    body = `<p><b>${esc(c.title)}</b></p><p>${esc(c.summary)}</p><dl>${row(`scenes (${sc.length})`,
      sc.map((z) => link("scene", z.id, `${mmss(z.start)} ${z.title}`)))}</dl>`;
  }
  box.innerHTML = `<div class="detail-head"><span>${head}</span><button id="detail-close" aria-label="Close">✕</button></div><div class="detail-body">${body}</div>`;
  box.hidden = false;
}

// ------------------------------------------------------------------ index a question
async function runIndex(ev) {
  ev.preventDefault();
  if (!current) return;
  const mid = encodeURIComponent(current);
  const question = $("qa-question").value.trim();
  const options = $("qa-options").value.split("\n").map((s) => s.trim()).filter(Boolean);
  const steps = $("qa-steps");
  steps.innerHTML = "";
  $("qa-send").disabled = true;
  $("qa-status").classList.remove("error");
  $("qa-state").textContent = "running";
  const step = async (n, method, path, body, summarize) => {
    $("qa-status").textContent = `Step ${n}: ${method} ${path}…`;
    const t0 = performance.now();
    const res = await call(method, path, body);
    const el = document.createElement("details");
    el.className = "step";
    const shown = path.replace(mid, "{id}");
    let resText = JSON.stringify(res, null, 2);
    if (resText.length > 20000) resText = resText.slice(0, 20000) + "\n… (truncated)";
    el.innerHTML = `<summary><span class="name">${n} · ${esc(method)} ${esc(shown)}</span><span>${esc(summarize(res))}</span>
      <span class="took">${((performance.now() - t0) / 1000).toFixed(1)} s</span></summary>
      <div class="io"><div><h4>request</h4><pre>${esc(body ? JSON.stringify(body, null, 2) : `${method} /v1/${shown}`)}</pre></div>
      <div><h4>response</h4><pre>${esc(resText)}</pre></div></div>`;
    steps.appendChild(el);
    return res;
  };
  try {
    const opts = options.length ? options : undefined;
    const units = await step(1, "GET", `memory/${mid}/units`, null,
      (r) => `${r.units.length} units, each with text${r.units.some((u) => u.frame_times.length) ? " and 8 frame times" : ""} to embed`);
    const c = await step(2, "POST", `memory/${mid}/query/contract`, { question, options: opts }, (r) => {
      const k = r.contract || {};
      return `target ${k.target || "?"} · anchors ${[...new Set((k.anchors || []).map((a) => a.entity || a.desc))].join(", ") || "none"} · ` +
             `constraint ${k.constraint || "none"} · ${r.ops.length} graph operators${r.contract_error ? " · " + r.contract_error : ""}`;
    });
    const ops = await step(3, "POST", `memory/${mid}/query/graph-ops`, { ops: c.ops },
      (r) => Object.entries(r.results).map(([k, v]) => `${k}: ${v.units.length} units`).join(" · ") || "no operators");
    // evidence on the graph: anchor entities (and their events), on-screen text hits, explicit time windows
    const anchors = [...new Set(((c.contract || {}).anchors || []).map((a) => a.entity).filter((e) => e && idx.ent[e]))];
    const evs = new Set(ops.results.ocr?.events || []);
    for (const a of anchors) for (const [e] of idx.evOf[a] || []) evs.add(e);
    highlight = { entities: anchors, events: [...evs], spans: c.times || [] };
    if ($("qa-highlight").checked) { focus = null; draw(false); }
    $("legend").textContent = `Gold = indexed question: ${anchors.length} anchor entities, ${evs.size} events` +
      (c.times.length ? `, ${c.times.length} time windows (bands)` : "");
    $("qa-status").textContent = "Done — open a step to see its request and response.";
    $("qa-state").textContent = "done";
  } catch (e) {
    $("qa-status").textContent = e.message;
    $("qa-status").classList.add("error");
    $("qa-state").textContent = "failed";
  } finally {
    $("qa-send").disabled = false;
  }
}

// ------------------------------------------------------------------ memory text (OKF pages, built from the state)
function buildPages(s, caps) {
  const ent = (id) => idx.ent[id]?.name || id;
  const span = (a, b) => `${mmss(a)}–${mmss(b)}`;
  const out = [];
  const lines = [`# ${current}`, "", s.overview || "", "", "## Chapters"];
  for (const c of s.chapters) {
    const sc = s.scenes.filter((z) => z.chapter === c.id).sort((a, b) => a.start - b.start);
    if (sc.length) lines.push(`- ${c.id} ${c.title} (${span(sc[0].start, sc[sc.length - 1].end)})`);
    for (const z of sc) lines.push(`  - [${z.title}](timeline/${c.id}/${z.id}.md) ${span(z.start, z.end)}`);
  }
  lines.push("", "## Entities");
  for (const e of s.entities) lines.push(`- [${e.name}](entities/${e.id}.md) — ${e.kind}, ${(idx.evOf[e.id] || []).length} events`);
  out.push(["index.md", lines.join("\n")]);
  for (const z of [...s.scenes].sort((a, b) => a.start - b.start)) {
    const l = [`# ${z.title}`, "", `- chapter: ${idx.ch[z.chapter]?.title || z.chapter}`, `- span: ${span(z.start, z.end)}`];
    if (z.place || z.place_text) l.push(`- place: ${z.place ? ent(z.place) : z.place_text}`);
    if ((z.present || []).length) l.push(`- present: ${z.present.map(ent).join(", ")}`);
    l.push("", "## Summary", "", z.summary || "", "", "## Events", "");
    for (const e of s.events.filter((x) => x.scene === z.id).sort((a, b) => a.start - b.start)) {
      l.push(`- \`#${e.id}\` ${span(e.start, e.end)} ${e.text}`);
      for (const [role, ids] of roles(e)) if (ids.length) l.push(`  ${role[0].toUpperCase() + role.slice(1)}: ${ids.map(ent).join(", ")}`);
      if ((e.on_screen_text || []).length) l.push(`  Text: ${e.on_screen_text.join(" | ")}`);
      if ((e.count || []).length) l.push(`  Count: ${e.count.join(" | ")}`);
      if ((e.because || []).length) l.push(`  Because: ${e.because.map((b) => "#" + b).join(", ")}`);
    }
    out.push([`timeline/${z.chapter}/${z.id}.md`, l.join("\n")]);
  }
  for (const e of s.entities) {
    const l = [`# ${e.name}`, "", `- kind: ${e.kind}`];
    if ((e.aliases || []).length) l.push(`- aliases: ${e.aliases.join(", ")}`);
    if (e.role) l.push(`- role: ${e.role}`);
    if (e.name_source) l.push(`- name source: ${e.name_source}`);
    l.push("", "## Identity", "", e.identity || "", "", "## Appearance", "", e.appearance || "");
    if ((e.wardrobe || []).length) l.push("", "## Wardrobe", "", ...e.wardrobe.map((w) => `- ${span(w.start, w.end)} ${w.text}`));
    if ((e.descriptors || []).length) l.push("", "## Described as", "", ...e.descriptors.map((d) => `- ${span(d.start, d.end)} ${d.text}`));
    const rels = s.relations.filter((r) => r.src === e.id || r.dst === e.id);
    if (rels.length) l.push("", "## Relations", "", ...rels.map((r) => `- ${ent(r.src)} ${r.label} ${ent(r.dst)} (evidence ${r.evidence.map((x) => "#" + x).join(", ")})`));
    l.push("", "## Events", "", ...(idx.evOf[e.id] || []).map(([id, role]) => `- ${span(idx.ev[id].start, idx.ev[id].end)} (${role}) ${idx.ev[id].text}`));
    out.push([`entities/${e.id}.md`, l.join("\n")]);
  }
  if (caps && caps.length)
    out.push(["captions.md", ["# Chunk captions", "", ...caps.map((c) => `## c${c.chunk_id} ${span(c.start, c.end)}\n\n${c.text}\n`)].join("\n")]);
  return out;
}

async function showText() {
  if (!state) return;
  if (!captions) {
    captions = [];
    let since = -1;
    try {
      for (;;) {
        const p = await call("GET", `memory/${encodeURIComponent(current)}/captions?since=${since}&limit=2000`);
        captions.push(...p.captions);
        if (p.next_since == null) break;
        since = p.next_since;
      }
    } catch (e) { /* imported memories have no captions */ }
  }
  pages = buildPages(state, captions);
  const keep = $("page").value;
  $("page").innerHTML = `<option value="*">All pages (merged)</option>` + pages.map(([p], i) => `<option value="${i}">${esc(p)}</option>`).join("");
  if ([...$("page").options].some((o) => o.value === keep)) $("page").value = keep;
  $("page-count").textContent = `${pages.length} pages`;
  renderPage();
}

function renderPage() {
  if (!pages) return;
  const v = $("page").value;
  $("raw-text").textContent = v === "*" ? pages.map(([p, t]) => `<!-- ${p} -->\n${t}`).join("\n\n") : pages[+v][1];
  $("raw-text").scrollTop = 0;
}

function setTab(text) {
  $("graph-tab").classList.toggle("active", !text);
  $("text-tab").classList.toggle("active", text);
  $("graph-panel").hidden = text;
  $("text-panel").hidden = !text;
  if (text) showText(); else fit();
}

// ------------------------------------------------------------------ zoom / pan
let view = { k: 1, tx: 0, ty: 0 };
const svgSize = () => { const s = $("graph").querySelector("svg"); return s ? [s.width.baseVal.value, s.height.baseVal.value] : null; };
function apply() {
  $("graph").style.transform = `translate(${view.tx}px, ${view.ty}px) scale(${view.k})`;
  $("zoom-label").textContent = `${Math.round(view.k * 100)}%`;
}
function fit() {
  const size = svgSize();
  if (!size) return;
  const box = $("viewport").getBoundingClientRect();
  const k = Math.min((box.width - 40) / size[0], (box.height - 40) / size[1]);
  view = { k, tx: (box.width - size[0] * k) / 2, ty: (box.height - size[1] * k) / 2 };
  apply();
}
function zoomAt(f, cx, cy) {
  const k = Math.min(8, Math.max(0.08, view.k * f));
  view.tx = cx - (cx - view.tx) * (k / view.k);
  view.ty = cy - (cy - view.ty) * (k / view.k);
  view.k = k;
  apply();
}

// ------------------------------------------------------------------ events
$("filter").addEventListener("input", renderList);
$("memories").addEventListener("click", (ev) => {
  const item = ev.target.closest(".memory");
  if (!item) return;
  if (ev.target.type === "checkbox") {
    ev.target.checked ? selected.add(item.dataset.id) : selected.delete(item.dataset.id);
    renderList();
  } else {
    show(item.dataset.id);
  }
});
$("select-all").addEventListener("change", (ev) => {
  for (const m of memories.filter(matches)) ev.target.checked ? selected.add(m.memory_id) : selected.delete(m.memory_id);
  renderList();
});
$("download-selected").addEventListener("click", () => download([...selected]));
$("download-one").addEventListener("click", () => current && download([current]));
$("download-svg").addEventListener("click", () => {
  const svg = $("graph").querySelector("svg");
  if (!svg) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([svg.outerHTML], { type: "image/svg+xml" }));
  a.download = `${current}.svg`;
  a.click();
});
$("zoom-in").addEventListener("click", () => { const b = $("viewport").getBoundingClientRect(); zoomAt(1.25, b.width / 2, b.height / 2); });
$("zoom-out").addEventListener("click", () => { const b = $("viewport").getBoundingClientRect(); zoomAt(0.8, b.width / 2, b.height / 2); });
$("fit").addEventListener("click", fit);
$("qa-form").addEventListener("submit", runIndex);
$("graph-tab").addEventListener("click", () => setTab(false));
$("text-tab").addEventListener("click", () => setTab(true));
$("page").addEventListener("change", renderPage);
$("qa-highlight").addEventListener("change", (ev) => { if (!ev.target.checked) highlight = null; draw(false); });

const vp = $("viewport");
vp.addEventListener("wheel", (ev) => {
  if (!svgSize() || ev.target.closest("#detail")) return;    // the details panel scrolls itself
  ev.preventDefault();
  const b = vp.getBoundingClientRect();
  zoomAt(ev.deltaY < 0 ? 1.15 : 1 / 1.15, ev.clientX - b.left, ev.clientY - b.top);
}, { passive: false });
let drag = null;
vp.addEventListener("mousedown", (ev) => {
  if (ev.target.closest("#detail")) return;
  drag = { x: ev.clientX - view.tx, y: ev.clientY - view.ty, x0: ev.clientX, y0: ev.clientY, moved: false };
});
window.addEventListener("mousemove", (ev) => {
  if (!drag) return;
  if (Math.abs(ev.clientX - drag.x0) + Math.abs(ev.clientY - drag.y0) > 4) { drag.moved = true; vp.classList.add("dragging"); }
  if (drag.moved) { view.tx = ev.clientX - drag.x; view.ty = ev.clientY - drag.y; apply(); }
});
window.addEventListener("mouseup", (ev) => {
  const d = drag;
  drag = null;
  vp.classList.remove("dragging");
  if (!d || d.moved || ev.target.closest("#detail")) return;
  const node = ev.target.closest("[data-node]");           // a click, not a drag: open the node
  focus = node ? node.dataset.node : null;
  if (state) draw(false);
});
vp.addEventListener("dblclick", (ev) => { if (!ev.target.closest("#detail")) fit(); });
$("detail").addEventListener("click", (ev) => {
  if (ev.target.id === "detail-close") { focus = null; draw(false); return; }
  const a = ev.target.closest("a[data-node]");
  if (a) { ev.preventDefault(); focus = a.dataset.node; draw(false); }
});
window.addEventListener("resize", fit);

// ------------------------------------------------------------------ workbench
const wbSelected = new Set();
let wbMemories = [];
let wbTimer = null;
const openEvents = new Set();             // job ids whose events are expanded
const ago = (ts) => { if (!ts) return "—"; const d = Date.now() / 1000 - ts;
  return d < 60 ? `${Math.round(d)} s ago` : d < 3600 ? `${Math.round(d / 60)} min ago` : d < 86400 ? `${(d / 3600).toFixed(1)} h ago` : new Date(ts * 1000).toLocaleDateString(); };
const STATUS_CLASS = { queued: "st-queued", running: "st-running", completed: "st-done", failed: "st-failed", cancelled: "st-cancelled" };

function setView(workbench) {
  $("view-inspector").classList.toggle("active", !workbench);
  $("view-workbench").classList.toggle("active", workbench);
  $("inspector-view").hidden = workbench;
  $("workbench-view").hidden = !workbench;
  clearInterval(wbTimer);
  if (workbench) {
    refreshWorkbench();
    wbTimer = setInterval(() => { if ($("job-auto").checked && !document.hidden) refreshJobs(); }, 3000);
  } else {
    loadList();
  }
}

async function refreshWorkbench() { await Promise.all([refreshJobs(), refreshMemories()]); }

async function refreshJobs() {
  const q = new URLSearchParams({ limit: "100" });
  if ($("job-status").value) q.set("status", $("job-status").value);
  if ($("job-type").value) q.set("type", $("job-type").value);
  try {
    const d = await call("GET", `jobs?${q}`);
    const rows = [];
    for (const j of d.jobs) {
      const p = j.progress || {}, pct = Math.round(p.overall_pct || (j.status === "completed" ? 100 : 0));
      const caps = p.captions_total ? `${p.captions_done}/${p.captions_total} captions` : "";
      const acts = [
        ["queued", "running"].includes(j.status) ? `<button data-act="cancel" data-job="${j.job_id}">Cancel</button>` : "",
        ["failed", "cancelled"].includes(j.status) ? `<button data-act="resume" data-job="${j.job_id}">Resume</button>` : "",
        `<button data-act="events" data-job="${j.job_id}">${openEvents.has(j.job_id) ? "Hide events" : "Events"}</button>`,
        j.memory_id && j.status === "completed" ? `<button data-act="open" data-mem="${esc(j.memory_id)}">Open</button>` : "",
      ].join("");
      rows.push(`<tr><td class="mono" title="${j.job_id}">${j.job_id.slice(0, 8)}${j.attempt > 1 ? ` <span class="muted">#${j.attempt}</span>` : ""}</td>
        <td>${esc(j.type)}</td><td class="mono small">${esc(j.memory_id || "—")}</td>
        <td><span class="status ${STATUS_CLASS[j.status] || ""}">${esc(j.status)}</span></td><td>${esc(j.stage || "—")}</td>
        <td><div class="bar"><i style="width:${pct}%"></i></div><span class="small">${pct}%${caps ? " · " + caps : ""}</span>
          ${j.error ? `<div class="err small" title="${esc(j.error)}">${esc(j.error.slice(0, 140))}</div>` : ""}</td>
        <td>${j.eta_s != null && !["completed", "failed", "cancelled"].includes(j.status) ? dur(j.eta_s) : "—"}</td>
        <td class="small">${ago(j.updated_at)}</td><td class="actions">${acts}</td></tr>`);
      if (openEvents.has(j.job_id)) rows.push(`<tr class="events-row"><td colspan="9"><pre id="ev-${j.job_id}">Loading…</pre></td></tr>`);
    }
    $("jobs-table").querySelector("tbody").innerHTML = rows.join("") || '<tr><td colspan="9" class="hint">No jobs.</td></tr>';
    $("jobs-status").textContent = `${d.jobs.length} jobs · refreshed ${new Date().toLocaleTimeString()}`;
    for (const id of openEvents) loadEvents(id);
  } catch (e) {
    $("jobs-status").textContent = `Jobs unavailable: ${e.message}`;
  }
}

async function loadEvents(jobId) {
  const el = document.getElementById(`ev-${jobId}`);
  if (!el) return;
  const evs = [];
  let cursor = null;
  try {
    for (let i = 0; i < 20; i++) {
      const page = await call("GET", `jobs/${jobId}/events?limit=1000${cursor ? `&cursor=${cursor}` : ""}`);
      evs.push(...page.events);
      if (page.events.length < 1000) break;
      cursor = page.next_cursor;
    }
  } catch (e) { el.textContent = e.message; return; }
  const line = (e) => {
    const t = new Date(e.ts * 1000).toLocaleTimeString(), d = e.data || {};
    const body = e.type === "chunk_caption" ? `chunk ${d.chunk_id} [${mmss(d.start)}-${mmss(d.end)}] ${String(d.text || "").slice(0, 160)}`
      : e.type === "log" ? `${d.level}: ${d.msg}` : JSON.stringify(d).slice(0, 220);
    return `${t}  ${e.type.padEnd(14)} ${body}`;
  };
  el.textContent = `${evs.length} events (latest 60)\n` + evs.slice(-60).map(line).join("\n");
  el.scrollTop = el.scrollHeight;
}

async function refreshMemories() {
  try {
    wbMemories = (await call("GET", "memory")).memories.sort((a, b) => (b.last_access || 0) - (a.last_access || 0));
  } catch (e) { $("mem-status").textContent = e.message; return; }
  renderMemTable();
}

function renderMemTable() {
  const q = $("mem-filter").value.trim().toLowerCase();
  const shown = wbMemories.filter((m) => !q || m.memory_id.toLowerCase().includes(q) || (m.video_name || "").toLowerCase().includes(q));
  for (const id of [...wbSelected]) if (!wbMemories.some((m) => m.memory_id === id)) wbSelected.delete(id);
  $("mem-table").querySelector("tbody").innerHTML = shown.map((m) => {
    const b = m.bundle || {};
    const video = m.video && m.video !== "none" ? m.video.split("/").pop() : "text-only";
    return `<tr><td><input type="checkbox" data-sel="${esc(m.memory_id)}" ${wbSelected.has(m.memory_id) ? "checked" : ""} ${m.complete ? "" : "disabled"}></td>
      <td><b>${esc(m.video_name || m.memory_id)}</b><div class="mono small muted">${esc(m.memory_id)}</div></td>
      <td>${esc(m.source || "construct")}</td><td class="small">${esc(video)}${m.video_duration ? ` · ${mmss(m.video_duration)}` : ""}</td>
      <td>${b.events ?? "—"} · ${b.entities ?? "—"}</td><td class="small">${m.size_bytes ? (m.size_bytes / 1048576).toFixed(1) + " MB" : "—"}</td>
      <td class="small">${ago(m.last_access)}</td>
      <td>${m.complete ? '<span class="status st-done">ready</span>' : '<span class="status st-running">building</span>'}${m.pinned ? ' <span class="status st-pin">pinned</span>' : ""}</td>
      <td class="actions">${m.complete ? `<button data-act="open" data-mem="${esc(m.memory_id)}">Open</button>
        <button data-act="pin" data-mem="${esc(m.memory_id)}" data-pinned="${m.pinned ? 1 : 0}">${m.pinned ? "Unpin" : "Pin"}</button>
        <button data-act="download" data-mem="${esc(m.memory_id)}">↓</button>` : ""}
        <button data-act="delete" data-mem="${esc(m.memory_id)}" class="danger">Delete</button></td></tr>`;
  }).join("") || '<tr><td colspan="9" class="hint">No memories.</td></tr>';
  $("mem-all").checked = shown.some((m) => m.complete) && shown.filter((m) => m.complete).every((m) => wbSelected.has(m.memory_id));
  $("mem-download").disabled = $("mem-delete").disabled = wbSelected.size === 0;
  $("mem-download").textContent = `Download selected${wbSelected.size ? ` (${wbSelected.size})` : ""} ↓`;
  $("mem-status").textContent = `${shown.length} of ${wbMemories.length} memories · ${(wbMemories.reduce((a, m) => a + (m.size_bytes || 0), 0) / 1048576).toFixed(1)} MB`;
}

async function deleteMemory(id) {
  try {
    await fetch(`${API}/memory/${encodeURIComponent(id)}`, { method: "DELETE" }).then(async (r) => {
      if (r.status === 409) {
        if (!confirm(`${id} is being built. Cancel its job and delete it?`)) return;
        const f = await fetch(`${API}/memory/${encodeURIComponent(id)}?force=true`, { method: "DELETE" });
        if (!f.ok) throw new Error(`HTTP ${f.status}`);
      } else if (!r.ok) throw new Error(`HTTP ${r.status}`);
    });
    wbSelected.delete(id);
  } catch (e) { $("mem-status").textContent = `Delete ${id}: ${e.message}`; }
}

function openInInspector(id) {
  setView(false);
  loadList().then(() => show(id));
}

$("view-inspector").addEventListener("click", () => setView(false));
$("view-workbench").addEventListener("click", () => setView(true));
$("job-refresh").addEventListener("click", refreshWorkbench);
$("job-status").addEventListener("change", refreshJobs);
$("job-type").addEventListener("change", refreshJobs);
$("mem-filter").addEventListener("input", renderMemTable);
$("jobs-table").addEventListener("click", async (ev) => {
  const b = ev.target.closest("button[data-act]");
  if (!b) return;
  const { act, job, mem } = b.dataset;
  try {
    if (act === "cancel") await call("POST", `jobs/${job}/cancel`);
    if (act === "resume") await call("POST", `jobs/${job}/resume`);
    if (act === "events") openEvents.has(job) ? openEvents.delete(job) : openEvents.add(job);
    if (act === "open") return openInInspector(mem);
  } catch (e) { $("jobs-status").textContent = e.message; }
  refreshJobs();
});
$("mem-table").addEventListener("click", async (ev) => {
  const sel = ev.target.closest("input[data-sel]");
  if (sel) { sel.checked ? wbSelected.add(sel.dataset.sel) : wbSelected.delete(sel.dataset.sel); return renderMemTable(); }
  const b = ev.target.closest("button[data-act]");
  if (!b) return;
  const id = b.dataset.mem;
  if (b.dataset.act === "open") return openInInspector(id);
  if (b.dataset.act === "download") return download([id]);
  if (b.dataset.act === "pin") {
    try { await call("PATCH", `memory/${encodeURIComponent(id)}`, { pinned: b.dataset.pinned !== "1" }); }
    catch (e) { $("mem-status").textContent = e.message; }
  }
  if (b.dataset.act === "delete") {
    if (!confirm(`Delete memory ${id}? This cannot be undone.`)) return;
    await deleteMemory(id);
  }
  refreshMemories();
});
$("mem-all").addEventListener("change", (ev) => {
  const q = $("mem-filter").value.trim().toLowerCase();
  for (const m of wbMemories) if (m.complete && (!q || m.memory_id.toLowerCase().includes(q) || (m.video_name || "").toLowerCase().includes(q)))
    ev.target.checked ? wbSelected.add(m.memory_id) : wbSelected.delete(m.memory_id);
  renderMemTable();
});
$("mem-download").addEventListener("click", () => download([...wbSelected]));
$("mem-delete").addEventListener("click", async () => {
  const ids = [...wbSelected];
  if (!confirm(`Delete ${ids.length} memories? This cannot be undone.`)) return;
  for (const id of ids) await deleteMemory(id);
  refreshMemories();
});
$("construct-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const body = { video: $("c-video").value.trim(), force_rebuild: $("c-force").checked,
                 processor_kwargs: { chunk_duration: parseFloat($("c-chunk").value) || 60 } };
  $("construct-status").textContent = "Submitting… (local files are fingerprinted first)";
  try {
    const r = await call("POST", "memory", body);
    $("construct-status").innerHTML = r.status === "ready"
      ? `Ready: <a href="#" data-open="${esc(r.memory_id)}">${esc(r.memory_id)}</a> (reused; nothing to build)`
      : `${esc(r.status)}: job ${esc(r.job_id)}${r.memory_id ? ` → ${esc(r.memory_id)}` : ""}. Progress below.`;
    refreshWorkbench();
  } catch (e) { $("construct-status").textContent = e.message; }
});
$("construct-status").addEventListener("click", (ev) => {
  const a = ev.target.closest("a[data-open]");
  if (a) { ev.preventDefault(); openInInspector(a.dataset.open); }
});

loadList();
