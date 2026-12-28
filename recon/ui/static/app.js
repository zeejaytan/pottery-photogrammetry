const $ = (id) => document.getElementById(id);

const AUTO_REFRESH_MIN_SECONDS = 60;
const AUTO_REFRESH_INTERVAL_MS = Math.max(60000, AUTO_REFRESH_MIN_SECONDS * 1000);
const ACTIVE_JOB_STATES = new Set(["PENDING", "RUNNING"]);
const BADGE_PRIORITY = { FAIL: 0, NEEDS_EYE: 1, WARN: 2, PASS: 3 };
const STAGE_CARDS = [
  ["masks", "1. Masks", ["masks", "sam3"]],
  ["sfm", "2. Camera solve", ["sfm", "sfm_mvs"]],
  ["mvs", "3. Dense mesh", ["mvs"]],
  ["scale", "4. Scale", ["scale"]],
  ["post", "5. Texture / split / patch / QA", ["post", "texture", "split", "patch", "qa"]],
];

const state = {
  captures: [],
  runs: [],
  activeRunId: null,
  runDetail: null,
  autoTimer: null,
  lightboxZoom: 1,
  lastDryRunText: "Click \"Dry-run preview\" to inspect the planned jobs.",
};

function pillClass(status) {
  const s = String(status || "neutral").toLowerCase();
  if (s === "pass" || s === "completed" || s === "ok" || s === "accept") return "pill-pass";
  if (s === "warn" || s === "warning") return "pill-warn";
  if (s === "needs_eye" || s === "needs-eye" || s === "needs_eye_warn" || s === "fail" || s === "failed") return "pill-needs_eye";
  if (s === "fail" || s === "failed" || s === "reject") return "pill-fail";
  if (s === "pending" || s === "skipped" || s === "running") return "pill-pending";
  return "pill-neutral";
}

function esc(value) {
  return String(value == null ? "" : value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(message) {
  const el = $("toast");
  if (!el) return;
  el.textContent = message;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 5000);
}

function showRateLimit(retryAfterSeconds, message) {
  const el = $("rate-limit-banner");
  if (!el) return;
  const secs = Number(retryAfterSeconds || 15);
  el.textContent = (message || "Spartan SSH is rate-limited (kex_exchange_identification).") +
    " Back off and retry after " + Math.round(secs) + " s.";
  el.classList.remove("hidden");
}

function clearRateLimit() {
  const el = $("rate-limit-banner");
  if (el) el.classList.add("hidden");
}

function noteRateLimit(data) {
  if (!data || typeof data !== "object") return false;
  if (data.rate_limited || data.retry_after_s != null) {
    showRateLimit(data.retry_after_s, data.error && data.error !== "rate_limited" ? String(data.error) : "");
    return true;
  }
  return false;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = null;
  try {
    data = await res.json();
  } catch (err) {
    data = { ok: false, error: "non-JSON response (" + res.status + ")" };
  }
  noteRateLimit(data);
  if (!res.ok && !(data && data.ok === false && data.error)) {
    throw new Error(res.status + " " + (data && data.error ? data.error : "request failed"));
  }
  if (!res.ok) {
    const error = new Error(data && data.error ? data.error : res.status + " request failed");
    error.data = data;
    throw error;
  }
  if (!noteRateLimit(data)) clearRateLimit();
  return data;
}

// --------------------------------------------------------------------------- modals
function openLightbox(title, url) {
  $("lightbox-title").textContent = title;
  const img = $("lightbox-img");
  img.src = url;
  img.classList.remove("zoomed");
  state.lightboxZoom = 1;
  $("lightbox").classList.remove("hidden");
}

function closeLightbox() {
  $("lightbox").classList.add("hidden");
  $("lightbox-img").src = "";
}

function zoomLightbox(delta) {
  state.lightboxZoom = Math.min(4, Math.max(1, state.lightboxZoom + delta));
  const img = $("lightbox-img");
  if (state.lightboxZoom > 1) {
    img.style.transform = "scale(" + state.lightboxZoom + ")";
    img.classList.add("zoomed");
  } else {
    img.style.transform = "";
    img.classList.remove("zoomed");
  }
}

function openInfo(title, text) {
  $("info-title").textContent = title;
  $("info-body").textContent = text;
  $("info-modal").classList.remove("hidden");
}

function syncRunSelectors(runId) {
  const value = runId || "";
  ["run-selector", "gallery-run-selector", "cli-run-selector"].forEach((id) => {
    const sel = $(id);
    if (sel && sel.value !== value) sel.value = value;
  });
  if ($("gallery-run-label")) $("gallery-run-label").textContent = value || "no run";
  if ($("cli-run-label")) $("cli-run-label").textContent = value || "no run";
  if ($("active-run-pill")) $("active-run-pill").textContent = value || "no run";
}

function populateRunSelectors() {
  const ids = ["run-selector", "gallery-run-selector", "cli-run-selector"];
  ids.forEach((id) => {
    const sel = $(id);
    if (!sel) return;
    sel.innerHTML = "";
    if (!state.runs.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No runs fetched yet";
      sel.appendChild(opt);
      return;
    }
    state.runs.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.run_id;
      opt.textContent = r.run_id + " (" + (r.capture || "?") + " · " + (r.overall_status || "?") + ")";
      if (r.run_id === state.activeRunId) opt.selected = true;
      sel.appendChild(opt);
    });
  });
}

async function switchTab(name) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  const needsLoad = state.activeRunId && (!state.runDetail || state.runDetail.run_id !== state.activeRunId);
  if (name === "gallery") {
    if (needsLoad || (state.activeRunId && state.runDetail && !state.runDetail.qa_manifest)) {
      await selectRun(state.activeRunId);
    } else {
      renderGallery();
    }
  }
  if (name === "cli") {
    if (needsLoad) await selectRun(state.activeRunId);
    await loadCliPreview();
  }
  if (name === "status" && needsLoad) await selectRun(state.activeRunId);
}

// --------------------------------------------------------------------------- captures & run
function captureBadge(capture, plateGuess) {
  const name = String(capture || "");
  const plate = String(plateGuess || "").toLowerCase();
  if (name.startsWith("2025") || plate === "blue") return "2025 blue";
  if (name.startsWith("2026") || plate === "gray" || plate === "grey") return "2026 gray";
  if (plate === "board") return "board";
  return "auto";
}

function renderCaptures() {
  const q = ($("capture-search").value || "").trim().toLowerCase();
  const selected = ($("form-capture").value || "").trim();
  const wrap = $("capture-list");
  if (!wrap) return;
  wrap.innerHTML = "";
  const items = (state.captures || []).filter((c) => {
    if (!q) return true;
    const text = [c.capture, captureBadge(c.capture, c.plate_guess), c.date, c.tree].join(" ").toLowerCase();
    return text.includes(q);
  });
  if (!items.length) {
    wrap.innerHTML = '<div class="thumb-empty">No captures match the current filter. Press Refresh to scan Spartan.</div>';
    return;
  }
  items.forEach((c) => {
    const row = document.createElement("div");
    row.className = "capture-row" + (c.capture === selected ? " selected" : "");
    const prevRuns = c.previous_runs || [];
    const runChipsHtml = prevRuns.length
      ? prevRuns.map((rid) => `<button type="button" class="run-chip${rid === state.activeRunId ? " active" : ""}" data-run-id="${esc(rid)}">${esc(rid)}</button>`).join(" ")
      : '<span class="muted small">none</span>';
    row.innerHTML = `
      <div class="capture-title">
        <span><strong>${esc(c.capture)}</strong></span>
        <span class="row-gap">
          <span class="pill pill-plate">${esc(captureBadge(c.capture, c.plate_guess))}</span>
        </span>
      </div>
      <div class="muted small" style="margin-top:4px;">Photos: ${esc(c.photo_count != null ? c.photo_count : "unknown")} · runs (newest first): ${runChipsHtml}</div>
    `;
    row.querySelectorAll(".run-chip").forEach((chip) => {
      chip.onclick = async (ev) => {
        ev.stopPropagation();
        const rid = chip.dataset.runId;
        if (!rid) return;
        $("form-capture").value = c.capture;
        $("selected-plate-pill").textContent = captureBadge(c.capture, c.plate_guess);
        await selectRun(rid);
        renderCaptures();
        showToast("Selected run " + rid + " across all tabs.");
      };
    });
    row.onclick = async () => {
      $("form-capture").value = c.capture;
      $("selected-plate-pill").textContent = captureBadge(c.capture, c.plate_guess);
      if (prevRuns.length) {
        await selectRun(prevRuns[0]);
      } else {
        runDryRun();
      }
      renderCaptures();
    };
    wrap.appendChild(row);
  });
}

function formPayload() {
  return {
    capture: $("form-capture").value.trim(),
    plate: $("form-plate").value,
    tag: $("form-tag").value.trim() || "default",
    from_stage: $("form-from").value,
    epipolar_error: Number($("form-epipolar").value) || 4,
    ticket: $("form-ticket").value.trim(),
    with_milo: $("form-milo").checked,
    with_colmap_mesh: $("form-colmap-mesh").checked,
    unmasked: $("form-unmasked").checked,
    allow_bent: $("form-allow-bent").checked,
  };
}

async function runDryRun() {
  const box = $("dry-run-output");
  try {
    const data = await fetchJson("/api/runs/dry-run", {
      method: "POST",
      body: JSON.stringify(formPayload()),
    });
    const text = data.text || JSON.stringify(data, null, 2);
    state.lastDryRunText = text;
    box.textContent = text;
    if (data.plate) $("selected-plate-pill").textContent = String(data.plate);
    $("cli-dry-run").textContent = text;
  } catch (err) {
    box.textContent = "Dry-run failed: " + err.message;
    showToast("Dry-run failed: " + err.message);
  }
}

async function loadCaptures(refresh) {
  const url = refresh ? "/api/captures/refresh" : "/api/captures";
  const data = await fetchJson(url, { method: refresh ? "POST" : "GET" });
  state.captures = data.captures || [];
  renderCaptures();
  $("ssh-state").textContent = "captures: " + (data.source || "cache") + (data.cached ? " (cached)" : "");
  if (data.error && !data.rate_limited) showToast("Captures: " + data.error);
  return data;
}

// --------------------------------------------------------------------------- run status
function hasActiveJob(detail) {
  if (!detail) return false;
  const stages = (detail.run_summary && detail.run_summary.stages) || (detail.stages) || {};
  if (Object.values(stages).some((st) => ACTIVE_JOB_STATES.has(String(st && st.state || "").toUpperCase()))) return true;
  const overall = String((detail.run_summary && detail.run_summary.overall_status) || detail.overall_status || "").toUpperCase();
  return ACTIVE_JOB_STATES.has(overall);
}

function stopAutoRefresh() {
  if (state.autoTimer) {
    clearTimeout(state.autoTimer);
    state.autoTimer = null;
  }
}

function scheduleAutoRefresh() {
  stopAutoRefresh();
  const toggle = $("toggle-autorefresh");
  if (!toggle || !toggle.checked) return;
  state.autoTimer = setTimeout(async () => {
    state.autoTimer = null;
    if (!toggle.checked) return;
    if (document.visibilityState !== "visible") {
      scheduleAutoRefresh();
      return;
    }
    if (!hasActiveJob(state.runDetail)) {
      showToast("Auto-refresh paused: no PENDING/RUNNING job.");
      return;
    }
    await refreshRunStatus();
    if (toggle.checked && hasActiveJob(state.runDetail)) scheduleAutoRefresh();
  }, AUTO_REFRESH_INTERVAL_MS);
}

async function loadRuns() {
  const data = await fetchJson("/api/runs");
  state.runs = data.runs || [];
  if (!state.activeRunId && state.runs.length) {
    state.activeRunId = state.runs[0].run_id;
  }
  populateRunSelectors();
  syncRunSelectors(state.activeRunId);
}

function renderStageCards(detail) {
  const wrap = $("stage-cards");
  if (!wrap) return;
  wrap.innerHTML = "";
  const summary = (detail && detail.run_summary) || detail || {};
  const stages = summary.stages || {};
  STAGE_CARDS.forEach(([key, label, candidates]) => {
    let foundKey = null;
    let stage = null;
    for (const candidate of candidates) {
      if (stages[candidate]) { foundKey = candidate; stage = stages[candidate]; break; }
    }
    if (!stage && key === "mvs" && stages.sfm_mvs) {
      foundKey = "sfm_mvs";
      stage = { ...stages.sfm_mvs, gate_messages: ["Bundled with 2. Camera solve (sfm_mvs)"].concat(stages.sfm_mvs.gate_messages || []) };
    }
    if (!stage && key === "post") {
      const parts = ["texture", "split", "patch", "qa"].filter((k) => stages[k]);
      if (parts.length) {
        const first = stages[parts[parts.length - 1]];
        stage = { ...first, state: parts.map((k) => k + ":" + (stages[k] && stages[k].state)).join(" · "), gate_messages: [] };
      }
    }
    const div = document.createElement("div");
    div.className = "stage-card";
    if (!stage) {
      div.innerHTML = `<h4>${esc(label)}</h4><span class="pill pill-pending">not started / not recorded</span>`;
    } else {
      const dur = stage.elapsed_s != null ? stage.elapsed_s + " s" : "time n/a";
      const msgs = (stage.gate_messages || []).map((m) => `<div class="stage-msg">• ${esc(m)}</div>`).join("");
      div.innerHTML = `
        <h4>${esc(label)}</h4>
        <div><span class="pill ${pillClass(stage.gate_status || stage.state)}">${esc(stage.state || "?")} · gate ${esc(stage.gate_status || "?")}</span></div>
        <div class="small muted" style="margin-top:4px;">Job: <code>${esc(stage.job_id || "-")}</code> · ${esc(dur)}</div>
        ${msgs}
      `;
    }
    wrap.appendChild(div);
  });
  if (stages.colmap_mesh) {
    const div = document.createElement("div");
    div.className = "stage-card";
    const st = stages.colmap_mesh;
    div.innerHTML = `<h4>COLMAP mesh</h4><div><span class="pill ${pillClass(st.gate_status || st.state)}">${esc(st.state || "?")} · gate ${esc(st.gate_status || "?")}</span></div><div class="small muted">Job: <code>${esc(st.job_id || "-")}</code></div>`;
    wrap.appendChild(div);
  }
  if (stages.milo) {
    const div = document.createElement("div");
    div.className = "stage-card";
    const st = stages.milo;
    div.innerHTML = `<h4>MILo 3DGS</h4><div><span class="pill ${pillClass(st.gate_status || st.state)}">${esc(st.state || "?")} · gate ${esc(st.gate_status || "?")}</span></div><div class="small muted">Job: <code>${esc(st.job_id || "-")}</code></div>`;
    wrap.appendChild(div);
  }
}

function renderScaleAndDefects(detail) {
  const summary = (detail && detail.run_summary) || detail || {};
  const scale = summary.scale;
  const scaleEl = $("scale-card");
  if (scaleEl) {
    if (!scale) {
      scaleEl.innerHTML = '<span class="pill pill-pending">not recorded yet</span>';
    } else {
      const mm = scale.mm_per_unit != null ? Number(scale.mm_per_unit).toFixed(3) + " mm/unit" : "unknown";
      scaleEl.innerHTML = `
        <div><span class="pill ${scale.accepted ? "pill-pass" : "pill-warn"}">${scale.accepted ? "ACCEPTED" : "NOT ACCEPTED"}</span> <strong>${esc(mm)}</strong> <span class="pill pill-plate">${esc(scale.mode || "?")}</span></div>
        <div class="small muted" style="margin-top:6px;">Source: ${esc(scale.source || "-")}<br/>Edge disagreement: ${scale.disagreement_pct != null ? esc(scale.disagreement_pct) + "%" : "unknown"}<br/>${esc(scale.caveat || "")}</div>
      `;
    }
  }
  const df = summary.defects;
  const defEl = $("defect-card");
  if (defEl) {
    if (!df) {
      defEl.innerHTML = '<span class="pill pill-pending">Pending</span> Post-processing has not run yet.';
    } else {
      defEl.innerHTML = `
        <div class="row-gap" style="margin-bottom:6px;">
          <span class="pill pill-pass">${esc(df.n_sherds)} sherds</span>
          <span class="pill pill-plate">${esc(df.n_plate_components)} plate</span>
          <span class="pill ${df.n_non_watertight_sherds ? "pill-warn" : "pill-pass"}">${esc(df.n_non_watertight_sherds)} non-watertight</span>
          <span class="pill ${df.n_duplicate_face_sherds ? "pill-warn" : "pill-pass"}">${esc(df.n_duplicate_face_sherds)} duplicate-face</span>
        </div>
        <div class="small">Components: ${esc(df.n_components)} · patch exit <code>${esc(df.patch_exit_code)}</code><br/>
        Kept defects: <strong>${esc(df.total_kept)}</strong> · repaired: <strong>${esc(df.total_repaired)}</strong> · failed: ${esc(df.total_failed)} · rolled back: ${esc(df.total_rolled_back)} · skipped magenta: ${esc(df.total_skipped_magenta)}</div>
      `;
    }
  }
}

function renderRunDetail(detail) {
  state.runDetail = detail;
  const summary = (detail && detail.run_summary) || detail || {};
  const rid = (detail && detail.run_id) || summary.run_id || state.activeRunId || "";
  syncRunSelectors(rid);
  if (summary.capture && $("form-capture") && $("form-capture").value !== summary.capture) {
    $("form-capture").value = summary.capture;
    if ($("selected-plate-pill")) $("selected-plate-pill").textContent = captureBadge(summary.capture, (summary.scale && summary.scale.mode) || "");
  }
  const meta = $("run-meta");
  if (meta) {
    meta.innerHTML = summary.run_id
      ? `Capture <code>${esc(summary.capture || "?")}</code> · Overall: <span class="pill ${pillClass(summary.overall_status)}">${esc(summary.overall_status || "?")}</span> · Ticket: <code>${esc((summary.ticket && summary.ticket.spartan_ticket) || "-")}</code> · updated ${esc(summary.updated_utc || "-")}`
      : "No run selected.";
  }
  renderStageCards(summary);
  renderScaleAndDefects(summary);
  renderGallery();
  updateCliFromDetail(detail);
}

async function refreshRunStatus() {
  if (!state.activeRunId) {
    await loadRuns();
    if (!state.activeRunId) return null;
  }
  const rid = state.activeRunId;
  try {
    const data = await fetchJson("/api/runs/" + encodeURIComponent(rid) + "/refresh", { method: "POST" });
    if (data.rate_limited) {
      $("ssh-state").textContent = "SSH: rate-limited";
      return data;
    }
    const sameRun = state.runDetail && state.runDetail.run_id === rid;
    const detail = {
      ...data,
      run_id: rid,
      run_summary: data,
      status: data,
      qa_manifest: data.qa_manifest || (sameRun ? state.runDetail.qa_manifest : null),
      qa_review: data.qa_review || (sameRun ? state.runDetail.qa_review : null),
      local_fetched: data.local_fetched != null ? data.local_fetched : (sameRun ? state.runDetail.local_fetched : undefined),
    };
    renderRunDetail(detail);
    $("ssh-state").textContent = "SSH: refreshed " + new Date().toLocaleTimeString();
    return detail;
  } catch (err) {
    showToast("Refresh failed: " + err.message);
    return null;
  }
}

async function selectRun(runId) {
  if (!runId) return;
  state.activeRunId = runId;
  syncRunSelectors(runId);
  try {
    const detail = await fetchJson("/api/runs/" + encodeURIComponent(runId));
    renderRunDetail(detail);
    syncRunSelectors(runId);
    renderCaptures();
    if (detail && detail.run_summary && detail.run_summary.capture) {
      runDryRun();
    }
  } catch (err) {
    showToast("Could not load run: " + err.message);
  }
}

// --------------------------------------------------------------------------- QA gallery
function artifactUrl(runId, rawPath) {
  if (!rawPath) return "";
  let s = String(rawPath).replace(/\\/g, "/");
  const outIdx = s.indexOf("/out/");
  if (outIdx >= 0) s = s.slice(outIdx + 1);
  else if (s.startsWith("out/")) { /* keep */ }
  else if (s.startsWith("/")) {
    const base = s.split("/").pop();
    s = "out/renders/" + base;
  } else if (!s.includes("/")) {
    s = "out/renders/" + s;
  }
  const encoded = s.split("/").filter(Boolean).map((p) => encodeURIComponent(p)).join("/");
  return "/artifacts/" + encodeURIComponent(runId) + "/" + encoded;
}

function roleFor(sherd, review) {
  const overrides = (review && review.role_overrides) || {};
  if (overrides[sherd.sherd_id]) return String(overrides[sherd.sherd_id]).toUpperCase();
  if (sherd.role_guess) return String(sherd.role_guess).toUpperCase();
  return sherd.is_plate_guess ? "PLATE" : "SHERD";
}

function isPlateSherd(sherd, review) {
  return Boolean(sherd.is_plate_guess) || roleFor(sherd, review) === "PLATE";
}

function badgeRank(sherd) {
  const b = String(sherd.badge || "PASS").toUpperCase();
  return Object.prototype.hasOwnProperty.call(BADGE_PRIORITY, b) ? BADGE_PRIORITY[b] : 9;
}

function sortSherds(sherds, review) {
  return [...(sherds || [])].sort((a, b) => {
    const pa = isPlateSherd(a, review) ? 1 : 0;
    const pb = isPlateSherd(b, review) ? 1 : 0;
    if (pa !== pb) return pa - pb;
    const diff = badgeRank(a) - badgeRank(b);
    if (diff !== 0) return diff;
    return String(a.sherd_id || "").localeCompare(String(b.sherd_id || ""));
  });
}

function attachImgFallback(img, label) {
  if (!img) return;
  img.addEventListener("error", () => {
    const parent = img.parentElement;
    if (!parent) return;
    const note = document.createElement("div");
    note.className = "thumb-missing";
    note.textContent = "Image unavailable locally: " + label;
    img.replaceWith(note);
  }, { once: true });
}

function renderSceneStrip(manifest, runId, localFetched) {
  const wrap = $("scene-strip");
  if (!wrap) return;
  wrap.innerHTML = "";
  const scene = (manifest && manifest.scene_renders) || {};
  const items = [];
  if (scene.scene_photo_overview) items.push({ label: "Scene overview (flat picture)", url: scene.scene_photo_overview });
  if (scene.camera_ring) items.push({ label: "Camera ring", url: scene.camera_ring });
  if (scene.sam3_overlays) items.push({ label: "SAM 3 overlays", url: scene.sam3_overlays });
  (scene.plate_fit || []).forEach((p, i) => items.push({ label: "Plate fit" + (scene.plate_fit.length > 1 ? " " + (i + 1) : ""), url: p }));
  if (!items.length) {
    wrap.innerHTML = '<div class="thumb-empty">No scene renders in qa_manifest.json yet. Fetch sherds after the QA stage completes.</div>';
    return;
  }
  if (localFetched === false) {
    wrap.innerHTML = '<div class="thumb-empty">Renders are on Spartan and not fetched locally yet — click <strong>Fetch sherds</strong> to download them.</div>';
    return;
  }
  items.forEach((it) => {
    const url = artifactUrl(runId, it.url);
    const b = document.createElement("button");
    b.className = "thumb";
    b.type = "button";
    b.innerHTML = `<img src="${esc(url)}" alt="${esc(it.label)}" loading="lazy" /><span>${esc(it.label)}</span>`;
    attachImgFallback(b.querySelector("img"), it.label);
    b.onclick = () => openLightbox(it.label, url);
    wrap.appendChild(b);
  });
}

function makeThumbButton(label, url) {
  const b = document.createElement("button");
  b.className = "btn btn-secondary btn-sm";
  b.type = "button";
  b.textContent = label;
  b.onclick = () => openLightbox(label, url);
  return b;
}

function renderSherdCard(sherd, review, runId, localFetched) {
  const card = document.createElement("div");
  const badge = String(sherd.badge || "PASS").toUpperCase();
  card.className = "sherd-card badge-" + badge.toLowerCase() + (isPlateSherd(sherd, review) ? " is-plate" : "");
  const ext = (sherd.extent_mm || []).map((x) => Number(x).toFixed(1)).join(" × ");
  const reasons = (sherd.badge_reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  const renders = sherd.renders || {};
  const role = roleFor(sherd, review);
  const overviewUrl = renders.overview ? artifactUrl(runId, renders.overview) : "";
  const thumbHtml = (overviewUrl && localFetched !== false)
    ? `<button type="button" class="sherd-thumb-btn" title="Open overview in lightbox"><img class="sherd-thumb" src="${esc(overviewUrl)}" alt="${esc(sherd.sherd_id || "sherd")} overview" loading="lazy" /></button>`
    : "";
  card.innerHTML = `
    <div class="sherd-head">
      <strong>${esc(sherd.sherd_id || "sherd")} ${isPlateSherd(sherd, review) ? '<span class="pill pill-plate">Base Plate</span>' : ""}</strong>
      <span class="row-gap">
        <span class="pill ${sherd.watertight_after ? "pill-pass" : "pill-warn"}">${sherd.watertight_after ? "watertight" : "open"}</span>
        <span class="pill ${pillClass(badge)}">${esc(badge)}</span>
      </span>
    </div>
    ${thumbHtml}
    <div class="sherd-stats">
      <span>V: ${esc(sherd.vertices_before)} → ${esc(sherd.vertices_after)}</span>
      <span>F: ${esc(sherd.faces_before)} → ${esc(sherd.faces_after)}</span>
      <span>dup: ${esc(sherd.duplicate_faces)}</span>
      <span>mag: ${esc(sherd.mag_faces)}</span>
      <span>defects: ${esc(sherd.n_repaired)}/${esc(sherd.n_kept_defects)} rep, ${esc(sherd.n_rolled_back)} rb</span>
      <span>${esc(ext)} mm</span>
    </div>
    ${reasons ? `<ul class="sherd-reasons">${reasons}</ul>` : ""}
    <div class="sherd-actions"></div>
    <div class="sherd-note-row">
      <input class="input sherd-note" data-sherd="${esc(sherd.sherd_id)}" placeholder="sherd note…" value="${esc(((review && review.sherd_notes) || {})[sherd.sherd_id] || "")}" />
      <select class="input role-select" data-sherd="${esc(sherd.sherd_id)}" title="role_override">
        <option value="" ${role === "SHERD" ? "selected" : ""}>role: SHERD</option>
        <option value="PLATE" ${role === "PLATE" ? "selected" : ""}>role: PLATE</option>
      </select>
    </div>
  `;
  const thumbBtn = card.querySelector(".sherd-thumb-btn");
  if (thumbBtn) {
    attachImgFallback(thumbBtn.querySelector("img"), (sherd.sherd_id || "sherd") + " overview");
    thumbBtn.onclick = () => openLightbox((sherd.sherd_id || "sherd") + " overview", overviewUrl);
  }
  const actions = card.querySelector(".sherd-actions");
  const buttons = [];
  if (renders.overview) buttons.push(makeThumbButton("Overview", overviewUrl));
  (renders.kept_closeups || []).forEach((p, i) => buttons.push(makeThumbButton("Kept magenta" + ((renders.kept_closeups || []).length > 1 ? " " + (i + 1) : ""), artifactUrl(runId, p))));
  (renders.skipped_closeups || []).forEach((p, i) => buttons.push(makeThumbButton("Skipped magenta" + ((renders.skipped_closeups || []).length > 1 ? " " + (i + 1) : ""), artifactUrl(runId, p))));
  (renders.dark_luma_closeups || []).forEach((p, i) => buttons.push(makeThumbButton("Dark-luma" + ((renders.dark_luma_closeups || []).length > 1 ? " " + (i + 1) : ""), artifactUrl(runId, p))));
  const stageBtn = document.createElement("button");
  stageBtn.className = "btn btn-ghost btn-sm";
  stageBtn.type = "button";
  stageBtn.textContent = "Stage in visual-qa";
  stageBtn.onclick = () => stageVisualQa(sherd.sherd_id);
  buttons.push(stageBtn);
  const needsIsolate = !isPlateSherd(sherd, review) && (
    badge === "NEEDS_EYE" || badge === "FAIL" || !sherd.watertight_after ||
    (sherd.badge_reasons || []).some((r) => String(r).includes("suspected_wing_mismatch"))
  );
  if (needsIsolate) {
    const isoBtn = document.createElement("button");
    isoBtn.className = "btn btn-secondary btn-sm";
    isoBtn.type = "button";
    isoBtn.textContent = "Isolate & rematch";
    isoBtn.onclick = () => isolateSherd(sherd.sherd_id);
    buttons.push(isoBtn);
  }
  buttons.forEach((b) => actions.appendChild(b));
  return card;
}

function renderGallery() {
  const detail = state.runDetail || {};
  const manifest = detail.qa_manifest;
  const review = detail.qa_review || {};
  const runId = detail.run_id || state.activeRunId || "";
  const localFetched = detail.local_fetched;
  if ($("gallery-run-label")) $("gallery-run-label").textContent = runId || "no run";
  renderSceneStrip(manifest, runId, localFetched);
  const sherdWrap = $("sherd-cards");
  const plateWrap = $("plate-cards");
  if (!sherdWrap || !plateWrap) return;
  sherdWrap.innerHTML = "";
  plateWrap.innerHTML = "";
  const sherds = (manifest && manifest.sherds) || [];
  const sorted = sortSherds(sherds, review);
  const plates = sorted.filter((s) => isPlateSherd(s, review));
  const normal = sorted.filter((s) => !isPlateSherd(s, review));
  if ($("sherd-count-pill")) $("sherd-count-pill").textContent = normal.length + " sherds + " + plates.length + " plate";
  if (!normal.length) sherdWrap.innerHTML = '<div class="thumb-empty">No sherd cards yet. Fetch sherds once the QA stage has rendered qa_manifest.json.</div>';
  normal.forEach((s) => sherdWrap.appendChild(renderSherdCard(s, review, runId, localFetched)));
  if (!plates.length) plateWrap.innerHTML = '<div class="thumb-empty">No base-plate components detected in this run.</div>';
  plates.forEach((s) => plateWrap.appendChild(renderSherdCard(s, review, runId, localFetched)));
  if ($("review-verdict")) $("review-verdict").value = review.verdict || "";
  if ($("review-note")) $("review-note").value = review.human_note || "";
  if ($("review-saved-at")) {
    $("review-saved-at").innerHTML = review.updated_utc
      ? "Saved locally at <code>" + esc(review.updated_utc) + "</code>" + (review.synced_to_index_utc ? " · synced " + esc(review.synced_to_index_utc) : "")
      : "Saved locally in <code>qa_review.json</code>";
  }
}

function collectSherdEdits() {
  const notes = {};
  document.querySelectorAll(".sherd-note").forEach((el) => {
    const sid = el.dataset.sherd;
    if (sid && el.value.trim()) notes[sid] = el.value.trim();
  });
  const overrides = {};
  document.querySelectorAll(".role-select").forEach((el) => {
    const sid = el.dataset.sherd;
    if (sid && el.value === "PLATE") overrides[sid] = "PLATE";
  });
  return { sherd_notes: notes, role_overrides: overrides };
}

async function fetchSherds() {
  if (!state.activeRunId) return showToast("Select a run first.");
  try {
    const res = await fetchJson("/api/runs/" + encodeURIComponent(state.activeRunId) + "/fetch", { method: "POST" });
    showToast("Fetched " + (res.file_count != null ? res.file_count : "sherd") + " files into " + (res.dest || "artifacts/recon"));
    await selectRun(state.activeRunId);
  } catch (err) { showToast("Fetch failed: " + err.message); }
}

async function openFolder() {
  if (!state.activeRunId) return showToast("Select a run first.");
  try {
    const res = await fetchJson("/api/runs/" + encodeURIComponent(state.activeRunId) + "/open-folder", { method: "POST" });
    showToast(res.opened !== false ? "Opened " + (res.path || "run folder") : "Local folder: " + (res.path || ""));
  } catch (err) { showToast("Open folder failed: " + err.message); }
}

async function stageVisualQa(sherdId) {
  if (!state.activeRunId) return showToast("Select a run first.");
  try {
    const res = await fetchJson("/api/runs/" + encodeURIComponent(state.activeRunId) + "/stage-visual-qa", {
      method: "POST",
      body: JSON.stringify(sherdId ? { sherd_id: sherdId } : {}),
    });
    openInfo("Stage in visual-qa (" + (sherdId || "run") + ")", (res.command ? res.command.join(" ") + "\n\n" : "") + JSON.stringify(res, null, 2));
  } catch (err) { showToast("visual-qa staging failed: " + err.message); }
}

async function isolateSherd(sherdId) {
  if (!state.activeRunId) return showToast("Select a run first.");
  const rawEx = window.prompt(
    "Isolate & rematch " + sherdId + " on Spartan.\nOptional: comma-separated hand-occluded frame names to exclude (leave blank for none):",
    ""
  );
  if (rawEx === null) return;
  const excludeFrames = rawEx.split(",").map((s) => s.trim()).filter(Boolean);
  try {
    const res = await fetchJson("/api/runs/" + encodeURIComponent(state.activeRunId) + "/isolate", {
      method: "POST",
      body: JSON.stringify({
        sherd: sherdId,
        exclude_frames: excludeFrames,
        swap_into_parent: true,
        partition: "auto",
        dry_run: false,
      }),
    });
    if (res.rate_limited) {
      showToast("Rate limited; retry in " + (res.retry_after_s || 15) + " s");
    } else if (res.ok) {
      showToast("Submitted isolate " + sherdId + ": Stage A " + (res.job_a || "?") + ", Stage B " + (res.job_b || "?"));
    } else {
      showToast("Isolate failed: " + (res.error || res.stderr || "unknown error"));
    }
  } catch (err) { showToast("Isolate failed: " + err.message); }
}

async function saveLocalReview() {
  if (!state.activeRunId) return showToast("Select a run first.");
  const edits = collectSherdEdits();
  const body = {
    verdict: $("review-verdict").value,
    human_note: $("review-note").value,
    sherd_notes: edits.sherd_notes,
    role_overrides: edits.role_overrides,
  };
  try {
    const res = await fetchJson("/api/runs/" + encodeURIComponent(state.activeRunId) + "/review", {
      method: "PUT",
      body: JSON.stringify(body),
    });
    if (state.runDetail) state.runDetail.qa_review = res.review;
    renderGallery();
    showToast("Saved locally to " + (res.path || "qa_review.json"));
  } catch (err) { showToast("Local save failed: " + err.message); }
}

async function syncVerdict() {
  if (!state.activeRunId) return showToast("Select a run first.");
  if (!window.confirm("Sync verdict to Spartan runs/index.tsv? This writes the saved verdict and human_note on Spartan.")) return;
  try {
    const res = await fetchJson("/api/runs/" + encodeURIComponent(state.activeRunId) + "/sync-verdict", {
      method: "POST",
      body: JSON.stringify({}),
    });
    if (res.ok) {
      if (state.runDetail) state.runDetail.qa_review = { ...(state.runDetail.qa_review || {}), synced_to_index_utc: res.synced_to_index_utc || "" };
      renderGallery();
      showToast("Synced verdict to Spartan runs/index.tsv");
    } else {
      showToast("Sync failed: " + (res.error || res.stderr || "unknown error"));
    }
  } catch (err) { showToast("Sync failed: " + err.message); }
}

// --------------------------------------------------------------------------- CLI preview
function formatStatusPlain(status) {
  if (!status) return "No status available.";
  const lines = [];
  lines.push("recon status - " + (status.run_id || "(unknown)"));
  if (status.error && !status.found) { lines.push(String(status.error)); return lines.join("\n"); }
  lines.push("capture: " + (status.capture || "unknown") + "   tag: " + (status.tag || "unknown") + "   overall: " + (status.overall_status || "unknown"));
  if (status.updated_utc) lines.push("updated: " + status.updated_utc);
  lines.push("");
  lines.push("Progress:");
  const stages = status.stages || {};
  const labels = [
    ["masks", "1. Masks", ["masks", "sam3"]],
    ["sfm", "2. Camera solve", ["sfm_mvs", "sfm"]],
    ["mvs", "3. Dense mesh", ["mvs"]],
    ["scale", "4. Scale", ["scale"]],
    ["post", "5. Texture / split / patch / QA", ["post", "texture", "split", "patch", "qa"]],
  ];
  labels.forEach(([key, label, candidates]) => {
    let stage = null;
    for (const c of candidates) { if (stages[c]) { stage = stages[c]; break; } }
    if (!stage && key === "mvs" && stages.sfm_mvs) {
      lines.push("  " + label + ": bundled with 2. Camera solve (sfm_mvs, state " + stages.sfm_mvs.state + ")");
      return;
    }
    if (!stage) { lines.push("  " + label + ": not started / not recorded"); return; }
    const bits = ["state " + stage.state, "gate " + stage.gate_status];
    if (stage.job_id) bits.push("job " + stage.job_id);
    if (stage.exit_code != null) bits.push("exit " + stage.exit_code);
    if (stage.elapsed_s != null) bits.push("elapsed " + stage.elapsed_s + "s");
    lines.push("  " + label + ": " + bits.join(", "));
    (stage.gate_messages || []).forEach((m) => lines.push("    - " + m));
  });
  lines.push("");
  lines.push("Scale provenance:");
  if (!status.scale) lines.push("  not recorded yet");
  else {
    const s = status.scale;
    lines.push("  mode: " + s.mode + "   accepted: " + (s.accepted ? "yes" : "no") + "   mm_per_unit: " + (s.mm_per_unit != null ? s.mm_per_unit : "unknown"));
    if (s.source) lines.push("  source: " + s.source);
    if (s.caveat) lines.push("  caveat: " + s.caveat);
  }
  lines.push("");
  lines.push("Defects:");
  const d = status.defects || {};
  lines.push("  components: " + (d.n_components || 0) + " (plate: " + (d.n_plate_components || 0) + ", sherds: " + (d.n_sherds || 0) + ")   patch exit: " + (d.patch_exit_code != null ? d.patch_exit_code : 0));
  lines.push("  kept defects: " + (d.total_kept || 0) + "   repaired: " + (d.total_repaired || 0) + "   failed: " + (d.total_failed || 0) + "   rolled back: " + (d.total_rolled_back || 0) + "   skipped magenta: " + (d.total_skipped_magenta || 0));
  lines.push("  non-watertight sherds: " + (d.n_non_watertight_sherds || 0) + "   duplicate-face sherds: " + (d.n_duplicate_face_sherds || 0));
  return lines.join("\n");
}

function updateCliFromDetail(detail) {
  if (!detail) return;
  const status = (detail && detail.run_summary) || detail;
  if ($("cli-status-plain")) $("cli-status-plain").textContent = formatStatusPlain(status);
  if ($("cli-status-json")) $("cli-status-json").textContent = JSON.stringify(status, null, 2);
}

async function loadCliPreview() {
  try {
    const dry = await fetchJson("/api/runs/dry-run", { method: "POST", body: JSON.stringify(formPayload()) });
    state.lastDryRunText = dry.text || JSON.stringify(dry, null, 2);
    $("cli-dry-run").textContent = state.lastDryRunText;
  } catch (err) {
    $("cli-dry-run").textContent = "recon run --dry-run failed: " + err.message;
  }
  if (state.activeRunId && state.runDetail && state.runDetail.run_id === state.activeRunId) {
    updateCliFromDetail(state.runDetail);
  } else if (state.activeRunId) {
    try {
      const detail = await fetchJson("/api/runs/" + encodeURIComponent(state.activeRunId));
      renderRunDetail(detail);
    } catch (err) {
      $("cli-status-plain").textContent = "recon status failed: " + err.message;
    }
  } else {
    $("cli-status-plain").textContent = "No run selected.";
    $("cli-status-json").textContent = "{}";
  }
}

// --------------------------------------------------------------------------- init
async function init() {
  document.querySelectorAll(".tab").forEach((b) => { b.onclick = () => switchTab(b.dataset.tab); });
  $("lightbox-close").onclick = closeLightbox;
  $("lightbox-btn-close").onclick = closeLightbox;
  $("lightbox-zoom-in").onclick = () => zoomLightbox(0.5);
  $("lightbox-zoom-out").onclick = () => zoomLightbox(-0.5);
  $("lightbox-img").onclick = () => { if (state.lightboxZoom > 1) { state.lightboxZoom = 1; zoomLightbox(0); } else zoomLightbox(0.5); };
  $("info-close").onclick = () => $("info-modal").classList.add("hidden");
  $("info-btn-close").onclick = () => $("info-modal").classList.add("hidden");
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      $("info-modal").classList.add("hidden");
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && $("toggle-autorefresh").checked) scheduleAutoRefresh();
  });
  $("capture-search").oninput = renderCaptures;
  $("form-capture").onchange = () => { $("selected-plate-pill").textContent = captureBadge($("form-capture").value, ""); renderCaptures(); };
  $("btn-refresh-captures").onclick = async () => { try { const data = await loadCaptures(true); showToast("Captures refreshed (" + (data.captures || []).length + ")"); } catch (err) { showToast("Refresh failed: " + err.message); } };
  $("btn-dry-run").onclick = runDryRun;
  $("btn-submit-default").onclick = async () => {
    if (!$("form-capture").value.trim()) return showToast("Choose a capture first.");
    if (!window.confirm("Submit the default pipeline to Spartan for " + $("form-capture").value.trim() + "?")) return;
    try {
      const res = await fetchJson("/api/runs", { method: "POST", body: JSON.stringify(formPayload()) });
      showToast(res.ok ? "Submitted run " + (res.run_id || "") : "Submit returned: " + (res.error || "failed"));
      await loadRuns();
      if (res.run_id) { state.activeRunId = res.run_id; await selectRun(res.run_id); switchTab("status"); }
    } catch (err) { showToast("Submit failed: " + err.message); }
  };
  $("run-selector").onchange = (e) => selectRun(e.target.value);
  if ($("gallery-run-selector")) $("gallery-run-selector").onchange = (e) => selectRun(e.target.value);
  if ($("cli-run-selector")) $("cli-run-selector").onchange = (e) => selectRun(e.target.value);
  $("btn-refresh-run").onclick = async () => { await refreshRunStatus(); };
  $("toggle-autorefresh").onchange = (e) => {
    if (e.target.checked) {
      showToast("Auto-refresh ON (>=" + AUTO_REFRESH_MIN_SECONDS + " s, only PENDING/RUNNING and visible tab).");
      if (hasActiveJob(state.runDetail) && document.visibilityState === "visible") scheduleAutoRefresh();
    } else {
      stopAutoRefresh();
      showToast("Auto-refresh OFF (manual Refresh).");
    }
  };
  $("btn-doctor").onclick = async () => {
    try {
      const d = await fetchJson("/api/doctor");
      openInfo("recon doctor", JSON.stringify(d, null, 2));
    } catch (err) { showToast("Doctor failed: " + err.message); }
  };
  $("btn-fetch-sherds").onclick = fetchSherds;
  $("btn-open-folder").onclick = openFolder;
  $("btn-stage-vqa").onclick = () => stageVisualQa(null);
  $("btn-save-review").onclick = saveLocalReview;
  $("btn-sync-verdict").onclick = syncVerdict;
  try {
    await loadCaptures(false);
  } catch (err) { showToast("Could not load captures: " + err.message); }
  try {
    await loadRuns();
    if (state.activeRunId) await selectRun(state.activeRunId);
  } catch (err) { showToast("Could not load runs: " + err.message); }
  try { await runDryRun(); } catch (err) { /* shown in box */ }
}

init().catch((err) => showToast("UI error: " + err.message));
