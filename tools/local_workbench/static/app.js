/* StripLint Stage 5B Local Engineering Workbench orchestrator.
 * Architectural invariant: ANY sample switch, geometry edit, review edit,
 * calibration change, assumption/budget edit, request start, or error
 * clears ALL derived outputs via clearDerivedOutputs() before rendering.
 */
(function (root) {
  "use strict";

  const G = root.WBGeom;
  const C = root.WBCanvas;
  const O = root.WBOpt;

  const PSTEPS = ["boundary", "pockets", "ruler", "align", "ocr", "review", "optimize", "verify"];

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  const wb = {
    sampleId: "synth_cg",
    sampleSeq: 0,
    optSeq: 0,
    auditSeq: 0,
    optAbort: null,
    auditAbort: null,
    sampleAbort: null,
    data: null,
    rulerData: null,
    twoPointMode: false,
    twoPoints: [],
    frontImg: new Image(),
    foilImg: new Image(),
    warpImg: new Image(),
    rulerImg: new Image(),
    frontTf: null,
    foilTf: null,
    rulerTf: null,
    view: { zoom: 1.0, panX: 0, panY: 0 },
    frontMode: "corners",
    selectedPocketIdx: -1,
    selectedInstId: null,
    selectedTransform: "h_flip",
    partitionMode: "voronoi_from_front_pockets",
    reviewFlags: { foil: false, orient: false, mirror: false, pockets: false, cells: false, top: false },
    instEdits: {},
    lastOptResp: null,
    activeOptRunId: null,
    invalidate(msg) {
      this.reviewFlags = { foil: false, orient: false, mirror: false, pockets: false, cells: false, top: false };
      renderReviewFlags();
      clearDerivedOutputs(msg || "Inputs changed — prior results cleared.", "warn", { clearAudit: true });
      if (msg) showGlobal(msg, "warn");
    },
    reproject,
    refreshWarp,
    selectInstance,
    compareEvent,
  };

  function setProgress(stepStates) {
    PSTEPS.forEach(k => {
      const el = document.querySelector(`.prog-step[data-pstep="${k}"]`);
      if (!el) return;
      el.className = "prog-step" + (stepStates[k] ? " " + stepStates[k] : "");
    });
  }

  function showGlobal(msg, kind) {
    const el = document.getElementById("globalBanner");
    if (!msg) { el.className = "banner hidden"; el.textContent = ""; return; }
    el.className = "banner " + (kind || "info");
    el.textContent = msg;
  }

  function renderFriendlyError(containerId, errPayload, fallbackText) {
    const el = document.getElementById(containerId);
    if (!el) return;
    if (!errPayload && !fallbackText) {
      el.className = "banner danger hidden";
      el.innerHTML = "";
      return;
    }
    let summary = fallbackText || "Action could not be completed.";
    let items = [];
    let tech = "";
    if (errPayload && typeof errPayload === "object") {
      if (errPayload.detail && typeof errPayload.detail === "object") {
        summary = errPayload.detail.summary || summary;
        items = Array.isArray(errPayload.detail.items) ? errPayload.detail.items : [];
        tech = errPayload.detail.technical_details || JSON.stringify(errPayload.detail, null, 2);
      } else if (typeof errPayload.detail === "string") {
        summary = errPayload.detail;
        tech = errPayload.detail;
      } else {
        tech = JSON.stringify(errPayload, null, 2);
      }
    } else if (typeof errPayload === "string") {
      summary = errPayload;
      tech = errPayload;
    }

    const itemsHtml = items.length
      ? `<ul>${items.map(it => {
          const jump = it.action_stage
            ? ` <button class="err-jump" data-stage="${esc(it.action_stage)}" data-target="${esc(it.action_target || "")}">Go to ${esc(it.action_stage)}</button>`
            : "";
          return `<li>${esc(it.message || String(it))}${jump}</li>`;
        }).join("")}</ul>`
      : "";
    const techHtml = tech
      ? `<details><summary>Technical details</summary><pre>${esc(tech)}</pre></details>`
      : "";
    el.className = "banner danger";
    el.innerHTML = `<b>${esc(summary)}</b>${itemsHtml}${techHtml}`;
    el.querySelectorAll(".err-jump").forEach(btn => {
      btn.onclick = () => {
        switchStage(btn.dataset.stage);
        const target = btn.dataset.target && document.getElementById(btn.dataset.target);
        if (target && target.scrollIntoView) target.scrollIntoView({ behavior: "smooth", block: "center" });
      };
    });
  }

  function abortPendingOptAndAudit() {
    wb.optSeq += 1;
    wb.auditSeq += 1;
    if (wb.optAbort) { try { wb.optAbort.abort(); } catch (_) {} wb.optAbort = null; }
    if (wb.auditAbort) { try { wb.auditAbort.abort(); } catch (_) {} wb.auditAbort = null; }
  }

  function clearDerivedOutputs(reason, kind, opts) {
    const o = opts || {};
    if (o.abort !== false) abortPendingOptAndAudit();

    wb.lastOptResp = null;
    wb.activeOptRunId = null;

    const svgMsg = reason || "No optimization result for current selection.";
    O.renderEmptySvg("svgOriginal", svgMsg);
    O.renderEmptySvg("svgOptimized", svgMsg);
    O.renderEmptySvg("svgDiff", svgMsg);

    const kpiHost = document.getElementById("optKpis");
    if (kpiHost) kpiHost.innerHTML = "";
    const pBody = document.getElementById("placementBody");
    if (pBody) pBody.innerHTML = `<tr><td colspan="8" class="sub">${esc(svgMsg)}</td></tr>`;

    const optBanner = document.getElementById("optBanner");
    if (optBanner) {
      if (reason) {
        optBanner.className = "banner " + (kind || "info");
        optBanner.textContent = reason;
      } else {
        optBanner.className = "banner hidden";
        optBanner.textContent = "";
      }
    }
    if (!o.keepError) renderFriendlyError("optErrorBox", null, "");

    const fw = document.getElementById("frontierWrap");
    const fb = document.getElementById("frontierButtons");
    if (fw) fw.style.display = "none";
    if (fb) fb.innerHTML = "";

    const metaBadge = document.getElementById("optMetaBadge");
    if (metaBadge) {
      metaBadge.textContent = o.badgeText || "No run yet";
      metaBadge.className = "badge " + (o.badgeKind || "info");
    }
    updateOptHeaderMeta();

    // Clear Stage 5 compare
    const cs = document.getElementById("compareSummary");
    if (cs) cs.textContent = "Run ANALYZE & OPTIMIZE or Optimize (Stage 4) for the active sample to compare fragments.";
    ["chipsRecovered", "chipsRegressions", "chipsFailures"].forEach(id => {
      const h = document.getElementById(id);
      if (h) h.innerHTML = "<span class='sub'>None — no active run</span>";
    });
    const fd = document.getElementById("fragmentDetail");
    if (fd) fd.innerHTML = "<div class='sub'>Click any fragment ID chip after running optimization for this sample.</div>";

    if (o.clearAudit) {
      const ak = document.getElementById("auditKpis");
      const ad = document.getElementById("auditDetails");
      const ast = document.getElementById("auditStatus");
      if (ak) ak.innerHTML = "";
      if (ad) ad.textContent = "";
      if (ast) ast.textContent = "";
      renderFriendlyError("auditErrorBox", null, "");
    }
  }

  function updateOptHeaderMeta() {
    const d = wb.data;
    const sampleEl = document.getElementById("optMetaSample");
    const pockEl = document.getElementById("optMetaPockets");
    const revEl = document.getElementById("optMetaRevision");
    const dimsEl = document.getElementById("optMetaDims");
    const ctxEl = document.getElementById("activeContextSummary");
    if (!d) {
      if (sampleEl) sampleEl.innerHTML = "<b>Sample:</b> —";
      if (pockEl) pockEl.innerHTML = "<b>Pockets:</b> —";
      if (revEl) revEl.innerHTML = "<b>Revision:</b> —";
      if (dimsEl) dimsEl.innerHTML = "<b>Dimensions:</b> —";
      if (ctxEl) ctxEl.textContent = "Active sample: —";
      return;
    }
    const pCount = d.kind === "synthetic"
      ? (d.snapshot && d.snapshot.geometry && d.snapshot.geometry.cells.length) || 0
      : (d.pockets || []).length;
    const revId = d.kind === "synthetic"
      ? (d.snapshot && d.snapshot.revision && d.snapshot.revision.revision_id) || "synthetic"
      : (d.extraction && d.extraction.revision && d.extraction.revision.revision_id) || "no_extraction";
    const wVal = Number(document.getElementById("simW").value || 0);
    const hVal = Number(document.getElementById("simH").value || 0);
    const dimTxt = d.kind === "synthetic"
      ? "100.0×40.0 mm (canonical)"
      : (wVal > 0 && hVal > 0 ? `${wVal.toFixed(1)}×${hVal.toFixed(1)} mm` : "uncalibrated");
    if (sampleEl) sampleEl.innerHTML = `<b>Sample:</b> ${esc(d.label || wb.sampleId)}`;
    if (pockEl) pockEl.innerHTML = `<b>Pockets:</b> ${pCount}`;
    if (revEl) revEl.innerHTML = `<b>Revision:</b> ${esc(revId)}`;
    if (dimsEl) dimsEl.innerHTML = `<b>Dimensions:</b> ${esc(dimTxt)}`;
    if (ctxEl) ctxEl.textContent = `Active: ${d.label || wb.sampleId} · ${pCount} pockets`;
  }

  function switchStage(name) {
    document.querySelectorAll(".stage-btn").forEach(b => b.classList.toggle("active", b.dataset.stage === name));
    document.querySelectorAll(".stage-panel").forEach(p => p.classList.toggle("active", p.id === "stage-" + name));
    if (name === "detect") {
      C.renderFront(wb);
      C.renderFoil(wb);
      C.renderRulerCanvas(wb);
    }
  }

  async function loadSample(sampleId) {
    const seq = ++wb.sampleSeq;
    if (wb.sampleAbort) { try { wb.sampleAbort.abort(); } catch (_) {} }
    wb.sampleAbort = new AbortController();

    wb.sampleId = sampleId;
    wb.data = null;
    wb.rulerData = null;
    wb.twoPoints = [];
    wb.twoPointMode = false;
    wb.view = { zoom: 1.0, panX: 0, panY: 0 };
    wb.selectedPocketIdx = -1;
    wb.selectedInstId = null;
    wb.partitionMode = "voronoi_from_front_pockets";
    wb.instEdits = {};
    wb.reviewFlags = { foil: false, orient: false, mirror: false, pockets: false, cells: false, top: false };
    document.getElementById("simAcceptAssumptions").checked = false;
    document.getElementById("btnApplyTwoPoint").disabled = true;
    document.getElementById("tpReadout").textContent = "Points selected: 0 / 2";
    document.getElementById("reviewStatus").textContent = "";
    document.getElementById("instanceEditor").innerHTML = "";
    document.getElementById("cropGrid").innerHTML = "";
    document.getElementById("smartReviewGrid").innerHTML = "";
    document.getElementById("smartReviewBanner").className = "banner hidden";
    document.getElementById("d4RankingBanner").className = "banner hidden";
    document.getElementById("rulerKpis").innerHTML = "";
    document.getElementById("rulerLimitBanner").className = "banner hidden";
    document.getElementById("rulerOverlayImg").classList.add("hidden");
    document.getElementById("rulerEmptyMsg").classList.remove("hidden");
    document.getElementById("rulerStatusBadge").textContent = "Not analyzed";
    document.getElementById("rulerStatusBadge").className = "badge info";
    document.getElementById("btnDeletePocket").disabled = true;
    renderReviewFlags();
    setProgress({});

    // P0: Immediately clear ALL stale outputs BEFORE fetching the new sample!
    clearDerivedOutputs(`Loading ${sampleId}...`, "info", { clearAudit: true, badgeText: "Loading", badgeKind: "info" });
    C.clearCanvas("frontCanvas", `Loading ${sampleId}...`);
    C.clearCanvas("foilCanvas", `Loading ${sampleId}...`);
    C.clearCanvas("rulerCanvas", `Loading ${sampleId}...`);

    let r;
    try {
      r = await fetch(`/api/samples/${encodeURIComponent(sampleId)}`, { signal: wb.sampleAbort.signal });
    } catch (err) {
      if (seq !== wb.sampleSeq || (err && err.name === "AbortError")) return;
      showGlobal(`Failed to load ${sampleId}: ${err}`, "danger");
      return;
    }
    if (seq !== wb.sampleSeq) return;
    if (!r.ok) {
      const txt = await r.text();
      clearDerivedOutputs(`Could not load ${sampleId}.`, "danger", { clearAudit: true, badgeText: "Load Error", badgeKind: "danger" });
      showGlobal(`Failed to load ${sampleId}: ${txt}`, "danger");
      return;
    }
    const payload = await r.json();
    if (seq !== wb.sampleSeq || payload.sample_id !== wb.sampleId) return;
    wb.data = payload;

    const btnProv = document.getElementById("btnRunProvisional");
    const btnOpt = document.getElementById("btnRunOptimize");
    const btnAuto = document.getElementById("btnAutoAnalyze");

    if (wb.data.kind === "synthetic") {
      document.getElementById("evidenceBadge").textContent = "ENGINEERING_EVALUATION (synthetic 2x5)";
      document.getElementById("evidenceBadge").className = "badge ok";
      document.getElementById("simAssumptionsBox").style.display = "none";
      document.getElementById("optPhotoOverlay").disabled = true;
      document.getElementById("optPhotoOverlay").checked = false;
      btnProv.classList.add("hidden");
      btnOpt.textContent = "Run Real CP-SAT Optimize";
      btnAuto.disabled = false;
      showGlobal("Canonical synthetic 2x5 fixture loaded. Click ANALYZE & OPTIMIZE (or Stage 4 → Run Real CP-SAT Optimize).", "info");
      renderAuditSynthetic(wb.data.audit_bundle);
      document.getElementById("ocrTableBody").innerHTML = "<tr><td colspan='7' class='sub'>Synthetic fixture — no OCR extraction.</td></tr>";
      document.getElementById("d4Buttons").innerHTML = "<span class='sub'>Not applicable for synthetic fixture.</span>";
      document.getElementById("detectDiag").textContent = "Canonical 2x5 fixture loaded (100×40 mm).";
      document.getElementById("blockersBox").className = "banner hidden";
      clearDerivedOutputs("Synthetic fixture loaded — run ANALYZE & OPTIMIZE or Run Real CP-SAT Optimize.", "info", { clearAudit: false, badgeText: "Ready", badgeKind: "info" });
      setProgress({ boundary: "done", pockets: "done", ruler: "done", align: "done", ocr: "done", review: "done" });
      C.renderFront(wb);
      C.renderFoil(wb);
      C.renderRulerCanvas(wb);
    } else {
      wb.selectedTransform = wb.data.default_transform || "h_flip";
      const isPiiHold = wb.data.cloud_status === "EXCLUDED_PENDING_PII_CONFIRMATION";
      document.getElementById("evidenceBadge").textContent = isPiiHold
        ? "PII HOLD (0 cloud calls)"
        : "PHOTO_AUDIT (uncalibrated px)";
      document.getElementById("evidenceBadge").className = isPiiHold ? "badge danger" : "badge warn";
      document.getElementById("simAssumptionsBox").style.display = "block";
      document.getElementById("optPhotoOverlay").disabled = false;
      btnProv.classList.toggle("hidden", isPiiHold);
      btnProv.disabled = isPiiHold;
      btnOpt.textContent = "Run Formal Confirmed Optimize";
      btnAuto.disabled = false;

      // Apply auto-detected ruler dimensions if backend already supplied them (never silent 100x60!)
      if (wb.data.ruler_summary && (wb.data.ruler_summary.foil_aligned_width_mm || wb.data.ruler_summary.strip_width_mm)) {
        renderRulerResult(wb.data.ruler_summary);
      } else {
        document.getElementById("simW").value = "0";
        document.getElementById("simH").value = "0";
        document.getElementById("simDimsSource").textContent = "Click Analyze Ruler";
        document.getElementById("simDimsSource").className = "badge warn";
      }

      if (wb.data.saved_review) {
        const sr = wb.data.saved_review;
        if (sr.selected_transform) wb.selectedTransform = sr.selected_transform;
        if (sr.foil_corners) wb.data.foil_quad.corners_tl_tr_br_bl_px = sr.foil_corners;
        if (sr.front_corners) wb.data.front_quad.corners_tl_tr_br_bl_px = sr.front_corners;
        if (sr.inst_edits) wb.instEdits = sr.inst_edits;
        if (sr.reviewer) document.getElementById("revName").value = sr.reviewer;
        document.getElementById("reviewStatus").textContent = "Loaded saved local review (confirmations remain unchecked).";
      }

      showGlobal(
        isPiiHold
          ? "strip04_foil.jpg is on PII HOLD (0 cloud calls). Front geometry, cavities, and ruler measurement work offline; OCR & optimization are paused."
          : `Loaded ${wb.data.label} (${wb.data.pockets.length} pockets). Click ANALYZE & OPTIMIZE for automatic ruler scale, review summary, and provisional redesign.`,
        isPiiHold ? "danger" : "warn"
      );

      clearDerivedOutputs(
        isPiiHold
          ? "OCR & optimization paused — strip04 is EXCLUDED_PENDING_PII_CONFIRMATION."
          : `Loaded ${wb.data.label} — click ANALYZE & OPTIMIZE to run real optimization on this ${wb.data.pockets.length}-pocket strip.`,
        isPiiHold ? "danger" : "info",
        { clearAudit: true, badgeText: isPiiHold ? "PII Hold" : "Not Run Yet", badgeKind: isPiiHold ? "danger" : "info" }
      );

      renderD4Buttons();
      renderDetectDiag();
      renderOcrTable();
      renderSmartReview(wb.data.smart_review || null);
      renderReviewFlags();
      setProgress({
        boundary: "done",
        pockets: "done",
        ocr: isPiiHold ? "warn" : "done",
      });

      const localSeq = wb.sampleSeq;
      wb.frontImg = new Image();
      wb.foilImg = new Image();
      wb.rulerImg = new Image();
      wb.frontImg.onload = () => { if (wb.sampleSeq === localSeq) C.renderFront(wb); };
      wb.foilImg.onload = () => { if (wb.sampleSeq === localSeq) { C.renderFoil(wb); refreshWarp(); } };
      wb.rulerImg.onload = () => { if (wb.sampleSeq === localSeq) C.renderRulerCanvas(wb); };
      wb.frontImg.src = `/api/media/${encodeURIComponent(sampleId)}/front`;
      wb.foilImg.src = `/api/media/${encodeURIComponent(sampleId)}/foil`;
      wb.rulerImg.src = `/api/media/${encodeURIComponent(sampleId)}/ruler`;
    }
    updateOptHeaderMeta();
  }

  function applyRulerDimensionsToInputs(rs) {
    if (!rs) return;
    const w = rs.foil_aligned_width_mm || rs.strip_width_mm || rs.estimated_width_mm;
    const h = rs.foil_aligned_height_mm || rs.strip_height_mm || rs.estimated_height_mm;
    if (w > 0) document.getElementById("simW").value = Number(w).toFixed(1);
    if (h > 0) document.getElementById("simH").value = Number(h).toFixed(1);
    const badge = document.getElementById("simDimsSource");
    if (badge) {
      const ok = rs.reliable || rs.status === "calibrated_single_axis" || rs.status === "calibrated_two_point";
      const swapTag = rs.axes_swapped_for_foil ? " · rotated to foil" : "";
      badge.textContent = ok
        ? `Ruler: ${rs.measurement_summary || "single-axis measured"}${swapTag}`
        : `Provisional (${rs.status || "unverified"})`;
      badge.className = "badge " + (ok ? "ok" : "warn");
    }
    updateOptHeaderMeta();
  }

  function renderRulerResult(res) {
    wb.rulerData = res;
    const badge = document.getElementById("rulerStatusBadge");
    const limitBanner = document.getElementById("rulerLimitBanner");
    const kpiHost = document.getElementById("rulerKpis");
    const ok = res.status === "calibrated_single_axis" || res.status === "calibrated_two_point";
    badge.textContent = `${res.status} (conf ${(Number(res.confidence || 0) * 100).toFixed(0)}%)`;
    badge.className = "badge " + (ok ? "ok" : "warn");

    const wVal = res.foil_aligned_width_mm || res.strip_width_mm;
    const hVal = res.foil_aligned_height_mm || res.strip_height_mm;
    const wTxt = wVal ? `${Number(wVal).toFixed(1)} mm` : "—";
    const hTxt = hVal ? `${Number(hVal).toFixed(1)} mm` : "—";
    const ppm = res.pixels_per_mm ? `${Number(res.pixels_per_mm).toFixed(2)} px/mm` : "—";
    const unc = res.pixels_per_mm_uncertainty != null ? `±${Number(res.pixels_per_mm_uncertainty).toFixed(2)} px/mm` : "—";
    const pCnt = res.tick_count != null ? String(res.tick_count) : (res.status === "calibrated_two_point" ? "manual" : "—");
    const pSlope = res.perspective_slope_pct_per_100mm != null ? `${Number(res.perspective_slope_pct_per_100mm).toFixed(1)}%/100mm` : "—";
    const resid = res.tick_residual_rmse_px != null ? `rmse ${Number(res.tick_residual_rmse_px).toFixed(2)} px` : "2-pt span";
    const rulerOrigHorizontal = res.ruler_orientation === "horizontal";
    const parallelIsWidthFoil = res.status === "calibrated_two_point"
      ? false
      : (res.axes_swapped_for_foil ? !rulerOrigHorizontal : rulerOrigHorizontal);
    const wSub = res.status === "calibrated_two_point"
      ? "two_point_manual"
      : (parallelIsWidthFoil ? "ruler_direct_parallel" : "aspect_inferred");
    const hSub = res.status === "calibrated_two_point"
      ? "two_point_manual"
      : (parallelIsWidthFoil ? "aspect_inferred" : "ruler_direct_parallel");
    kpiHost.innerHTML = [
      ["Scale", ppm, unc],
      ["Width (foil frame)", wTxt, wSub],
      ["Height (foil frame)", hTxt, hSub],
      ["Ticks Found", pCnt, res.ruler_orientation || "—"],
      ["Perspective", pSlope, resid],
    ].map(([l, v, d]) => `<div class="kpi-card"><div class="kpi-label">${esc(l)}</div><div class="kpi-val">${esc(v)}</div><div class="kpi-delta neutral">${esc(d)}</div></div>`).join("");

    const notes = [];
    if (Array.isArray(res.warnings)) notes.push(...res.warnings);
    if (Array.isArray(res.retake_guidance) && res.retake_guidance.length) {
      notes.push("Retake guidance: " + res.retake_guidance.join(" "));
    }
    if (notes.length) {
      limitBanner.className = "banner warn";
      limitBanner.textContent = notes.join(" · ");
    } else {
      limitBanner.className = "banner hidden";
    }

    const ovImg = document.getElementById("rulerOverlayImg");
    const emptyMsg = document.getElementById("rulerEmptyMsg");
    if (wb.data && wb.data.kind === "real_photo") {
      ovImg.src = `/api/ruler/${encodeURIComponent(wb.sampleId)}/overlay?_=${Date.now()}`;
      ovImg.classList.remove("hidden");
      emptyMsg.classList.add("hidden");
    }
    if (wVal && hVal) {
      applyRulerDimensionsToInputs(res);
    }
  }

  async function analyzeRulerClick() {
    if (!wb.data || wb.data.kind !== "real_photo") return;
    const seq = wb.sampleSeq;
    document.getElementById("rulerStatusBadge").textContent = "Analyzing...";
    const r = await fetch(`/api/ruler/${encodeURIComponent(wb.sampleId)}`);
    if (seq !== wb.sampleSeq) return;
    if (!r.ok) {
      document.getElementById("rulerStatusBadge").textContent = "Error";
      document.getElementById("rulerStatusBadge").className = "badge danger";
      showGlobal("Ruler analysis failed: " + await r.text(), "danger");
      return;
    }
    const res = await r.json();
    if (seq !== wb.sampleSeq || res.sample_id !== wb.sampleId) return;
    renderRulerResult(res);
    setProgress({
      boundary: "done",
      pockets: "done",
      ruler: res.status === "calibrated_single_axis" ? "done" : "warn",
    });
  }

  async function applyTwoPointClick() {
    if (!wb.data || wb.data.kind !== "real_photo" || wb.twoPoints.length !== 2) return;
    const seq = wb.sampleSeq;
    const distMm = Number(document.getElementById("tpDistanceMm").value || 0);
    const r = await fetch(`/api/ruler/${encodeURIComponent(wb.sampleId)}/two-point`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        p1_px: wb.twoPoints[0],
        p2_px: wb.twoPoints[1],
        known_distance_mm: distMm,
      }),
    });
    if (seq !== wb.sampleSeq) return;
    if (!r.ok) {
      showGlobal("2-point calibration failed: " + await r.text(), "danger");
      return;
    }
    const out = await r.json();
    if (seq !== wb.sampleSeq || out.sample_id !== wb.sampleId) return;
    wb.invalidate("2-point ruler scale updated; prior optimization results cleared.");
    renderRulerResult(out);
    showGlobal(`2-point fallback applied: ${Number(out.pixels_per_mm || 0).toFixed(2)} px/mm.`, "ok");
  }

  function renderD4Buttons() {
    const host = document.getElementById("d4Buttons");
    host.innerHTML = "";
    const ranking = wb.data && wb.data.orientation_ranking;
    const scoreMap = {};
    if (ranking && Array.isArray(ranking.candidates)) {
      ranking.candidates.forEach(c => { scoreMap[c.transform] = c; });
    }
    const banner = document.getElementById("d4RankingBanner");
    const recTf = ranking && (ranking.recommended_transform || ranking.top_transform);
    const recScore = recTf && scoreMap[recTf] ? Number(scoreMap[recTf].total_score || 0) : 0;
    if (ranking && recTf) {
      banner.className = ranking.ambiguous ? "banner warn" : "banner info";
      banner.textContent =
        `Auto-ranked top D4: ${recTf} (${(recScore * 100).toFixed(0)}%, gap ${Number(ranking.score_gap_top2 || 0).toFixed(3)})` +
        (ranking.symmetry_explanation ? ` · ${ranking.symmetry_explanation}` : "") +
        (ranking.ambiguous ? " · Ambiguous — verify orientation physically before formal Audit." : "");
    } else {
      banner.className = "banner hidden";
    }

    G.D4.forEach(t => {
      const b = document.createElement("button");
      const sc = scoreMap[t];
      const isTop = recTf === t;
      b.className = "d4-btn" + (wb.selectedTransform === t ? " active" : "") + (isTop ? " top-rank" : "");
      b.innerHTML = esc(t) + (sc ? ` <span class="rank-tag">${(Number(sc.total_score || 0) * 100).toFixed(0)}%</span>` : "");
      b.onclick = () => {
        wb.selectedTransform = t;
        wb.invalidate("D4 orientation changed to " + t + "; prior results cleared while reprojecting.");
        renderD4Buttons();
        reproject();
        refreshWarp();
      };
      host.appendChild(b);
    });
  }

  function refreshWarp() {
    if (!wb.data || wb.data.kind !== "real_photo") return;
    const seq = wb.sampleSeq;
    const fc = encodeURIComponent(JSON.stringify(wb.data.front_quad.corners_tl_tr_br_bl_px));
    const bc = encodeURIComponent(JSON.stringify(wb.data.foil_quad.corners_tl_tr_br_bl_px));
    const next = new Image();
    next.onload = () => { if (wb.sampleSeq === seq) { wb.warpImg = next; C.renderFoil(wb); } };
    next.src = `/api/warp/${encodeURIComponent(wb.sampleId)}?transform=${wb.selectedTransform}&front_corners=${fc}&foil_corners=${bc}&_=${Date.now()}`;
  }

  async function reproject(adjustCavities) {
    if (!wb.data || wb.data.kind !== "real_photo") return;
    const seq = wb.sampleSeq;
    const r = await fetch("/api/geometry/project", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sample_id: wb.sampleId,
        front_size_px: wb.data.front_size_px,
        foil_corners_tl_tr_br_bl_px: wb.data.foil_quad.corners_tl_tr_br_bl_px,
        transform: wb.selectedTransform,
        pockets: wb.data.pockets,
        adjust_cavities: !!adjustCavities,
      }),
    });
    if (seq !== wb.sampleSeq) return;
    if (!r.ok) { showGlobal("Geometry projection failed: " + await r.text(), "danger"); return; }
    const out = await r.json();
    if (seq !== wb.sampleSeq) return;
    wb.data.rectified_size_px = out.rectified_size_px;
    wb.data.foil_quad.applied_foil_corners_digest = out.foil_corners_digest;
    wb.data.projected_cavities = out.projected_cavities;
    wb.data.registration_validation = out.registration_validation;
    wb.data.outline_polygon = out.outline_polygon;
    wb.data.cells = out.cells;
    wb.data.seam_polylines = out.seam_polylines;
    wb.data.topology_validation = out.topology_validation;
    wb.data.out_of_quad_instances = out.out_of_quad_instances || [];
    wb.partitionMode = (out.seam_adjustment && out.seam_adjustment.adjusted)
      ? "custom_foil_rectified"
      : "voronoi_from_front_pockets";
    if (adjustCavities || wb.lastOptResp || wb.activeOptRunId) {
      wb.invalidate(adjustCavities ? "Seams adjusted away from cavities; prior optimization results cleared." : "Geometry reprojected; prior optimization results cleared.");
    }
    renderDetectDiag(out.seam_adjustment);
    C.renderFront(wb);
    C.renderFoil(wb);
  }

  function renderDetectDiag(seamAdj) {
    const d = wb.data;
    if (!d || d.kind !== "real_photo") return;
    const fq = d.foil_quad, reg = d.registration_validation, topo = d.topology_validation;
    const ooq = d.out_of_quad_instances || [];
    const clipped = (d.pockets || []).filter(p => p.glare_protrusion_clipped).length;
    const msg =
      `foil_source=${fq.boundary_source} | touch=${JSON.stringify(fq.border_contact_edges)} | ` +
      `pockets=${d.pockets.length} (glare_clipped=${clipped}) | rect=${d.rectified_size_px.join("x")} px | partition=${wb.partitionMode} | ` +
      `reg_valid=${reg.valid} (rt=${reg.round_trip_max_error_px.toFixed(4)}px) | ` +
      `topo_valid=${topo.valid} | cavity_cut_violations=${(topo.cavity_cut_violations || []).length}` +
      (ooq.length ? ` | out_of_quad_instances=${ooq.length}` : "") +
      (seamAdj ? ` | seam_adjust_feasible=${seamAdj.feasible}, adjusted=${seamAdj.adjusted}` : "");
    document.getElementById("detectDiag").textContent = msg;
    const box = document.getElementById("blockersBox");
    const ooqMsgs = ooq.map(x => `Instance ${x.instance_id} (${x.type}) extends outside foil quad — drag corners or edit polygon before formal Audit.`);
    const blockers = [...(reg.errors || []), ...(topo.errors || []), ...ooqMsgs];
    if (blockers.length) {
      box.className = "banner warn";
      box.textContent = "Geometry / Partition Blockers: " + blockers.join(" | ");
    } else {
      box.className = "banner hidden";
    }
  }

  function formatReviewItem(item) {
    if (!item || typeof item !== "object") return String(item || "");
    if (item.field_type && item.representative_value) {
      return `${item.field_type}: "${item.representative_value}" (${item.visible_occurrences || 1}×)`;
    }
    if (item.field_type && item.display_candidate) {
      return `${item.field_type} ${item.instance_id || ""}: ${item.display_candidate} (${item.reason || "review"})`;
    }
    if (item.pocket_id) {
      return `${item.pocket_id}: conf=${Number(item.confidence || 0).toFixed(2)} — ${item.reason || "check outline"}`;
    }
    if (item.examples && item.examples.length) {
      return `${item.examples.join(" / ")} (${item.count || 1}×, ${item.script || "mixed"})`;
    }
    if (item.status && item.reason) {
      return `${item.status}: ${item.reason}`;
    }
    if (item.strip_width_mm && item.strip_height_mm) {
      return `${Number(item.strip_width_mm).toFixed(1)}×${Number(item.strip_height_mm).toFixed(1)} mm (${item.placement_granularity || ""})`;
    }
    return item.reason || item.kind || JSON.stringify(item);
  }

  function renderSmartReview(sr) {
    const banner = document.getElementById("smartReviewBanner");
    const grid = document.getElementById("smartReviewGrid");
    if (!sr || !Array.isArray(sr.groups)) {
      banner.className = "banner hidden";
      grid.innerHTML = "<div class='sub'>Click ANALYZE &amp; OPTIMIZE to populate the grouped Smart Review summary.</div>";
      return;
    }
    const reqCnt = sr.required_actions_count != null ? sr.required_actions_count : (sr.required_human_actions_count || 0);
    banner.className = reqCnt > 0 ? "banner warn" : "banner ok";
    banner.textContent =
      `Smart Review: ${reqCnt} action group(s) need human check for formal PHOTO_AUDIT` +
      (sr.unresolved_fields && sr.unresolved_fields.length ? ` · Unresolved fields: ${sr.unresolved_fields.join(", ")}` : "") +
      (sr.summary_bullets && sr.summary_bullets.length ? ` · ${sr.groups.length} grouped section(s)` : "");
    grid.innerHTML = sr.groups.map(g => {
      const sevCls = g.severity === "info" ? "ok" : (g.severity === "action_required" ? "danger" : "warn");
      const items = Array.isArray(g.items) ? g.items : [];
      return `<div class="summary-tile">
        <h4>${esc(g.title)} <span class="badge ${sevCls}">${items.length}</span></h4>
        <ul>${items.length ? items.slice(0, 6).map(x => `<li>${esc(formatReviewItem(x))}</li>`).join("") : "<li class='sub'>None</li>"}</ul>
        ${g.recommended_action ? `<div class="sub" style="margin-top:4px">${esc(g.recommended_action)}</div>` : ""}
      </div>`;
    }).join("");
  }

  function renderOcrTable() {
    const tbody = document.getElementById("ocrTableBody");
    const evs = (wb.data && wb.data.ocr_evidence) || [];
    if (!evs.length) {
      tbody.innerHTML = "<tr><td colspan='7' class='sub'>No extraction available (strip04 excluded pending PII check).</td></tr>";
      return;
    }
    tbody.innerHTML = evs.map(ev => {
      const ed = wb.instEdits[ev.instance_id] || {};
      const sel = ev.instance_id === wb.selectedInstId;
      const disp = ev.display_is_placeholder
        ? `<span class="badge warn">${esc(ev.display_candidate || "unresolved")}</span>`
        : esc(ev.display_candidate || ev.raw || "null");
      return `<tr class="${sel ? "selected" : ""}" data-iid="${esc(ev.instance_id)}">
        <td><input type="checkbox" class="inst-chk" data-iid="${esc(ev.instance_id)}" ${ed.confirmed ? "checked" : ""}></td>
        <td><span class="badge info">${esc(ev.field_type)}</span></td>
        <td class="mono">${disp}</td>
        <td class="mono">${esc(ev.raw === null ? "null" : ev.raw)}</td>
        <td>${esc(ed.observation_state || (ev.raw === null ? "unreadable" : ev.is_incomplete_fragment ? "partial" : "visible"))}</td>
        <td>${esc(ed.review_state || "unreviewed")}</td>
        <td class="mono">${esc(ed.approved_value_ref || "—")}</td>
      </tr>`;
    }).join("");

    tbody.querySelectorAll("tr[data-iid]").forEach(tr => {
      tr.onclick = () => selectInstance(tr.dataset.iid);
    });
    tbody.querySelectorAll(".inst-chk").forEach(cb => {
      cb.onclick = e => {
        e.stopPropagation();
        const iid = cb.dataset.iid;
        wb.instEdits[iid] = wb.instEdits[iid] || {};
        wb.instEdits[iid].confirmed = cb.checked;
        if (!cb.checked) wb.reviewFlags.top = false;
        renderReviewFlags();
      };
    });
  }

  function selectInstance(iid) {
    wb.selectedInstId = iid;
    const ev = (wb.data.ocr_evidence || []).find(e => e.instance_id === iid);
    const inst = (wb.data.extraction.instances || []).find(i => i.instance_id === iid);
    if (!ev || !inst) return;
    renderOcrTable();
    C.renderFoil(wb);

    const ed = wb.instEdits[iid] || {};
    const host = document.getElementById("instanceEditor");
    host.innerHTML = `
      <div class="toolbar"><b>${esc(iid)}</b> <span class="badge info">${esc(ev.field_type)}</span>
        ${ev.display_is_placeholder ? `<span class="badge warn">Display placeholder (? unverified): ${esc(ev.display_candidate)}</span>` : ""}
        ${ev.is_incomplete_fragment ? `<span class="badge danger">Incomplete fragment stub</span>` : ""}
      </div>
      <div class="sub" style="margin-bottom:6px">
        Prefix: <b>${esc(ev.visible_prefix || "—")}</b> | Suffix: <b>${esc(ev.visible_suffix || "—")}</b> |
        Reason: ${esc(ev.uncertainty_reason || "—")}
      </div>
      <div class="toolbar">
        <label>Verified raw <input id="edRaw" type="text" value="${esc(ed.raw !== undefined ? (ed.raw || "") : (inst.raw || ""))}"></label>
        <label>Obs <select id="edObs"><option>visible</option><option>partial</option><option>unreadable</option><option>absent</option></select></label>
        <label>Review <select id="edRev"><option>unreviewed</option><option>confirmed</option><option>edited</option><option>rejected</option></select></label>
        <label>Approved ref <input id="edRef" type="text" value="${esc(ed.approved_value_ref || "")}"></label>
        <button id="btnApplyEd" class="primary">Apply Correction</button>
      </div>`;
    document.getElementById("edObs").value = ed.observation_state || inst.observation_state;
    document.getElementById("edRev").value = ed.review_state || inst.review_state;
    document.getElementById("btnApplyEd").onclick = () => {
      const obs = document.getElementById("edObs").value;
      wb.instEdits[iid] = {
        raw: (obs === "unreadable" || obs === "absent") ? null : (document.getElementById("edRaw").value.trim() || null),
        observation_state: obs,
        review_state: document.getElementById("edRev").value,
        approved_value_ref: document.getElementById("edRef").value.trim() || null,
        confirmed: false,
      };
      wb.invalidate("OCR evidence edited; confirmations and prior optimization results cleared.");
      renderOcrTable();
    };

    const variants = [
      ["original", "1. Original Crop"],
      ["oriented_magnified", "2. Rotated +90 CCW (4×)"],
      ["oriented_magnified_alt", "3. Rotated -90 CW (4×)"],
      ["clahe_contrast", "4. CLAHE Contrast"],
      ["sharpened", "5. Unsharp Mask"],
      ["grayscale", "6. Grayscale"],
      ["adaptive_threshold", "7. Adaptive Threshold"],
    ];
    document.getElementById("cropInfo").textContent =
      `Deterministic non-generative previews for ${iid} (${ev.field_type}${ev.is_vertical_text ? ", vertical auto-rotated" : ""}).`;
    document.getElementById("cropGrid").innerHTML = variants.map(([v, label]) =>
      `<div class="crop-tile"><div class="sub" style="margin-bottom:4px">${esc(label)}</div>
       <img src="/api/ocr-preview/${encodeURIComponent(wb.sampleId)}/${encodeURIComponent(iid)}/${v}" alt="${esc(label)}"></div>`
    ).join("");
  }

  function renderReviewFlags() {
    document.getElementById("chkFoil").checked = wb.reviewFlags.foil;
    document.getElementById("chkOrient").checked = wb.reviewFlags.orient;
    document.getElementById("chkMirror").checked = wb.reviewFlags.mirror;
    document.getElementById("chkPockets").checked = wb.reviewFlags.pockets;
    document.getElementById("chkCells").checked = wb.reviewFlags.cells;
    document.getElementById("chkTop").checked = wb.reviewFlags.top;
  }

  function buildStage4bBundle() {
    const d = wb.data;
    const ext = d.extraction;
    if (!ext) return null;
    const digest = G.foilCornersDigest(d.foil_quad.corners_tl_tr_br_bl_px);
    return {
      schema_version: "stage4b.v1",
      status: wb.reviewFlags.top ? "REVIEWER_CONFIRMED" : "CANDIDATE_PROPOSAL_UNCONFIRMED",
      strip_id: wb.sampleId,
      human_confirmation_required: true,
      confirmed: wb.reviewFlags.top,
      reviewer: document.getElementById("revName").value.trim(),
      review_notes: "Reviewed in StripLint Stage 5B Local Workbench",
      source_extraction_path: `tmp/real_results_stage4/live_runs/${wb.sampleId}/extraction.json`,
      cloud_status: d.cloud_status,
      source_revision_id: ext.revision.revision_id,
      source_revision_digest: ext.revision.revision_digest || null,
      source_artifact_digest: ext.revision.artifact_digest,
      foil_rectification_proposal: {
        confirmed: wb.reviewFlags.foil,
        corners_tl_tr_br_bl_px: d.foil_quad.corners_tl_tr_br_bl_px,
        applied_foil_corners_digest: digest,
        unit: "px", scale_calibrated: false,
      },
      orientation_correspondence: {
        confirmed: wb.reviewFlags.orient,
        selected_transform: wb.selectedTransform,
        mirror_verified: wb.reviewFlags.mirror,
      },
      pocket_proposals: {
        confirmed: wb.reviewFlags.pockets,
        front_strip_quad_px: d.front_quad.corners_tl_tr_br_bl_px,
        front_rectified_size_px: d.front_size_px,
        items: d.pockets.map(p => ({ ...p, confirmed: wb.reviewFlags.pockets })),
      },
      cell_partition_proposal: {
        confirmed: wb.reviewFlags.cells,
        status: wb.reviewFlags.cells ? "REVIEWER_CONFIRMED" : "PROPOSED_UNCONFIRMED",
        partition_mode: wb.partitionMode || "voronoi_from_front_pockets",
        geometry_id: `geom-${wb.sampleId}-wb-px`,
        unit: "px", path_policy: "unrestricted_shared_edge",
        applied_transform: wb.selectedTransform,
        applied_foil_corners_digest: digest,
        outline_polygon: d.outline_polygon,
        cells: d.cells,
        seam_polylines: d.seam_polylines,
      },
      instance_confirmations: ext.instances.map(inst => {
        const ed = wb.instEdits[inst.instance_id] || {};
        const obs = ed.observation_state || inst.observation_state;
        return {
          confirmed: !!ed.confirmed,
          coordinate_frame: "foil_image",
          instance_id: inst.instance_id,
          type: inst.type,
          original_raw: inst.original_raw,
          raw: ed.raw !== undefined ? ed.raw : inst.raw,
          approved_value_ref: ed.approved_value_ref || inst.approved_value_ref || null,
          semantic_group: inst.semantic_group || null,
          observation_state: obs,
          review_state: ed.review_state || inst.review_state,
          polygon: inst.polygon,
          issue: inst.issue || null,
        };
      }),
    };
  }

  function renderAuditSynthetic(bundle) {
    const pop = bundle.population_summary.all_connected;
    document.getElementById("auditKpis").innerHTML = [
      ["Mode", bundle.execution_mode_used, bundle.evidence_level],
      ["Total Events", String(pop.total_events), "all_connected"],
      ["Outgoing", `${pop.outgoing_successes}/${pop.total_events}`, `${(pop.outgoing_metrics.stable * 100).toFixed(2)}%`],
      ["Joint", `${pop.joint_successes}/${pop.total_events}`, `${(pop.joint_metrics.stable * 100).toFixed(2)}%`],
      ["Pairs", `${pop.pair_successes}/${pop.pair_total}`, "2-cell cuts"],
      ["Singletons", `${pop.singleton_successes}/${pop.singleton_total}`, "1-cell cuts"],
    ].map(([l, v, s]) => `<div class="kpi-card"><div class="kpi-label">${esc(l)}</div><div class="kpi-val">${esc(v)}</div><div class="kpi-delta neutral">${esc(s)}</div></div>`).join("");
    document.getElementById("auditDetails").textContent = "Bundle ID: " + bundle.bundle_id + " | Triage items: " + bundle.triage_queue.length;
  }

  async function runAuditClick() {
    if (!wb.data) return;
    const status = document.getElementById("auditStatus");
    if (wb.auditAbort) { try { wb.auditAbort.abort(); } catch (_) {} }
    wb.auditAbort = new AbortController();
    const seq = ++wb.auditSeq;
    const sampleId = wb.sampleId;

    document.getElementById("auditKpis").innerHTML = "";
    document.getElementById("auditDetails").textContent = "";
    renderFriendlyError("auditErrorBox", null, "");
    status.textContent = "Running deterministic engine...";

    const body = wb.data.kind === "real_photo" ? JSON.stringify({ bundle: buildStage4bBundle() }) : "{}";
    let r;
    try {
      r = await fetch(`/api/audit/${encodeURIComponent(sampleId)}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body, signal: wb.auditAbort.signal,
      });
    } catch (err) {
      if (seq !== wb.auditSeq || (err && err.name === "AbortError")) return;
      status.textContent = "Error";
      renderFriendlyError("auditErrorBox", String(err), "Audit request failed.");
      return;
    }
    if (seq !== wb.auditSeq || sampleId !== wb.sampleId) return;
    if (!r.ok) {
      let errJson = null;
      try { errJson = await r.json(); } catch (_) { errJson = await r.text(); }
      status.textContent = "Blocked — review items below.";
      renderFriendlyError("auditErrorBox", errJson, "Formal audit requires review confirmation before proceeding.");
      showGlobal("Formal audit refused — unresolved review items remain.", "warn");
      return;
    }
    const out = await r.json();
    if (seq !== wb.auditSeq || out.sample_id !== wb.sampleId) return;
    status.textContent = `Completed (${out.evidence_level}).`;
    renderAuditSynthetic(out.audit.bundle);
  }

  function getOptPayload(isProvisional) {
    const payload = {
      mode: document.getElementById("optMode").value,
      granularity: document.getElementById("optGranularity").value,
      extra_copies: Number(document.getElementById("optExtra").value || 0),
      target_joint_fraction: Number(document.getElementById("optTarget").value || 35) / 100,
      allow_relocation: document.getElementById("optReloc").checked,
      fixed_sites_only: document.getElementById("optFixedOnly").checked,
      protect_floors: document.getElementById("optFloors").checked,
      allow_printing_over_cavities: document.getElementById("simAllowOverCav").checked,
    };
    if (wb.data && wb.data.kind === "real_photo" && !isProvisional) {
      const effAllowReloc = payload.fixed_sites_only ? false : payload.allow_relocation;
      payload.bundle = buildStage4bBundle();
      payload.assumptions = {
        assumptions_accepted_by_reviewer: document.getElementById("simAcceptAssumptions").checked,
        reviewer: document.getElementById("revName").value.trim(),
        strip_width_mm: Number(document.getElementById("simW").value || 0),
        strip_height_mm: Number(document.getElementById("simH").value || 0),
        pocket_margin_mm: Number(document.getElementById("simPM").value || 0.5),
        placement_granularity: payload.granularity,
        allow_printing_over_cavities: payload.allow_printing_over_cavities,
        allow_relocation_of_existing: effAllowReloc,
        synthetic_placeholders: { BATCH: document.getElementById("simPhBatch").value.trim() },
      };
    }
    return payload;
  }

  async function runOptimizeClick() {
    if (!wb.data) return;
    const sampleId = wb.sampleId;
    clearDerivedOutputs(`Running real OR-Tools CP-SAT solver for ${sampleId}...`, "info", { badgeText: "Solving...", badgeKind: "info" });
    const seq = wb.optSeq;
    wb.optAbort = new AbortController();
    setProgress({ ...getBaseProgress(), optimize: "running" });

    let r;
    try {
      r = await fetch(`/api/optimize/${encodeURIComponent(sampleId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(getOptPayload(false)),
        signal: wb.optAbort.signal,
      });
    } catch (err) {
      if (seq !== wb.optSeq || (err && err.name === "AbortError")) return;
      clearDerivedOutputs("Optimization request failed.", "danger", { badgeText: "Error", badgeKind: "danger" });
      renderFriendlyError("optErrorBox", String(err), "Could not contact local solver.");
      setProgress({ ...getBaseProgress(), optimize: "error" });
      return;
    }
    if (seq !== wb.optSeq || sampleId !== wb.sampleId) return;
    if (!r.ok) {
      let errJson = null;
      try { errJson = await r.json(); } catch (_) { errJson = await r.text(); }
      clearDerivedOutputs("Optimization blocked — previous results were cleared.", "warn", { badgeText: "Blocked", badgeKind: "warn", keepError: true });
      renderFriendlyError("optErrorBox", errJson, "Optimization needs review or valid assumptions first.");
      showGlobal("Optimization blocked — see checklist in Stage 4 OPTIMIZE.", "warn");
      setProgress({ ...getBaseProgress(), optimize: "warn" });
      return;
    }
    const resp = await r.json();
    if (seq !== wb.optSeq || resp.sample_id !== wb.sampleId) return;
    wb.lastOptResp = resp;
    wb.activeOptRunId = resp.opt_run_id || null;
    O.renderOptimizationResult(wb, resp);
    const verified = !!(resp.result && resp.result.independent_check_passed);
    setProgress({ ...getBaseProgress(), optimize: "done", verify: verified ? "done" : "warn" });
    showGlobal(`Real CP-SAT optimization completed for ${resp.sample_id}` + (verified ? " & independently verified." : "."), verified ? "ok" : "warn");
  }

  function getBaseProgress() {
    if (!wb.data || wb.data.kind === "synthetic") {
      return { boundary: "done", pockets: "done", ruler: "done", align: "done", ocr: "done", review: "done" };
    }
    const isPii = wb.data.cloud_status === "EXCLUDED_PENDING_PII_CONFIRMATION";
    return {
      boundary: "done",
      pockets: "done",
      ruler: wb.rulerData && wb.rulerData.status === "calibrated_single_axis" ? "done" : (wb.rulerData ? "warn" : ""),
      align: "done",
      ocr: isPii ? "warn" : "done",
      review: "done",
    };
  }

  async function autoAnalyzeClick() {
    if (!wb.data) return;
    const sampleId = wb.sampleId;
    clearDerivedOutputs(`Running automatic pipeline for ${sampleId}...`, "info", { badgeText: "Analyzing...", badgeKind: "info" });
    const seq = wb.optSeq;
    wb.optAbort = new AbortController();
    setProgress({ boundary: "running", pockets: "running", ruler: "running", align: "running", ocr: "running", review: "running", optimize: "running" });

    const payload = getOptPayload(true);
    if (wb.data.kind === "real_photo") {
      payload.selected_transform = wb.selectedTransform;
      payload.foil_corners_tl_tr_br_bl_px = wb.data.foil_quad.corners_tl_tr_br_bl_px;
      payload.front_corners_tl_tr_br_bl_px = wb.data.front_quad.corners_tl_tr_br_bl_px;
      payload.pockets = wb.data.pockets;
      payload.override_width_mm = Number(document.getElementById("simW").value || 0) || null;
      payload.override_height_mm = Number(document.getElementById("simH").value || 0) || null;
      payload.pocket_margin_mm = Number(document.getElementById("simPM").value || 0.5);
    }

    let r;
    try {
      r = await fetch(`/api/auto-analyze/${encodeURIComponent(sampleId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: wb.optAbort.signal,
      });
    } catch (err) {
      if (seq !== wb.optSeq || (err && err.name === "AbortError")) return;
      clearDerivedOutputs("Auto-analysis failed.", "danger", { badgeText: "Error", badgeKind: "danger" });
      renderFriendlyError("optErrorBox", String(err), "Auto-analysis request failed.");
      setProgress({ optimize: "error" });
      return;
    }
    if (seq !== wb.optSeq || sampleId !== wb.sampleId) return;
    if (!r.ok) {
      let errJson = null;
      try { errJson = await r.json(); } catch (_) { errJson = await r.text(); }
      clearDerivedOutputs("Auto-analysis could not complete optimization.", "warn", { badgeText: "Blocked", badgeKind: "warn", keepError: true });
      renderFriendlyError("optErrorBox", errJson, "Auto-analysis needs one or more inputs.");
      switchStage("optimize");
      return;
    }
    const resp = await r.json();
    if (seq !== wb.optSeq || resp.sample_id !== wb.sampleId) return;

    if (resp.ruler_result) renderRulerResult(resp.ruler_result);
    if (resp.orientation_ranking && wb.data.kind === "real_photo") {
      wb.data.orientation_ranking = resp.orientation_ranking;
      renderD4Buttons();
    }
    if (resp.smart_review) renderSmartReview(resp.smart_review);
    if (resp.stage_statuses) setProgress(resp.stage_statuses);

    if (resp.optimization && resp.optimization.result) {
      wb.lastOptResp = resp.optimization;
      wb.activeOptRunId = resp.optimization.opt_run_id || null;
      O.renderOptimizationResult(wb, resp.optimization);
      switchStage("optimize");
      showGlobal(
        resp.optimization.is_provisional_simulation
          ? `Provisional hypothetical redesign generated for ${resp.sample_id} (${resp.optimization.result.baseline_snapshot.geometry.cells.length} pockets). Formal PHOTO_AUDIT still requires human confirmation.`
          : `Analysis & optimization completed for ${resp.sample_id}.`,
        resp.optimization.is_provisional_simulation ? "purple" : "ok"
      );
    } else {
      const msg = resp.message || "Geometry & ruler analyzed; optimization paused.";
      clearDerivedOutputs(msg, "warn", { badgeText: resp.pii_hold ? "PII Hold" : "Paused", badgeKind: "warn", keepError: true });
      if (resp.error_payload) renderFriendlyError("optErrorBox", { detail: resp.error_payload }, msg);
      showGlobal(msg, resp.pii_hold ? "danger" : "warn");
    }
    updateOptHeaderMeta();
  }

  async function compareEvent(eid, cells) {
    if (!wb.lastOptResp || !wb.activeOptRunId) {
      showGlobal("No active optimization run for this sample — run ANALYZE & OPTIMIZE first.", "warn");
      return;
    }
    const seq = wb.optSeq;
    const sampleId = wb.sampleId;
    const r = await fetch(`/api/compare-fragment/${encodeURIComponent(sampleId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ opt_run_id: wb.activeOptRunId, outgoing_cells: cells }),
    });
    if (seq !== wb.optSeq || sampleId !== wb.sampleId) return;
    if (!r.ok) {
      showGlobal("Fragment compare unavailable: " + await r.text(), "warn");
      return;
    }
    O.renderFragmentComparison(await r.json());
  }

  async function init() {
    document.querySelectorAll(".stage-btn").forEach(b => { b.onclick = () => switchStage(b.dataset.stage); });
    const sel = document.getElementById("sampleSelect");
    const sr = await fetch("/api/samples");
    const sdata = await sr.json();
    sdata.samples.forEach(s => {
      const opt = document.createElement("option");
      opt.value = s.sample_id; opt.textContent = s.label;
      sel.appendChild(opt);
    });
    sel.onchange = () => loadSample(sel.value);

    document.getElementById("btnAutoAnalyze").onclick = autoAnalyzeClick;
    document.getElementById("btnRunProvisional").onclick = autoAnalyzeClick;
    document.getElementById("btnContinueProvisional").onclick = autoAnalyzeClick;
    document.getElementById("btnRunAudit").onclick = runAuditClick;
    document.getElementById("btnRunOptimize").onclick = runOptimizeClick;

    document.getElementById("btnZoomIn").onclick = () => { wb.view.zoom = Math.min(6, wb.view.zoom * 1.2); C.renderFront(wb); C.renderFoil(wb); };
    document.getElementById("btnZoomOut").onclick = () => { wb.view.zoom = Math.max(0.4, wb.view.zoom / 1.2); C.renderFront(wb); C.renderFoil(wb); };
    document.getElementById("btnZoomReset").onclick = () => { wb.view = { zoom: 1, panX: 0, panY: 0 }; C.renderFront(wb); C.renderFoil(wb); };
    document.getElementById("btnModeCorners").onclick = () => { wb.frontMode = "corners"; document.getElementById("btnModeCorners").className = "active"; document.getElementById("btnModeAddPocket").className = ""; };
    document.getElementById("btnModeAddPocket").onclick = () => { wb.frontMode = "add_pocket"; document.getElementById("btnModeAddPocket").className = "active"; document.getElementById("btnModeCorners").className = ""; };
    document.getElementById("btnDeletePocket").onclick = () => {
      if (wb.selectedPocketIdx >= 0 && wb.data && wb.data.pockets) {
        wb.data.pockets.splice(wb.selectedPocketIdx, 1);
        wb.selectedPocketIdx = -1;
        document.getElementById("btnDeletePocket").disabled = true;
        wb.invalidate("Deleted pocket; prior optimization results cleared.");
        reproject();
      }
    };
    ["lyrOutline", "lyrCavity", "lyrRawCavity", "lyrCenters", "lyrCells", "lyrSeams", "lyrText", "lyrWarp", "warpOpacity"].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.oninput = () => { C.renderFront(wb); C.renderFoil(wb); };
    });
    document.getElementById("btnReproject").onclick = () => reproject(false);
    document.getElementById("btnAdjustSeams").onclick = () => reproject(true);

    // Ruler controls
    document.getElementById("btnAnalyzeRuler").onclick = analyzeRulerClick;
    document.getElementById("btnModeTwoPoint").onclick = () => {
      wb.twoPointMode = !wb.twoPointMode;
      document.getElementById("btnModeTwoPoint").classList.toggle("active", wb.twoPointMode);
      showGlobal(wb.twoPointMode ? "Click two known ruler marks on the 2-Point Fallback Canvas." : "", "info");
    };
    document.getElementById("btnApplyTwoPoint").onclick = applyTwoPointClick;
    document.getElementById("btnClearTwoPoint").onclick = () => {
      wb.twoPoints = [];
      document.getElementById("btnApplyTwoPoint").disabled = true;
      document.getElementById("tpReadout").textContent = "Points selected: 0 / 2";
      C.renderRulerCanvas(wb);
    };

    // Smart Review quick buttons
    document.getElementById("btnJumpBatch").onclick = () => {
      const batchEv = ((wb.data && wb.data.ocr_evidence) || []).find(e => e.field_type === "BATCH");
      if (batchEv) selectInstance(batchEv.instance_id);
      else showGlobal("No BATCH occurrence on this sample.", "info");
    };
    document.getElementById("btnJumpOrient").onclick = () => switchStage("detect");
    document.getElementById("btnJumpRuler").onclick = () => {
      switchStage("detect");
      document.getElementById("rulerCard").scrollIntoView({ behavior: "smooth" });
    };
    document.getElementById("btnAcceptAssumpQuick").onclick = () => {
      document.getElementById("simAcceptAssumptions").checked = true;
      showGlobal("Hypothetical simulation assumptions accepted for provisional runs (does NOT confirm PHOTO_AUDIT).", "info");
    };
    document.getElementById("btnConfirmCleanBatch").onclick = () => {
      const evs = (wb.data && wb.data.ocr_evidence) || [];
      let count = 0;
      evs.forEach(ev => {
        if (ev.raw && !ev.display_is_placeholder && !ev.is_incomplete_fragment) {
          wb.instEdits[ev.instance_id] = wb.instEdits[ev.instance_id] || {};
          wb.instEdits[ev.instance_id].confirmed = true;
          count += 1;
        }
      });
      renderOcrTable();
      showGlobal(`Marked ${count} unflagged visible occurrence(s) confirmed. Ambiguous/partial items remain unchecked.`, "info");
    };

    // P0: ANY change to optimization parameters, assumptions, or budgets immediately clears stale results!
    [
      "optMode", "optGranularity", "optExtra", "optTarget", "optReloc", "optFixedOnly", "optFloors",
      "simW", "simH", "simPM", "simPhBatch", "simAllowOverCav", "simAcceptAssumptions",
    ].forEach(id => {
      const el = document.getElementById(id);
      if (!el) return;
      const onEdit = () => {
        updateOptHeaderMeta();
        if (wb.lastOptResp || wb.activeOptRunId) {
          clearDerivedOutputs("Parameters or assumptions changed — re-run optimization to update results.", "info", { badgeText: "Dirty — Re-run", badgeKind: "warn" });
          showGlobal("Parameters or assumptions changed — re-run optimization to update results.", "info");
          setProgress(getBaseProgress());
        }
      };
      el.addEventListener("change", onEdit);
      if (el.tagName === "INPUT" && (el.type === "number" || el.type === "text")) {
        el.addEventListener("input", onEdit);
      }
    });

    document.getElementById("optPhotoOverlay").addEventListener("change", () => {
      if (wb.lastOptResp) O.renderOptimizationResult(wb, wb.lastOptResp);
    });

    [["chkFoil", "foil"], ["chkOrient", "orient"], ["chkMirror", "mirror"], ["chkPockets", "pockets"], ["chkCells", "cells"], ["chkTop", "top"]].forEach(([id, key]) => {
      document.getElementById(id).onchange = e => {
        wb.reviewFlags[key] = e.target.checked;
        if (!e.target.checked && wb.lastOptResp && wb.data && wb.data.kind === "real_photo" && !wb.lastOptResp.is_provisional_simulation) {
          clearDerivedOutputs("Confirmation unchecked — re-run formal optimization.", "warn");
        }
      };
    });

    document.getElementById("btnSaveReview").onclick = async () => {
      if (!wb.data || wb.data.kind !== "real_photo") return;
      const r = await fetch(`/api/reviews/${encodeURIComponent(wb.sampleId)}/save`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          review_state: {
            reviewer: document.getElementById("revName").value.trim(),
            selected_transform: wb.selectedTransform,
            foil_corners: wb.data.foil_quad.corners_tl_tr_br_bl_px,
            front_corners: wb.data.front_quad.corners_tl_tr_br_bl_px,
            inst_edits: wb.instEdits,
          },
        }),
      });
      const out = await r.json();
      document.getElementById("reviewStatus").textContent = "Saved to " + out.path;
      clearDerivedOutputs("Review saved — run optimization again if you want fresh results matching saved state.", "info");
    };
    document.getElementById("btnExportReport").onclick = async () => {
      const r = await fetch(`/api/export/${encodeURIComponent(wb.sampleId)}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ payload: { sample_id: wb.sampleId, opt_run_id: wb.activeOptRunId, review: wb.reviewFlags, last_opt: wb.lastOptResp } }),
      });
      const out = await r.json();
      showGlobal("Exported report to " + out.path, "ok");
    };

    C.bindInteractiveCanvas(wb, "frontCanvas", "front");
    C.bindInteractiveCanvas(wb, "foilCanvas", "foil");
    C.bindRulerCanvas(wb);

    await loadSample("synth_cg");
  }

  document.addEventListener("DOMContentLoaded", init);
})(window);
