/* StripLint Stage 5 Local Engineering Workbench orchestrator. */
(function (root) {
  "use strict";

  const G = root.WBGeom;
  const C = root.WBCanvas;
  const O = root.WBOpt;

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  const wb = {
    sampleId: "synth_cg",
    data: null,
    frontImg: new Image(),
    foilImg: new Image(),
    warpImg: new Image(),
    frontTf: null,
    foilTf: null,
    view: { zoom: 1.0, panX: 0, panY: 0 },
    frontMode: "corners",
    selectedPocketIdx: -1,
    selectedInstId: null,
    selectedTransform: "h_flip",
    partitionMode: "voronoi_from_front_pockets",
    reviewFlags: { foil: false, orient: false, mirror: false, pockets: false, cells: false, top: false },
    instEdits: {},
    lastOptResp: null,
    invalidate(msg) {
      this.reviewFlags = { foil: false, orient: false, mirror: false, pockets: false, cells: false, top: false };
      renderReviewFlags();
      showGlobal(msg, "warn");
    },
    reproject,
    refreshWarp,
    selectInstance,
    compareEvent,
  };

  function showGlobal(msg, kind) {
    const el = document.getElementById("globalBanner");
    if (!msg) { el.className = "banner hidden"; el.textContent = ""; return; }
    el.className = "banner " + (kind || "info");
    el.textContent = msg;
  }

  function switchStage(name) {
    document.querySelectorAll(".stage-btn").forEach(b => b.classList.toggle("active", b.dataset.stage === name));
    document.querySelectorAll(".stage-panel").forEach(p => p.classList.toggle("active", p.id === "stage-" + name));
    if (name === "detect") { C.renderFront(wb); C.renderFoil(wb); }
  }

  async function loadSample(sampleId) {
    wb.sampleId = sampleId;
    wb.view = { zoom: 1.0, panX: 0, panY: 0 };
    wb.selectedPocketIdx = -1;
    wb.selectedInstId = null;
    wb.partitionMode = "voronoi_from_front_pockets";
    wb.instEdits = {};
    wb.lastOptResp = null;
    wb.reviewFlags = { foil: false, orient: false, mirror: false, pockets: false, cells: false, top: false };
    const r = await fetch(`/api/samples/${sampleId}`);
    if (!r.ok) { showGlobal(`Failed to load ${sampleId}: ${await r.text()}`, "danger"); return; }
    wb.data = await r.json();

    if (wb.data.kind === "synthetic") {
      document.getElementById("evidenceBadge").textContent = "ENGINEERING_EVALUATION (synthetic 2x5)";
      document.getElementById("evidenceBadge").className = "badge ok";
      document.getElementById("simAssumptionsBox").style.display = "none";
      showGlobal("Canonical synthetic 2x5 fixture loaded. Click Stage 4 OPTIMIZE → Run Real CP-SAT Optimize to inspect solver-generated placements.", "info");
      renderAuditSynthetic(wb.data.audit_bundle);
      O.renderLayoutSvg("svgOriginal", wb.data.snapshot.geometry, wb.data.snapshot.instances, "plain");
      O.renderLayoutSvg("svgOptimized", wb.data.snapshot.geometry, wb.data.snapshot.instances, "plain");
      O.renderLayoutSvg("svgDiff", wb.data.snapshot.geometry, wb.data.snapshot.instances, "plain");
      document.getElementById("ocrTableBody").innerHTML = "<tr><td colspan='7' class='sub'>Synthetic fixture — no OCR extraction.</td></tr>";
      document.getElementById("cropGrid").innerHTML = "";
    } else {
      wb.selectedTransform = wb.data.default_transform || "h_flip";
      document.getElementById("evidenceBadge").textContent =
        wb.data.cloud_status === "EXCLUDED_PENDING_PII_CONFIRMATION" ? "PII HOLD (0 cloud calls)" : "PHOTO_AUDIT (uncalibrated px)";
      document.getElementById("evidenceBadge").className =
        wb.data.cloud_status === "EXCLUDED_PENDING_PII_CONFIRMATION" ? "badge danger" : "badge warn";
      document.getElementById("simAssumptionsBox").style.display = "block";
      showGlobal(
        wb.data.cloud_status === "EXCLUDED_PENDING_PII_CONFIRMATION"
          ? "strip04_foil.jpg is EXCLUDED_PENDING_PII_CONFIRMATION (non-Latin handwriting). Geometry inspection is offline-only."
          : "Real photo loaded with multi-signal boundary detection, actual cavity footprints, and genuine OpenCV perspective-warped overlay. All confirmations remain unchecked.",
        wb.data.cloud_status === "EXCLUDED_PENDING_PII_CONFIRMATION" ? "danger" : "warn"
      );
      if (wb.data.saved_review) {
        const sr = wb.data.saved_review;
        if (sr.selected_transform) wb.selectedTransform = sr.selected_transform;
        if (sr.foil_corners) wb.data.foil_quad.corners_tl_tr_br_bl_px = sr.foil_corners;
        if (sr.front_corners) wb.data.front_quad.corners_tl_tr_br_bl_px = sr.front_corners;
        if (sr.inst_edits) wb.instEdits = sr.inst_edits;
        if (sr.reviewer) document.getElementById("revName").value = sr.reviewer;
        document.getElementById("reviewStatus").textContent = "Loaded saved local review.";
      }
      renderD4Buttons();
      renderDetectDiag();
      renderOcrTable();
      renderReviewFlags();
      wb.frontImg = new Image();
      wb.foilImg = new Image();
      wb.frontImg.onload = () => C.renderFront(wb);
      wb.foilImg.onload = () => { C.renderFoil(wb); refreshWarp(); };
      wb.frontImg.src = `/api/media/${sampleId}/front`;
      wb.foilImg.src = `/api/media/${sampleId}/foil`;
    }
  }

  function renderD4Buttons() {
    const host = document.getElementById("d4Buttons");
    host.innerHTML = "";
    G.D4.forEach(t => {
      const b = document.createElement("button");
      b.textContent = t;
      b.className = wb.selectedTransform === t ? "active" : "";
      b.onclick = () => {
        wb.selectedTransform = t;
        wb.invalidate("D4 orientation changed to " + t + "; reprojecting cavities & warped overlay.");
        renderD4Buttons();
        reproject();
        refreshWarp();
      };
      host.appendChild(b);
    });
  }

  function refreshWarp() {
    if (!wb.data || wb.data.kind !== "real_photo") return;
    const fc = encodeURIComponent(JSON.stringify(wb.data.front_quad.corners_tl_tr_br_bl_px));
    const bc = encodeURIComponent(JSON.stringify(wb.data.foil_quad.corners_tl_tr_br_bl_px));
    const next = new Image();
    next.onload = () => { wb.warpImg = next; C.renderFoil(wb); };
    next.src = `/api/warp/${wb.sampleId}?transform=${wb.selectedTransform}&front_corners=${fc}&foil_corners=${bc}&_=${Date.now()}`;
  }

  async function reproject(adjustCavities) {
    if (!wb.data || wb.data.kind !== "real_photo") return;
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
    if (!r.ok) { showGlobal("Geometry projection failed: " + await r.text(), "danger"); return; }
    const out = await r.json();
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
    renderDetectDiag(out.seam_adjustment);
    C.renderFront(wb);
    C.renderFoil(wb);
  }

  function renderDetectDiag(seamAdj) {
    const d = wb.data;
    if (!d || d.kind !== "real_photo") return;
    const fq = d.foil_quad, reg = d.registration_validation, topo = d.topology_validation;
    const ooq = d.out_of_quad_instances || [];
    const msg =
      `foil_source=${fq.boundary_source} | touch=${JSON.stringify(fq.border_contact_edges)} | cropped_review=${fq.cropped_review_required} | ` +
      `pockets=${d.pockets.length} | rect=${d.rectified_size_px.join("x")} px | partition=${wb.partitionMode} | ` +
      `reg_valid=${reg.valid} (rt=${reg.round_trip_max_error_px.toFixed(4)}px) | ` +
      `topo_valid=${topo.valid} | cavity_cut_violations=${(topo.cavity_cut_violations || []).length}` +
      (ooq.length ? ` | out_of_quad_instances=${ooq.length}` : "") +
      (seamAdj ? ` | seam_adjust_feasible=${seamAdj.feasible}, adjusted=${seamAdj.adjusted}` : "");
    document.getElementById("detectDiag").textContent = msg;
    const box = document.getElementById("blockersBox");
    const ooqMsgs = ooq.map(x => `Instance ${x.instance_id} (${x.type}) extends outside foil quad — drag BL/BR/TR/TL corners or edit polygon before Audit.`);
    const blockers = [...(reg.errors || []), ...(topo.errors || []), ...ooqMsgs];
    if (blockers.length) {
      box.className = "banner warn";
      box.textContent = "Geometry / Partition Blockers: " + blockers.join(" | ");
    } else {
      box.className = "banner hidden";
    }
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
        Reason: ${esc(ev.uncertainty_reason || "—")} |
        Prior passes: ${esc(JSON.stringify(ev.previous_pass_candidates || []))}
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
      wb.reviewFlags.top = false;
      renderOcrTable();
      renderReviewFlags();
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
       <img src="/api/ocr-preview/${wb.sampleId}/${encodeURIComponent(iid)}/${v}" alt="${esc(label)}"></div>`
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
      review_notes: "Reviewed in StripLint Stage 5 Local Workbench",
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
    ].map(([l, v, s]) => `<div class="kpi-card"><div class="kpi-label">${esc(l)}</div><div class="kpi-val">${esc(v)}</div><div class="kpi-delta">${esc(s)}</div></div>`).join("");
    document.getElementById("auditDetails").textContent = "Bundle ID: " + bundle.bundle_id + " | Triage items: " + bundle.triage_queue.length;
  }

  async function runAuditClick() {
    const status = document.getElementById("auditStatus");
    status.textContent = "Running deterministic engine...";
    const body = wb.data.kind === "real_photo" ? JSON.stringify({ bundle: buildStage4bBundle() }) : "{}";
    const r = await fetch(`/api/audit/${wb.sampleId}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body,
    });
    if (!r.ok) {
      const txt = await r.text();
      status.textContent = "Blocked: " + txt;
      showGlobal("Audit refused (enforcing human confirmation & validation gates): " + txt, "warn");
      return;
    }
    const out = await r.json();
    status.textContent = `Completed (${out.evidence_level}).`;
    renderAuditSynthetic(out.audit.bundle);
  }

  async function runOptimizeClick() {
    const payload = {
      mode: document.getElementById("optMode").value,
      granularity: document.getElementById("optGranularity").value,
      extra_copies: Number(document.getElementById("optExtra").value || 0),
      target_joint_fraction: Number(document.getElementById("optTarget").value || 35) / 100,
      allow_relocation: document.getElementById("optReloc").checked,
      fixed_sites_only: document.getElementById("optFixedOnly").checked,
      protect_floors: document.getElementById("optFloors").checked,
    };
    if (wb.data.kind === "real_photo") {
      payload.bundle = buildStage4bBundle();
      payload.assumptions = {
        assumptions_accepted_by_reviewer: document.getElementById("simAcceptAssumptions").checked,
        reviewer: document.getElementById("revName").value.trim(),
        strip_width_mm: Number(document.getElementById("simW").value || 100),
        strip_height_mm: Number(document.getElementById("simH").value || 60),
        pocket_margin_mm: Number(document.getElementById("simPM").value || 0.5),
        placement_granularity: payload.granularity,
        synthetic_placeholders: { BATCH: document.getElementById("simPhBatch").value.trim() },
      };
    }
    showGlobal("Running real OR-Tools CP-SAT solver...", "info");
    const r = await fetch(`/api/optimize/${wb.sampleId}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    if (!r.ok) {
      showGlobal("Optimize refused: " + await r.text(), "warn");
      return;
    }
    wb.lastOptResp = await r.json();
    O.renderOptimizationResult(wb, wb.lastOptResp);
    showGlobal("Real CP-SAT optimization completed & independently verified.", "ok");
  }

  async function compareEvent(eid, cells) {
    const r = await fetch(`/api/compare-fragment/${wb.sampleId}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ outgoing_cells: cells }),
    });
    if (!r.ok) { showGlobal("Fragment compare error: " + await r.text(), "danger"); return; }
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
        wb.invalidate("Deleted pocket; reprojecting geometry.");
        reproject();
      }
    };
    ["lyrOutline", "lyrCavity", "lyrCenters", "lyrCells", "lyrSeams", "lyrText", "lyrWarp", "warpOpacity"].forEach(id => {
      document.getElementById(id).oninput = () => { C.renderFront(wb); C.renderFoil(wb); };
    });
    document.getElementById("btnReproject").onclick = () => reproject(false);
    document.getElementById("btnAdjustSeams").onclick = () => reproject(true);

    [["chkFoil", "foil"], ["chkOrient", "orient"], ["chkMirror", "mirror"], ["chkPockets", "pockets"], ["chkCells", "cells"], ["chkTop", "top"]].forEach(([id, key]) => {
      document.getElementById(id).onchange = e => { wb.reviewFlags[key] = e.target.checked; };
    });
    document.getElementById("btnSaveReview").onclick = async () => {
      if (!wb.data || wb.data.kind !== "real_photo") return;
      const r = await fetch(`/api/reviews/${wb.sampleId}/save`, {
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
    };
    document.getElementById("btnExportReport").onclick = async () => {
      const r = await fetch(`/api/export/${wb.sampleId}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ payload: { sample_id: wb.sampleId, review: wb.reviewFlags, last_opt: wb.lastOptResp } }),
      });
      const out = await r.json();
      showGlobal("Exported report to " + out.path, "ok");
    };
    document.getElementById("btnRunAudit").onclick = runAuditClick;
    document.getElementById("btnRunOptimize").onclick = runOptimizeClick;

    C.bindInteractiveCanvas(wb, "frontCanvas", "front");
    C.bindInteractiveCanvas(wb, "foilCanvas", "foil");

    await loadSample("synth_cg");
  }

  document.addEventListener("DOMContentLoaded", init);
})(window);
