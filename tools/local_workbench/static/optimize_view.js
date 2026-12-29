/* Synchronized Original / Optimized / Before-After SVG layout renderer & Fragment Explorer. */
(function (root) {
  "use strict";

  const FIELD_COLORS = { NAME: "#38bdf8", STRENGTH: "#22c55e", BATCH: "#f59e0b", EXPIRY: "#ef4444" };

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function polyStr(pts) {
    return pts.map(p => p.x.toFixed(2) + "," + p.y.toFixed(2)).join(" ");
  }

  function bbox(pts) {
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  }

  function renderEmptySvg(svgId, msg) {
    const svg = document.getElementById(svgId);
    if (!svg) return;
    svg.setAttribute("viewBox", "0 0 360 180");
    svg.innerHTML =
      `<rect x="4" y="4" width="352" height="172" rx="8" fill="#0d121c" stroke="#243044" stroke-dasharray="6,4"/>` +
      `<text x="180" y="92" text-anchor="middle" fill="#64748b" font-size="12" font-family="system-ui, sans-serif">${esc(msg || "No result for current sample")}</text>`;
  }

  function renderLayoutSvg(svgId, geom, instances, mode, compareInsts, overlayOpts) {
    const svg = document.getElementById(svgId);
    if (!svg) return;
    if (!geom || !Array.isArray(geom.cells) || !geom.cells.length) {
      renderEmptySvg(svgId, "No layout geometry available.");
      return;
    }
    const outlinePts = (geom.oriented_outline && geom.oriented_outline.points) || [];
    const allPts = outlinePts.length ? outlinePts : geom.cells.flatMap(c => c.polygon.points);
    const [x0, y0, x1, y1] = bbox(allPts);
    const w = Math.max(1, x1 - x0);
    const h = Math.max(1, y1 - y0);
    const pad = Math.max(2.5, Math.max(w, h) * 0.045);
    svg.setAttribute("viewBox", `${x0 - pad} ${y0 - pad} ${w + 2 * pad} ${h + 2 * pad}`);
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");

    const parts = [];
    // Optional rectified foil photograph backdrop behind schematic layout
    if (overlayOpts && overlayOpts.enabled && overlayOpts.href) {
      parts.push(
        `<image href="${esc(overlayOpts.href)}" x="${x0.toFixed(2)}" y="${y0.toFixed(2)}" ` +
        `width="${w.toFixed(2)}" height="${h.toFixed(2)}" preserveAspectRatio="none" opacity="0.42"/>`
      );
    }

    const fontScale = Math.max(1.2, Math.min(2.8, Math.min(w, h) * 0.036));
    const smallFont = Math.max(0.95, fontScale * 0.62);
    const strokeUnit = Math.max(0.18, Math.min(w, h) * 0.005);

    // Cells + cavity keep-outs
    geom.cells.forEach(c => {
      const fillOp = overlayOpts && overlayOpts.enabled ? "0.28" : "0.95";
      parts.push(
        `<polygon points="${polyStr(c.polygon.points)}" fill="#182030" fill-opacity="${fillOp}" stroke="#475569" stroke-width="${(strokeUnit * 1.1).toFixed(2)}"/>`
      );
      if (c.pocket_keep_out && c.pocket_keep_out.points) {
        parts.push(
          `<polygon points="${polyStr(c.pocket_keep_out.points)}" fill="#0e1420" fill-opacity="${overlayOpts && overlayOpts.enabled ? "0.18" : "0.85"}" stroke="#334155" stroke-width="${(strokeUnit * 0.7).toFixed(2)}" stroke-dasharray="1.2,1.0"/>`
        );
      }
      const cb = bbox(c.polygon.points);
      parts.push(
        `<text x="${(cb[0] + strokeUnit * 2.5).toFixed(2)}" y="${(cb[1] + fontScale * 1.15).toFixed(2)}" fill="#cbd5e1" font-size="${fontScale.toFixed(2)}" font-weight="700">${esc(c.cell_id)}</text>`
      );
    });

    // Seams
    (geom.seam_polylines || []).forEach(s => {
      parts.push(
        `<polyline points="${polyStr(s.points)}" fill="none" stroke="#eab308" stroke-width="${(strokeUnit * 0.9).toFixed(2)}" stroke-opacity="0.75"/>`
      );
    });

    const sig = i => i.type + "|" + i.polygon.points.map(p => p.x.toFixed(1) + "," + p.y.toFixed(1)).join(";");

    const list = Array.isArray(instances) ? instances : [];
    if (mode === "diff" && compareInsts) {
      const baseSigs = new Set(compareInsts.map(sig));
      const optSigs = new Set(list.map(sig));
      compareInsts.filter(i => !optSigs.has(sig(i))).forEach(i => {
        parts.push(
          `<polygon points="${polyStr(i.polygon.points)}" fill="rgba(239,68,68,0.28)" stroke="#ef4444" stroke-width="${(strokeUnit * 1.3).toFixed(2)}" stroke-dasharray="1.3,0.9"/>`
        );
      });
      list.forEach(i => {
        const isAdded = !baseSigs.has(sig(i));
        const col = isAdded ? "#22c55e" : "#64748b";
        const fill = isAdded ? "rgba(34,197,94,0.48)" : "rgba(100,116,139,0.26)";
        parts.push(
          `<polygon points="${polyStr(i.polygon.points)}" fill="${fill}" stroke="${col}" stroke-width="${(isAdded ? strokeUnit * 1.5 : strokeUnit * 0.85).toFixed(2)}"/>`
        );
        const ib = bbox(i.polygon.points);
        parts.push(
          `<text x="${((ib[0] + ib[2]) / 2).toFixed(2)}" y="${((ib[1] + ib[3]) / 2 + smallFont * 0.36).toFixed(2)}" text-anchor="middle" fill="#fff" font-size="${smallFont.toFixed(2)}" font-weight="700">${esc(i.type)}</text>`
        );
      });
    } else {
      list.filter(i => i.review_state !== "rejected").forEach(i => {
        const col = FIELD_COLORS[i.type] || "#94a3b8";
        const isPh = String(i.raw || "").includes("SYNTHETIC_PLACEHOLDER");
        parts.push(
          `<polygon points="${polyStr(i.polygon.points)}" fill="${col}" fill-opacity="${isPh ? "0.48" : "0.76"}" stroke="${isPh ? "#fde047" : "#fff"}" stroke-width="${(strokeUnit * 0.85).toFixed(2)}" ${isPh ? 'stroke-dasharray="1.0,0.8"' : ""}/>`
        );
        const ib = bbox(i.polygon.points);
        const rawLabel = isPh ? `[SIM] ${i.type}` : (i.raw || i.type);
        const label = rawLabel.slice(0, 12);
        parts.push(
          `<text x="${((ib[0] + ib[2]) / 2).toFixed(2)}" y="${((ib[1] + ib[3]) / 2 + smallFont * 0.36).toFixed(2)}" text-anchor="middle" fill="#061018" font-size="${smallFont.toFixed(2)}" font-weight="700">${esc(label)}</text>`
        );
      });
    }
    svg.innerHTML = parts.join("");
  }

  function renderKpis(res, hasSolution) {
    const bk = res.baseline_kpi;
    const kpiHost = document.getElementById("optKpis");
    const statusOk = hasSolution && res.independent_check_passed;
    const verifiedText = !hasSolution
      ? (res.independent_check_passed ? "Bound Proven (No Solution)" : "No Feasible Solution")
      : (res.independent_check_passed ? "Indep. Verified" : "Check Failed");
    const ok = hasSolution ? res.optimized_kpi : null;
    const jointMain = ok
      ? `${(ok.joint_rate * 100).toFixed(2)}% (${ok.joint_successes}/${ok.total_events})`
      : `— (base ${(bk.joint_rate * 100).toFixed(2)}%)`;
    const jointSub = ok
      ? (() => {
          const jDelta = (ok.joint_rate - bk.joint_rate) * 100;
          const rel = bk.joint_rate > 0 ? ((ok.joint_rate - bk.joint_rate) / bk.joint_rate) * 100 : null;
          return `vs ${(bk.joint_rate * 100).toFixed(2)}% (${jDelta >= 0 ? "+" : ""}${jDelta.toFixed(2)} pp${rel !== null ? `, ${rel >= 0 ? "+" : ""}${rel.toFixed(1)}% rel` : ""})`;
        })()
      : "No feasible optimized layout";
    kpiHost.innerHTML = [
      ["Solver Status", res.solver_status, verifiedText, statusOk ? "" : "warn"],
      ["Joint Retention", jointMain, jointSub, ok && ok.joint_rate >= bk.joint_rate ? "" : "warn"],
      ["Outgoing Retention", ok ? `${(ok.outgoing_rate * 100).toFixed(2)}%` : "—", `base ${(bk.outgoing_rate * 100).toFixed(2)}%`, "neutral"],
      [
        "Remaining Stock",
        ok ? `${(ok.stock_rate * 100).toFixed(2)}%` : "—",
        ok ? `Pairs ${ok.pair_successes}/${ok.pair_total} · Singles ${ok.singleton_successes}/${ok.singleton_total}` : `base ${(bk.stock_rate * 100).toFixed(2)}%`,
        "neutral",
      ],
      [
        "Printing Area",
        ok ? `${res.optimized_area_mm2.toFixed(1)} mm²` : `${res.original_area_mm2.toFixed(1)} mm² (base)`,
        ok ? `Orig ${res.original_area_mm2.toFixed(1)} · Added ${res.added_area_mm2.toFixed(1)} mm²` : "Unchanged (no solution)",
        "neutral",
      ],
      ["Runtime", `${res.elapsed_s.toFixed(2)} s`, res.evidence_level, "neutral"],
    ].map(([l, v, d, cls]) =>
      `<div class="kpi-card"><div class="kpi-label">${esc(l)}</div><div class="kpi-val">${esc(v)}</div><div class="kpi-delta ${cls}">${esc(d)}</div></div>`
    ).join("");
  }

  function renderPlacementTable(optInsts, overflowList) {
    const ovIds = new Set((overflowList || []).map(v => v.instance_id));
    const tbody = document.getElementById("placementBody");
    if (!optInsts || !optInsts.length) {
      tbody.innerHTML = "<tr><td colspan='8' class='sub'>No placements for current selection.</td></tr>";
      return;
    }
    tbody.innerHTML = optInsts.map(i => {
      const [x0, y0, x1, y1] = bbox(i.polygon.points);
      const ov = ovIds.has(i.instance_id);
      const isPh = String(i.raw || "").includes("SYNTHETIC_PLACEHOLDER");
      return `<tr>
        <td><span class="badge info">${esc(i.type)}</span></td>
        <td class="mono">${isPh ? `<span class="badge warn">${esc(i.raw)}</span>` : esc(i.raw || "null")}</td>
        <td>${esc(i.cell_hint || "—")}</td>
        <td class="mono">${esc(i.layer)}</td>
        <td>${esc(i.permission)}</td>
        <td class="mono">(${x0.toFixed(1)}, ${y0.toFixed(1)})–(${x1.toFixed(1)}, ${y1.toFixed(1)})</td>
        <td class="mono">${(x1 - x0).toFixed(1)}×${(y1 - y0).toFixed(1)}</td>
        <td>${ov ? "<span class='badge danger'>OVERFLOW</span>" : "<span class='badge ok'>FIT</span>"}</td>
      </tr>`;
    }).join("");
  }

  function getOverlayOpts(wb) {
    const chk = document.getElementById("optPhotoOverlay");
    if (!chk || !chk.checked || !wb.data || wb.data.kind !== "real_photo") return null;
    const bc = encodeURIComponent(JSON.stringify(wb.data.foil_quad.corners_tl_tr_br_bl_px));
    return {
      enabled: true,
      href: `/api/rectified-foil/${wb.sampleId}?foil_corners=${bc}`,
    };
  }

  function renderOptimizationResult(wb, apiResp) {
    const res = apiResp.result;
    const isProv = !!apiResp.is_provisional_simulation;
    const hasSolution = Boolean(res.optimized_snapshot) && (res.solver_status === "OPTIMAL" || res.solver_status === "FEASIBLE");
    const banner = document.getElementById("optBanner");
    if (hasSolution && res.independent_check_passed) {
      banner.className = isProv ? "banner purple" : "banner ok";
    } else if (!hasSolution) {
      banner.className = "banner danger";
    } else {
      banner.className = "banner warn";
    }
    const labelPrefix = isProv
      ? "PROVISIONAL HYPOTHETICAL SIMULATION (not confirmed PHOTO_AUDIT)"
      : (wb.data && wb.data.kind === "synthetic" ? "SYNTHETIC FIXTURE DEMONSTRATION" : "CONFIRMED PHOTO_AUDIT → DESIGN_SIMULATION");
    banner.textContent =
      `${labelPrefix} · Mode=${res.mode} · Status=${res.solver_status} · Floors accepted=${res.accepted_under_floors}` +
      (res.failure_reason ? " · " + res.failure_reason : "") +
      (res.diagnostic_message ? " · " + res.diagnostic_message : "") +
      (res.template_overflow_violations.length ? ` · OVERFLOW WARNINGS: ${res.template_overflow_violations.length}` : "");

    const metaBadge = document.getElementById("optMetaBadge");
    if (metaBadge) {
      if (!hasSolution) {
        metaBadge.textContent = res.solver_status || "INFEASIBLE";
        metaBadge.className = "badge danger";
      } else {
        metaBadge.textContent = isProv ? "PROVISIONAL SIM" : (res.independent_check_passed ? "VERIFIED" : "CHECK WARNING");
        metaBadge.className = "badge " + (isProv ? "purple" : (res.independent_check_passed ? "ok" : "warn"));
      }
    }
    const geom = res.baseline_snapshot.geometry;
    document.getElementById("optMetaSample").innerHTML = `<b>Sample:</b> ${esc(apiResp.sample_id)}`;
    document.getElementById("optMetaPockets").innerHTML = `<b>Pockets:</b> ${geom.cells.length}`;
    document.getElementById("optMetaRevision").innerHTML = `<b>Revision:</b> ${esc(res.baseline_snapshot.revision.revision_id)}`;
    const outline = (geom.oriented_outline && geom.oriented_outline.points) || [];
    if (outline.length) {
      const [ox0, oy0, ox1, oy1] = bbox(outline);
      document.getElementById("optMetaDims").innerHTML = `<b>Dimensions:</b> ${(ox1 - ox0).toFixed(1)}×${(oy1 - oy0).toFixed(1)} ${esc(geom.unit)}`;
    }

    renderKpis(res, hasSolution);

    const baseInsts = res.baseline_snapshot.instances;
    const ov = getOverlayOpts(wb);
    renderLayoutSvg("svgOriginal", geom, baseInsts, "plain", null, ov);
    if (hasSolution) {
      const optInsts = res.optimized_snapshot.instances;
      renderLayoutSvg("svgOptimized", geom, optInsts, "plain", null, ov);
      renderLayoutSvg("svgDiff", geom, optInsts, "diff", baseInsts, ov);
      renderPlacementTable(optInsts, res.template_overflow_violations);
    } else {
      renderEmptySvg("svgOptimized", `${res.solver_status} — no feasible redesign`);
      renderEmptySvg("svgDiff", "No diff — no feasible redesign");
      renderPlacementTable([], []);
    }

    // Mode C frontier buttons
    const fw = document.getElementById("frontierWrap");
    const fb = document.getElementById("frontierButtons");
    if (res.frontier && res.frontier.length) {
      fw.style.display = "block";
      fb.innerHTML = "";
      res.frontier.forEach((pt, idx) => {
        const b = document.createElement("button");
        b.textContent = `+${pt.extra_copies} copies (+${pt.extra_area_mm2.toFixed(0)} mm²) → ${(pt.achieved_joint_fraction * 100).toFixed(2)}% (${pt.solver_status})`;
        b.onclick = () => {
          fb.querySelectorAll("button").forEach(x => x.classList.remove("active"));
          b.classList.add("active");
          const curOv = getOverlayOpts(wb);
          renderLayoutSvg("svgOptimized", geom, pt.selected_instances, "plain", null, curOv);
          renderLayoutSvg("svgDiff", geom, pt.selected_instances, "diff", baseInsts, curOv);
          renderPlacementTable(pt.selected_instances, []);
        };
        if (idx === 0) b.className = "active";
        fb.appendChild(b);
      });
    } else {
      fw.style.display = "none";
      fb.innerHTML = "";
    }

    // Populate Stage 5 Compare chips
    document.getElementById("compareSummary").textContent =
      `${apiResp.sample_id} (${geom.cells.length} pockets) · Newly recovered: ${res.newly_recovered_event_ids.length} | Regressions: ${res.regression_event_ids.length} | Unchanged failures: ${res.unchanged_failure_event_ids.length} | Already passing: ${res.passing_event_ids.length}`;

    const fillChips = (hostId, ids, cls) => {
      const host = document.getElementById(hostId);
      host.innerHTML = "";
      ids.slice(0, 60).forEach(eid => {
        const chip = document.createElement("span");
        chip.className = "chip " + cls;
        chip.textContent = eid;
        chip.onclick = () => wb.compareEvent(eid, apiResp.event_cells[eid]);
        host.appendChild(chip);
      });
      if (!ids.length) host.innerHTML = "<span class='sub'>None</span>";
    };
    fillChips("chipsRecovered", res.newly_recovered_event_ids, "rec");
    fillChips("chipsRegressions", res.regression_event_ids, "reg");
    fillChips("chipsFailures", res.unchanged_failure_event_ids, "fail");
  }

  function renderFragmentComparison(comp) {
    const fmt = map => Object.entries(map).map(([k, v]) => {
      const lv = String(v).toLowerCase();
      const cls = lv === "preserved" ? "ok" : (lv === "missing" ? "danger" : "warn");
      return `<span class="badge ${cls}">${esc(k)}: ${esc(v)}</span>`;
    }).join(" ");
    const host = document.getElementById("fragmentDetail");
    host.innerHTML = `
      <div style="margin-bottom:6px"><b>${esc(comp.event_id)}</b> (scenario: ${esc(comp.scenario_id)}) · Outgoing: ${esc(comp.outgoing_cells.join(","))}</div>
      <h3>Original Outgoing</h3><div class="pill-row">${fmt(comp.baseline_outgoing_fields)}</div>
      <h3>Optimized Outgoing</h3><div class="pill-row">${fmt(comp.optimized_outgoing_fields)}</div>
      <h3>Original Stock Pieces (${comp.baseline_stock_fields.length})</h3>
      ${comp.baseline_stock_fields.map((s, i) => `<div class="pill-row" style="margin-bottom:3px"><span class="sub">R${i + 1} (${esc(comp.stock_components_cells[i].join(","))}):</span> ${fmt(s)}</div>`).join("")}
      <h3>Optimized Stock Pieces (${comp.optimized_stock_fields.length})</h3>
      ${comp.optimized_stock_fields.map((s, i) => `<div class="pill-row" style="margin-bottom:3px"><span class="sub">R${i + 1} (${esc(comp.stock_components_cells[i].join(","))}):</span> ${fmt(s)}</div>`).join("")}
      <div style="margin-top:8px"><span class="badge ${comp.recovered_joint ? "ok" : (comp.regressed_joint ? "danger" : "info")}">
        ${comp.recovered_joint ? "RECOVERED JOINT" : (comp.regressed_joint ? "REGRESSED JOINT" : "UNCHANGED JOINT")}
      </span></div>`;
  }

  root.WBOpt = { renderOptimizationResult, renderFragmentComparison, renderLayoutSvg, renderEmptySvg, getOverlayOpts };
})(window);
