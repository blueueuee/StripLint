/* Synchronized Original / Optimized / Before-After SVG layout renderer & Fragment Explorer. */
(function (root) {
  "use strict";

  const FIELD_COLORS = { NAME: "#38bdf8", STRENGTH: "#22c55e", BATCH: "#f59e0b", EXPIRY: "#ef4444" };

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function polyStr(pts) {
    return pts.map(p => p.x.toFixed(2) + "," + p.y.toFixed(2)).join(" ");
  }

  function bbox(pts) {
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  }

  function renderLayoutSvg(svgId, geom, instances, mode, compareInsts) {
    const svg = document.getElementById(svgId);
    if (!svg || !geom) return;
    const allPts = geom.cells.flatMap(c => c.polygon.points);
    const [x0, y0, x1, y1] = bbox(allPts);
    const pad = Math.max(4, (x1 - x0) * 0.04);
    svg.setAttribute("viewBox", `${x0 - pad} ${y0 - pad} ${x1 - x0 + 2 * pad} ${y1 - y0 + 2 * pad}`);

    const parts = [];
    // Cells + cavity keep-outs
    geom.cells.forEach(c => {
      parts.push(`<polygon points="${polyStr(c.polygon.points)}" fill="#182030" stroke="#475569" stroke-width="0.35"/>`);
      if (c.pocket_keep_out && c.pocket_keep_out.points) {
        parts.push(`<polygon points="${polyStr(c.pocket_keep_out.points)}" fill="#0e1420" stroke="#334155" stroke-width="0.2" stroke-dasharray="1,1"/>`);
      }
      const cb = bbox(c.polygon.points);
      parts.push(`<text x="${(cb[0] + 1).toFixed(2)}" y="${(cb[1] + 2.8).toFixed(2)}" fill="#cbd5e1" font-size="2.3" font-weight="700">${esc(c.cell_id)}</text>`);
    });

    // Seams
    (geom.seam_polylines || []).forEach(s => {
      parts.push(`<polyline points="${polyStr(s.points)}" fill="none" stroke="#eab308" stroke-width="0.25" stroke-opacity="0.7"/>`);
    });

    const sig = i => i.type + "|" + i.polygon.points.map(p => p.x.toFixed(1) + "," + p.y.toFixed(1)).join(";");

    if (mode === "diff" && compareInsts) {
      const baseSigs = new Set(compareInsts.map(sig));
      const optSigs = new Set(instances.map(sig));
      compareInsts.filter(i => !optSigs.has(sig(i))).forEach(i => {
        parts.push(`<polygon points="${polyStr(i.polygon.points)}" fill="rgba(239,68,68,0.25)" stroke="#ef4444" stroke-width="0.4" stroke-dasharray="1.2,0.8"/>`);
      });
      instances.forEach(i => {
        const isAdded = !baseSigs.has(sig(i));
        const col = isAdded ? "#22c55e" : "#64748b";
        const fill = isAdded ? "rgba(34,197,94,0.45)" : "rgba(100,116,139,0.22)";
        parts.push(`<polygon points="${polyStr(i.polygon.points)}" fill="${fill}" stroke="${col}" stroke-width="${isAdded ? 0.45 : 0.25}"/>`);
        const ib = bbox(i.polygon.points);
        parts.push(`<text x="${((ib[0] + ib[2]) / 2).toFixed(2)}" y="${((ib[1] + ib[3]) / 2 + 0.6).toFixed(2)}" text-anchor="middle" fill="#fff" font-size="1.35" font-weight="700">${esc(i.type)}</text>`);
      });
    } else {
      instances.filter(i => i.review_state !== "rejected").forEach(i => {
        const col = FIELD_COLORS[i.type] || "#94a3b8";
        parts.push(`<polygon points="${polyStr(i.polygon.points)}" fill="${col}" fill-opacity="0.72" stroke="#fff" stroke-width="0.22"/>`);
        const ib = bbox(i.polygon.points);
        const label = (i.raw || i.type).slice(0, 12);
        parts.push(`<text x="${((ib[0] + ib[2]) / 2).toFixed(2)}" y="${((ib[1] + ib[3]) / 2 + 0.65).toFixed(2)}" text-anchor="middle" fill="#061018" font-size="1.45" font-weight="700">${esc(label)}</text>`);
      });
    }
    svg.innerHTML = parts.join("");
  }

  function renderKpis(res) {
    const bk = res.baseline_kpi;
    const ok = res.optimized_kpi || bk;
    const jDelta = (ok.joint_rate - bk.joint_rate) * 100;
    const rel = bk.joint_rate > 0 ? ((ok.joint_rate - bk.joint_rate) / bk.joint_rate) * 100 : null;
    const kpiHost = document.getElementById("optKpis");
    kpiHost.innerHTML = [
      ["Solver Status", res.solver_status, res.independent_check_passed ? "Indep. Verified" : "Check Failed"],
      ["Joint Retention", `${(ok.joint_rate * 100).toFixed(2)}% (${ok.joint_successes}/${ok.total_events})`,
       `vs ${(bk.joint_rate * 100).toFixed(2)}% (${jDelta >= 0 ? "+" : ""}${jDelta.toFixed(2)} pp${rel !== null ? `, ${rel >= 0 ? "+" : ""}${rel.toFixed(1)}% rel` : ""})`],
      ["Outgoing Retention", `${(ok.outgoing_rate * 100).toFixed(2)}%`, `vs ${(bk.outgoing_rate * 100).toFixed(2)}%`],
      ["Remaining Stock", `${(ok.stock_rate * 100).toFixed(2)}%`, `Pairs ${ok.pair_successes}/${ok.pair_total} · Singles ${ok.singleton_successes}/${ok.singleton_total}`],
      ["Printing Area", `${res.optimized_area_mm2.toFixed(1)} mm²`, `Orig ${res.original_area_mm2.toFixed(1)} · Added ${res.added_area_mm2.toFixed(1)} mm²`],
      ["Runtime", `${res.elapsed_s.toFixed(2)} s`, res.evidence_level],
    ].map(([l, v, d]) =>
      `<div class="kpi-card"><div class="kpi-label">${esc(l)}</div><div class="kpi-val">${esc(v)}</div><div class="kpi-delta">${esc(d)}</div></div>`
    ).join("");
  }

  function renderPlacementTable(optInsts, overflowList) {
    const ovIds = new Set((overflowList || []).map(v => v.instance_id));
    const tbody = document.getElementById("placementBody");
    tbody.innerHTML = optInsts.map(i => {
      const [x0, y0, x1, y1] = bbox(i.polygon.points);
      const ov = ovIds.has(i.instance_id);
      return `<tr>
        <td><span class="badge info">${esc(i.type)}</span></td>
        <td class="mono">${esc(i.raw || "null")}</td>
        <td>${esc(i.cell_hint || "—")}</td>
        <td class="mono">${esc(i.layer)}</td>
        <td>${esc(i.permission)}</td>
        <td class="mono">(${x0.toFixed(1)}, ${y0.toFixed(1)})–(${x1.toFixed(1)}, ${y1.toFixed(1)})</td>
        <td class="mono">${(x1 - x0).toFixed(1)}×${(y1 - y0).toFixed(1)}</td>
        <td>${ov ? "<span class='badge danger'>OVERFLOW</span>" : "<span class='badge ok'>FIT</span>"}</td>
      </tr>`;
    }).join("");
  }

  function renderOptimizationResult(wb, apiResp) {
    const res = apiResp.result;
    const banner = document.getElementById("optBanner");
    banner.className = "banner " + (res.independent_check_passed && res.solver_status !== "INFEASIBLE" ? "ok" : "warn");
    banner.textContent =
      `Mode=${res.mode} | Status=${res.solver_status} | Floors accepted=${res.accepted_under_floors}` +
      (res.failure_reason ? " | " + res.failure_reason : "") +
      (res.diagnostic_message ? " | " + res.diagnostic_message : "") +
      (res.template_overflow_violations.length ? ` | OVERFLOW WARNINGS: ${res.template_overflow_violations.length}` : "");

    renderKpis(res);

    const baseInsts = res.baseline_snapshot.instances;
    const optInsts = res.optimized_snapshot ? res.optimized_snapshot.instances : baseInsts;
    renderLayoutSvg("svgOriginal", res.baseline_snapshot.geometry, baseInsts, "plain");
    renderLayoutSvg("svgOptimized", res.baseline_snapshot.geometry, optInsts, "plain");
    renderLayoutSvg("svgDiff", res.baseline_snapshot.geometry, optInsts, "diff", baseInsts);
    renderPlacementTable(optInsts, res.template_overflow_violations);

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
          renderLayoutSvg("svgOptimized", res.baseline_snapshot.geometry, pt.selected_instances, "plain");
          renderLayoutSvg("svgDiff", res.baseline_snapshot.geometry, pt.selected_instances, "diff", baseInsts);
          renderPlacementTable(pt.selected_instances, []);
        };
        if (idx === 0) b.className = "active";
        fb.appendChild(b);
      });
    } else {
      fw.style.display = "none";
    }

    // Populate Stage 5 Compare chips
    document.getElementById("compareSummary").textContent =
      `Newly recovered: ${res.newly_recovered_event_ids.length} | Regressions: ${res.regression_event_ids.length} | Unchanged failures: ${res.unchanged_failure_event_ids.length} | Already passing: ${res.passing_event_ids.length}`;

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

  root.WBOpt = { renderOptimizationResult, renderFragmentComparison, renderLayoutSvg };
})(window);
