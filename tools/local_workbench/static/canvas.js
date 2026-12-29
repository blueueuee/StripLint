/* Coordinate-invariant zoom/pan canvases with warped overlay, raw/refined cavities, and 2-point ruler fallback. */
(function (root) {
  "use strict";

  const G = root.WBGeom;
  const FIELD_COLORS = { NAME: "#38bdf8", STRENGTH: "#22c55e", BATCH: "#f59e0b", EXPIRY: "#ef4444" };

  function fitTransform(cv, iw, ih, view) {
    const cw = cv.clientWidth || 640, ch = cv.clientHeight || 480;
    if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
    const base = Math.min(cw / Math.max(1, iw), ch / Math.max(1, ih));
    const scale = base * view.zoom;
    const ox = (cw - iw * scale) * 0.5 + view.panX;
    const oy = (ch - ih * scale) * 0.5 + view.panY;
    return { scale, ox, oy };
  }

  function imgToScreen(tf, x, y) { return [x * tf.scale + tf.ox, y * tf.scale + tf.oy]; }
  function screenToImg(tf, sx, sy) { return [(sx - tf.ox) / tf.scale, (sy - tf.oy) / tf.scale]; }

  function polyPath(ctx, tf, pts) {
    ctx.beginPath();
    pts.forEach((p, i) => {
      const [sx, sy] = imgToScreen(tf, p[0], p[1]);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
  }

  function drawQuadHandles(ctx, tf, corners, color) {
    ctx.save();
    polyPath(ctx, tf, corners);
    ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.stroke();
    ["TL", "TR", "BR", "BL"].forEach((lbl, i) => {
      const [sx, sy] = imgToScreen(tf, corners[i][0], corners[i][1]);
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(sx, sy, 7, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#04141b"; ctx.font = "bold 9px system-ui, sans-serif";
      ctx.fillText(lbl, sx - 6, sy + 3);
    });
    ctx.restore();
  }

  function clearCanvas(id, message) {
    const cv = document.getElementById(id);
    if (!cv) return;
    const cw = cv.clientWidth || 640, ch = cv.clientHeight || 340;
    if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (message) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(message, cv.width / 2, cv.height / 2);
      ctx.textAlign = "left";
    }
  }

  function renderFront(wb) {
    const cv = document.getElementById("frontCanvas");
    const img = wb.frontImg;
    const d = wb.data;
    if (!cv) return;
    if (!d || d.kind !== "real_photo") {
      clearCanvas("frontCanvas", "Synthetic fixture — no real front photo.");
      return;
    }
    if (!img.complete || !img.naturalWidth) return;
    const tf = fitTransform(cv, img.naturalWidth, img.naturalHeight, wb.view);
    wb.frontTf = tf;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);

    if (document.getElementById("lyrOutline").checked && (d.front_quad.physical_outline_px || []).length >= 3) {
      ctx.save();
      polyPath(ctx, tf, d.front_quad.physical_outline_px);
      ctx.strokeStyle = "#fde047"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 3]); ctx.stroke();
      ctx.restore();
    }
    drawQuadHandles(ctx, tf, d.front_quad.corners_tl_tr_br_bl_px, "#38bdf8");

    const showRaw = document.getElementById("lyrRawCavity") && document.getElementById("lyrRawCavity").checked;
    const showCav = document.getElementById("lyrCavity").checked;
    const showCen = document.getElementById("lyrCenters").checked;
    (d.pockets || []).forEach((p, idx) => {
      const sel = idx === wb.selectedPocketIdx;
      const col = sel ? "#fff" : (p.size_discrepancy_flagged || p.ambiguous || p.glare_protrusion_clipped ? "#f59e0b" : "#22c55e");
      if (showRaw && Array.isArray(p.raw_contour_points_front_px) && p.raw_contour_points_front_px.length >= 3) {
        ctx.save();
        polyPath(ctx, tf, p.raw_contour_points_front_px);
        ctx.strokeStyle = "#f472b6"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.stroke();
        ctx.restore();
      }
      if (showCav && Array.isArray(p.contour_points_front_px) && p.contour_points_front_px.length >= 3) {
        ctx.save();
        polyPath(ctx, tf, p.contour_points_front_px);
        ctx.fillStyle = p.glare_protrusion_clipped
          ? "rgba(245,158,11,0.16)"
          : (p.size_discrepancy_flagged ? "rgba(245,158,11,0.16)" : "rgba(34,197,94,0.14)");
        ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = sel ? 3 : 2; ctx.stroke();
        ctx.restore();
      }
      if (showCen) {
        const [sx, sy] = imgToScreen(tf, p.x_front_px, p.y_front_px);
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(sx, sy, sel ? 4.5 : 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#fff"; ctx.font = "bold 10px system-ui, sans-serif";
        ctx.fillText(p.pocket_id, sx + 5, sy - 4);
      }
    });
  }

  function renderFoil(wb) {
    const cv = document.getElementById("foilCanvas");
    const img = wb.foilImg;
    const d = wb.data;
    if (!cv) return;
    if (!d || d.kind !== "real_photo") {
      clearCanvas("foilCanvas", "Synthetic fixture — no real foil photo.");
      return;
    }
    if (!img.complete || !img.naturalWidth) return;
    const tf = fitTransform(cv, img.naturalWidth, img.naturalHeight, wb.view);
    wb.foilTf = tf;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);

    const opacity = Number(document.getElementById("warpOpacity").value) / 100;
    if (document.getElementById("lyrWarp").checked && opacity > 0.01 && wb.warpImg.complete && wb.warpImg.naturalWidth) {
      ctx.save();
      ctx.globalAlpha = opacity;
      ctx.drawImage(wb.warpImg, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);
      ctx.restore();
    }

    if (document.getElementById("lyrOutline").checked && (d.foil_quad.physical_outline_px || []).length >= 3) {
      ctx.save();
      polyPath(ctx, tf, d.foil_quad.physical_outline_px);
      ctx.strokeStyle = "#fde047"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 3]); ctx.stroke();
      ctx.restore();
    }

    const corners = d.foil_quad.corners_tl_tr_br_bl_px;
    const [wr, hr] = d.rectified_size_px || [100, 100];
    const H = G.solveHomography(corners, [[0, 0], [wr, 0], [wr, hr], [0, hr]]);
    const HInv = H ? G.invert3x3(H) : null;

    if (document.getElementById("lyrCells").checked && HInv) {
      (d.cells || []).forEach(c => {
        const pts = c.polygon.points.map(p => G.applyHomography(HInv, [p.x, p.y]));
        ctx.save();
        polyPath(ctx, tf, pts);
        ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.4; ctx.stroke();
        ctx.restore();
      });
    }
    if (document.getElementById("lyrSeams").checked && HInv) {
      const viols = new Set((d.topology_validation && d.topology_validation.cavity_cut_violations) || []);
      (d.seam_polylines || []).forEach(s => {
        const bad = Array.from(viols).some(v => v.includes(s.seam_id));
        const pts = s.points.map(p => G.applyHomography(HInv, [p.x, p.y]));
        ctx.save();
        ctx.beginPath();
        pts.forEach((p, i) => {
          const [sx, sy] = imgToScreen(tf, p[0], p[1]);
          if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        });
        ctx.strokeStyle = bad ? "#ef4444" : "#facc15";
        ctx.lineWidth = bad ? 3 : 2;
        ctx.stroke();
        ctx.restore();
      });
    }

    if (document.getElementById("lyrCavity").checked) {
      (d.projected_cavities || []).forEach(item => {
        const pts = item.polygon_foil_image_px || [];
        if (pts.length < 3) return;
        ctx.save();
        polyPath(ctx, tf, pts);
        ctx.fillStyle = "rgba(56,189,248,0.12)";
        ctx.fill();
        ctx.strokeStyle = item.size_discrepancy_flagged ? "#f59e0b" : "#38bdf8";
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.restore();
      });
    }
    if (document.getElementById("lyrCenters").checked) {
      (d.projected_cavities || []).forEach(item => {
        const [sx, sy] = imgToScreen(tf, item.center_foil_image_px[0], item.center_foil_image_px[1]);
        ctx.fillStyle = "#e0f2fe";
        ctx.beginPath(); ctx.arc(sx, sy, 2.8, 0, Math.PI * 2); ctx.fill();
      });
    }

    if (document.getElementById("lyrText").checked && d.extraction && d.extraction.instances) {
      d.extraction.instances.forEach(inst => {
        const sel = inst.instance_id === wb.selectedInstId;
        const pts = inst.polygon.points.map(p => [p.x, p.y]);
        ctx.save();
        polyPath(ctx, tf, pts);
        ctx.strokeStyle = sel ? "#fff" : (FIELD_COLORS[inst.type] || "#94a3b8");
        ctx.lineWidth = sel ? 3 : 1.7;
        if (inst.observation_state !== "visible") ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      });
    }

    drawQuadHandles(ctx, tf, corners, "#22c55e");
  }

  function renderRulerCanvas(wb) {
    const cv = document.getElementById("rulerCanvas");
    if (!cv) return;
    if (!wb.data || wb.data.kind !== "real_photo") {
      clearCanvas("rulerCanvas", "No ruler photograph for synthetic fixture.");
      return;
    }
    const img = wb.rulerImg;
    if (!img || !img.complete || !img.naturalWidth) {
      clearCanvas("rulerCanvas", "Loading ruler photo...");
      return;
    }
    const tf = fitTransform(cv, img.naturalWidth, img.naturalHeight, { zoom: 1, panX: 0, panY: 0 });
    wb.rulerTf = tf;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);

    const pts = wb.twoPoints || [];
    if (pts.length === 2) {
      const [x1, y1] = imgToScreen(tf, pts[0][0], pts[0][1]);
      const [x2, y2] = imgToScreen(tf, pts[1][0], pts[1][1]);
      ctx.save();
      ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.restore();
    }
    pts.forEach((p, idx) => {
      const [sx, sy] = imgToScreen(tf, p[0], p[1]);
      ctx.fillStyle = "#facc15";
      ctx.beginPath(); ctx.arc(sx, sy, 6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#04141b"; ctx.font = "bold 9px system-ui, sans-serif";
      ctx.fillText(String(idx + 1), sx - 3, sy + 3);
    });
  }

  function bindRulerCanvas(wb) {
    const cv = document.getElementById("rulerCanvas");
    if (!cv) return;
    cv.addEventListener("pointerdown", e => {
      if (!wb.twoPointMode || !wb.data || wb.data.kind !== "real_photo" || !wb.rulerTf) return;
      const r = cv.getBoundingClientRect();
      const [ix, iy] = screenToImg(wb.rulerTf, e.clientX - r.left, e.clientY - r.top);
      const img = wb.rulerImg;
      const cx = Math.max(0, Math.min(img.naturalWidth - 1, Math.round(ix * 100) / 100));
      const cy = Math.max(0, Math.min(img.naturalHeight - 1, Math.round(iy * 100) / 100));
      if ((wb.twoPoints || []).length >= 2) wb.twoPoints = [];
      wb.twoPoints.push([cx, cy]);
      document.getElementById("btnApplyTwoPoint").disabled = wb.twoPoints.length !== 2;
      document.getElementById("tpReadout").textContent =
        wb.twoPoints.length === 2
          ? `Points: P1=(${wb.twoPoints[0][0]}, ${wb.twoPoints[0][1]}) · P2=(${wb.twoPoints[1][0]}, ${wb.twoPoints[1][1]}) · span=${Math.hypot(wb.twoPoints[1][0] - wb.twoPoints[0][0], wb.twoPoints[1][1] - wb.twoPoints[0][1]).toFixed(1)} px`
          : `Points selected: ${wb.twoPoints.length} / 2`;
      renderRulerCanvas(wb);
    });
  }

  function bindInteractiveCanvas(wb, id, kind) {
    const cv = document.getElementById(id);
    let drag = null;
    cv.addEventListener("wheel", e => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      wb.view.zoom = Math.max(0.4, Math.min(6.0, wb.view.zoom * factor));
      renderFront(wb); renderFoil(wb);
    }, { passive: false });

    cv.addEventListener("pointerdown", e => {
      const d = wb.data;
      if (!d || d.kind !== "real_photo") return;
      const tf = kind === "front" ? wb.frontTf : wb.foilTf;
      if (!tf) return;
      const r = cv.getBoundingClientRect();
      const sx = e.clientX - r.left, sy = e.clientY - r.top;
      const [ix, iy] = screenToImg(tf, sx, sy);

      const corners = kind === "front" ? d.front_quad.corners_tl_tr_br_bl_px : d.foil_quad.corners_tl_tr_br_bl_px;
      const cHit = corners.findIndex(pt => Math.hypot(pt[0] - ix, pt[1] - iy) * tf.scale < 14);
      if (cHit >= 0) {
        drag = { kind: "corner", side: kind, idx: cHit };
        cv.setPointerCapture(e.pointerId);
        return;
      }

      if (kind === "front" && wb.frontMode === "add_pocket") {
        const fh = G.solveHomography(corners, [[0, 0], [1, 0], [1, 1], [0, 1]]);
        const [u, v] = fh ? G.applyHomography(fh, [ix, iy]) : [0.5, 0.5];
        d.pockets.push({
          pocket_id: "P" + String(d.pockets.length + 1).padStart(2, "0") + "_R",
          x_front_px: Math.round(ix * 100) / 100,
          y_front_px: Math.round(iy * 100) / 100,
          u_norm: Math.max(0, Math.min(1, Math.round(u * 1e5) / 1e5)),
          v_norm: Math.max(0, Math.min(1, Math.round(v * 1e5) / 1e5)),
          rx_norm: 0.06, ry_norm: 0.06, angle_deg: 0,
          confidence: 0.5, source: "multi_cue_cv", ambiguous: true, confirmed: false,
          shape_kind: "ellipse", contour_points_front_px: [], contour_points_norm: [], size_discrepancy_flagged: false,
        });
        wb.selectedPocketIdx = d.pockets.length - 1;
        wb.invalidate("Added pocket center; prior optimization results cleared.");
        wb.reproject();
        return;
      }

      if (kind === "front") {
        const pHit = (d.pockets || []).findIndex(p => Math.hypot(p.x_front_px - ix, p.y_front_px - iy) * tf.scale < 16);
        if (pHit >= 0) {
          wb.selectedPocketIdx = pHit;
          document.getElementById("btnDeletePocket").disabled = false;
          renderFront(wb);
          return;
        }
      }

      if (kind === "foil" && d.extraction && d.extraction.instances) {
        const hitInst = d.extraction.instances.find(inst => {
          const xs = inst.polygon.points.map(p => p.x), ys = inst.polygon.points.map(p => p.y);
          return ix >= Math.min(...xs) - 5 && ix <= Math.max(...xs) + 5 && iy >= Math.min(...ys) - 5 && iy <= Math.max(...ys) + 5;
        });
        if (hitInst) {
          wb.selectInstance(hitInst.instance_id);
          return;
        }
      }

      drag = { kind: "pan", startX: e.clientX, startY: e.clientY, panX: wb.view.panX, panY: wb.view.panY };
      cv.setPointerCapture(e.pointerId);
    });

    cv.addEventListener("pointermove", e => {
      if (!drag) return;
      if (drag.kind === "pan") {
        wb.view.panX = drag.panX + (e.clientX - drag.startX);
        wb.view.panY = drag.panY + (e.clientY - drag.startY);
        renderFront(wb); renderFoil(wb);
        return;
      }
      const d = wb.data;
      const tf = drag.side === "front" ? wb.frontTf : wb.foilTf;
      const img = drag.side === "front" ? wb.frontImg : wb.foilImg;
      const r = cv.getBoundingClientRect();
      const [ix, iy] = screenToImg(tf, e.clientX - r.left, e.clientY - r.top);
      const cx = Math.max(0, Math.min(img.naturalWidth - 1, Math.round(ix * 100) / 100));
      const cy = Math.max(0, Math.min(img.naturalHeight - 1, Math.round(iy * 100) / 100));
      if (drag.side === "front") {
        d.front_quad.corners_tl_tr_br_bl_px[drag.idx] = [cx, cy];
        d.front_quad.boundary_source = "manual_corrected";
        renderFront(wb);
      } else {
        d.foil_quad.corners_tl_tr_br_bl_px[drag.idx] = [cx, cy];
        d.foil_quad.boundary_source = "manual_corrected";
        d.foil_quad.applied_foil_corners_digest = G.foilCornersDigest(d.foil_quad.corners_tl_tr_br_bl_px);
        renderFoil(wb);
      }
    });

    cv.addEventListener("pointerup", () => {
      if (!drag) return;
      const wasCorner = drag.kind === "corner";
      const side = drag.side;
      drag = null;
      if (wasCorner) {
        if (side === "front") {
          const d = wb.data;
          const fh = G.solveHomography(d.front_quad.corners_tl_tr_br_bl_px, [[0, 0], [1, 0], [1, 1], [0, 1]]);
          if (fh) {
            (d.pockets || []).forEach(p => {
              const [u, v] = G.applyHomography(fh, [p.x_front_px, p.y_front_px]);
              p.u_norm = Math.max(0, Math.min(1, Math.round(u * 1e5) / 1e5));
              p.v_norm = Math.max(0, Math.min(1, Math.round(v * 1e5) / 1e5));
              if (Array.isArray(p.contour_points_front_px) && p.contour_points_front_px.length >= 3) {
                p.contour_points_norm = p.contour_points_front_px.map(pt => {
                  const [cu, cv2] = G.applyHomography(fh, pt);
                  return [Math.round(cu * 1e5) / 1e5, Math.round(cv2 * 1e5) / 1e5];
                });
              }
              if (Array.isArray(p.raw_contour_points_front_px) && p.raw_contour_points_front_px.length >= 3) {
                p.raw_contour_points_norm = p.raw_contour_points_front_px.map(pt => {
                  const [cu, cv2] = G.applyHomography(fh, pt);
                  return [Math.round(cu * 1e5) / 1e5, Math.round(cv2 * 1e5) / 1e5];
                });
              }
            });
          }
        }
        wb.invalidate("Boundary corner moved; dependent geometry, confirmations, and prior optimization results cleared.");
        wb.reproject();
        wb.refreshWarp();
      }
    });
  }

  root.WBCanvas = { renderFront, renderFoil, renderRulerCanvas, bindInteractiveCanvas, bindRulerCanvas, clearCanvas };
})(window);
