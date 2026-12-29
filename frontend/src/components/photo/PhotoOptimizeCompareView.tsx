import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronUp, Loader2, ShieldAlert, ShieldCheck, Sparkles } from "lucide-react";
import { LEGAL_DISCLAIMER } from "@/lib/benchmarks";
import { cn, formatPct } from "@/lib/utils";
import type { QuadCorners } from "@/lib/photoGeom";
import {
  photoRectifiedFoilUrl,
  type FragmentComparisonResult,
  type PhotoCellDto,
  type PhotoInstanceDto,
  type PhotoOptimizationEnvelope,
  type PhotoSessionState,
  type PhotoSnapshotDto,
  type Point2D,
} from "@/lib/photoApi";
import type { OptControlsState } from "@/components/photo/usePhotoWorkflow";
import {
  ErrorChecklist,
  FieldStateBadge,
  StatusBadge,
  type FriendlyErrorValue,
} from "@/components/photo/PhotoPrimitives";
import { sanitizeTranscribedText } from "../engine/engineHelpers";

interface PhotoOptimizeCompareViewProps {
  session: PhotoSessionState;
  foilCorners: QuadCorners | null;
  isSyntheticSession: boolean;
  controls: OptControlsState;
  optEnvelope: PhotoOptimizationEnvelope | null;
  optError: FriendlyErrorValue | null;
  selectedFrontierIdx: number;
  fragmentComparison: FragmentComparisonResult | null;
  fragmentError: FriendlyErrorValue | null;
  busy: {
    analyzing: boolean;
    optimizing: boolean;
    comparing: boolean;
  };
  onUpdateControls: (patch: Partial<OptControlsState>) => void;
  onSelectFrontierIdx: (idx: number) => void;
  onRunAutoAnalyze: () => void;
  onRunFormalOptimize: () => void;
  onCompareFragment: (eventId: string) => void;
  onJumpTab: (tab: "detect" | "review" | "audit" | "optimize") => void;
}

const FOCUS_RING =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]";

const SECONDARY_BTN =
  `rounded-lg border border-white/[0.08] bg-[#14151B] text-[#D1D5DB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.16] hover:bg-[#191B22] hover:text-[#F5F6F7] active:scale-[0.98] disabled:opacity-45 ${FOCUS_RING}`;

const PRIMARY_BTN =
  `rounded-lg bg-[#F5F6F7] font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] disabled:opacity-45 ${FOCUS_RING}`;

const INPUT_CLS =
  `rounded-lg border border-white/[0.08] bg-[#14151B] text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.14] focus:border-white/30 ${FOCUS_RING}`;

export const FIELD_COLORS: Record<string, string> = {
  NAME: "#60A5FA",
  STRENGTH: "#34D399",
  BATCH: "#A78BFA",
  EXPIRY: "#38BDF8",
};

const REQUIRED_FIELD_KEYS = ["NAME", "STRENGTH", "BATCH", "EXPIRY"] as const;
type RequiredFieldKey = (typeof REQUIRED_FIELD_KEYS)[number];

const FIELD_PLACEHOLDER_DEFAULTS: Record<RequiredFieldKey, string> = {
  NAME: "SIM-PLACEHOLDER-NAME",
  STRENGTH: "SIM-PLACEHOLDER-STRENGTH",
  BATCH: "SIM-PLACEHOLDER-BATCH",
  EXPIRY: "SIM-PLACEHOLDER-EXPIRY",
};

type OptControlsWithExtensions = OptControlsState & {
  syntheticPlaceholders?: Partial<Record<RequiredFieldKey, string>>;
  solverTimeLimit?: number;
};

export function formatSignedArea(delta: number): string {
  if (!Number.isFinite(delta) || Math.abs(delta) < 0.05) return "0.0 mm²";
  return delta > 0 ? `+${delta.toFixed(1)} mm²` : `-${Math.abs(delta).toFixed(1)} mm²`;
}

export function formatLayerLabel(layer: string): string {
  const key = layer.trim().toLowerCase();
  if (key === "variable_coder") return "Batch & expiry coder";
  if (key === "registered_artwork") return "Artwork layer";
  if (!key) return "—";
  const cleaned = key.replace(/_/g, " ");
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

export function formatFieldPlainLabel(fieldType: string): string {
  const key = fieldType.trim().toUpperCase();
  if (key === "NAME") return "Drug name";
  if (key === "STRENGTH") return "Strength";
  if (key === "BATCH") return "Batch";
  if (key === "EXPIRY") return "Expiry";
  if (!key) return "—";
  const cleaned = key.toLowerCase().replace(/_/g, " ");
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

function formatModePlainLabel(mode: string): string {
  const key = mode.trim().toLowerCase();
  if (key === "fixed_budget") return "Fixed budget";
  if (key === "additional_budget") return "Add extra labels";
  if (key === "min_budget_target") return "Min budget for target";
  if (!key) return "—";
  const cleaned = key.replace(/_/g, " ");
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

function formatSolverStatusLabel(status: string): string {
  const key = status.trim().toUpperCase();
  if (key === "OPTIMAL") return "Optimal";
  if (key === "FEASIBLE") return "Feasible";
  if (key === "INFEASIBLE") return "Infeasible";
  if (key === "UNKNOWN") return "Unknown";
  if (!key) return "—";
  return key.charAt(0) + key.slice(1).toLowerCase().replace(/_/g, " ");
}

function bbox(pts: readonly Point2D[]): [number, number, number, number] {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const p of pts) {
    if (p.x < x0) x0 = p.x;
    if (p.y < y0) y0 = p.y;
    if (p.x > x1) x1 = p.x;
    if (p.y > y1) y1 = p.y;
  }
  if (!Number.isFinite(x0)) return [0, 0, 100, 40];
  return [x0, y0, x1, y1];
}

function polyStr(pts: readonly Point2D[]): string {
  return pts.map((p) => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
}

function bboxIoU(ptsA: readonly Point2D[], ptsB: readonly Point2D[]): number {
  const a = bbox(ptsA);
  const b = bbox(ptsB);
  const ix0 = Math.max(a[0], b[0]);
  const iy0 = Math.max(a[1], b[1]);
  const ix1 = Math.min(a[2], b[2]);
  const iy1 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix1 - ix0);
  const ih = Math.max(0, iy1 - iy0);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export function isSyntheticPlaceholder(inst: PhotoInstanceDto): boolean {
  return (
    inst.instance_id.startsWith("sim-placeholder-") ||
    String(inst.raw ?? "").includes("SYNTHETIC_PLACEHOLDER")
  );
}

export function formatShortFieldLabel(fieldType: string): string {
  const key = fieldType.trim().toUpperCase();
  if (key === "NAME") return "NAME";
  if (key === "STRENGTH") return "STR";
  if (key === "BATCH") return "BATCH";
  if (key === "EXPIRY") return "EXP";
  return key.slice(0, 5) || "?";
}

type CellWithOptionalRowCol = PhotoCellDto & {
  row?: number | null;
  col?: number | null;
};

export function computeCellRowColMap(
  cells: PhotoCellDto[] | undefined,
): Record<string, { row: number; col: number; label: string }> {
  const map: Record<string, { row: number; col: number; label: string }> = {};
  if (!cells || cells.length === 0) return map;

  const allExplicit = cells.every((raw) => {
    const c = raw as CellWithOptionalRowCol;
    return (
      typeof c.row === "number" &&
      Number.isFinite(c.row) &&
      typeof c.col === "number" &&
      Number.isFinite(c.col)
    );
  });

  if (allExplicit) {
    const minRow = Math.min(...cells.map((raw) => (raw as CellWithOptionalRowCol).row as number));
    const minCol = Math.min(...cells.map((raw) => (raw as CellWithOptionalRowCol).col as number));
    const rowOffset = minRow === 0 ? 1 : 0;
    const colOffset = minCol === 0 ? 1 : 0;
    for (const raw of cells) {
      const c = raw as CellWithOptionalRowCol;
      const row = (c.row as number) + rowOffset;
      const col = (c.col as number) + colOffset;
      map[c.cell_id] = { row, col, label: `Row ${row}, Col ${col}` };
    }
    return map;
  }

  const entries = cells.map((cell) => {
    const [x0, y0, x1, y1] = bbox(cell.polygon.points);
    return {
      cell,
      cx: (x0 + x1) / 2,
      cy: (y0 + y1) / 2,
      height: Math.max(0, y1 - y0),
    };
  });

  const sortedHeights = entries
    .map((e) => e.height)
    .filter((h) => h > 0)
    .sort((a, b) => a - b);
  const mid = Math.floor(sortedHeights.length / 2);
  const medHeight =
    sortedHeights.length === 0
      ? 1
      : sortedHeights.length % 2 === 1
        ? sortedHeights[mid]
        : (sortedHeights[mid - 1] + sortedHeights[mid]) / 2;
  const rowTol = Math.max(0.01, medHeight * 0.45);

  const byY = [...entries].sort((a, b) => a.cy - b.cy || a.cx - b.cx);
  const rowGroups: Array<{ meanY: number; items: typeof entries }> = [];
  for (const item of byY) {
    const last = rowGroups[rowGroups.length - 1];
    if (!last || Math.abs(item.cy - last.meanY) > rowTol) {
      rowGroups.push({ meanY: item.cy, items: [item] });
    } else {
      last.items.push(item);
      last.meanY =
        last.items.reduce((acc, it) => acc + it.cy, 0) / last.items.length;
    }
  }

  rowGroups.forEach((group, rIdx) => {
    const sortedRow = [...group.items].sort((a, b) => a.cx - b.cx);
    sortedRow.forEach((item, cIdx) => {
      const c = item.cell as CellWithOptionalRowCol;
      const hasExplicit =
        typeof c.row === "number" &&
        Number.isFinite(c.row) &&
        typeof c.col === "number" &&
        Number.isFinite(c.col);
      const row = hasExplicit ? (c.row as number) : rIdx + 1;
      const col = hasExplicit ? (c.col as number) : cIdx + 1;
      map[item.cell.cell_id] = { row, col, label: `Row ${row}, Col ${col}` };
    });
  });

  return map;
}

export function resolveInstanceCellKey(
  inst: PhotoInstanceDto,
  geom: PhotoSnapshotDto["geometry"] | null,
): string | null {
  const hint = typeof inst.cell_hint === "string" ? inst.cell_hint.trim().toUpperCase() : "";
  if (hint) return hint;
  if (!geom?.cells?.length || inst.polygon.points.length === 0) return null;
  const [x0, y0, x1, y1] = bbox(inst.polygon.points);
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  for (const c of geom.cells) {
    const [cx0, cy0, cx1, cy1] = bbox(c.polygon.points);
    if (cx >= cx0 && cx <= cx1 && cy >= cy0 && cy <= cy1) {
      return c.cell_id.trim().toUpperCase();
    }
  }
  return null;
}

export function matchDiffInstances(
  baseline: readonly PhotoInstanceDto[],
  optimized: readonly PhotoInstanceDto[],
  geom: PhotoSnapshotDto["geometry"] | null,
): { matchedBaseIdx: Set<number>; matchedOptIdx: Set<number> } {
  const matchedBaseIdx = new Set<number>();
  const matchedOptIdx = new Set<number>();

  // Pass 1: match by same type and highest bounding-box IoU >= 0.65.
  const iouPairs: { bIdx: number; oIdx: number; iou: number }[] = [];
  for (let bIdx = 0; bIdx < baseline.length; bIdx += 1) {
    const b = baseline[bIdx];
    for (let oIdx = 0; oIdx < optimized.length; oIdx += 1) {
      const o = optimized[oIdx];
      if (b.type !== o.type) continue;
      const iou = bboxIoU(b.polygon.points, o.polygon.points);
      if (iou >= 0.65) {
        iouPairs.push({ bIdx, oIdx, iou });
      }
    }
  }
  iouPairs.sort((a, b) => b.iou - a.iou);
  for (const pair of iouPairs) {
    if (matchedBaseIdx.has(pair.bIdx) || matchedOptIdx.has(pair.oIdx)) continue;
    matchedBaseIdx.add(pair.bIdx);
    matchedOptIdx.add(pair.oIdx);
  }

  // Pass 2: match remaining instances by semantic (type, cell_id).
  const baseCells = baseline.map((inst) => resolveInstanceCellKey(inst, geom));
  const optCells = optimized.map((inst) => resolveInstanceCellKey(inst, geom));
  for (let bIdx = 0; bIdx < baseline.length; bIdx += 1) {
    if (matchedBaseIdx.has(bIdx)) continue;
    const bCell = baseCells[bIdx];
    if (!bCell) continue;
    const bType = baseline[bIdx].type;
    for (let oIdx = 0; oIdx < optimized.length; oIdx += 1) {
      if (matchedOptIdx.has(oIdx)) continue;
      if (optimized[oIdx].type !== bType) continue;
      if (optCells[oIdx] === bCell) {
        matchedBaseIdx.add(bIdx);
        matchedOptIdx.add(oIdx);
        break;
      }
    }
  }

  return { matchedBaseIdx, matchedOptIdx };
}

function truncateGraphemes(text: string, maxGraphemes = 12): string {
  if (typeof Intl !== "undefined" && typeof Intl.Segmenter === "function") {
    const seg = new Intl.Segmenter(undefined, { granularity: "grapheme" });
    const parts: string[] = [];
    for (const s of seg.segment(text)) {
      parts.push(s.segment);
      if (parts.length >= maxGraphemes) break;
    }
    return parts.join("");
  }
  return Array.from(text).slice(0, maxGraphemes).join("");
}

export function SolverLayoutSvg({
  title,
  geom,
  instances,
  mode,
  compareInstances,
  underlayUrl,
  emptyMessage,
  heightClass = "h-80 sm:h-96",
  focusNewOnly = false,
  calloutBadges,
  highlightCellId,
}: {
  title: string;
  geom: PhotoSnapshotDto["geometry"] | null;
  instances: PhotoInstanceDto[];
  mode: "plain" | "diff";
  compareInstances?: PhotoInstanceDto[];
  underlayUrl?: string | null;
  emptyMessage?: string;
  heightClass?: string;
  focusNewOnly?: boolean;
  calloutBadges?: Array<{ cellId: string; number: number; active?: boolean }>;
  highlightCellId?: string | null;
}) {
  const rendered = useMemo(() => {
    if (!geom || !geom.cells || geom.cells.length === 0) return null;
    const outlinePts = geom.oriented_outline?.points ?? [];
    const allPts = outlinePts.length > 0 ? outlinePts : geom.cells.flatMap((c) => c.polygon.points);
    const [x0, y0, x1, y1] = bbox(allPts);
    const w = Math.max(1, x1 - x0);
    const h = Math.max(1, y1 - y0);
    const pad = Math.max(2.5, Math.max(w, h) * 0.045);
    const fontScale = Math.max(1.2, Math.min(2.8, Math.min(w, h) * 0.036));
    const smallFont = Math.max(0.95, fontScale * 0.6);
    const strokeUnit = Math.max(0.18, Math.min(w, h) * 0.005);
    return { x0, y0, w, h, pad, fontScale, smallFont, strokeUnit };
  }, [geom]);

  const visibleInstances = useMemo(
    () => instances.filter((i) => i.review_state !== "rejected"),
    [instances],
  );

  const diffMatches = useMemo(() => {
    if (mode !== "diff" || !compareInstances) return null;
    return matchDiffInstances(compareInstances, instances, geom);
  }, [compareInstances, geom, instances, mode]);

  const focusMatches = useMemo(() => {
    if (mode !== "plain" || !focusNewOnly || !compareInstances) return null;
    return matchDiffInstances(compareInstances, visibleInstances, geom);
  }, [compareInstances, focusNewOnly, geom, mode, visibleInstances]);

  const normalizedHighlight = highlightCellId ? highlightCellId.trim().toUpperCase() : null;

  const badgeEntries = useMemo(() => {
    if (!calloutBadges?.length || !geom?.cells?.length || !rendered) return [];
    const cellLookup = new Map<string, PhotoCellDto>();
    for (const c of geom.cells) {
      cellLookup.set(c.cell_id.trim().toUpperCase(), c);
    }
    return calloutBadges
      .map((badge) => {
        const cell = cellLookup.get(badge.cellId.trim().toUpperCase());
        if (!cell) return null;
        const cb = bbox(cell.polygon.points);
        const cellW = Math.max(0.5, cb[2] - cb[0]);
        const cellH = Math.max(0.5, cb[3] - cb[1]);
        const r = Math.max(
          1.45,
          Math.min(2.9, Math.min(cellW, cellH) * 0.16, Math.min(rendered.w, rendered.h) * 0.04),
        );
        return {
          ...badge,
          cx: cb[0] + r * 1.15,
          cy: cb[1] + r * 1.15,
          r,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [calloutBadges, geom?.cells, rendered]);

  return (
    <div className="space-y-1.5">
      <div className="text-[11px] font-medium text-[#D1D5DB]">{title}</div>
      <div className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#090A0D] p-2.5">
        {!rendered || !geom ? (
          <div className={cn("flex items-center justify-center text-center text-xs text-[#9BA1AE]", heightClass)}>
            {emptyMessage ?? "No layout available"}
          </div>
        ) : (
          <svg
            role="img"
            aria-label={title}
            viewBox={`${rendered.x0 - rendered.pad} ${rendered.y0 - rendered.pad} ${rendered.w + rendered.pad * 2} ${rendered.h + rendered.pad * 2}`}
            preserveAspectRatio="xMidYMid meet"
            className={cn("w-full tabular-nums", heightClass)}
          >
            <title>{title}</title>
            {underlayUrl && (
              <image
                href={underlayUrl}
                x={rendered.x0}
                y={rendered.y0}
                width={rendered.w}
                height={rendered.h}
                preserveAspectRatio="none"
                opacity={0.44}
              />
            )}

            {geom.cells.map((c) => {
              const cb = bbox(c.polygon.points);
              const isHighlighted =
                normalizedHighlight !== null &&
                c.cell_id.trim().toUpperCase() === normalizedHighlight;
              return (
                <g key={c.cell_id}>
                  <polygon
                    points={polyStr(c.polygon.points)}
                    fill={isHighlighted ? "#38BDF8" : "#13151B"}
                    fillOpacity={isHighlighted ? 0.14 : underlayUrl ? 0.36 : 0.96}
                    stroke={isHighlighted ? "#38BDF8" : "#2A2E3A"}
                    strokeWidth={isHighlighted ? rendered.strokeUnit * 2.2 : rendered.strokeUnit * 1.1}
                  />
                  {c.pocket_keep_out?.points && (
                    <polygon
                      points={polyStr(c.pocket_keep_out.points)}
                      fill="#0B0C10"
                      fillOpacity={underlayUrl ? 0.3 : 0.92}
                      stroke="#232733"
                      strokeWidth={rendered.strokeUnit * 0.75}
                      strokeDasharray="1.2,1.0"
                    />
                  )}
                  <text
                    x={cb[2] - 1.2}
                    y={cb[1] + 2.5}
                    textAnchor="end"
                    fill={isHighlighted ? "#E0F2FE" : "#9BA1AE"}
                    fillOpacity={0.9}
                    fontSize={rendered.fontScale}
                    fontWeight={600}
                    fontFamily="JetBrains Mono, ui-monospace, monospace"
                  >
                    {c.cell_id}
                  </text>
                </g>
              );
            })}

            {(geom.seam_polylines ?? []).map((s) => (
              <polyline
                key={s.seam_id}
                points={polyStr(s.points)}
                fill="none"
                stroke="#E5484D"
                strokeWidth={rendered.strokeUnit * 0.95}
                strokeOpacity={0.85}
                strokeDasharray="1.4,0.9"
              />
            ))}

            {mode === "diff" && compareInstances && diffMatches ? (
              <>
                {compareInstances
                  .filter((_, idx) => !diffMatches.matchedBaseIdx.has(idx))
                  .map((i) => (
                    <polygon
                      key={`rm-${i.instance_id}`}
                      points={polyStr(i.polygon.points)}
                      fill="rgba(255,99,105,0.20)"
                      stroke="#FF6369"
                      strokeWidth={rendered.strokeUnit * 1.35}
                      strokeDasharray="1.3,0.9"
                    />
                  ))}
                {instances.map((i, idx) => {
                  const isAdded = !diffMatches.matchedOptIdx.has(idx);
                  const ib = bbox(i.polygon.points);
                  const ibWidth = Math.max(0.1, ib[2] - ib[0]);
                  const ibHeight = Math.max(0.1, ib[3] - ib[1]);
                  const shortLabel = formatShortFieldLabel(i.type);
                  const heightBasedFont = Math.max(1.2, Math.min(ibHeight * 0.62, 2.35));
                  const labelText =
                    Math.max(i.type.length, 3) * 0.62 * heightBasedFont > ibWidth * 0.88
                      ? shortLabel
                      : i.type;
                  const widthCappedFont =
                    (ibWidth * 0.88) / (Math.max(labelText.length, 3) * 0.62);
                  const labelFont = Math.max(0.85, Math.min(heightBasedFont, widthCappedFont));
                  const tooltipText = sanitizeTranscribedText(i.raw, i.type);
                  return (
                    <g key={`df-${i.instance_id}`}>
                      <title>{`${formatFieldPlainLabel(i.type)}${tooltipText ? `: ${tooltipText}` : ""}`}</title>
                      <polygon
                        points={polyStr(i.polygon.points)}
                        fill={isAdded ? "rgba(52,211,153,0.22)" : "rgba(255,255,255,0.06)"}
                        stroke={isAdded ? "#34D399" : "#4A5060"}
                        strokeWidth={isAdded ? rendered.strokeUnit * 1.55 : rendered.strokeUnit * 0.85}
                      />
                      <text
                        x={(ib[0] + ib[2]) / 2}
                        y={(ib[1] + ib[3]) / 2 + labelFont * 0.34}
                        textAnchor="middle"
                        fill={isAdded ? "#D1FAE5" : "#E5E7EB"}
                        stroke="#090A0D"
                        strokeWidth={rendered.strokeUnit * 0.55}
                        paintOrder="stroke"
                        fontSize={labelFont}
                        fontWeight={700}
                        fontFamily="JetBrains Mono, ui-monospace, monospace"
                      >
                        {labelText}
                      </text>
                    </g>
                  );
                })}
              </>
            ) : (
              visibleInstances.map((i, idx) => {
                const col = FIELD_COLORS[i.type] ?? "#9BA1AE";
                const isPh = isSyntheticPlaceholder(i);
                const isExistingInFocusMode =
                  focusNewOnly && focusMatches !== null && focusMatches.matchedOptIdx.has(idx);
                const isHighlightedNew =
                  focusNewOnly && focusMatches !== null && !focusMatches.matchedOptIdx.has(idx);
                const ib = bbox(i.polygon.points);
                const ibWidth = Math.max(0.1, ib[2] - ib[0]);
                const ibHeight = Math.max(0.1, ib[3] - ib[1]);
                const heightBasedFont = Math.max(1.2, Math.min(ibHeight * 0.60, 2.35));
                const shortLabel = formatShortFieldLabel(i.type);
                const rawFullLabel = isPh
                  ? `[SIM] ${i.type}`
                  : sanitizeTranscribedText(i.raw, i.type);
                const estWidth = Math.max(rawFullLabel.length, 3) * 0.62 * heightBasedFont;
                const displayLabel =
                  estWidth > ibWidth * 0.88
                    ? shortLabel
                    : truncateGraphemes(rawFullLabel, 12);
                const widthCappedFont =
                  (ibWidth * 0.88) / (Math.max(displayLabel.length, 3) * 0.62);
                const labelFont = Math.max(0.85, Math.min(heightBasedFont, widthCappedFont));

                return (
                  <g key={`pl-${i.instance_id}`}>
                    <title>{`${formatFieldPlainLabel(i.type)}: ${rawFullLabel}`}</title>
                    {isHighlightedNew && (
                      <polygon
                        points={polyStr(i.polygon.points)}
                        fill="none"
                        stroke={col}
                        strokeOpacity={0.42}
                        strokeWidth={rendered.strokeUnit * 3.1}
                        strokeLinejoin="round"
                      />
                    )}
                    <polygon
                      points={polyStr(i.polygon.points)}
                      fill={col}
                      fillOpacity={
                        isExistingInFocusMode
                          ? 0.12
                          : isHighlightedNew
                            ? 0.88
                            : underlayUrl
                              ? isPh
                                ? 0.18
                                : 0.28
                              : isPh
                                ? 0.78
                                : 0.92
                      }
                      stroke={
                        isHighlightedNew
                          ? "#F5F6F7"
                          : isExistingInFocusMode
                            ? col
                            : isPh
                              ? "#F5A524"
                              : underlayUrl
                                ? col
                                : "#090A0D"
                      }
                      strokeOpacity={isExistingInFocusMode ? 0.30 : 1}
                      strokeWidth={
                        isHighlightedNew
                          ? rendered.strokeUnit * 1.4
                          : isExistingInFocusMode
                            ? rendered.strokeUnit * 0.8
                            : underlayUrl
                              ? rendered.strokeUnit * 1.15
                              : rendered.strokeUnit * 0.85
                      }
                      strokeDasharray={isPh && !isExistingInFocusMode ? "1.0,0.8" : undefined}
                    />
                    {!isExistingInFocusMode && (
                      <text
                        x={(ib[0] + ib[2]) / 2}
                        y={(ib[1] + ib[3]) / 2 + labelFont * 0.34}
                        textAnchor="middle"
                        fill={underlayUrl && !isHighlightedNew ? "#F5F6F7" : "#070709"}
                        stroke={underlayUrl && !isHighlightedNew ? "#090A0D" : undefined}
                        strokeWidth={
                          underlayUrl && !isHighlightedNew
                            ? rendered.strokeUnit * 0.7
                            : undefined
                        }
                        paintOrder={underlayUrl && !isHighlightedNew ? "stroke" : undefined}
                        fontSize={labelFont}
                        fontWeight={700}
                        fontFamily="JetBrains Mono, ui-monospace, monospace"
                      >
                        {displayLabel}
                      </text>
                    )}
                  </g>
                );
              })
            )}

            {badgeEntries.map((badge) => (
              <g key={`badge-${badge.cellId}-${badge.number}`} pointerEvents="none">
                <title>{`Print step ${badge.number} (${badge.cellId})`}</title>
                {badge.active && (
                  <circle
                    cx={badge.cx}
                    cy={badge.cy}
                    r={badge.r * 1.42}
                    fill="rgba(56,189,248,0.22)"
                    stroke="#38BDF8"
                    strokeWidth={rendered.strokeUnit * 1.0}
                  />
                )}
                <circle
                  cx={badge.cx}
                  cy={badge.cy}
                  r={badge.r}
                  fill={badge.active ? "#38BDF8" : "#F5F6F7"}
                  stroke="#090A0D"
                  strokeWidth={rendered.strokeUnit * 1.15}
                />
                <text
                  x={badge.cx}
                  y={badge.cy + badge.r * 0.39}
                  textAnchor="middle"
                  fill="#070709"
                  fontSize={badge.r * 1.18}
                  fontWeight={800}
                  fontFamily="JetBrains Mono, ui-monospace, monospace"
                >
                  {badge.number}
                </text>
              </g>
            ))}
          </svg>
        )}
      </div>
    </div>
  );
}

export function PhotoOptimizeCompareView({
  session,
  foilCorners,
  isSyntheticSession,
  controls,
  optEnvelope,
  optError,
  selectedFrontierIdx,
  fragmentComparison,
  fragmentError,
  busy,
  onUpdateControls,
  onSelectFrontierIdx,
  onRunAutoAnalyze,
  onRunFormalOptimize,
  onCompareFragment,
  onJumpTab,
}: PhotoOptimizeCompareViewProps) {
  const extControls = controls as OptControlsWithExtensions;
  const [extraCopiesDraft, setExtraCopiesDraft] = useState(String(controls.extraCopies));
  const [targetJointDraft, setTargetJointDraft] = useState(String(controls.targetJointPct));
  const [solverTimeLimitDraft, setSolverTimeLimitDraft] = useState(
    extControls.solverTimeLimit !== undefined ? String(extControls.solverTimeLimit) : "30",
  );
  const [localPlaceholders, setLocalPlaceholders] = useState<
    Partial<Record<RequiredFieldKey, string>>
  >({});
  const [showFragmentExplorer, setShowFragmentExplorer] = useState(false);

  useEffect(() => {
    setLocalPlaceholders({});
  }, [session.session_id]);

  useEffect(() => {
    setExtraCopiesDraft((prev) =>
      prev !== "" && Number(prev) === controls.extraCopies ? prev : String(controls.extraCopies),
    );
  }, [controls.extraCopies]);

  useEffect(() => {
    setTargetJointDraft((prev) =>
      prev !== "" && Number(prev) === controls.targetJointPct
        ? prev
        : String(controls.targetJointPct),
    );
  }, [controls.targetJointPct]);

  useEffect(() => {
    if (extControls.solverTimeLimit === undefined) return;
    setSolverTimeLimitDraft((prev) =>
      prev !== "" && Number(prev) === extControls.solverTimeLimit
        ? prev
        : String(extControls.solverTimeLimit),
    );
  }, [extControls.solverTimeLimit]);

  const unresolvedFields = useMemo(() => {
    const sourceInstances =
      session.extraction?.instances ?? session.snapshot?.instances ?? [];
    const resolved = new Set<string>();
    for (const inst of sourceInstances) {
      const obs = String(inst.observation_state ?? "").toLowerCase();
      const rev = String(inst.review_state ?? "").toLowerCase();
      const raw = String(inst.raw ?? "").trim();
      if (
        obs === "visible" &&
        (rev === "confirmed" || rev === "edited") &&
        raw.length > 0 &&
        !raw.includes("SYNTHETIC_PLACEHOLDER")
      ) {
        resolved.add(inst.type.toUpperCase());
      }
    }
    return REQUIRED_FIELD_KEYS.filter((k) => !resolved.has(k));
  }, [session.extraction?.instances, session.snapshot?.instances]);

  const getPlaceholderValue = (field: RequiredFieldKey): string => {
    if (extControls.syntheticPlaceholders?.[field] !== undefined) {
      return extControls.syntheticPlaceholders[field] ?? "";
    }
    if (localPlaceholders[field] !== undefined) {
      return localPlaceholders[field] ?? "";
    }
    if (field === "BATCH") return controls.placeholderBatch;
    return FIELD_PLACEHOLDER_DEFAULTS[field];
  };

  const handlePlaceholderChange = (field: RequiredFieldKey, value: string) => {
    setLocalPlaceholders((prev) => ({ ...prev, [field]: value }));
    const nextMap: Partial<Record<RequiredFieldKey, string>> = {
      ...(extControls.syntheticPlaceholders ?? {}),
      ...localPlaceholders,
      [field]: value,
    };
    const patch: Partial<OptControlsWithExtensions> = {
      syntheticPlaceholders: nextMap,
      ...(field === "BATCH" ? { placeholderBatch: value } : {}),
    };
    onUpdateControls(patch);
  };

  const res = optEnvelope?.result ?? null;
  const isProvisional = Boolean(optEnvelope?.is_provisional_simulation);
  const hasSolution = Boolean(
    res &&
      res.optimized_snapshot &&
      (res.solver_status === "OPTIMAL" || res.solver_status === "FEASIBLE"),
  );
  const frontier = res?.frontier ?? [];
  const activeFrontierPt = frontier[selectedFrontierIdx] ?? null;
  const displayedOptInstances =
    activeFrontierPt?.selected_instances ??
    res?.optimized_snapshot?.instances ??
    [];

  const underlayUrl =
    controls.showPhotoOverlay && !isSyntheticSession && foilCorners
      ? photoRectifiedFoilUrl(session.session_id, foilCorners)
      : null;

  const overflowIds = new Set(
    (res?.template_overflow_violations ?? []).map((v) => v.instance_id),
  );

  // Honest verification label: never claim "Verified" on a provisional simulation.
  const statusLabel = !res
    ? ""
    : !hasSolution
      ? "No feasible layout"
      : isProvisional
        ? res.solver_status === "OPTIMAL"
          ? "Solver optimal"
          : "Provisional"
        : res.independent_check_passed
          ? "Verified"
          : "Check warning";

  const statusTone = !res
    ? "muted"
    : !hasSolution || (!isProvisional && !res.independent_check_passed)
      ? "crimson"
      : isProvisional
        ? "amber"
        : "emerald";

  return (
    <div className="space-y-6">
      {/* Controls & hypothetical assumptions */}
      <section className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-medium text-[#F5F6F7]">
              Redesign optimization &amp; comparison
            </h2>
            <p className="mt-0.5 text-[11px] text-[#9BA1AE]">{LEGAL_DISCLAIMER}</p>
          </div>
          {optEnvelope && (
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge tone={isProvisional ? "sky" : "emerald"}>
                {isProvisional
                  ? "Provisional preview"
                  : isSyntheticSession
                    ? "Synthetic fixture"
                    : "Confirmed audit"}
              </StatusBadge>
              {res && (
                <StatusBadge tone={statusTone}>
                  {hasSolution && (res.independent_check_passed || isProvisional) ? (
                    <ShieldCheck className="h-3 w-3" />
                  ) : (
                    <ShieldAlert className="h-3 w-3" />
                  )}
                  <span>{statusLabel}</span>
                </StatusBadge>
              )}
            </div>
          )}
        </div>

        {/* Solver controls */}
        <div className="flex flex-wrap items-end gap-3 border-t border-white/[0.06] pt-4 text-xs">
          <label className="space-y-1">
            <span className="block text-[11px] text-[#9BA1AE]">Mode</span>
            <select
              value={controls.mode}
              onChange={(e) =>
                onUpdateControls({
                  mode: e.target.value as OptControlsState["mode"],
                })
              }
              className={cn(INPUT_CLS, "px-2.5 py-1.5")}
            >
              <option value="fixed_budget">Fixed budget</option>
              <option value="additional_budget">Add extra labels</option>
              <option value="min_budget_target">Min budget for target</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] text-[#9BA1AE]">Granularity</span>
            <select
              value={controls.granularity}
              onChange={(e) =>
                onUpdateControls({
                  granularity: e.target.value as OptControlsState["granularity"],
                })
              }
              className={cn(INPUT_CLS, "px-2.5 py-1.5")}
            >
              <option value="grouped_packets">Grouped packets</option>
              <option value="independent_fields">Independent fields</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] text-[#9BA1AE]">Extra copies</span>
            <input
              type="number"
              min={0}
              max={10}
              value={extraCopiesDraft}
              onChange={(e) => {
                const raw = e.target.value;
                setExtraCopiesDraft(raw);
                if (raw.trim() === "") return;
                const parsed = Number(raw);
                if (Number.isFinite(parsed)) {
                  onUpdateControls({ extraCopies: Math.max(0, Math.min(10, Math.round(parsed))) });
                }
              }}
              onBlur={() => {
                const trimmed = extraCopiesDraft.trim();
                const parsed = trimmed === "" ? NaN : Number(trimmed);
                if (!Number.isFinite(parsed)) {
                  setExtraCopiesDraft(String(controls.extraCopies));
                  return;
                }
                const clamped = Math.max(0, Math.min(10, Math.round(parsed)));
                setExtraCopiesDraft(String(clamped));
                onUpdateControls({ extraCopies: clamped });
              }}
              className={cn(INPUT_CLS, "w-20 px-2 py-1.5 font-mono-tech tabular-nums")}
            />
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] text-[#9BA1AE]">Target joint %</span>
            <input
              type="number"
              min={1}
              max={100}
              value={targetJointDraft}
              onChange={(e) => {
                const raw = e.target.value;
                setTargetJointDraft(raw);
                if (raw.trim() === "") return;
                const parsed = Number(raw);
                if (Number.isFinite(parsed)) {
                  onUpdateControls({ targetJointPct: Math.max(1, Math.min(100, parsed)) });
                }
              }}
              onBlur={() => {
                const trimmed = targetJointDraft.trim();
                const parsed = trimmed === "" ? NaN : Number(trimmed);
                if (!Number.isFinite(parsed)) {
                  setTargetJointDraft(String(controls.targetJointPct));
                  return;
                }
                const clamped = Math.max(1, Math.min(100, parsed));
                setTargetJointDraft(String(clamped));
                onUpdateControls({ targetJointPct: clamped });
              }}
              className={cn(INPUT_CLS, "w-20 px-2 py-1.5 font-mono-tech tabular-nums")}
            />
          </label>

          {extControls.solverTimeLimit !== undefined && (
            <label className="space-y-1">
              <span className="block text-[11px] text-[#9BA1AE]">Time limit (s)</span>
              <input
                type="number"
                min={1}
                max={300}
                value={solverTimeLimitDraft}
                onChange={(e) => {
                  const raw = e.target.value;
                  setSolverTimeLimitDraft(raw);
                  if (raw.trim() === "") return;
                  const parsed = Number(raw);
                  if (Number.isFinite(parsed)) {
                    onUpdateControls({
                      solverTimeLimit: Math.max(1, Math.min(300, parsed)),
                    } as Partial<OptControlsState>);
                  }
                }}
                onBlur={() => {
                  const trimmed = solverTimeLimitDraft.trim();
                  const parsed = trimmed === "" ? NaN : Number(trimmed);
                  if (!Number.isFinite(parsed)) {
                    setSolverTimeLimitDraft(String(extControls.solverTimeLimit ?? 30));
                    return;
                  }
                  const clamped = Math.max(1, Math.min(300, parsed));
                  setSolverTimeLimitDraft(String(clamped));
                  onUpdateControls({
                    solverTimeLimit: clamped,
                  } as Partial<OptControlsState>);
                }}
                className={cn(INPUT_CLS, "w-20 px-2 py-1.5 font-mono-tech tabular-nums")}
              />
            </label>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-[#D1D5DB]">
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={controls.allowRelocation}
              onChange={(e) =>
                onUpdateControls({
                  allowRelocation: e.target.checked,
                  fixedSitesOnly: e.target.checked ? false : true,
                })
              }
              className={cn("accent-[#F5F6F7]", FOCUS_RING)}
            />
            <span>Allow relocation</span>
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={controls.fixedSitesOnly}
              onChange={(e) =>
                onUpdateControls({
                  fixedSitesOnly: e.target.checked,
                  allowRelocation: e.target.checked ? false : true,
                })
              }
              className={cn("accent-[#F5F6F7]", FOCUS_RING)}
            />
            <span>Fixed sites only</span>
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={controls.protectFloors}
              onChange={(e) => onUpdateControls({ protectFloors: e.target.checked })}
              className={cn("accent-[#F5F6F7]", FOCUS_RING)}
            />
            <span>Protect baseline floors</span>
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={controls.allowPrintingOverCavities}
              onChange={(e) =>
                onUpdateControls({ allowPrintingOverCavities: e.target.checked })
              }
              className={cn("accent-[#F5F6F7]", FOCUS_RING)}
            />
            <span>Allow lidding-foil print over cavities</span>
          </label>
          {!isSyntheticSession && (
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={controls.showPhotoOverlay}
                onChange={(e) => onUpdateControls({ showPhotoOverlay: e.target.checked })}
                className={cn("accent-[#F5F6F7]", FOCUS_RING)}
              />
              <span>Source photo overlay</span>
            </label>
          )}
        </div>

        {/* Hypothetical assumptions panel for real-photo formal optimize */}
        {!isSyntheticSession && (
          <div className="space-y-3 rounded-xl border border-[#F5A524]/30 bg-[#F5A524]/[0.08] p-3.5 text-xs">
            <div className="text-[11px] font-medium text-[#F5A524]">
              Hypothetical design assumptions (separate from confirmed photo audit)
            </div>
            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex items-center gap-1.5 text-[#D1D5DB]">
                <span>Strip W (mm)</span>
                <input
                  type="number"
                  min={0}
                  step={0.5}
                  value={controls.stripWidthMm}
                  onChange={(e) =>
                    onUpdateControls({ stripWidthMm: Number(e.target.value || 0) })
                  }
                  className={cn(INPUT_CLS, "w-20 bg-[#090A0D] px-2 py-1 font-mono-tech tabular-nums")}
                />
              </label>
              <label className="inline-flex items-center gap-1.5 text-[#D1D5DB]">
                <span>Strip H (mm)</span>
                <input
                  type="number"
                  min={0}
                  step={0.5}
                  value={controls.stripHeightMm}
                  onChange={(e) =>
                    onUpdateControls({ stripHeightMm: Number(e.target.value || 0) })
                  }
                  className={cn(INPUT_CLS, "w-20 bg-[#090A0D] px-2 py-1 font-mono-tech tabular-nums")}
                />
              </label>
              <label className="inline-flex items-center gap-1.5 text-[#D1D5DB]">
                <span>Pocket margin (mm)</span>
                <input
                  type="number"
                  min={0}
                  step={0.1}
                  value={controls.pocketMarginMm}
                  onChange={(e) =>
                    onUpdateControls({ pocketMarginMm: Number(e.target.value || 0) })
                  }
                  className={cn(INPUT_CLS, "w-16 bg-[#090A0D] px-2 py-1 font-mono-tech tabular-nums")}
                />
              </label>
              {unresolvedFields.length > 0 ? (
                unresolvedFields.map((field) => (
                  <label key={field} className="inline-flex items-center gap-1.5 text-[#D1D5DB]">
                    <span>Sim placeholder {field}</span>
                    <input
                      type="text"
                      value={getPlaceholderValue(field)}
                      onChange={(e) => handlePlaceholderChange(field, e.target.value)}
                      className={cn(INPUT_CLS, "w-44 bg-[#090A0D] px-2 py-1 font-mono-tech")}
                    />
                  </label>
                ))
              ) : (
                <span className="text-[11px] text-[#9BA1AE]">
                  All 4 required fields have confirmed visible text.
                </span>
              )}
              <label className="inline-flex cursor-pointer items-center gap-1.5 font-medium text-[#F5A524]">
                <input
                  type="checkbox"
                  checked={controls.assumptionsAccepted}
                  onChange={(e) =>
                    onUpdateControls({ assumptionsAccepted: e.target.checked })
                  }
                  className={cn("accent-[#F5A524]", FOCUS_RING)}
                />
                <span>I accept these hypothetical assumptions</span>
              </label>
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <button
            type="button"
            onClick={onRunAutoAnalyze}
            disabled={busy.analyzing || busy.optimizing}
            className={cn(
              PRIMARY_BTN,
              "inline-flex min-w-[210px] items-center justify-center gap-1.5 px-4 py-1.5",
            )}
          >
            {busy.analyzing ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Sparkles className="h-3.5 w-3.5" />
            )}
            <span>Run provisional simulation</span>
          </button>

          <button
            type="button"
            onClick={onRunFormalOptimize}
            disabled={busy.optimizing || busy.analyzing}
            className={cn(
              SECONDARY_BTN,
              "inline-flex min-w-[235px] items-center justify-center gap-1.5 border-white/[0.16] px-3.5 py-1.5 font-medium text-[#F5F6F7]",
            )}
          >
            {busy.optimizing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            <span>Run formal confirmed optimize</span>
          </button>
        </div>

        <ErrorChecklist
          error={optError}
          onJumpStage={(stage) => {
            if (stage === "detect" || stage === "review" || stage === "audit" || stage === "optimize") {
              onJumpTab(stage);
            }
          }}
        />
      </section>

      {/* Solver KPIs + 3-panel SVG layout comparison */}
      {res && (
        <>
          <section className="space-y-5 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
            <div className="space-y-3">
              <div
                className={cn(
                  "flex flex-wrap items-center gap-x-2 gap-y-1 text-xs",
                  isProvisional
                    ? "text-[#60A5FA]"
                    : hasSolution && res.independent_check_passed
                      ? "text-[#34D399]"
                      : "text-[#FF6369]",
                )}
              >
                <span className="font-medium">
                  {isProvisional
                    ? "Provisional preview"
                    : isSyntheticSession
                      ? "Synthetic fixture demo"
                      : "Confirmed audit"}
                </span>
                <span className="text-[#8F939D]" aria-hidden="true">·</span>
                <span className="text-[#D1D5DB]">{formatModePlainLabel(res.mode)}</span>
                <span className="text-[#8F939D]" aria-hidden="true">·</span>
                <span>{formatSolverStatusLabel(res.solver_status)}</span>
                {statusLabel &&
                  statusLabel !== "Solver optimal" &&
                  statusLabel.toLowerCase() !==
                    formatSolverStatusLabel(res.solver_status).toLowerCase() && (
                    <>
                      <span className="text-[#8F939D]" aria-hidden="true">·</span>
                      <span>{statusLabel}</span>
                    </>
                  )}
                <span className="text-[#8F939D]" aria-hidden="true">·</span>
                <span className="font-mono-tech tabular-nums text-[#D1D5DB]">
                  {Number.isFinite(res.elapsed_s) ? `${res.elapsed_s.toFixed(2)} s` : "—"}
                </span>
                {optEnvelope?.opt_run_id && (
                  <>
                    <span className="text-[#8F939D]" aria-hidden="true">·</span>
                    <span
                      className="font-mono-tech text-[11px] text-[#9BA1AE]"
                      title="Active optimization run ID; cleared when inputs change"
                    >
                      run {optEnvelope.opt_run_id.slice(0, 8)}
                    </span>
                  </>
                )}
                {isProvisional && (
                  <>
                    <span className="text-[#8F939D]" aria-hidden="true">·</span>
                    <span className="text-[#9BA1AE]">Not a confirmed photo audit</span>
                  </>
                )}
                {!res.accepted_under_floors && (
                  <>
                    <span className="text-[#8F939D]" aria-hidden="true">·</span>
                    <span className="text-[#FF6369]">Baseline floors not met</span>
                  </>
                )}
              </div>

              {(res.failure_reason ||
                res.diagnostic_message ||
                res.template_overflow_violations.length > 0) && (
                <div
                  role="alert"
                  className="rounded-xl border border-white/[0.06] bg-[#090A0D] px-3 py-2 text-[11px] text-[#D1D5DB]"
                >
                  {[
                    res.failure_reason,
                    res.diagnostic_message,
                    res.template_overflow_violations.length > 0
                      ? res.template_overflow_violations.length === 1
                        ? "1 label overflows strip bounds"
                        : `${res.template_overflow_violations.length} labels overflow strip bounds`
                      : null,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </div>
              )}

              <div className="grid grid-cols-2 divide-y divide-white/[0.06] border-y border-white/[0.06] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
                <div className="px-3 py-3 sm:first:pl-0">
                  <div className="text-[11px] text-[#9BA1AE]">Joint retention</div>
                  <div className="mt-0.5 font-mono-tech text-sm font-medium tabular-nums text-[#F5F6F7]">
                    {res.optimized_kpi
                      ? `${res.optimized_kpi.joint_successes}/${res.optimized_kpi.total_events} (${formatPct(res.optimized_kpi.joint_successes, res.optimized_kpi.total_events)})`
                      : "—"}
                  </div>
                  <div className="mt-0.5 text-[11px] tabular-nums text-[#9BA1AE]">
                    Base {formatPct(res.baseline_kpi.joint_successes, res.baseline_kpi.total_events)}
                  </div>
                </div>
                <div className="px-3 py-3">
                  <div className="text-[11px] text-[#9BA1AE]">Outgoing piece</div>
                  <div className="mt-0.5 font-mono-tech text-sm font-medium tabular-nums text-[#F5F6F7]">
                    {res.optimized_kpi
                      ? `${res.optimized_kpi.outgoing_successes}/${res.optimized_kpi.total_events}`
                      : "—"}
                  </div>
                  <div className="mt-0.5 text-[11px] tabular-nums text-[#9BA1AE]">
                    Base {res.baseline_kpi.outgoing_successes}/{res.baseline_kpi.total_events}
                  </div>
                </div>
                <div className="px-3 py-3">
                  <div className="text-[11px] text-[#9BA1AE]">Pairs / Singles</div>
                  <div className="mt-0.5 font-mono-tech text-sm font-medium tabular-nums text-[#F5F6F7]">
                    {res.optimized_kpi
                      ? `${res.optimized_kpi.pair_successes}/${res.optimized_kpi.pair_total} · ${res.optimized_kpi.singleton_successes}/${res.optimized_kpi.singleton_total}`
                      : "—"}
                  </div>
                  <div className="mt-0.5 text-[11px] tabular-nums text-[#9BA1AE]">
                    Base {res.baseline_kpi.pair_successes}/{res.baseline_kpi.pair_total} ·{" "}
                    {res.baseline_kpi.singleton_successes}/{res.baseline_kpi.singleton_total}
                  </div>
                </div>
                <div className="px-3 py-3 sm:last:pr-0">
                  <div className="text-[11px] text-[#9BA1AE]">Printing area</div>
                  <div className="mt-0.5 font-mono-tech text-sm font-medium tabular-nums text-[#F5F6F7]">
                    {hasSolution && Number.isFinite(res.optimized_area_mm2)
                      ? `${res.optimized_area_mm2.toFixed(1)} mm²`
                      : "Unchanged"}
                  </div>
                  <div className="mt-0.5 text-[11px] tabular-nums text-[#9BA1AE]">
                    {hasSolution
                      ? `${formatSignedArea(res.added_area_mm2)} change`
                      : res.evidence_level === "photo_audit"
                        ? "Photo audit"
                        : res.evidence_level === "engineering_evaluation"
                          ? "Engineering evaluation"
                          : "Design simulation"}
                  </div>
                </div>
              </div>
            </div>

            {/* Minimum-budget frontier selector */}
            {frontier.length > 0 && (
              <div className="space-y-2 rounded-xl border border-white/[0.06] bg-[#090A0D] p-3">
                <div className="text-[11px] font-medium text-[#D1D5DB]">
                  Minimum-budget frontier (select a point to inspect its layout)
                </div>
                <div className="flex flex-wrap gap-2">
                  {frontier.map((pt, idx) => (
                    <button
                      key={`${idx}-${pt.extra_copies}`}
                      type="button"
                      onClick={() => onSelectFrontierIdx(idx)}
                      className={cn(
                        "rounded-full border px-2.5 py-1 font-mono-tech text-[11px] tabular-nums transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                        FOCUS_RING,
                        selectedFrontierIdx === idx
                          ? "border-white/30 bg-white/[0.12] font-medium text-[#F5F6F7]"
                          : "border-white/[0.08] bg-[#14151B] text-[#9BA1AE] hover:border-white/[0.18] hover:text-[#F5F6F7]",
                      )}
                    >
                      +{pt.extra_copies} {pt.extra_copies === 1 ? "copy" : "copies"} ({formatSignedArea(pt.extra_area_mm2)}) →{" "}
                      {Number.isFinite(pt.achieved_joint_fraction)
                        ? `${(pt.achieved_joint_fraction * 100).toFixed(2)}%`
                        : "—"}{" "}
                      ({formatSolverStatusLabel(pt.solver_status)})
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Synchronized 3-panel SVG layout view */}
            {(() => {
              const realBaselineInstances = res.baseline_snapshot.instances.filter(
                (inst) => !isSyntheticPlaceholder(inst),
              );
              return (
                <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
                  <SolverLayoutSvg
                    title="Current strip"
                    geom={res.baseline_snapshot.geometry}
                    instances={realBaselineInstances}
                    mode="plain"
                    underlayUrl={underlayUrl}
                  />
                  <SolverLayoutSvg
                    title="Proposed layout"
                    geom={hasSolution || activeFrontierPt ? res.baseline_snapshot.geometry : null}
                    instances={displayedOptInstances}
                    compareInstances={realBaselineInstances}
                    mode="plain"
                    underlayUrl={underlayUrl}
                    emptyMessage={`${formatSolverStatusLabel(res.solver_status)}: no feasible redesign`}
                  />
                  <SolverLayoutSvg
                    title="Changes overlay"
                    geom={hasSolution || activeFrontierPt ? res.baseline_snapshot.geometry : null}
                    instances={displayedOptInstances}
                    compareInstances={realBaselineInstances}
                    mode="diff"
                    underlayUrl={underlayUrl}
                    emptyMessage="No diff: no feasible redesign"
                  />
                </div>
              );
            })()}

            <div
              aria-label="Changes overlay legend"
              className="flex flex-wrap items-center justify-end gap-x-5 gap-y-2 text-[11px] text-[#9BA1AE]"
            >
              <span className="inline-flex items-center gap-2">
                <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true" className="shrink-0">
                  <line
                    x1="1"
                    y1="6"
                    x2="19"
                    y2="6"
                    stroke="#E5484D"
                    strokeWidth="2"
                    strokeDasharray="3.5,2.5"
                  />
                </svg>
                <span className="text-[#D1D5DB]">Cut lines between tablets</span>
              </span>
              <span className="inline-flex items-center gap-2">
                <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true" className="shrink-0">
                  <rect
                    x="1"
                    y="1.5"
                    width="18"
                    height="9"
                    rx="1.5"
                    fill="#13151B"
                    stroke="#2A2E3A"
                    strokeWidth="1.25"
                  />
                  <rect
                    x="5"
                    y="3.5"
                    width="10"
                    height="5"
                    rx="1"
                    fill="#0B0C10"
                    stroke="#232733"
                    strokeWidth="1"
                    strokeDasharray="2,1.5"
                  />
                </svg>
                <span className="text-[#D1D5DB]">Tablet pockets</span>
              </span>
              <span className="inline-flex items-center gap-2">
                <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true" className="shrink-0">
                  <rect
                    x="1"
                    y="1.5"
                    width="18"
                    height="9"
                    rx="1.5"
                    fill="rgba(255,255,255,0.06)"
                    stroke="#4A5060"
                    strokeWidth="1.25"
                  />
                </svg>
                <span>Kept</span>
              </span>
              <span className="inline-flex items-center gap-2">
                <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true" className="shrink-0">
                  <rect
                    x="1"
                    y="1.5"
                    width="18"
                    height="9"
                    rx="1.5"
                    fill="rgba(52,211,153,0.22)"
                    stroke="#34D399"
                    strokeWidth="2.2"
                  />
                </svg>
                <span className="text-[#D1D5DB]">Added or moved</span>
              </span>
              <span className="inline-flex items-center gap-2">
                <svg width="20" height="12" viewBox="0 0 20 12" aria-hidden="true" className="shrink-0">
                  <rect
                    x="1"
                    y="1.5"
                    width="18"
                    height="9"
                    rx="1.5"
                    fill="rgba(255,99,105,0.20)"
                    stroke="#FF6369"
                    strokeWidth="1.5"
                    strokeDasharray="3,2"
                  />
                </svg>
                <span className="text-[#D1D5DB]">Removed</span>
              </span>
            </div>

            {/* Placement coordinates table */}
            <div className="space-y-2">
              <h3 className="text-xs font-medium text-[#D1D5DB]">
                Placement coordinates ({displayedOptInstances.length})
              </h3>
              <div className="max-h-56 overflow-x-auto overflow-y-auto rounded-xl border border-white/[0.06] bg-[#090A0D]">
                <table className="w-full min-w-[680px] border-collapse text-left text-xs">
                  <thead className="sticky top-0 bg-[#090A0D] text-[11px] font-medium text-[#9BA1AE]">
                    <tr>
                      <th className="border-b border-white/[0.08] px-2.5 py-2">Field</th>
                      <th className="border-b border-white/[0.08] px-2.5 py-2">Text</th>
                      <th className="border-b border-white/[0.08] px-2.5 py-2">Cell</th>
                      <th className="border-b border-white/[0.08] px-2.5 py-2">Layer</th>
                      <th className="border-b border-white/[0.08] px-2.5 py-2">Rect (mm)</th>
                      <th className="border-b border-white/[0.08] px-2.5 py-2">Size (mm)</th>
                      <th className="border-b border-white/[0.08] px-2.5 py-2">Fit</th>
                    </tr>
                  </thead>
                  <tbody>
                    {displayedOptInstances.length === 0 ? (
                      <tr>
                        <td colSpan={7} className="px-3 py-4 text-center text-[#9BA1AE]">
                          No placements for current selection.
                        </td>
                      </tr>
                    ) : (
                      displayedOptInstances.map((inst) => {
                        const [x0, y0, x1, y1] = bbox(inst.polygon.points);
                        const isOv = overflowIds.has(inst.instance_id);
                        const safeRaw = sanitizeTranscribedText(inst.raw, "—");
                        return (
                          <tr
                            key={inst.instance_id}
                            className="border-b border-white/[0.06] text-[11px] last:border-b-0 hover:bg-white/[0.03]"
                          >
                            <td className="px-2.5 py-1.5">
                              <StatusBadge tone="sky">{formatFieldPlainLabel(inst.type)}</StatusBadge>
                            </td>
                            <td
                              className="max-w-[180px] min-w-0 truncate px-2.5 py-1.5 font-mono-tech text-[#F5F6F7]"
                              title={inst.raw ? safeRaw : undefined}
                            >
                              {safeRaw}
                            </td>
                            <td className="px-2.5 py-1.5 font-mono-tech tabular-nums text-[#D1D5DB]">
                              {inst.cell_hint ?? "—"}
                            </td>
                            <td className="px-2.5 py-1.5 text-[#9BA1AE]">
                              {formatLayerLabel(inst.layer ?? "")}
                            </td>
                            <td className="px-2.5 py-1.5 font-mono-tech tabular-nums text-[#D1D5DB]">
                              ({x0.toFixed(1)}, {y0.toFixed(1)})–({x1.toFixed(1)}, {y1.toFixed(1)})
                            </td>
                            <td className="px-2.5 py-1.5 font-mono-tech tabular-nums text-[#D1D5DB]">
                              {(x1 - x0).toFixed(1)}×{(y1 - y0).toFixed(1)}
                            </td>
                            <td className="px-2.5 py-1.5">
                              <StatusBadge tone={isOv ? "crimson" : "emerald"}>
                                {isOv ? "OVERFLOW" : "FIT"}
                              </StatusBadge>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* Before / after fragment explorer */}
          <section className="rounded-2xl border border-white/[0.08] bg-[#0F1014]">
            <button
              type="button"
              aria-expanded={showFragmentExplorer}
              onClick={() => setShowFragmentExplorer((v) => !v)}
              className={cn(
                "flex w-full flex-wrap items-center justify-between gap-2 rounded-2xl px-5 py-4 text-left transition-[background-color,color] duration-150 hover:bg-white/[0.02]",
                FOCUS_RING,
              )}
            >
              <span className="flex items-center gap-2 text-sm font-medium text-[#F5F6F7]">
                {showFragmentExplorer ? (
                  <ChevronUp className="h-4 w-4 text-[#9BA1AE]" aria-hidden="true" />
                ) : (
                  <ChevronDown className="h-4 w-4 text-[#9BA1AE]" aria-hidden="true" />
                )}
                <span>Before / after fragment explorer</span>
              </span>
              <span className="font-mono-tech text-[11px] tabular-nums text-[#9BA1AE]">
                Recovered: {res.newly_recovered_event_ids.length} · Regressions:{" "}
                {res.regression_event_ids.length} · Unchanged failures:{" "}
                {res.unchanged_failure_event_ids.length} · Already passing:{" "}
                {res.passing_event_ids.length}
              </span>
            </button>

            {showFragmentExplorer && (
              <div className="border-t border-white/[0.06] p-5">
                <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                  <div className="space-y-4">
                    {(
                      [
                        ["Newly recovered", res.newly_recovered_event_ids, "emerald"],
                        ["Regressions", res.regression_event_ids, "crimson"],
                        ["Unchanged failures", res.unchanged_failure_event_ids, "muted"],
                      ] as const
                    ).map(([label, ids, tone]) => (
                      <div key={label} className="space-y-1.5">
                        <div className="text-[11px] font-medium text-[#D1D5DB] tabular-nums">
                          {label} ({ids.length})
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {ids.length === 0 ? (
                            <span className="text-[11px] text-[#9BA1AE]">None</span>
                          ) : (
                            ids.slice(0, 60).map((eid) => (
                              <button
                                key={eid}
                                type="button"
                                onClick={() => onCompareFragment(eid)}
                                className={cn(
                                  "rounded-md border px-2 py-0.5 font-mono-tech text-[10px] transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                                  FOCUS_RING,
                                  tone === "emerald"
                                    ? "border-[#34D399]/30 bg-[#34D399]/10 text-[#34D399] hover:bg-[#34D399]/20"
                                    : tone === "crimson"
                                      ? "border-[#FF6369]/30 bg-[#FF6369]/10 text-[#FF6369] hover:bg-[#FF6369]/20"
                                      : "border-white/[0.08] bg-[#14151B] text-[#D1D5DB] hover:bg-[#191B22] hover:text-[#F5F6F7]",
                                )}
                              >
                                {eid}
                              </button>
                            ))
                          )}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="space-y-3 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4 text-xs">
                    {busy.comparing && (
                      <div className="flex items-center gap-2 text-[#D1D5DB]">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-[#F5F6F7]" /> Comparing fragment…
                      </div>
                    )}

                    <ErrorChecklist error={fragmentError} />

                    {fragmentComparison ? (
                      <div className="space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <span className="font-mono-tech font-medium text-[#F5F6F7]">
                              {fragmentComparison.event_id}
                            </span>
                            <span className="ml-2 text-[11px] text-[#9BA1AE]">
                              Outgoing: {fragmentComparison.outgoing_cells.join(", ")} · Scenario:{" "}
                              {fragmentComparison.scenario_id}
                            </span>
                          </div>
                          <StatusBadge
                            tone={
                              fragmentComparison.recovered_joint
                                ? "emerald"
                                : fragmentComparison.regressed_joint
                                  ? "crimson"
                                  : "muted"
                            }
                          >
                            {fragmentComparison.recovered_joint
                              ? "RECOVERED JOINT"
                              : fragmentComparison.regressed_joint
                                ? "REGRESSED JOINT"
                                : "UNCHANGED JOINT"}
                          </StatusBadge>
                        </div>

                        <div className="space-y-1.5">
                          <div className="text-[11px] text-[#9BA1AE]">Original outgoing</div>
                          <div className="flex flex-wrap gap-1.5">
                            {Object.entries(fragmentComparison.baseline_outgoing_fields).map(
                              ([field, state]) => (
                                <FieldStateBadge key={field} fieldLabel={field} state={state} />
                              ),
                            )}
                          </div>
                        </div>

                        <div className="space-y-1.5">
                          <div className="text-[11px] text-[#9BA1AE]">Optimized outgoing</div>
                          <div className="flex flex-wrap gap-1.5">
                            {Object.entries(fragmentComparison.optimized_outgoing_fields).map(
                              ([field, state]) => (
                                <FieldStateBadge key={field} fieldLabel={field} state={state} />
                              ),
                            )}
                          </div>
                        </div>

                        <div className="space-y-1.5">
                          <div className="text-[11px] text-[#9BA1AE] tabular-nums">
                            Original stock pieces ({fragmentComparison.baseline_stock_fields.length})
                          </div>
                          {fragmentComparison.baseline_stock_fields.map((stockMap, idx) => (
                            <div key={`bs-${idx}`} className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono-tech text-[10px] text-[#9BA1AE]">
                                R{idx + 1} (
                                {(fragmentComparison.stock_components_cells[idx] ?? []).join(",")}):
                              </span>
                              {Object.entries(stockMap).map(([field, state]) => (
                                <FieldStateBadge key={field} fieldLabel={field} state={state} />
                              ))}
                            </div>
                          ))}
                        </div>

                        <div className="space-y-1.5">
                          <div className="text-[11px] text-[#9BA1AE] tabular-nums">
                            Optimized stock pieces ({fragmentComparison.optimized_stock_fields.length})
                          </div>
                          {fragmentComparison.optimized_stock_fields.map((stockMap, idx) => (
                            <div key={`os-${idx}`} className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono-tech text-[10px] text-[#9BA1AE]">
                                R{idx + 1} (
                                {(fragmentComparison.stock_components_cells[idx] ?? []).join(",")}):
                              </span>
                              {Object.entries(stockMap).map(([field, state]) => (
                                <FieldStateBadge key={field} fieldLabel={field} state={state} />
                              ))}
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : (
                      !busy.comparing && (
                        <p className="text-[#9BA1AE]">
                          Click any fragment chip to inspect exact PRESERVED, MISSING, or UNKNOWN field
                          states on the outgoing piece and remaining stock pieces.
                        </p>
                      )
                    )}
                  </div>
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
