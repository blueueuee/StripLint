import { useMemo, useState } from "react";
import type {
  ComponentStatus,
  FieldOutcomeState,
  FieldType,
  Instance,
  Point2D,
  SeamPolyline,
  StripGeometry,
} from "@shared/striplint";
import {
  classifyInstanceState,
  FIELD_SHORT_LABELS,
  findExposedCutSeams,
  geometryBounds,
  polygonBounds,
  resolveInstanceCells,
  sanitizeTranscribedText,
} from "@/components/engine/engineHelpers";

const CANONICAL_STATE_LABELS: Record<FieldOutcomeState, string> = {
  PRESERVED: "PRESERVED",
  MISSING: "MISSING",
  UNKNOWN: "UNKNOWN",
};

function getUnknownReason(inst: Instance): string | null {
  if (inst.review_state === "blocked_conflict") return "Conflict";
  if (inst.observation_state === "unreadable") return "Unreadable";
  if (inst.observation_state === "partial") return "Partial";
  if (inst.review_state === "unreviewed") return "Unreviewed";
  if (!inst.raw || !inst.raw.trim()) return "Blank";
  return null;
}

export interface StockOverlayGroup {
  label: string;
  cellIds: readonly string[];
  status: ComponentStatus;
}

export interface CanvasEventHighlight {
  label: string;
  outgoingCells: readonly string[];
  outgoingStatus?: ComponentStatus;
  stockGroups?: readonly StockOverlayGroup[];
  dispensedCells?: readonly string[];
  exposedCutSeams?: readonly SeamPolyline[];
}

export interface StripSvgCanvasProps {
  geometry: StripGeometry;
  instances: readonly Instance[];
  selectedCellId: string | null;
  selectedInstanceId: string | null;
  onSelectCell: (cellId: string) => void;
  onSelectInstance: (instanceId: string) => void;
  customSplitMode?: boolean;
  customSplitCells?: readonly string[];
  onToggleCustomSplitCell?: (cellId: string) => void;
  eventHighlight?: CanvasEventHighlight | null;
  showHeatmap?: boolean;
  cellFailureMap?: Record<string, { failed: number; total: number }>;
  sourceImageUrl?: string | null;
  showSourceImage?: boolean;
  overlayOpacity?: number;
}

const FIELD_COLORS: Record<FieldType, { stroke: string; fill: string; fillSelected: string; text: string }> = {
  NAME: {
    stroke: "#60A5FA",
    fill: "rgba(96, 165, 250, 0.16)",
    fillSelected: "rgba(96, 165, 250, 0.30)",
    text: "#BFDBFE",
  },
  STRENGTH: {
    stroke: "#34D399",
    fill: "rgba(52, 211, 153, 0.16)",
    fillSelected: "rgba(52, 211, 153, 0.30)",
    text: "#A7F3D0",
  },
  BATCH: {
    stroke: "#A78BFA",
    fill: "rgba(167, 139, 250, 0.16)",
    fillSelected: "rgba(167, 139, 250, 0.30)",
    text: "#DDD6FE",
  },
  EXPIRY: {
    stroke: "#38BDF8",
    fill: "rgba(56, 189, 248, 0.16)",
    fillSelected: "rgba(56, 189, 248, 0.30)",
    text: "#BAE6FD",
  },
};

function pointsToAttr(points: readonly Point2D[]): string {
  return points.map((p) => `${p.x.toFixed(3)},${p.y.toFixed(3)}`).join(" ");
}

export function StripSvgCanvas({
  geometry,
  instances,
  selectedCellId,
  selectedInstanceId,
  onSelectCell,
  onSelectInstance,
  customSplitMode = false,
  customSplitCells = [],
  onToggleCustomSplitCell,
  eventHighlight = null,
  showHeatmap = false,
  cellFailureMap,
  sourceImageUrl = null,
  showSourceImage = true,
  overlayOpacity = 0.88,
}: StripSvgCanvasProps) {
  const [hoveredCaption, setHoveredCaption] = useState<string | null>(null);

  const bounds = useMemo(() => geometryBounds(geometry), [geometry]);

  const metrics = useMemo(() => {
    const cellCount = Math.max(1, geometry.cells.length);
    const avgCellSpan = Math.sqrt((bounds.width * bounds.height) / cellCount);
    const padX = Math.max(bounds.width * 0.035, avgCellSpan * 0.18);
    const padY = Math.max(bounds.height * 0.075, avgCellSpan * 0.22);
    const strokeUnit = Math.max(avgCellSpan * 0.015, 0.14);
    const fontUnit = Math.max(avgCellSpan * 0.125, 1.4);
    return { padX, padY, strokeUnit, fontUnit, avgCellSpan };
  }, [bounds, geometry.cells.length]);

  const viewBox = `${(bounds.minX - metrics.padX).toFixed(2)} ${(bounds.minY - metrics.padY).toFixed(2)} ${(bounds.width + metrics.padX * 2).toFixed(2)} ${(bounds.height + metrics.padY * 2).toFixed(2)}`;

  const cellStates = useMemo(() => {
    const map = new Map<
      string,
      { hasUnknown: boolean; hasCompletePacket: boolean; instanceCount: number }
    >();
    for (const c of geometry.cells) {
      map.set(c.cell_id, { hasUnknown: false, hasCompletePacket: false, instanceCount: 0 });
    }
    const preservedFieldsByCell = new Map<string, Set<string>>();
    for (const inst of instances) {
      const cells = resolveInstanceCells(inst, geometry.cells);
      const state = classifyInstanceState(inst);
      for (const cid of cells) {
        const entry = map.get(cid);
        if (!entry) continue;
        entry.instanceCount += 1;
        if (state === "UNKNOWN") entry.hasUnknown = true;
        if (state === "PRESERVED") {
          if (!preservedFieldsByCell.has(cid)) preservedFieldsByCell.set(cid, new Set());
          preservedFieldsByCell.get(cid)!.add(inst.type);
        }
      }
    }
    for (const [cid, fields] of preservedFieldsByCell.entries()) {
      const entry = map.get(cid);
      if (entry && fields.size >= 4) entry.hasCompletePacket = true;
    }
    return map;
  }, [geometry.cells, instances]);

  const outgoingSet = useMemo(
    () => new Set(eventHighlight?.outgoingCells ?? customSplitCells),
    [eventHighlight?.outgoingCells, customSplitCells],
  );
  const dispensedSet = useMemo(
    () => new Set(eventHighlight?.dispensedCells ?? []),
    [eventHighlight?.dispensedCells],
  );

  const stockGroupByCell = useMemo(() => {
    const map = new Map<string, StockOverlayGroup>();
    for (const grp of eventHighlight?.stockGroups ?? []) {
      for (const cid of grp.cellIds) {
        map.set(cid, grp);
      }
    }
    return map;
  }, [eventHighlight?.stockGroups]);

  const exposedCutSeamIds = useMemo(() => {
    if (eventHighlight?.exposedCutSeams) {
      return new Set(eventHighlight.exposedCutSeams.map((s) => s.seam_id));
    }
    if (outgoingSet.size > 0) {
      const activeStockSet =
        eventHighlight?.stockGroups && eventHighlight.stockGroups.length > 0
          ? new Set(eventHighlight.stockGroups.flatMap((g) => [...g.cellIds]))
          : undefined;
      return new Set(
        findExposedCutSeams(geometry, outgoingSet, activeStockSet).map((s) => s.seam_id),
      );
    }
    return new Set<string>();
  }, [eventHighlight, geometry, outgoingSet]);

  const effectiveOverlayOpacity = sourceImageUrl && showSourceImage ? overlayOpacity : 1;

  return (
    <div className="space-y-3">
      <div className="rounded-xl border border-white/[0.06] bg-[#090A0D] px-4 py-6 sm:px-8 sm:py-8">
        <svg
          viewBox={viewBox}
          className="mx-auto block h-auto max-h-[380px] w-full select-none"
          role="img"
          aria-label={`Interactive blister strip with ${geometry.cells.length} ${geometry.cells.length === 1 ? "pocket" : "pockets"}`}
        >
          <defs>
            <pattern
              id="striplint-hatch-unknown"
              width={metrics.avgCellSpan * 0.22}
              height={metrics.avgCellSpan * 0.22}
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <line
                x1="0"
                y1="0"
                x2="0"
                y2={metrics.avgCellSpan * 0.22}
                stroke="#F5A524"
                strokeWidth={metrics.strokeUnit * 0.9}
                strokeOpacity="0.45"
              />
            </pattern>
            <pattern
              id="striplint-hatch-dispensed"
              width={metrics.avgCellSpan * 0.26}
              height={metrics.avgCellSpan * 0.26}
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(-45)"
            >
              <line
                x1="0"
                y1="0"
                x2="0"
                y2={metrics.avgCellSpan * 0.26}
                stroke="#232732"
                strokeWidth={metrics.strokeUnit * 1.1}
                strokeOpacity="0.85"
              />
            </pattern>
          </defs>

          {sourceImageUrl && showSourceImage && (
            <image
              href={sourceImageUrl}
              x={bounds.minX}
              y={bounds.minY}
              width={bounds.width}
              height={bounds.height}
              preserveAspectRatio="none"
              opacity={1}
            />
          )}

          <g opacity={effectiveOverlayOpacity}>
            <polygon
              points={pointsToAttr(geometry.oriented_outline.points)}
              fill={sourceImageUrl && showSourceImage ? "rgba(9,10,13,0.28)" : "#0F1014"}
              stroke="#2A2E3A"
              strokeWidth={metrics.strokeUnit * 1.3}
            />

            {geometry.cells.map((cell) => {
              const cb = polygonBounds(cell.polygon);
              const info = cellStates.get(cell.cell_id);
              const isSelected = selectedCellId === cell.cell_id;
              const isDispensed = dispensedSet.has(cell.cell_id);
              const isOutgoing = outgoingSet.has(cell.cell_id);
              const stockGrp = stockGroupByCell.get(cell.cell_id);
              const heat = cellFailureMap?.[cell.cell_id];

              let fill = "#13151B";
              let stroke = "#2A2E3A";
              let strokeWidth = metrics.strokeUnit * 1.05;
              let strokeDasharray: string | undefined;
              let roleTag: string | null = null;
              let roleTagColor = "#949BA8";

              if (isDispensed) {
                fill = "url(#striplint-hatch-dispensed)";
                stroke = "#1F232C";
                roleTag = "Used";
                roleTagColor = "#7C8494";
              } else if (isOutgoing) {
                const outStatus = eventHighlight?.outgoingStatus;
                if (outStatus === "FAILED_MISSING") {
                  fill = "rgba(229, 72, 77, 0.16)";
                  stroke = "#E5484D";
                  roleTag = "Cut, MISSING";
                  roleTagColor = "#FF6369";
                } else if (outStatus === "UNRESOLVED_UNKNOWN") {
                  fill = "rgba(245, 165, 36, 0.13)";
                  stroke = "#F5A524";
                  strokeDasharray = `${metrics.strokeUnit * 3} ${metrics.strokeUnit * 2}`;
                  roleTag = "Cut, UNKNOWN";
                  roleTagColor = "#F5A524";
                } else {
                  fill = "rgba(52, 211, 153, 0.16)";
                  stroke = "#34D399";
                  roleTag = "Cut, PRESERVED";
                  roleTagColor = "#34D399";
                }
                strokeWidth = metrics.strokeUnit * 1.85;
              } else if (stockGrp) {
                if (stockGrp.status === "COMPLETE") {
                  fill = "rgba(52, 211, 153, 0.10)";
                  stroke = "#34D399";
                  roleTag = "PRESERVED";
                  roleTagColor = "#34D399";
                } else if (stockGrp.status === "FAILED_MISSING") {
                  fill = "rgba(229, 72, 77, 0.16)";
                  stroke = "#E5484D";
                  roleTag = "MISSING";
                  roleTagColor = "#FF6369";
                } else {
                  fill = "rgba(245, 165, 36, 0.12)";
                  stroke = "#F5A524";
                  strokeDasharray = `${metrics.strokeUnit * 3} ${metrics.strokeUnit * 2}`;
                  roleTag = "UNKNOWN";
                  roleTagColor = "#F5A524";
                }
                strokeWidth = metrics.strokeUnit * 1.45;
              } else if (showHeatmap && heat && heat.total > 0) {
                const ratio = heat.failed / heat.total;
                fill = `rgba(229, 72, 77, ${(0.06 + ratio * 0.34).toFixed(3)})`;
                stroke = ratio > 0.5 ? "#E5484D" : "#2A2E3A";
              } else if (info?.hasUnknown) {
                fill = "rgba(245, 165, 36, 0.10)";
                stroke = "#F5A524";
                strokeDasharray = `${metrics.strokeUnit * 3} ${metrics.strokeUnit * 2}`;
              } else if (info?.hasCompletePacket) {
                fill = "rgba(52, 211, 153, 0.10)";
                stroke = "#34D399";
                strokeWidth = metrics.strokeUnit * 1.4;
              }

              if (isSelected) {
                stroke = "#F5F6F7";
                strokeWidth = metrics.strokeUnit * 2.0;
              }

              const cellLabel = sanitizeTranscribedText(cell.label ?? cell.cell_id, cell.cell_id);
              const heatLabel =
                showHeatmap && heat
                  ? heat.total > 0
                    ? `${heat.failed}/${heat.total}`
                    : "N/A"
                  : null;

              const handleActivate = () => {
                if (customSplitMode && onToggleCustomSplitCell) {
                  onToggleCustomSplitCell(cell.cell_id);
                } else {
                  onSelectCell(cell.cell_id);
                }
              };

              const tooltipText = [
                `Pocket ${cellLabel}`,
                info?.hasCompletePacket
                  ? "All 4 labels PRESERVED"
                  : info?.hasUnknown
                    ? "Contains UNKNOWN mark"
                    : info && info.instanceCount > 0
                      ? `${info.instanceCount} ${info.instanceCount === 1 ? "printed mark" : "printed marks"}`
                      : "Unlabeled pocket",
                heatLabel ? `Failed cuts ${heatLabel}` : null,
                roleTag ? roleTag : null,
              ]
                .filter(Boolean)
                .join(", ");

              return (
                <g
                  key={cell.cell_id}
                  tabIndex={0}
                  role="button"
                  aria-label={tooltipText}
                  className="cursor-pointer outline-none focus-visible:outline-2 focus-visible:outline-white/80"
                  onClick={handleActivate}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      handleActivate();
                    }
                  }}
                  onMouseEnter={() => setHoveredCaption(tooltipText)}
                  onMouseLeave={() => setHoveredCaption(null)}
                >
                  <title>{tooltipText}</title>
                  <polygon
                    points={pointsToAttr(cell.polygon.points)}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={strokeWidth}
                    strokeDasharray={strokeDasharray}
                  />

                  {cell.pocket_keep_out && (
                    <polygon
                      points={pointsToAttr(cell.pocket_keep_out.points)}
                      fill={isDispensed ? "none" : "#0B0C10"}
                      fillOpacity={isDispensed ? 0 : 0.72}
                      stroke="#2A2E3A"
                      strokeOpacity={isDispensed ? 0.25 : 0.7}
                      strokeWidth={metrics.strokeUnit * 0.75}
                      strokeDasharray={`${metrics.strokeUnit * 2.2} ${metrics.strokeUnit * 1.8}`}
                    />
                  )}

                  <text
                    x={cb.maxX - 1.4}
                    y={cb.minY + 2.6}
                    textAnchor="end"
                    fill={
                      isSelected || info?.hasCompletePacket || isOutgoing
                        ? "#F5F6F7"
                        : "#949BA8"
                    }
                    fontSize={metrics.fontUnit * 0.92}
                    fontFamily="JetBrains Mono, ui-monospace, monospace"
                    fontWeight={500}
                  >
                    {cellLabel}
                  </text>

                  {(roleTag || heatLabel || info?.hasUnknown) && (
                    <text
                      x={cb.minX + cb.width * 0.07}
                      y={cb.minY + cb.height * 0.18}
                      textAnchor="start"
                      fill={
                        roleTag
                          ? roleTagColor
                          : info?.hasUnknown
                            ? "#F5A524"
                            : "#FF6369"
                      }
                      fontSize={metrics.fontUnit * 0.58}
                      fontFamily="Inter, system-ui, sans-serif"
                      fontWeight={500}
                    >
                      {roleTag ?? (heatLabel ? heatLabel : "UNKNOWN")}
                    </text>
                  )}
                </g>
              );
            })}

            {instances.map((inst) => {
              const state = classifyInstanceState(inst);
              const isSelected = selectedInstanceId === inst.instance_id;
              const ib = polygonBounds(inst.polygon);
              const palette = FIELD_COLORS[inst.type];

              const fill =
                state === "PRESERVED"
                  ? isSelected
                    ? palette.fillSelected
                    : palette.fill
                  : state === "UNKNOWN"
                    ? "url(#striplint-hatch-unknown)"
                    : "rgba(229, 72, 77, 0.22)";

              const stroke =
                state === "PRESERVED"
                  ? isSelected
                    ? "#F5F6F7"
                    : palette.stroke
                  : state === "UNKNOWN"
                    ? "#F5A524"
                    : "#E5484D";

              const textColor =
                state === "PRESERVED"
                  ? palette.text
                  : state === "UNKNOWN"
                    ? "#F5A524"
                    : "#FF6369";

              const safeRaw = sanitizeTranscribedText(inst.raw, "Empty");
              const unknownReason = state === "UNKNOWN" ? getUnknownReason(inst) : null;
              const stateLabel = unknownReason
                ? `${CANONICAL_STATE_LABELS[state]} (${unknownReason})`
                : CANONICAL_STATE_LABELS[state];
              const tooltipText = `${FIELD_SHORT_LABELS[inst.type]} (${stateLabel}): ${safeRaw}`;

              return (
                <g
                  key={inst.instance_id}
                  tabIndex={0}
                  role="button"
                  aria-label={tooltipText}
                  className="cursor-pointer outline-none focus-visible:outline-2 focus-visible:outline-white/80"
                  onClick={(e) => {
                    e.stopPropagation();
                    if (customSplitMode && onToggleCustomSplitCell && inst.cell_hint) {
                      onToggleCustomSplitCell(inst.cell_hint);
                      return;
                    }
                    onSelectInstance(inst.instance_id);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      e.stopPropagation();
                      onSelectInstance(inst.instance_id);
                    }
                  }}
                  onMouseEnter={() => setHoveredCaption(tooltipText)}
                  onMouseLeave={() => setHoveredCaption(null)}
                >
                  <title>{tooltipText}</title>
                  <polygon
                    points={pointsToAttr(inst.polygon.points)}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={
                      isSelected ? metrics.strokeUnit * 1.7 : metrics.strokeUnit * 0.95
                    }
                    strokeDasharray={
                      state === "UNKNOWN"
                        ? `${metrics.strokeUnit * 2.4} ${metrics.strokeUnit * 1.5}`
                        : undefined
                    }
                  />
                  {(() => {
                    const labelFontSize = Math.max(1.1, Math.min(ib.height * 0.65, metrics.fontUnit));
                    return (
                      <text
                        x={ib.cx}
                        y={ib.cy + labelFontSize * 0.34}
                        textAnchor="middle"
                        fill={textColor}
                        fontSize={labelFontSize}
                        fontFamily="Inter, system-ui, sans-serif"
                        fontWeight={500}
                        pointerEvents="none"
                      >
                        {state === "UNKNOWN"
                          ? `${FIELD_SHORT_LABELS[inst.type]}, UNKNOWN`
                          : state === "MISSING"
                            ? `${FIELD_SHORT_LABELS[inst.type]}, MISSING`
                            : FIELD_SHORT_LABELS[inst.type]}
                      </text>
                    );
                  })()}
                </g>
              );
            })}

            {(geometry.seam_polylines ?? []).map((seam) => {
              if (seam.points.length < 2) return null;
              const isCut = exposedCutSeamIds.has(seam.seam_id);
              const ptsAttr = pointsToAttr(seam.points);
              const lossBandWidth = Math.max(
                (geometry.default_loss_band ?? 0) * 2,
                (seam.uncertainty_band ?? 0) * 2,
                metrics.strokeUnit * 4.8,
              );

              return (
                <g key={seam.seam_id} pointerEvents="none">
                  {isCut ? (
                    <>
                      <polyline
                        points={ptsAttr}
                        fill="none"
                        stroke="#E5484D"
                        strokeOpacity={0.26}
                        strokeWidth={lossBandWidth}
                        strokeLinecap="round"
                      />
                      <polyline
                        points={ptsAttr}
                        fill="none"
                        stroke="#FF6369"
                        strokeWidth={metrics.strokeUnit * 2.1}
                        strokeLinecap="round"
                      />
                    </>
                  ) : (
                    <polyline
                      points={ptsAttr}
                      fill="none"
                      stroke="#E5484D"
                      strokeOpacity={seam.allowed === false ? 0.16 : 0.48}
                      strokeWidth={metrics.strokeUnit * 0.9}
                      strokeDasharray={`${metrics.strokeUnit * 2.8} ${metrics.strokeUnit * 2.4}`}
                    />
                  )}
                </g>
              );
            })}
          </g>
        </svg>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-[#7C8494]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border border-[#60A5FA] bg-[#60A5FA]/20" />
            <span className="text-[#B0B6C2]">Name</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border border-[#34D399] bg-[#34D399]/20" />
            <span className="text-[#B0B6C2]">Strength / PRESERVED</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border border-[#A78BFA] bg-[#A78BFA]/20" />
            <span className="text-[#B0B6C2]">Batch</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border border-[#38BDF8] bg-[#38BDF8]/20" />
            <span className="text-[#B0B6C2]">Expiry</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border border-dashed border-[#F5A524] bg-[#F5A524]/20" />
            <span className="text-[#F5A524]">UNKNOWN</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm border border-[#E5484D] bg-[#E5484D]/25" />
            <span className="text-[#FF6369]">MISSING / Cut seam</span>
          </span>
        </div>

        <span className="truncate font-mono-tech tabular-nums text-[#949BA8]">
          {hoveredCaption ??
            (customSplitMode
              ? "Click connected pockets to test a cut"
              : `${geometry.cells.length} ${geometry.cells.length === 1 ? "pocket" : "pockets"}`)}
        </span>
      </div>
    </div>
  );
}
