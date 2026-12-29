import { useMemo, useState } from "react";
import type {
  ComponentStatus,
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
  STATE_PLAIN_LABELS,
} from "@/components/engine/engineHelpers";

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

  // Dynamic coordinate-agnostic scale metrics derived purely from geometry extents and cell count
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
      <div className="rounded-xl border border-[#1E222B] bg-[#0B0C10] px-4 py-6 sm:px-8 sm:py-8">
        <svg
          viewBox={viewBox}
          className="mx-auto block h-auto max-h-[380px] w-full select-none"
          role="img"
          aria-label={`Interactive blister strip with ${geometry.cells.length} pockets`}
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
                stroke="#8F98A6"
                strokeWidth={metrics.strokeUnit * 0.85}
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
                stroke="#1E222B"
                strokeWidth={metrics.strokeUnit * 1.1}
                strokeOpacity="0.8"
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
              fill={sourceImageUrl && showSourceImage ? "rgba(9,10,13,0.22)" : "#101217"}
              stroke="#2C323E"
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

              let fill = "#12151C";
              let stroke = "#232833";
              let strokeWidth = metrics.strokeUnit * 1.05;
              let strokeDasharray: string | undefined;
              let roleTag: string | null = null;
              let roleTagColor = "#A5AEBC";

              if (isDispensed) {
                fill = "url(#striplint-hatch-dispensed)";
                stroke = "#1E222B";
                roleTag = "Used";
                roleTagColor = "#788190";
              } else if (isOutgoing) {
                const outStatus = eventHighlight?.outgoingStatus;
                if (outStatus === "FAILED_MISSING") {
                  fill = "rgba(217, 56, 58, 0.16)";
                  stroke = "#D9383A";
                  roleTag = "Cut, Missing";
                  roleTagColor = "#F28B8D";
                } else if (outStatus === "UNRESOLVED_UNKNOWN") {
                  fill = "rgba(143, 152, 166, 0.16)";
                  stroke = "#C8CFD8";
                  strokeDasharray = `${metrics.strokeUnit * 3} ${metrics.strokeUnit * 2}`;
                  roleTag = "Cut, Unreadable";
                  roleTagColor = "#C8CFD8";
                } else {
                  fill = "rgba(212, 180, 117, 0.2)";
                  stroke = "#F5E6C4";
                  roleTag = "Cut, Kept";
                  roleTagColor = "#F5E6C4";
                }
                strokeWidth = metrics.strokeUnit * 1.85;
              } else if (stockGrp) {
                if (stockGrp.status === "COMPLETE") {
                  fill = "rgba(212, 180, 117, 0.11)";
                  stroke = "#D4B475";
                  roleTag = "Kept";
                  roleTagColor = "#F5E6C4";
                } else if (stockGrp.status === "FAILED_MISSING") {
                  fill = "rgba(217, 56, 58, 0.16)";
                  stroke = "#D9383A";
                  roleTag = "Missing";
                  roleTagColor = "#F28B8D";
                } else {
                  fill = "rgba(143, 152, 166, 0.16)";
                  stroke = "#8F98A6";
                  strokeDasharray = `${metrics.strokeUnit * 3} ${metrics.strokeUnit * 2}`;
                  roleTag = "Unreadable";
                  roleTagColor = "#C8CFD8";
                }
                strokeWidth = metrics.strokeUnit * 1.45;
              } else if (showHeatmap && heat && heat.total > 0) {
                const ratio = heat.failed / heat.total;
                fill = `rgba(217, 56, 58, ${(0.06 + ratio * 0.34).toFixed(3)})`;
                stroke = ratio > 0.5 ? "#D9383A" : "#2E3442";
              } else if (info?.hasUnknown) {
                fill = "rgba(143, 152, 166, 0.12)";
                stroke = "#8F98A6";
                strokeDasharray = `${metrics.strokeUnit * 3} ${metrics.strokeUnit * 2}`;
              } else if (info?.hasCompletePacket) {
                fill = "rgba(212, 180, 117, 0.13)";
                stroke = "#D4B475";
                strokeWidth = metrics.strokeUnit * 1.4;
              }

              if (isSelected) {
                stroke = "#F5E6C4";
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
                  ? "All 4 labels kept"
                  : info?.hasUnknown
                    ? "Contains unreadable mark"
                    : info && info.instanceCount > 0
                      ? `${info.instanceCount} printed marks`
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
                  className="cursor-pointer outline-none"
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
                      fill="none"
                      stroke="#252B36"
                      strokeOpacity={isDispensed ? 0.25 : 0.72}
                      strokeWidth={metrics.strokeUnit * 0.75}
                      strokeDasharray={`${metrics.strokeUnit * 2.2} ${metrics.strokeUnit * 1.8}`}
                    />
                  )}

                  <text
                    x={cb.minX + cb.width * 0.08}
                    y={cb.minY + cb.height * 0.19}
                    fill={
                      isSelected || info?.hasCompletePacket || isOutgoing
                        ? "#F5F6F7"
                        : "#A5AEBC"
                    }
                    fontSize={metrics.fontUnit * 0.92}
                    fontFamily="JetBrains Mono, ui-monospace, monospace"
                    fontWeight={500}
                  >
                    {cellLabel}
                  </text>

                  {(roleTag || heatLabel || info?.hasUnknown) && (
                    <text
                      x={cb.maxX - cb.width * 0.07}
                      y={cb.minY + cb.height * 0.18}
                      textAnchor="end"
                      fill={
                        roleTag
                          ? roleTagColor
                          : info?.hasUnknown
                            ? "#C8CFD8"
                            : "#F28B8D"
                      }
                      fontSize={metrics.fontUnit * 0.58}
                      fontFamily="Inter, system-ui, sans-serif"
                      fontWeight={500}
                    >
                      {roleTag ?? (heatLabel ? heatLabel : "Unreadable")}
                    </text>
                  )}
                </g>
              );
            })}

            {instances.map((inst) => {
              const state = classifyInstanceState(inst);
              const isSelected = selectedInstanceId === inst.instance_id;
              const ib = polygonBounds(inst.polygon);

              const fill =
                state === "PRESERVED"
                  ? isSelected
                    ? "rgba(212, 180, 117, 0.32)"
                    : "rgba(212, 180, 117, 0.15)"
                  : state === "UNKNOWN"
                    ? "url(#striplint-hatch-unknown)"
                    : "rgba(217, 56, 58, 0.22)";

              const stroke =
                state === "PRESERVED"
                  ? isSelected
                    ? "#F5E6C4"
                    : "#D4B475"
                  : state === "UNKNOWN"
                    ? "#C8CFD8"
                    : "#D9383A";

              const textColor =
                state === "PRESERVED"
                  ? "#F5F6F7"
                  : state === "UNKNOWN"
                    ? "#C8CFD8"
                    : "#F28B8D";

              const safeRaw = sanitizeTranscribedText(inst.raw, "Empty");
              const tooltipText = `${FIELD_SHORT_LABELS[inst.type]} (${STATE_PLAIN_LABELS[state]}): ${safeRaw}`;

              return (
                <g
                  key={inst.instance_id}
                  tabIndex={0}
                  role="button"
                  aria-label={tooltipText}
                  className="cursor-pointer outline-none"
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
                  {ib.height >= metrics.fontUnit * 0.7 && (
                    <text
                      x={ib.cx}
                      y={ib.cy + metrics.fontUnit * 0.24}
                      textAnchor="middle"
                      fill={textColor}
                      fontSize={Math.min(metrics.fontUnit * 0.58, ib.height * 0.72)}
                      fontFamily="Inter, system-ui, sans-serif"
                      fontWeight={500}
                      pointerEvents="none"
                    >
                      {state === "UNKNOWN"
                        ? `${FIELD_SHORT_LABELS[inst.type]}, Unreadable`
                        : state === "MISSING"
                          ? `${FIELD_SHORT_LABELS[inst.type]}, Missing`
                          : FIELD_SHORT_LABELS[inst.type]}
                    </text>
                  )}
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
                        stroke="#8F98A6"
                        strokeOpacity={0.28}
                        strokeWidth={lossBandWidth}
                        strokeLinecap="round"
                      />
                      <polyline
                        points={ptsAttr}
                        fill="none"
                        stroke="#C8CFD8"
                        strokeWidth={metrics.strokeUnit * 2.1}
                        strokeLinecap="round"
                      />
                    </>
                  ) : (
                    <polyline
                      points={ptsAttr}
                      fill="none"
                      stroke="#D9383A"
                      strokeOpacity={seam.allowed === false ? 0.18 : 0.48}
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

      <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-[#788190]">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
          <span className="inline-flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-sm border border-[#D4B475] bg-[#D4B475]/25" />
            <span className="text-[#A5AEBC]">Kept label</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-sm border border-[#D9383A] bg-[#D9383A]/25" />
            <span className="text-[#F28B8D]">Missing or tear seam</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-sm border border-dashed border-[#8F98A6] bg-[#8F98A6]/20" />
            <span className="text-[#A5AEBC]">Unreadable or active cut</span>
          </span>
        </div>

        <span className="truncate text-[#A5AEBC]">
          {hoveredCaption ??
            (customSplitMode
              ? "Click connected pockets to test a cut"
              : `${geometry.cells.length} pockets`)}
        </span>
      </div>
    </div>
  );
}
