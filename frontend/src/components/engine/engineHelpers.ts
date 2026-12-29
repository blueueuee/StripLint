import type {
  AuditPlan,
  BaselineFloors,
  CellGeometry,
  ComponentOutcome,
  ComponentStatus,
  DesignSnapshot,
  EvidenceLevel,
  EventOutcome,
  FieldOutcome,
  FieldOutcomeState,
  FieldType,
  Instance,
  JointScenario,
  MissingReason,
  ObjectiveMode,
  Point2D,
  Polygon2D,
  ProcessProfile,
  ReplayStepSpec,
  ReplayTraceSpec,
  ResultBundle,
  SeamPolyline,
  SourceRevision,
  StripGeometry,
} from "@shared/striplint";
import type { DesignCode } from "@/lib/benchmarks";
import { STRIP_2X5_TOTALS, VERIFIED_DESIGNS } from "@/lib/benchmarks";

export const REQUIRED_FIELDS: readonly FieldType[] = [
  "NAME",
  "STRENGTH",
  "BATCH",
  "EXPIRY",
] as const;

export const FIELD_PLAIN_LABELS: Record<FieldType, string> = {
  NAME: "Drug name",
  STRENGTH: "Strength",
  BATCH: "Batch",
  EXPIRY: "Expiry",
};

export const FIELD_SHORT_LABELS: Record<FieldType, string> = {
  NAME: "Name",
  STRENGTH: "Dose",
  BATCH: "Batch",
  EXPIRY: "Expiry",
};

export const STATE_PLAIN_LABELS: Record<FieldOutcomeState, string> = {
  PRESERVED: "Kept",
  MISSING: "Missing",
  UNKNOWN: "Unreadable",
};

/**
 * Strip ASCII control characters, Unicode bidirectional overrides, and excess whitespace
 * so transcribed text from models or files is strictly inert plain text.
 */
export function sanitizeTranscribedText(
  value: string | null | undefined,
  fallback = "None",
): string {
  if (value == null) return fallback;
  const cleaned = value
    .replace(/[\u0000-\u001F\u007F-\u009F\u200E\u200F\u202A-\u202E\u2066-\u2069]/g, "")
    .replace(/[\u2013\u2014]/g, ", ")
    .replace(/\s+/g, " ")
    .trim();
  return cleaned.length > 0 ? cleaned : fallback;
}

/**
 * Strict three-state classification of an extracted or reviewed occurrence.
 * UNKNOWN never earns success credit.
 */
export function classifyInstanceState(inst: Instance): FieldOutcomeState {
  if (inst.review_state === "rejected" || inst.observation_state === "absent") {
    return "MISSING";
  }
  if (
    inst.review_state === "blocked_conflict" ||
    inst.review_state === "unreviewed" ||
    inst.observation_state === "unreadable" ||
    inst.observation_state === "partial" ||
    !inst.raw ||
    !inst.raw.trim()
  ) {
    return "UNKNOWN";
  }
  return "PRESERVED";
}

export function polygonBounds(poly: Polygon2D): {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
  cx: number;
  cy: number;
} {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of poly.points) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  if (!Number.isFinite(minX)) {
    return { minX: 0, minY: 0, maxX: 1, maxY: 1, width: 1, height: 1, cx: 0.5, cy: 0.5 };
  }
  return {
    minX,
    minY,
    maxX,
    maxY,
    width: Math.max(0, maxX - minX),
    height: Math.max(0, maxY - minY),
    cx: (minX + maxX) * 0.5,
    cy: (minY + maxY) * 0.5,
  };
}

export function geometryBounds(geometry: StripGeometry): {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
} {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  const consume = (pts: readonly Point2D[]) => {
    for (const p of pts) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
  };

  consume(geometry.oriented_outline.points);
  for (const cell of geometry.cells) {
    consume(cell.polygon.points);
  }
  if (!Number.isFinite(minX)) {
    return { minX: 0, minY: 0, maxX: 100, maxY: 40, width: 100, height: 40 };
  }
  return {
    minX,
    minY,
    maxX,
    maxY,
    width: Math.max(1e-3, maxX - minX),
    height: Math.max(1e-3, maxY - minY),
  };
}

function pointInPolygon(pt: Point2D, poly: Polygon2D): boolean {
  const pts = poly.points;
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i].x;
    const yi = pts[i].y;
    const xj = pts[j].x;
    const yj = pts[j].y;
    const onSeg =
      Math.abs((yi - pt.y) * (xj - pt.x) - (yj - pt.y) * (xi - pt.x)) < 1e-6 &&
      pt.x >= Math.min(xi, xj) - 1e-6 &&
      pt.x <= Math.max(xi, xj) + 1e-6 &&
      pt.y >= Math.min(yi, yj) - 1e-6 &&
      pt.y <= Math.max(yi, yj) + 1e-6;
    if (onSeg) return true;
    const intersect =
      yi > pt.y !== yj > pt.y &&
      pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Determine which cell(s) an occurrence polygon covers via geometric containment.
 */
export function resolveInstanceCells(inst: Instance, cells: readonly CellGeometry[]): string[] {
  const matched: string[] = [];
  for (const cell of cells) {
    const b = polygonBounds(inst.polygon);
    const samplePoints: Point2D[] = [...inst.polygon.points, { x: b.cx, y: b.cy }];
    if (samplePoints.some((pt) => pointInPolygon(pt, cell.polygon))) {
      matched.push(cell.cell_id);
    }
  }
  if (matched.length === 0 && inst.cell_hint) {
    const found = cells.find((c) => c.cell_id === inst.cell_hint);
    if (found) return [found.cell_id];
  }
  return matched;
}

/**
 * Build an adjacency map from shared-edge neighbor pairs (with seam and grid fallback).
 */
export function buildAdjacencyMap(geometry: StripGeometry): Map<string, Set<string>> {
  const adj = new Map<string, Set<string>>();
  for (const cell of geometry.cells) {
    adj.set(cell.cell_id, new Set<string>());
  }

  const addEdge = (a: string, b: string) => {
    if (a === b || !adj.has(a) || !adj.has(b)) return;
    adj.get(a)?.add(b);
    adj.get(b)?.add(a);
  };

  if (geometry.neighbor_pairs && geometry.neighbor_pairs.length > 0) {
    for (const [a, b] of geometry.neighbor_pairs) {
      addEdge(a, b);
    }
  } else if (geometry.seam_polylines && geometry.seam_polylines.length > 0) {
    for (const seam of geometry.seam_polylines) {
      if (seam.allowed !== false) addEdge(seam.cell_a, seam.cell_b);
    }
  } else {
    const byRC = new Map<string, string>();
    for (const c of geometry.cells) {
      if (c.row != null && c.col != null) byRC.set(`${c.row}:${c.col}`, c.cell_id);
    }
    for (const c of geometry.cells) {
      if (c.row != null && c.col != null) {
        const right = byRC.get(`${c.row}:${c.col + 1}`);
        const down = byRC.get(`${c.row + 1}:${c.col}`);
        if (right) addEdge(c.cell_id, right);
        if (down) addEdge(c.cell_id, down);
      }
    }
  }

  return adj;
}

export function connectedComponentsBfs(
  cellIds: Iterable<string>,
  adj: Map<string, Set<string>>,
  canonicalOrder: readonly string[],
): string[][] {
  const allowed = new Set<string>(cellIds);
  const orderIdx = new Map<string, number>();
  canonicalOrder.forEach((cid, idx) => orderIdx.set(cid, idx));

  const visited = new Set<string>();
  const components: string[][] = [];

  for (const start of canonicalOrder) {
    if (!allowed.has(start) || visited.has(start)) continue;
    const queue: string[] = [start];
    visited.add(start);
    const comp: string[] = [];
    while (queue.length > 0) {
      const cur = queue.shift()!;
      comp.push(cur);
      for (const nxt of adj.get(cur) ?? []) {
        if (allowed.has(nxt) && !visited.has(nxt)) {
          visited.add(nxt);
          queue.push(nxt);
        }
      }
    }
    comp.sort((a, b) => (orderIdx.get(a) ?? 0) - (orderIdx.get(b) ?? 0));
    components.push(comp);
  }

  return components;
}

export function findExposedCutSeams(
  geometry: StripGeometry,
  groupACells: ReadonlySet<string>,
  groupBCells?: ReadonlySet<string>,
): SeamPolyline[] {
  const seams = geometry.seam_polylines ?? [];
  return seams.filter((seam) => {
    const aInA = groupACells.has(seam.cell_a);
    const bInA = groupACells.has(seam.cell_b);
    if (aInA === bInA) return false;
    if (groupBCells) {
      const other = aInA ? seam.cell_b : seam.cell_a;
      return groupBCells.has(other);
    }
    return true;
  });
}

function pointToSegmentDistance(p: Point2D, a: Point2D, b: Point2D): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq <= 1e-12) return Math.hypot(p.x - a.x, p.y - a.y);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

function instanceTouchesCutLossBand(
  inst: Instance,
  cutSeams: readonly SeamPolyline[],
  defaultLossBand: number,
): boolean {
  for (const seam of cutSeams) {
    const band = Math.max(defaultLossBand, seam.uncertainty_band ?? 0, (seam.kerf_width ?? 0) * 0.5);
    if (band <= 1e-9 || seam.points.length < 2) continue;
    for (let i = 0; i < seam.points.length - 1; i++) {
      const sA = seam.points[i];
      const sB = seam.points[i + 1];
      for (const pt of inst.polygon.points) {
        if (pointToSegmentDistance(pt, sA, sB) < band - 1e-6) {
          return true;
        }
      }
    }
  }
  return false;
}

export function evaluateComponentLocal(
  componentId: string,
  role: "intact" | "outgoing" | "stock",
  componentCells: readonly string[],
  geometry: StripGeometry,
  instances: readonly Instance[],
  exposedCutSeams: readonly SeamPolyline[],
): ComponentOutcome {
  const cellSet = new Set(componentCells);
  const defaultBand = geometry.default_loss_band ?? 0;

  const fieldOutcomes: FieldOutcome[] = REQUIRED_FIELDS.map((field) => {
    const candidates = instances.filter((inst) => inst.type === field);
    let bestPreserved: Instance | null = null;
    let hasUnknown = false;
    let unknownNote: string | null = null;
    let sawSevered = false;
    let sawLossBand = false;
    let sawAbsent = false;

    for (const inst of candidates) {
      const state = classifyInstanceState(inst);
      const coveredCells = resolveInstanceCells(inst, geometry.cells);
      const allInside = coveredCells.length > 0 && coveredCells.every((cid) => cellSet.has(cid));
      const someInside = coveredCells.some((cid) => cellSet.has(cid));

      if (!someInside) continue;
      if (!allInside) {
        sawSevered = true;
        continue;
      }
      if (exposedCutSeams.length > 0 && instanceTouchesCutLossBand(inst, exposedCutSeams, defaultBand)) {
        sawLossBand = true;
        continue;
      }

      if (state === "PRESERVED") {
        bestPreserved = inst;
        break;
      }
      if (state === "UNKNOWN") {
        hasUnknown = true;
        unknownNote = inst.issue ?? inst.reason ?? "Unverified label";
      } else {
        sawAbsent = true;
      }
    }

    if (bestPreserved) {
      return {
        field,
        state: "PRESERVED",
        retained_instance_id: bestPreserved.instance_id,
        missing_reason: null,
        note: null,
      };
    }

    if (hasUnknown) {
      return {
        field,
        state: "UNKNOWN",
        retained_instance_id: null,
        missing_reason: null,
        note: unknownNote,
      };
    }

    let missingReason: MissingReason = "outside";
    if (sawLossBand) missingReason = "within_loss_band";
    else if (sawSevered) missingReason = "severed";
    else if (candidates.length === 0 || sawAbsent) missingReason = "absent_on_source";

    return {
      field,
      state: "MISSING",
      retained_instance_id: null,
      missing_reason: missingReason,
      note: null,
    };
  });

  let status: ComponentStatus = "COMPLETE";
  if (fieldOutcomes.some((fo) => fo.state === "MISSING")) {
    status = "FAILED_MISSING";
  } else if (fieldOutcomes.some((fo) => fo.state === "UNKNOWN")) {
    status = "UNRESOLVED_UNKNOWN";
  }

  return {
    component_id: componentId,
    role,
    cell_ids: [...componentCells],
    field_outcomes: fieldOutcomes,
    status,
  };
}

export interface CustomCutEvaluation {
  valid: boolean;
  rejectionReason: string | null;
  eventId: string;
  outgoing: ComponentOutcome | null;
  stockComponents: ComponentOutcome[];
  exposedCutSeams: SeamPolyline[];
  outgoingPasses: boolean;
  stockPasses: boolean;
  jointPasses: boolean;
  incompleteStockUnits: number;
}

export function evaluateCustomCutLocal(
  geometry: StripGeometry,
  instances: readonly Instance[],
  selectedOutgoingCells: readonly string[],
): CustomCutEvaluation {
  const canonicalOrder = geometry.cells.map((c) => c.cell_id);
  const adj = buildAdjacencyMap(geometry);
  const uniqueSelected = canonicalOrder.filter((cid) => selectedOutgoingCells.includes(cid));
  const eventId =
    uniqueSelected.length === 0
      ? "evt-empty"
      : Math.max(...uniqueSelected.map((c) => c.length)) > 1
        ? `evt-${uniqueSelected.join("_")}`
        : `evt-${uniqueSelected.join("")}`;

  if (uniqueSelected.length === 0) {
    return {
      valid: false,
      rejectionReason: "Click one or more connected pockets on the strip to test a cut",
      eventId,
      outgoing: null,
      stockComponents: [],
      exposedCutSeams: [],
      outgoingPasses: false,
      stockPasses: false,
      jointPasses: false,
      incompleteStockUnits: 0,
    };
  }

  if (uniqueSelected.length >= canonicalOrder.length) {
    return {
      valid: false,
      rejectionReason: "Leave at least one pocket on the leftover strip",
      eventId,
      outgoing: null,
      stockComponents: [],
      exposedCutSeams: [],
      outgoingPasses: false,
      stockPasses: false,
      jointPasses: false,
      incompleteStockUnits: 0,
    };
  }

  const outComps = connectedComponentsBfs(uniqueSelected, adj, canonicalOrder);
  if (outComps.length !== 1) {
    return {
      valid: false,
      rejectionReason: `Selected pockets split into ${outComps.length} separate pieces. Pick adjacent pockets.`,
      eventId,
      outgoing: null,
      stockComponents: [],
      exposedCutSeams: [],
      outgoingPasses: false,
      stockPasses: false,
      jointPasses: false,
      incompleteStockUnits: 0,
    };
  }

  const outSet = new Set(uniqueSelected);
  const remainingCells = canonicalOrder.filter((cid) => !outSet.has(cid));
  const stockCellGroups = connectedComponentsBfs(remainingCells, adj, canonicalOrder);
  const exposedCutSeams = findExposedCutSeams(geometry, outSet);

  const outgoing = evaluateComponentLocal(
    `out-${uniqueSelected.join("")}`,
    "outgoing",
    uniqueSelected,
    geometry,
    instances,
    exposedCutSeams,
  );

  const stockComponents = stockCellGroups.map((cells, idx) =>
    evaluateComponentLocal(
      `stock-${idx + 1}-${cells.join("")}`,
      "stock",
      cells,
      geometry,
      instances,
      exposedCutSeams,
    ),
  );

  const outgoingPasses = outgoing.status === "COMPLETE";
  const stockPasses = stockComponents.every((sc) => sc.status === "COMPLETE");
  const incompleteStockUnits = stockComponents
    .filter((sc) => sc.status !== "COMPLETE")
    .reduce((acc, sc) => acc + sc.cell_ids.length, 0);

  return {
    valid: true,
    rejectionReason: null,
    eventId,
    outgoing,
    stockComponents,
    exposedCutSeams,
    outgoingPasses,
    stockPasses,
    jointPasses: outgoingPasses && stockPasses,
    incompleteStockUnits,
  };
}

/**
 * Format one plain-English summary of a cut piece and every remaining leftover piece.
 */
export function describeComponentOutcome(comp: ComponentOutcome, prefix: string): string {
  const cells = comp.cell_ids.join("");
  const preservedCount = comp.field_outcomes.filter((f) => f.state === "PRESERVED").length;
  const missingCount = comp.field_outcomes.filter((f) => f.state === "MISSING").length;
  const unknownCount = comp.field_outcomes.filter((f) => f.state === "UNKNOWN").length;

  if (comp.status === "COMPLETE") {
    return `${prefix} ${cells}: all ${preservedCount} labels kept.`;
  }
  if (missingCount > 0 && unknownCount > 0) {
    return `${prefix} ${cells}: missing ${missingCount} and ${unknownCount} unreadable.`;
  }
  if (missingCount > 0) {
    return `${prefix} ${cells}: missing ${missingCount} ${missingCount === 1 ? "label" : "labels"}.`;
  }
  return `${prefix} ${cells}: ${unknownCount} unreadable ${unknownCount === 1 ? "label" : "labels"}.`;
}

export function buildDesignFromBaseFixture(
  baseCg: DesignSnapshot,
  code: DesignCode,
): DesignSnapshot {
  const targetCells = VERIFIED_DESIGNS[code].packetCells;
  const cellMap = new Map(baseCg.geometry.cells.map((c) => [c.cell_id, c]));
  const approvedValues: Record<FieldType, string> = {
    NAME: "SYNTHAMOL",
    STRENGTH: "500 mg",
    BATCH: "LOT SL2601",
    EXPIRY: "EXP 12/2028",
  };

  const instances: Instance[] = [];
  for (const cid of targetCells) {
    const cell = cellMap.get(cid);
    if (!cell) continue;
    const b = polygonBounds(cell.polygon);
    const padX = b.width * 0.1;
    const stepY = b.height * 0.2;
    const barH = b.height * 0.15;
    REQUIRED_FIELDS.forEach((ftype, idx) => {
      const y0 = b.minY + b.height * 0.1 + idx * stepY;
      instances.push({
        instance_id: `inst-${code}-${cid}-${ftype.toLowerCase()}`,
        type: ftype,
        raw: approvedValues[ftype],
        approved_value_ref: approvedValues[ftype],
        semantic_group: `pkt-${cid}`,
        polygon: {
          points: [
            { x: b.minX + padX, y: y0 },
            { x: b.maxX - padX, y: y0 },
            { x: b.maxX - padX, y: y0 + barH },
            { x: b.minX + padX, y: y0 + barH },
          ],
        },
        raw_box_2d: null,
        view_id: "foil-1",
        layer: ftype === "BATCH" || ftype === "EXPIRY" ? "variable_coder" : "registered_artwork",
        permission: "movable",
        crop_ref: null,
        observation_state: "visible",
        review_state: "confirmed",
        issue: null,
        reason: null,
        original_raw: null,
        cell_hint: cid,
      });
    });
  }

  const baseProfile = baseCg.process_profile;
  const updatedProfile: ProcessProfile | null = baseProfile
    ? {
        ...baseProfile,
        profile_id: `profile-2x5-${code.toLowerCase()}`,
        repetition_bounds: REQUIRED_FIELDS.map((field) => ({
          field,
          min_copies: 1,
          max_copies: targetCells.length,
        })),
        area_limits_mm2: {
          registered_artwork: 240 * targetCells.length,
        },
      }
    : null;

  return {
    design_label: code,
    revision: {
      ...baseCg.revision,
      revision_id: `rev-2x5-${code.toLowerCase()}-v1`,
      parent_revision_id: null,
      design_id: `design-2x5-${code.toLowerCase()}`,
    },
    geometry: baseCg.geometry,
    instances,
    process_profile: updatedProfile,
  };
}

export function buildAuditPlan(options: {
  planId: string;
  coderDriftStress: boolean;
  objectiveMode?: ObjectiveMode;
  targetJointFraction?: number | null;
  baselineFloors?: BaselineFloors;
}): AuditPlan {
  const scenarios: JointScenario[] = options.coderDriftStress
    ? [
        {
          scenario_id: "nominal",
          artwork_dx: 0,
          artwork_dy: 0,
          coder_dx: 0,
          coder_dy: 0,
          coder_relative_to_foil: true,
          seam_loss_band: 0,
          phase_offset: 0,
          is_nominal: true,
        },
        {
          scenario_id: "coder-drift-pos-x",
          artwork_dx: 0.4,
          artwork_dy: 0.2,
          coder_dx: 1.8,
          coder_dy: 0.6,
          coder_relative_to_foil: true,
          seam_loss_band: 0.75,
          phase_offset: 0,
          is_nominal: false,
        },
        {
          scenario_id: "coder-drift-neg-x",
          artwork_dx: -0.4,
          artwork_dy: -0.2,
          coder_dx: -1.8,
          coder_dy: -0.6,
          coder_relative_to_foil: true,
          seam_loss_band: 0.75,
          phase_offset: 0,
          is_nominal: false,
        },
        {
          scenario_id: "seam-loss-worst",
          artwork_dx: 0.0,
          artwork_dy: 0.5,
          coder_dx: 0.0,
          coder_dy: 1.6,
          coder_relative_to_foil: true,
          seam_loss_band: 1.25,
          phase_offset: 0,
          is_nominal: false,
        },
      ]
    : [
        {
          scenario_id: "nominal",
          artwork_dx: 0,
          artwork_dy: 0,
          coder_dx: 0,
          coder_dy: 0,
          coder_relative_to_foil: true,
          seam_loss_band: 0,
          phase_offset: 0,
          is_nominal: true,
        },
      ];

  return {
    plan_id: options.planId,
    required_fields: [...REQUIRED_FIELDS],
    populations: ["all_connected", "connected_stock", "rectangular"],
    execution_mode: "auto",
    joint_scenarios: scenarios,
    objective_mode: options.objectiveMode ?? "stable_joint",
    target_joint_fraction: options.targetJointFraction ?? 0.35,
    baseline_floors: options.baselineFloors ?? {
      protect_outgoing_overall: true,
      protect_singletons: true,
      protect_pairs: true,
      protect_batch_and_expiry: true,
      protect_joint: true,
      pin_prior_successes: false,
    },
  };
}

export function buildDefaultReplayTrace(geometry: StripGeometry): ReplayTraceSpec {
  const ids = geometry.cells.map((c) => c.cell_id);
  const canonical = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"];
  if (ids.length === 10 && canonical.every((c, idx) => ids[idx] === c)) {
    return {
      trace_id: "trace-report-p12-ABC-FG-DEIJ-H",
      steps: [
        { parent_component_cells: [...canonical], outgoing_cells: ["A", "B", "C"] },
        { parent_component_cells: ["D", "E", "F", "G", "H", "I", "J"], outgoing_cells: ["F", "G"] },
        { parent_component_cells: ["D", "E", "H", "I", "J"], outgoing_cells: ["D", "E", "I", "J"] },
        { parent_component_cells: ["H"], outgoing_cells: ["H"] },
      ],
    };
  }

  const adj = buildAdjacencyMap(geometry);
  const remaining = new Set(ids);
  const steps: ReplayStepSpec[] = [];
  while (remaining.size > 0) {
    const parent = ids.filter((cid) => remaining.has(cid));
    if (parent.length === 1) {
      steps.push({ parent_component_cells: parent, outgoing_cells: [parent[0]] });
      remaining.delete(parent[0]);
      break;
    }
    let picked = parent[0];
    for (const candidate of parent) {
      const rest = parent.filter((c) => c !== candidate);
      if (connectedComponentsBfs(rest, adj, ids).length === 1) {
        picked = candidate;
        break;
      }
    }
    steps.push({ parent_component_cells: parent, outgoing_cells: [picked] });
    remaining.delete(picked);
  }

  return { trace_id: `trace-${geometry.geometry_id}`, steps };
}

export function computeCellFailureHeatmap(
  geometry: StripGeometry,
  events: readonly EventOutcome[],
): Record<string, { failed: number; total: number }> {
  const map: Record<string, { failed: number; total: number }> = {};
  for (const cell of geometry.cells) {
    map[cell.cell_id] = { failed: 0, total: 0 };
  }
  for (const ev of events) {
    for (const cid of ev.outgoing_cells) {
      if (map[cid]) {
        map[cid].total += 1;
        if (!ev.joint_passes) map[cid].failed += 1;
      }
    }
  }
  return map;
}

export interface RevisionHistoryEntry {
  revisionIndex: number;
  label: string;
  revision: SourceRevision;
  instances: Instance[];
  processProfile: ProcessProfile | null;
  geometry: StripGeometry;
  sourceImageUrl: string | null;
  unknownCount: number;
}

export function createNextRevision(
  current: SourceRevision,
  nextIndex: number,
  updates?: Partial<SourceRevision>,
): SourceRevision {
  const baseId = current.revision_id.replace(/-r\d+$/, "");
  return {
    ...current,
    ...updates,
    revision_id: `${baseId}-r${nextIndex}`,
    parent_revision_id: current.revision_id,
    timestamp: new Date().toISOString(),
  };
}

export function buildOfflineFallbackBundle(
  code: DesignCode,
  baseMockBundle: ResultBundle,
  revision: SourceRevision,
  geometry: StripGeometry,
  instances: readonly Instance[],
): ResultBundle {
  const row = VERIFIED_DESIGNS[code];
  const unknownCount = instances.filter((i) => classifyInstanceState(i) === "UNKNOWN").length;
  const unkRate = instances.length > 0 ? unknownCount / instances.length : 0;

  const intact = evaluateComponentLocal(
    "intact-strip",
    "intact",
    geometry.cells.map((c) => c.cell_id),
    geometry,
    instances,
    [],
  );

  const hasEdits = unknownCount > 0 || intact.status !== "COMPLETE";
  const allConnOut = hasEdits ? 0 : row.connectedOutgoing;
  const allConnJoint = hasEdits ? 0 : row.connectedJoint;
  const connStockOut = hasEdits ? 0 : row.connectedStockOutgoing;
  const connStockJoint = hasEdits ? 0 : row.connectedStockJoint;
  const rectOut = hasEdits ? 0 : row.rectOutgoing;
  const rectJoint = hasEdits ? 0 : row.rectJoint;

  const makeMetrics = (num: number, den: number) => {
    const frac = den > 0 ? num / den : 0;
    return { mean: frac, worst: frac, stable: frac, nominal: frac };
  };

  const chEval = evaluateCustomCutLocal(geometry, instances, ["C", "H"]);
  const chEvent: EventOutcome | null =
    chEval.valid && chEval.outgoing
      ? {
          event_id: chEval.eventId,
          scenario_id: "nominal",
          outgoing_cells: ["C", "H"],
          outgoing: chEval.outgoing,
          stock_components: chEval.stockComponents,
          outgoing_passes: chEval.outgoingPasses,
          stock_passes: chEval.stockPasses,
          joint_passes: chEval.jointPasses,
          incomplete_stock_units: chEval.incompleteStockUnits,
        }
      : null;

  return {
    ...baseMockBundle,
    bundle_id: `bundle-offline-${code.toLowerCase()}-${revision.revision_id}`,
    evidence_level: (revision.evidence_level ?? "design_simulation") as EvidenceLevel,
    intact_control: intact,
    sample_events: chEvent ? [chEvent] : baseMockBundle.sample_events,
    population_summary: {
      all_connected: {
        profile: "all_connected",
        total_events: STRIP_2X5_TOTALS.allConnectedEvents,
        outgoing_successes: allConnOut,
        joint_successes: allConnJoint,
        pair_successes: hasEdits ? 0 : row.pairs,
        pair_total: STRIP_2X5_TOTALS.adjacentPairs,
        singleton_successes: hasEdits ? 0 : row.singletons,
        singleton_total: STRIP_2X5_TOTALS.singletons,
        outgoing_metrics: makeMetrics(allConnOut, STRIP_2X5_TOTALS.allConnectedEvents),
        joint_metrics: makeMetrics(allConnJoint, STRIP_2X5_TOTALS.allConnectedEvents),
        unknown_field_rate: unkRate,
        sampled: false,
      },
      connected_stock: {
        profile: "connected_stock",
        total_events: STRIP_2X5_TOTALS.connectedStockEvents,
        outgoing_successes: connStockOut,
        joint_successes: connStockJoint,
        pair_successes: hasEdits ? 0 : row.pairs,
        pair_total: STRIP_2X5_TOTALS.adjacentPairs,
        singleton_successes: hasEdits ? 0 : row.singletons,
        singleton_total: STRIP_2X5_TOTALS.singletons,
        outgoing_metrics: makeMetrics(connStockOut, STRIP_2X5_TOTALS.connectedStockEvents),
        joint_metrics: makeMetrics(connStockJoint, STRIP_2X5_TOTALS.connectedStockEvents),
        unknown_field_rate: unkRate,
        sampled: false,
      },
      rectangular: {
        profile: "rectangular",
        total_events: STRIP_2X5_TOTALS.rectangularEvents,
        outgoing_successes: rectOut,
        joint_successes: rectJoint,
        pair_successes: hasEdits ? 0 : row.pairs,
        pair_total: STRIP_2X5_TOTALS.adjacentPairs,
        singleton_successes: hasEdits ? 0 : row.singletons,
        singleton_total: STRIP_2X5_TOTALS.singletons,
        outgoing_metrics: makeMetrics(rectOut, STRIP_2X5_TOTALS.rectangularEvents),
        joint_metrics: makeMetrics(rectJoint, STRIP_2X5_TOTALS.rectangularEvents),
        unknown_field_rate: unkRate,
        sampled: false,
      },
    },
  };
}
