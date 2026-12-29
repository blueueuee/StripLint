import {
  API_BASE,
  DEFAULT_TIMEOUT_MS,
  EXTRACT_TIMEOUT_MS,
  OPTIMIZE_TIMEOUT_MS,
  requestJson,
  type StructuredApiErrorDetail,
} from "@/lib/api";
import type { D4Transform, PointTuple, QuadCorners } from "@/lib/photoGeom";

export type PhotoMediaKind = "foil" | "front" | "ruler";

export const OCR_PREVIEW_VARIANTS = [
  { id: "original", label: "1. Original Crop" },
  { id: "oriented_magnified", label: "2. Rotated +90 CCW (4×)" },
  { id: "oriented_magnified_alt", label: "3. Rotated -90 CW (4×)" },
  { id: "clahe_contrast", label: "4. CLAHE Contrast" },
  { id: "sharpened", label: "5. Unsharp Mask" },
  { id: "grayscale", label: "6. Grayscale" },
  { id: "adaptive_threshold", label: "7. Adaptive Threshold" },
] as const;

export type OcrPreviewVariant = (typeof OCR_PREVIEW_VARIANTS)[number]["id"];

export interface DemoItem {
  demo_id: string;
  label: string;
  cloud_status: string;
  pii_hold?: boolean;
  kind?: string;
}

export interface PhotoDemosResponse {
  synthetic_demos: DemoItem[];
  local_demos: DemoItem[];
  gemini_configured?: boolean;
  gemini_key_present?: boolean;
  gemini_ready?: boolean;
  cloud_extraction_enabled?: boolean;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface PolygonDto {
  points: Point2D[];
}

export interface PhotoQuad {
  corners_tl_tr_br_bl_px: QuadCorners;
  physical_outline_px?: PointTuple[];
  boundary_source?: string;
  border_contact_edges?: string[] | Record<string, boolean>;
  applied_foil_corners_digest?: string;
}

export type PocketSource =
  | "multi_cue_cv"
  | "smooth_interior_cue"
  | "dome_rim_cue"
  | "lattice_gap_proposal";

export interface PhotoPocket {
  pocket_id: string;
  x_front_px: number;
  y_front_px: number;
  u_norm: number;
  v_norm: number;
  rx_norm?: number;
  ry_norm?: number;
  angle_deg?: number;
  confidence?: number;
  source?: PocketSource;
  ambiguous?: boolean;
  confirmed?: boolean;
  shape_kind?: string;
  contour_points_front_px?: PointTuple[];
  contour_points_norm?: PointTuple[];
  raw_contour_points_front_px?: PointTuple[];
  raw_contour_points_norm?: PointTuple[];
  size_discrepancy_flagged?: boolean;
  glare_protrusion_clipped?: boolean;
}

export interface ProjectedCavity {
  pocket_id?: string;
  polygon_foil_image_px?: PointTuple[];
  center_foil_image_px: PointTuple;
  size_discrepancy_flagged?: boolean;
}

export interface PhotoCellDto {
  cell_id: string;
  polygon: PolygonDto;
  pocket_keep_out?: PolygonDto | null;
}

export interface SeamPolylineDto {
  seam_id: string;
  points: Point2D[];
}

export interface RegistrationValidation {
  valid: boolean;
  round_trip_max_error_px: number;
  errors?: string[];
}

export interface TopologyValidation {
  valid: boolean;
  cavity_cut_violations?: string[];
  errors?: string[];
}

export interface OutOfQuadInstance {
  instance_id: string;
  type: string;
  reason?: string;
}

export interface SeamAdjustmentInfo {
  feasible?: boolean;
  adjusted?: boolean;
}

export interface PhotoInstanceDto {
  instance_id: string;
  type: string;
  original_raw?: string | null;
  raw: string | null;
  approved_value_ref?: string | null;
  semantic_group?: string | null;
  observation_state: string;
  review_state: string;
  polygon: PolygonDto;
  cell_hint?: string | null;
  layer?: string;
  permission?: string;
  issue?: string | null;
}

export interface PhotoExtractionDto {
  revision: {
    revision_id: string;
    revision_digest?: string | null;
    artifact_digest?: string | null;
    evidence_level?: string;
    model_provenance?: string;
  };
  instances: PhotoInstanceDto[];
  model_used?: string;
  fallback_triggered?: boolean;
  manual_review_required?: boolean;
}

export interface OcrEvidenceItem {
  instance_id: string;
  field_type: string;
  raw: string | null;
  display_candidate?: string | null;
  display_is_placeholder?: boolean;
  is_incomplete_fragment?: boolean;
  is_vertical_text?: boolean;
  visible_prefix?: string | null;
  visible_suffix?: string | null;
  uncertainty_reason?: string | null;
}

export interface OrientationCandidate {
  transform: D4Transform;
  total_score?: number;
}

export interface OrientationRanking {
  recommended_transform?: D4Transform;
  top_transform?: D4Transform;
  score_gap_top2?: number;
  ambiguous?: boolean;
  symmetry_explanation?: string;
  candidates?: OrientationCandidate[];
}

export interface SmartReviewItem {
  field_type?: string;
  representative_value?: string;
  visible_occurrences?: number;
  display_candidate?: string;
  instance_id?: string;
  reason?: string;
  pocket_id?: string;
  confidence?: number;
  examples?: string[];
  count?: number;
  script?: string;
  status?: string;
  strip_width_mm?: number;
  strip_height_mm?: number;
  placement_granularity?: string;
  kind?: string;
}

export interface SmartReviewGroup {
  title: string;
  severity?: "info" | "warning" | "action_required" | string;
  items?: SmartReviewItem[];
  recommended_action?: string;
}

export interface SmartReviewSummary {
  required_actions_count?: number;
  required_human_actions_count?: number;
  unresolved_fields?: string[];
  summary_bullets?: string[];
  groups?: SmartReviewGroup[];
}

export interface RulerSummary {
  sample_id?: string;
  session_id?: string;
  session_revision?: number;
  status: string;
  reliable?: boolean;
  confidence?: number;
  pixels_per_mm?: number | null;
  pixels_per_mm_uncertainty?: number | null;
  strip_width_mm?: number | null;
  strip_height_mm?: number | null;
  foil_aligned_width_mm?: number | null;
  foil_aligned_height_mm?: number | null;
  estimated_width_mm?: number | null;
  estimated_height_mm?: number | null;
  tick_count?: number | null;
  ruler_orientation?: string | null;
  axes_swapped_for_foil?: boolean;
  perspective_slope_pct_per_100mm?: number | null;
  tick_residual_rmse_px?: number | null;
  measurement_summary?: string;
  warnings?: string[];
  retake_guidance?: string[];
}

export interface PhotoSessionState {
  session_id: string;
  source_kind: "upload" | "local_demo" | "synthetic";
  local_demo_id?: string | null;
  sample_id?: string;
  label: string;
  kind?: string;
  session_revision: number;
  cloud_status: string;
  has_front?: boolean;
  has_ruler?: boolean;
  media_available?: {
    foil?: boolean;
    front?: boolean;
    ruler?: boolean;
  };
  front_size_px?: [number, number] | null;
  foil_size_px?: [number, number] | null;
  rectified_size_px?: [number, number];
  default_transform?: D4Transform;
  front_quad?: PhotoQuad | null;
  foil_quad: PhotoQuad | null;
  pockets: PhotoPocket[];
  projected_cavities?: ProjectedCavity[];
  registration_validation?: RegistrationValidation | null;
  outline_polygon?: PolygonDto | null;
  cells: PhotoCellDto[];
  seam_polylines: SeamPolylineDto[];
  topology_validation?: TopologyValidation | null;
  out_of_quad_instances?: OutOfQuadInstance[];
  extraction?: PhotoExtractionDto | null;
  ocr_evidence?: OcrEvidenceItem[];
  orientation_ranking?: OrientationRanking | null;
  smart_review?: SmartReviewSummary | null;
  ruler_summary?: RulerSummary | null;
  saved_review?: Record<string, unknown> | null;
  snapshot?: PhotoSnapshotDto | null;
}

export interface PhotoExtractPayload {
  source_authorized: boolean;
  source_permission?: string;
  allow_fallback_neon?: boolean;
  design_id?: string;
  product_id?: string;
}

export interface PhotoExtractResponse {
  session_id: string;
  session_revision: number;
  extraction: PhotoExtractionDto;
  ocr_evidence: OcrEvidenceItem[];
  out_of_quad_instances: OutOfQuadInstance[];
  smart_review: SmartReviewSummary | null;
}

export interface PhotoProjectPayload {
  foil_corners_tl_tr_br_bl_px: QuadCorners;
  transform: D4Transform;
  pockets: PhotoPocket[];
  adjust_cavities: boolean;
  front_size_px?: [number, number] | null;
}

export interface PhotoProjectResponse {
  session_revision: number;
  rectified_size_px: [number, number];
  foil_corners_digest: string;
  projected_cavities: ProjectedCavity[];
  registration_validation: RegistrationValidation;
  outline_polygon: PolygonDto;
  cells: PhotoCellDto[];
  seam_polylines: SeamPolylineDto[];
  topology_validation: TopologyValidation;
  out_of_quad_instances: OutOfQuadInstance[];
  seam_adjustment?: SeamAdjustmentInfo | null;
}

export interface PhotoSnapshotDto {
  revision: {
    revision_id: string;
    evidence_level?: string;
    model_provenance?: string;
  };
  geometry: {
    unit: string;
    oriented_outline?: PolygonDto | null;
    cells: PhotoCellDto[];
    seam_polylines?: SeamPolylineDto[];
  };
  instances: PhotoInstanceDto[];
}

export interface OptKpiDto {
  total_events: number;
  outgoing_successes: number;
  outgoing_rate: number;
  stock_rate: number;
  joint_successes: number;
  joint_rate: number;
  pair_successes: number;
  pair_total: number;
  singleton_successes: number;
  singleton_total: number;
}

export interface OptFrontierPoint {
  extra_copies: number;
  extra_area_mm2: number;
  achieved_joint_fraction: number;
  solver_status: string;
  selected_instances: PhotoInstanceDto[];
}

export interface OptOverflowViolation {
  instance_id: string;
  reason?: string;
}

export interface PhotoOptimizeCoreResult {
  mode: string;
  solver_status: string;
  independent_check_passed: boolean;
  accepted_under_floors: boolean;
  evidence_level: string;
  elapsed_s: number;
  original_area_mm2: number;
  optimized_area_mm2: number;
  added_area_mm2: number;
  failure_reason?: string | null;
  diagnostic_message?: string | null;
  baseline_kpi: OptKpiDto;
  optimized_kpi?: OptKpiDto | null;
  baseline_snapshot: PhotoSnapshotDto;
  optimized_snapshot?: PhotoSnapshotDto | null;
  selected_instances?: PhotoInstanceDto[];
  template_overflow_violations: OptOverflowViolation[];
  newly_recovered_event_ids: string[];
  regression_event_ids: string[];
  unchanged_failure_event_ids: string[];
  passing_event_ids: string[];
  frontier?: OptFrontierPoint[];
}

export interface PhotoOptimizationEnvelope {
  opt_run_id: string;
  sample_id?: string;
  session_id?: string;
  session_revision?: number;
  input_fingerprint: string;
  is_provisional_simulation: boolean;
  result: PhotoOptimizeCoreResult;
  fit_warnings: string[];
  anchor_count_by_field: Record<string, number>;
  event_cells: Record<string, string[]>;
  assumptions_summary?: Record<string, unknown> | null;
}

export interface PhotoAutoAnalyzeResponse {
  sample_id?: string;
  session_id?: string;
  pii_hold?: boolean;
  extraction_missing?: boolean;
  message?: string;
  measurement_source?: string;
  strip_width_mm?: number | null;
  strip_height_mm?: number | null;
  ruler_result?: RulerSummary | null;
  orientation_ranking?: OrientationRanking | null;
  smart_review?: SmartReviewSummary | null;
  stage_statuses: Record<string, string>;
  error_payload?: StructuredApiErrorDetail | null;
  optimization: PhotoOptimizationEnvelope | null;
}

export interface PhotoOptimizePayload {
  mode: "fixed_budget" | "additional_budget" | "min_budget_target";
  granularity: "grouped_packets" | "independent_fields";
  extra_copies: number;
  target_joint_fraction: number;
  allow_relocation: boolean;
  fixed_sites_only: boolean;
  protect_floors: boolean;
  allow_printing_over_cavities: boolean;
  bundle?: Record<string, unknown>;
  assumptions?: {
    assumptions_accepted_by_reviewer: boolean;
    reviewer: string;
    strip_width_mm: number;
    strip_height_mm: number;
    pocket_margin_mm: number;
    placement_granularity: string;
    allow_printing_over_cavities: boolean;
    allow_relocation_of_existing: boolean;
    synthetic_placeholders: Record<string, string>;
  };
}

export interface PhotoAutoAnalyzePayload extends PhotoOptimizePayload {
  selected_transform?: D4Transform;
  foil_corners_tl_tr_br_bl_px?: QuadCorners;
  pockets?: PhotoPocket[];
  override_width_mm?: number | null;
  override_height_mm?: number | null;
  pocket_margin_mm?: number;
}

export interface FragmentComparisonResult {
  event_id: string;
  scenario_id: string;
  outgoing_cells: string[];
  stock_components_cells: string[][];
  baseline_outgoing_fields: Record<string, string>;
  optimized_outgoing_fields: Record<string, string>;
  baseline_stock_fields: Record<string, string>[];
  optimized_stock_fields: Record<string, string>[];
  recovered_joint: boolean;
  regressed_joint: boolean;
}

export interface PhotoAuditPopulation {
  total_events: number;
  outgoing_successes: number;
  joint_successes: number;
  pair_successes: number;
  pair_total: number;
  singleton_successes: number;
  singleton_total: number;
  outgoing_metrics?: { stable: number };
  joint_metrics?: { stable: number };
}

export interface PhotoAuditResponse {
  session_id?: string;
  sample_id?: string;
  evidence_level: string;
  audit: {
    bundle: {
      bundle_id: string;
      execution_mode_used: string;
      evidence_level: string;
      population_summary: {
        all_connected: PhotoAuditPopulation;
        connected_stock?: PhotoAuditPopulation | null;
        rectangular?: PhotoAuditPopulation | null;
      };
      triage_queue: unknown[];
    };
  };
}

export interface PhotoReviewSaveResponse {
  saved: boolean;
  session_id: string;
  session_revision: number;
}

export interface PhotoExportResponse {
  exported: boolean;
  session_id: string;
  session_revision: number;
  filename: string;
  bundle: Record<string, unknown>;
}

// URL builders
export function photoMediaUrl(
  sessionId: string,
  kind: PhotoMediaKind,
  cacheBust?: number | string,
): string {
  const base = `${API_BASE}/photo/sessions/${encodeURIComponent(sessionId)}/media/${kind}`;
  return cacheBust !== undefined ? `${base}?_=${encodeURIComponent(String(cacheBust))}` : base;
}

export function photoWarpUrl(
  sessionId: string,
  transform: D4Transform,
  foilCorners: QuadCorners,
  frontCorners: QuadCorners,
  cacheBust?: number | string,
): string {
  const qs = new URLSearchParams({
    transform,
    foil_corners: JSON.stringify(foilCorners),
    front_corners: JSON.stringify(frontCorners),
  });
  if (cacheBust !== undefined) qs.set("_", String(cacheBust));
  return `${API_BASE}/photo/sessions/${encodeURIComponent(sessionId)}/warp?${qs.toString()}`;
}

export function photoRectifiedFoilUrl(
  sessionId: string,
  foilCorners: QuadCorners,
): string {
  const qs = new URLSearchParams({
    foil_corners: JSON.stringify(foilCorners),
  });
  return `${API_BASE}/photo/sessions/${encodeURIComponent(sessionId)}/rectified-foil?${qs.toString()}`;
}

export function photoOcrPreviewUrl(
  sessionId: string,
  instanceId: string,
  variant: OcrPreviewVariant,
): string {
  return `${API_BASE}/photo/sessions/${encodeURIComponent(sessionId)}/ocr-preview/${encodeURIComponent(instanceId)}/${encodeURIComponent(variant)}`;
}

export function photoRulerOverlayUrl(
  sessionId: string,
  cacheBust?: number | string,
): string {
  const base = `${API_BASE}/photo/sessions/${encodeURIComponent(sessionId)}/ruler/overlay`;
  return cacheBust !== undefined ? `${base}?_=${encodeURIComponent(String(cacheBust))}` : base;
}

// Typed fetch helpers
export function fetchPhotoDemos(signal?: AbortSignal): Promise<PhotoDemosResponse> {
  return requestJson<PhotoDemosResponse>("/photo/demos", { method: "GET", signal });
}

export function createPhotoSession(
  files: { foil: File; front?: File | null; ruler?: File | null; label?: string },
  signal?: AbortSignal,
): Promise<PhotoSessionState> {
  const fd = new FormData();
  fd.append("foil", files.foil);
  if (files.front) fd.append("front", files.front);
  if (files.ruler) fd.append("ruler", files.ruler);
  if (files.label && files.label.trim()) fd.append("label", files.label.trim());
  return requestJson<PhotoSessionState>("/photo/sessions", {
    method: "POST",
    body: fd,
    signal,
  });
}

export function createPhotoSessionFromDemo(
  demoId: string,
  signal?: AbortSignal,
): Promise<PhotoSessionState> {
  return requestJson<PhotoSessionState>(
    `/photo/sessions/from-demo/${encodeURIComponent(demoId)}`,
    { method: "POST", signal },
  );
}

export function fetchPhotoSession(
  sessionId: string,
  signal?: AbortSignal,
): Promise<PhotoSessionState> {
  return requestJson<PhotoSessionState>(
    `/photo/sessions/${encodeURIComponent(sessionId)}`,
    { method: "GET", credentials: "include", timeoutMs: DEFAULT_TIMEOUT_MS, signal },
  );
}

export function deletePhotoSession(
  sessionId: string,
  signal?: AbortSignal,
): Promise<{ deleted: boolean; session_id: string }> {
  return requestJson<{ deleted: boolean; session_id: string }>(
    `/photo/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "DELETE",
      credentials: "include",
      timeoutMs: DEFAULT_TIMEOUT_MS,
      signal,
    },
  );
}

export function replacePhotoSessionMedia(
  sessionId: string,
  kind: PhotoMediaKind,
  file: File,
  signal?: AbortSignal,
): Promise<PhotoSessionState> {
  const fd = new FormData();
  fd.append("file", file);
  return requestJson<PhotoSessionState>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/media/${kind}`,
    { method: "PUT", body: fd, signal },
  );
}

export function extractPhotoSession(
  sessionId: string,
  payload: PhotoExtractPayload,
  signal?: AbortSignal,
): Promise<PhotoExtractResponse> {
  return requestJson<PhotoExtractResponse>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/extract`,
    {
      method: "POST",
      credentials: "include",
      timeoutMs: EXTRACT_TIMEOUT_MS,
      body: JSON.stringify(payload),
      signal,
    },
  );
}

export function fetchPhotoRuler(
  sessionId: string,
  signal?: AbortSignal,
): Promise<RulerSummary> {
  return requestJson<RulerSummary>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/ruler`,
    { method: "GET", signal },
  );
}

export function postTwoPointRuler(
  sessionId: string,
  payload: { p1_px: PointTuple; p2_px: PointTuple; known_distance_mm: number },
  signal?: AbortSignal,
): Promise<RulerSummary> {
  return requestJson<RulerSummary>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/ruler/two-point`,
    { method: "POST", body: JSON.stringify(payload), signal },
  );
}

export function postKnownDimensionRuler(
  sessionId: string,
  payload: { width_mm?: number | null; height_mm?: number | null },
  signal?: AbortSignal,
): Promise<RulerSummary> {
  return requestJson<RulerSummary>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/ruler/known-dimension`,
    { method: "POST", body: JSON.stringify(payload), signal },
  );
}

export function projectPhotoGeometry(
  sessionId: string,
  payload: PhotoProjectPayload,
  signal?: AbortSignal,
): Promise<PhotoProjectResponse> {
  return requestJson<PhotoProjectResponse>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/geometry/project`,
    { method: "POST", body: JSON.stringify(payload), signal },
  );
}

export function savePhotoReview(
  sessionId: string,
  reviewState: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<PhotoReviewSaveResponse> {
  return requestJson<PhotoReviewSaveResponse>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/review`,
    { method: "POST", body: JSON.stringify({ review_state: reviewState }), signal },
  );
}

export function postPhotoAudit(
  sessionId: string,
  bundle: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<PhotoAuditResponse> {
  return requestJson<PhotoAuditResponse>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/audit`,
    { method: "POST", body: JSON.stringify({ bundle }), signal },
  );
}

export function postPhotoAutoAnalyze(
  sessionId: string,
  payload: PhotoAutoAnalyzePayload,
  signal?: AbortSignal,
): Promise<PhotoAutoAnalyzeResponse> {
  return requestJson<PhotoAutoAnalyzeResponse>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/auto-analyze`,
    {
      method: "POST",
      credentials: "include",
      timeoutMs: OPTIMIZE_TIMEOUT_MS,
      body: JSON.stringify(payload),
      signal,
    },
  );
}

export function postPhotoOptimize(
  sessionId: string,
  payload: PhotoOptimizePayload,
  signal?: AbortSignal,
): Promise<PhotoOptimizationEnvelope> {
  return requestJson<PhotoOptimizationEnvelope>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/optimize`,
    {
      method: "POST",
      credentials: "include",
      timeoutMs: OPTIMIZE_TIMEOUT_MS,
      body: JSON.stringify(payload),
      signal,
    },
  );
}

export function postPhotoCompareFragment(
  sessionId: string,
  payload: { outgoing_cells: string[]; opt_run_id: string; scenario_id?: string | null },
  signal?: AbortSignal,
): Promise<FragmentComparisonResult> {
  return requestJson<FragmentComparisonResult>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/compare-fragment`,
    { method: "POST", body: JSON.stringify(payload), signal },
  );
}

export function postPhotoExport(
  sessionId: string,
  payload: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<PhotoExportResponse> {
  return requestJson<PhotoExportResponse>(
    `/photo/sessions/${encodeURIComponent(sessionId)}/export`,
    { method: "POST", body: JSON.stringify({ payload }), signal },
  );
}
