// AUTO-GENERATED from shared/schemas/ — do not edit manually.
// Regenerate with: uv run python -m shared.schemas.export_ts

export interface AnchorSite {
  anchor_id: string;
  cell_id: string;
  layer: LayerType;
  polygon: Polygon2D;
  allowed_template_ids?: string[];
}

export interface AuditPlan {
  plan_id: string;
  required_fields?: FieldType[];
  populations?: PopulationProfile[];
  execution_mode?: ExecutionMode;
  event_ids?: string[];
  trace_ids?: string[];
  event_weights?: Record<string, number>;
  joint_scenarios?: JointScenario[];
  baseline_floors?: BaselineFloors;
  objective_mode?: ObjectiveMode;
  target_joint_fraction?: number | null;
  target_outgoing_fraction?: number | null;
  limits?: WorkloadLimits;
  sampling_seed?: number | null;
  sampling_size?: number | null;
  plan_version?: string;
}

export interface AuditRequest {
  revision: SourceRevision;
  geometry: StripGeometry;
  instances?: Instance[];
  process_profile?: ProcessProfile | null;
  plan: AuditPlan;
  preliminary_draft?: boolean;
}

export interface AuditResponse {
  bundle: ResultBundle;
  event_manifest_digest: string;
  preliminary_draft?: boolean;
}

export interface BaselineFloors {
  protect_outgoing_overall?: boolean;
  protect_singletons?: boolean;
  protect_pairs?: boolean;
  protect_batch_and_expiry?: boolean;
  protect_joint?: boolean;
  pin_prior_successes?: boolean;
  pinned_event_ids?: string[];
}

export interface Box2D {
  y0: number;
  x0: number;
  y1: number;
  x1: number;
}

export interface BudgetFrontierPoint {
  extra_copies: number;
  extra_area_mm2: number;
  achieved_joint_fraction: number;
  achieved_outgoing_fraction: number;
  solver_status: SolverProofStatus;
  selected_cells?: string[];
  delta?: DesignDelta | null;
}

export interface BudgetRequest {
  revision: SourceRevision;
  geometry: StripGeometry;
  instances?: Instance[];
  process_profile: ProcessProfile;
  plan: AuditPlan;
  audit_digest: string;
  target_joint_fraction: number;
  max_extra_copies?: number;
  allow_relocation?: boolean;
}

export interface BudgetResponse {
  scarcity_bound: ScarcityBound;
  frontier?: BudgetFrontierPoint[];
  assumptions?: string[];
  diagnostic_message: string;
}

export interface CellGeometry {
  cell_id: string;
  row?: number | null;
  col?: number | null;
  polygon: Polygon2D;
  pocket_keep_out?: Polygon2D | null;
  label?: string | null;
}

export interface ComponentOutcome {
  component_id: string;
  role: ComponentRole;
  cell_ids: string[];
  field_outcomes: FieldOutcome[];
  status: ComponentStatus;
}

export type ComponentRole = "intact" | "outgoing" | "stock";

export type ComponentStatus = "COMPLETE" | "FAILED_MISSING" | "UNRESOLVED_UNKNOWN";

export interface DesignDelta {
  candidate_id: string;
  baseline_id: string;
  outgoing_lost_ids?: string[];
  outgoing_gained_ids?: string[];
  joint_lost_ids?: string[];
  joint_gained_ids?: string[];
  extra_copies_by_field?: Record<string, number>;
  extra_area_by_layer_mm2?: Record<string, number>;
  accepted_under_floors?: boolean;
  rejection_reasons?: string[];
}

export interface DesignSnapshot {
  design_label: string;
  revision: SourceRevision;
  geometry: StripGeometry;
  instances?: Instance[];
  process_profile?: ProcessProfile | null;
}

export interface EventOutcome {
  event_id: string;
  scenario_id: string;
  outgoing_cells: string[];
  outgoing: ComponentOutcome;
  stock_components?: ComponentOutcome[];
  outgoing_passes: boolean;
  stock_passes?: boolean | null;
  joint_passes: boolean;
  incomplete_stock_units?: number;
}

export type EvidenceLevel = "photo_audit" | "design_simulation" | "engineering_evaluation";

export type ExecutionMode = "auto" | "exhaustive" | "streamed" | "rectangular" | "sampled";

export interface ExportRestrictions {
  non_regulatory_audit_only?: true;
  permits_pack_release?: false;
  permits_clinical_advice?: false;
  withheld_operations?: string[];
  disclaimer?: string;
}

export interface ExtractRequest {
  design_id: string;
  product_id: string;
  source_authorized?: boolean;
  source_permission?: string;
  image_base64?: string | null;
  mime_type?: "image/jpeg" | "image/png";
  view_id?: string;
  view_transform?: Transform2D;
  allow_fallback_neon?: boolean;
}

export interface ExtractResponse {
  revision: SourceRevision;
  instances?: Instance[];
  model_used: string;
  fallback_triggered?: boolean;
  unresolved_issues?: string[];
  manual_review_required?: boolean;
}

export interface FieldOutcome {
  field: FieldType;
  state: FieldOutcomeState;
  retained_instance_id?: string | null;
  missing_reason?: MissingReason | null;
  note?: string | null;
}

export type FieldOutcomeState = "PRESERVED" | "MISSING" | "UNKNOWN";

export type FieldType = "NAME" | "STRENGTH" | "BATCH" | "EXPIRY";

export interface GridShape {
  rows: number;
  cols: number;
}

export interface HealthResponse {
  status?: "ok" | "degraded";
  version?: string;
  ready?: boolean;
}

export interface InputDigests {
  revision_digest: string;
  geometry_digest: string;
  profile_digest?: string | null;
  plan_digest: string;
}

export interface Instance {
  instance_id: string;
  type: FieldType;
  raw?: string | null;
  approved_value_ref?: string | null;
  semantic_group?: string | null;
  polygon: Polygon2D;
  raw_box_2d?: Box2D | null;
  view_id?: string;
  layer?: LayerType;
  permission?: PlacementPermission;
  crop_ref?: string | null;
  observation_state?: ObservationState;
  review_state?: ReviewState;
  issue?: string | null;
  reason?: string | null;
  original_raw?: string | null;
  cell_hint?: string | null;
}

export interface JointScenario {
  scenario_id: string;
  artwork_dx?: number;
  artwork_dy?: number;
  coder_dx?: number;
  coder_dy?: number;
  coder_relative_to_foil?: boolean;
  seam_loss_band?: number;
  phase_offset?: number;
  is_nominal?: boolean;
}

export interface LayerOffsetSpec {
  layer: LayerType;
  relative_to?: "tooling" | "foil";
  dx_offsets?: number[];
  dy_offsets?: number[];
  unit?: "mm" | "um";
}

export type LayerType = "registered_artwork" | "variable_coder" | "repeating_foil" | "protected_fixture";

export type MissingReason = "absent_on_source" | "truncated_on_source" | "outside" | "severed" | "within_loss_band";

export type ObjectiveMode = "stable_joint" | "stable_outgoing" | "small_quantities" | "weakest_size" | "worst_scenario" | "minimum_budget";

export type ObservationState = "visible" | "unreadable" | "partial" | "absent";

export interface OptimizeRequest {
  revision: SourceRevision;
  geometry: StripGeometry;
  instances?: Instance[];
  process_profile: ProcessProfile;
  plan: AuditPlan;
  audit_digest: string;
  objective_override?: ObjectiveMode | null;
  allow_relocation?: boolean;
}

export interface OptimizeResponse {
  solver_status: SolverProofStatus;
  elapsed_s: number;
  independent_check_passed: boolean;
  scarcity_bound?: ScarcityBound | null;
  selected_instances?: Instance[];
  delta?: DesignDelta | null;
  bundle?: ResultBundle | null;
  failure_reason?: string | null;
}

export type PlacementPermission = "locked" | "restricted" | "movable";

export interface Point2D {
  x: number;
  y: number;
}

export interface Polygon2D {
  points: Point2D[];
}

export type PopulationProfile = "rectangular" | "all_connected" | "connected_stock" | "observed" | "custom";

export interface PopulationSummary {
  profile: PopulationProfile;
  total_events: number;
  outgoing_successes: number;
  joint_successes: number;
  pair_successes?: number | null;
  pair_total?: number | null;
  singleton_successes?: number | null;
  singleton_total?: number | null;
  outgoing_metrics: RobustnessMetrics;
  joint_metrics: RobustnessMetrics;
  unknown_field_rate?: number;
  sampled?: boolean;
}

export interface ProcessProfile {
  profile_id: string;
  source: string;
  unit?: "mm" | "um";
  layer_offsets?: LayerOffsetSpec[];
  printable_masks?: Record<string, Polygon2D[]>;
  reserved_fixtures?: Polygon2D[];
  text_templates?: TextTemplate[];
  anchors?: AnchorSite[];
  repetition_bounds?: RepetitionBounds[];
  clearance_um?: number;
  area_limits_mm2?: Record<string, number>;
  repeat_pitch_mm?: number | null;
}

export interface RepetitionBounds {
  field: FieldType;
  min_copies?: number;
  max_copies: number;
}

export interface ReplayRequest {
  revision: SourceRevision;
  geometry: StripGeometry;
  instances?: Instance[];
  plan: AuditPlan;
  traces: ReplayTraceSpec[];
}

export interface ReplayResponse {
  revision_digest: string;
  results: ReplayTraceResult[];
}

export interface ReplayStep {
  step_index: number;
  parent_component_cells: string[];
  outgoing_cells: string[];
  outgoing_complete: boolean;
  remaining_stock_groups?: string[][];
  stock_complete?: boolean | null;
  incomplete_stock_units?: number;
  total_stock_units?: number;
}

export interface ReplayStepSpec {
  parent_component_cells: string[];
  outgoing_cells: string[];
}

export interface ReplayTraceResult {
  trace_id: string;
  scenario_id?: string;
  steps: ReplayStep[];
  complete_issues: number;
  total_issues: number;
  joint_proper_splits: number;
  total_proper_splits: number;
  first_stock_failure_step?: number | null;
  peak_incomplete_stock_units: number;
  first_blocked_request_step?: number | null;
}

export interface ReplayTraceSpec {
  trace_id: string;
  steps: ReplayStepSpec[];
}

export interface ResultBundle {
  bundle_id: string;
  input_digests: InputDigests;
  evidence_level: EvidenceLevel;
  execution_mode_used?: ExecutionMode;
  population_summary?: Record<string, PopulationSummary>;
  intact_control?: ComponentOutcome | null;
  sample_events?: EventOutcome[];
  triage_queue?: TriageItem[];
  scarcity_bound?: ScarcityBound | null;
  solver_proof_status?: SolverProofStatus | null;
  solver_elapsed_s?: number | null;
  independent_check_passed?: boolean;
  deltas?: DesignDelta[];
  replay_results?: ReplayTraceResult[];
  visual_test_results?: VisualTrialResult[];
  failures?: string[];
  export_restrictions?: ExportRestrictions;
}

export type ReviewState = "unreviewed" | "confirmed" | "edited" | "rejected" | "blocked_conflict";

export interface RobustnessMetrics {
  mean: number;
  worst: number;
  stable: number;
  nominal?: number | null;
}

export interface ScarcityBound {
  max_joint_events_by_count: number;
  total_events: number;
  count_ceiling_fraction: number;
  bipartite_upper_bound?: number | null;
  rules_out_target?: boolean;
  explanation: string;
}

export interface SeamPolyline {
  seam_id: string;
  cell_a: string;
  cell_b: string;
  points: Point2D[];
  allowed?: boolean;
  exposed_access?: boolean;
  kerf_width?: number;
  uncertainty_band?: number;
}

export type SolverProofStatus = "OPTIMAL" | "FEASIBLE" | "INFEASIBLE" | "UNKNOWN" | "MODEL_INVALID";

export interface SourceRevision {
  revision_id: string;
  parent_revision_id?: string | null;
  design_id: string;
  product_id: string;
  source_permission: string;
  artifact_digest: string;
  side?: "foil_back" | "pocket_front" | "synthetic_flat";
  width: number;
  height: number;
  unit?: "mm" | "um" | "px" | "normalized";
  forward_transform?: Transform2D;
  inverse_transform?: Transform2D;
  scale_evidence: string;
  evidence_level?: EvidenceLevel;
  reviewer: string;
  timestamp?: string;
  model_provenance?: string | null;
  notes?: string | null;
}

export interface StripGeometry {
  geometry_id: string;
  unit?: "mm" | "um" | "px" | "normalized";
  oriented_outline: Polygon2D;
  grid_shape?: GridShape | null;
  cells: CellGeometry[];
  neighbor_pairs?: [string, string][];
  seam_polylines?: SeamPolyline[];
  path_policy?: string;
  default_loss_band?: number;
  pre_existing_edges?: string[];
}

export interface TextTemplate {
  template_id: string;
  fields: FieldType[];
  layer: LayerType;
  width: number;
  height: number;
  unit?: "mm" | "um";
  allocated_area_mm2: number;
  allowed_rotations_deg?: number[];
  mandatory_prefix?: string | null;
}

export interface Transform2D {
  matrix: number[];
}

export interface TriageItem {
  instance_id: string;
  priority_rank: number;
  is_blocker?: boolean;
  affects_protected_cases?: boolean;
  changed_field_events?: number;
  changed_joint_events?: number;
  linked_instance_ids?: string[];
  reason: string;
}

export interface ValidateRequest {
  revision: SourceRevision;
  geometry: StripGeometry;
  instances?: Instance[];
  process_profile?: ProcessProfile | null;
}

export interface ValidateResponse {
  valid: boolean;
  blockers?: string[];
  geometry_errors?: string[];
  scale_calibrated?: boolean;
  allowed_evidence_level: EvidenceLevel;
  permitted_operations?: string[];
  withheld_reasons?: Record<string, string>;
  revision_digest: string;
}

export type VisualRecognitionOutcome = "exact_localized" | "wrong" | "abstained" | "partial" | "missing";

export interface VisualTestRequest {
  revision: SourceRevision;
  geometry: StripGeometry;
  instances?: Instance[];
  event_ids: string[];
  conditions?: ("clean" | "blur" | "glare" | "perspective" | "combined")[];
  render_dpi?: number;
  seed?: number;
  model_id?: string;
}

export interface VisualTestResponse {
  revision_digest: string;
  trials?: VisualTrialResult[];
  matrix_counts?: Record<string, number>;
  total_model_calls?: number;
}

export interface VisualTrialResult {
  trial_id: string;
  event_id: string;
  piece_role: ComponentRole;
  condition?: string;
  model_id: string;
  geometry_complete: boolean;
  recognition_outcome: VisualRecognitionOutcome;
  transcribed_fields?: Record<string, string | null>;
  render_dpi?: number;
  seed?: number | null;
  interpretation: string;
}

export interface WorkloadLimits {
  max_cells_exhaustive?: number;
  max_events_interactive?: number;
  max_scenarios_interactive?: number;
  solver_time_limit_s?: number;
  memory_limit_mb?: number;
}
