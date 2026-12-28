# StripLint Data Contract & Service Endpoints Reference

Distilled from `StripLint_Technical_Report_v3.pdf` (pp. 5, 23–24, 30, 32).

## Six Required Typed Records

| Record | Mandatory Contents & Integrity Checks |
| :--- | :--- |
| `SourceRevision` | `revision_id`, `parent_revision_id`, `design_id`, `product_id`, `source_permission`, `artifact_digest` (SHA-256), `side`, `dimensions`, `unit`, `forward_transform`, `inverse_transform`, `scale_evidence`, `evidence_level` (`photo_audit` \| `design_simulation` \| `engineering_evaluation`), `reviewer`, `timestamp` |
| `Instance` | `instance_id` (server-assigned immutable), `type` (`NAME` \| `STRENGTH` \| `BATCH` \| `EXPIRY`), `raw` (`str \| None`), `approved_value_ref`, `semantic_group`, `polygon` (rectified coords), `raw_box_2d`, `layer`, `crop_ref`, `observation_state`, `review_state`, `issue`, `reason`. Preserve every physical repeat and original observation even after edit. |
| `StripGeometry` | `oriented_outline`, `cells` (full cell polygons including inter-pocket foil, labeled `A–J` on `2×5`), `pocket_keep_outs`, `neighbor_pairs` (positive-length shared edge only), `seam_polylines`, `path_policy`, `loss_bands`, `pre_existing_edges` |
| `ProcessProfile` | `profile_id`, `layer_transforms` (registered static artwork vs. independent coder), `printable_masks`, `reserved_fixtures` (locked warnings/barcodes/quiet zones), `text_templates`, `approved_variants`, `anchors`, `repetition_bounds`, `clearance_um`, `area_limits`, `source`, `units` |
| `AuditPlan` | `plan_id`, `required_fields`, `event_ids` (frozen manifest), `trace_ids`, `weights`, `joint_scenarios`, `protected_cases`, `targets`, `limits` (time/memory), `sampling_protocol`, `objective_order`, `versions` |
| `ResultBundle` | `bundle_digest`, `input_digests` (revision, profile, plan), `evidence_level`, `component_outcomes`, `witnesses`, `failures`, `solver_proof_status` (`OPTIMAL` \| `FEASIBLE` \| `INFEASIBLE` \| `UNKNOWN` \| `MODEL_INVALID`), `bounds`, `independent_check_passed`, `visual_test_results`, `deltas` (lost & gained event IDs), `export_restrictions` |

## Eight FastAPI Service Endpoints

| Route | Request / Responsibility | Key Failure Rules |
| :--- | :--- | :--- |
| `POST /extract` | Authorized bounded JPEG/PNG + view transform → draft `Instance[]`, crop refs, model provenance (`gemini-helium` / `gemini-4-neon`), unresolved issues. | Manual import bypasses this route. Blocked/unauthorized upload never reaches model API. |
| `POST /validate` | `SourceRevision` + `ProcessProfile` → blockers, scale status, geometry errors, allowed `evidence_level`, `revision_digest`. | Reject ambiguous flip, nonplanarity, conflicting master lot/strength, or invalid polygon topology. |
| `POST /audit` | Confirmed revision (or labeled preliminary draft) + frozen `AuditPlan` → event manifest, exclusions, component witnesses, Stable/Worst/Mean metrics, review triage priorities. | Reject stale revision digests; keep all scenarios even on collision. |
| `POST /replay` | Revision + frozen trace manifest (e.g. `2/3/5`, `ABC→FG→DEIJ→H`) → state transitions, retained stock, dead ends, first stock failure, peak incomplete units. | Never rejoin pieces or double-count incomplete units. |
| `POST /optimize` | Confirmed revision + `audit_digest` + candidate rules + baseline floors + objective + resource caps → verified placements, deltas, solver status, elapsed time. | Run scarcity bound first; independently re-evaluate winner before returning. |
| `POST /budget` | Same + target fractions + authorized resource ranges → copy/matching bounds, nondominated candidate frontier, assumptions, infeasibility diagnostics. | Distinguish copy shortage vs. blocked sites vs. search limit. |
| `POST /visual-test` | Approved paired render manifest + fixed blind protocol → per-trial outputs, costs, 2×2 geometry-vs-recognition matrix. | Reference answers stay strictly separated from model prompts. |
| `GET /health` & Export | Readiness/version only (`/health`); portable JSON + reviewer PDF export from the exact verified `ResultBundle`. | No API keys, host file paths, or patient data in logs or exports. |
