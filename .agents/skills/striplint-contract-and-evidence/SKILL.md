---
name: striplint-contract-and-evidence
description: >-
  Use whenever creating or editing shared Pydantic/TypeScript schemas, FastAPI
  endpoint contracts, revision-control logic, export bundles, or evidence-level
  gating in StripLint. Enforces the 6-record data contract, immutable revisions,
  three-state field semantics (PRESERVED/MISSING/UNKNOWN), and regulatory safety
  boundaries from StripLint_Technical_Report_v3.pdf.
---

# StripLint Data Contract & Evidence Boundaries

Use this skill for all shared-seam work (`shared/schemas/`, `backend/api/`, cross-team handoffs `CP0–CP4`, and export bundles). See [references/data-contract.md](./references/data-contract.md) for the full field-by-field record table and API contract.

## Hard Invariants

1. **Four required fields:** `NAME`, `STRENGTH`, `BATCH`, `EXPIRY`. Never award human-readable text credit to a GS1 DataMatrix or barcode.
2. **Strict three-state field outcomes:** Every evaluated field on every component is strictly one of:
   - `PRESERVED` — complete verified occurrence with approved meaning, units/prefixes, and context survives intact; linked to retained `Instance.id`.
   - `MISSING` — region inventory is confirmed complete and no credible interpretation retains a full field; must record reason (`absent_on_source`, `truncated_on_source`, `outside`, `severed`, or `within_loss_band`).
   - `UNKNOWN` — unverified/ambiguous mark, unreadable glare/crop, missing inventory check, or uncertain transform; **earns zero success credit**.
3. **Component status rule:**
   - Complete iff all 4 required fields are `PRESERVED`.
   - Definite failure if any field is `MISSING`; otherwise unresolved if any field is `UNKNOWN`.
   - Always retain all 4 individual field states even when one field already fails.
   - Contradictions in product, strength, lot, or expiry **block** definitive comparison until reconciled.
4. **Immutable revisions:** Any reviewer edit creates a new `SourceRevision` with `parent_revision_id` and canonical content digest, and **invalidates** all downstream masks, events, scores, optimization candidates, and blind visual trials.
5. **Freeze before comparing:** Event list `E`, joint scenarios `U`, weights `w`, and baseline floors must be frozen by digest before optimization. Reject stale digests or incompatible plans with a validation error (distinct from `INFEASIBLE` or timeout).
6. **Evidence level gating (display on screen and in every export):**
   - `photo_audit` — geometry/field loss on normalized coords; **withhold** process relocation/budget recommendations.
   - `design_simulation` — declared dimensions/assumptions; mark hypothetical comparisons as illustrative and keep assumptions visible.
   - `engineering_evaluation` — calibrated artwork + confirmed master text + measured line profile + reviewer confirmation.
7. **Safety & legal boundary:** Never emit claims of regulatory approval, clinical/medical advice, stability/seal assurance, or manufacturing pack release.

## Shared-Seam Coordination Protocol

- `shared/schemas/` is the single source of truth for Shanmukh (`backend/engine/`), Pratham (`backend/vision/`), and Kesav (`backend/api/`, `frontend/`).
- Export OpenAPI JSON and TypeScript types whenever `shared/schemas/models.py` changes.
- Verify that an exported `ResultBundle` replays identically from authorized records without calling any LLM.
