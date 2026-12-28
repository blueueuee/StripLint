# StripLint — Research (`research.md`)

> Phase 1 of RPI (Research → Plan → Implement). Summarizes the constraints, architecture, benchmarks, and open questions from [StripLint_Technical_Report_v3.pdf](StripLint_Technical_Report_v3.pdf), [StripLint_Model_Strategy.md](StripLint_Model_Strategy.md), and [gemini_4_buildathon_playbook.md](gemini_4_buildathon_playbook.md).

## 1. Core Problem
When a patient or pharmacist separates pockets from a blister strip (default demo: `2×5` grid, cells `A–E` top, `F–J` bottom), critical identifying text can be lost on the **outgoing** portion or on one of the **remaining stock** pieces.

StripLint audits a design in 5 stages:
```
Acquire (Extract / Manual Import) → Confirm (Review & Revision) → Audit (Separate & Score) → Compare (Relocate / Budget) → Verify (Independent Recheck & Blind Visual Test)
```

## 2. Minimum Data Contract (Report p. 5)
All three workstreams connect through 6 typed records (JSON Schema / Pydantic):
1. `SourceRevision` — design/product IDs, image digest, side, dimensions, units, forward/inverse transforms, scale evidence, parent revision, evidence level (`photo_audit` | `design_simulation` | `engineering_evaluation`).
2. `Instance` — unique ID, field type (`NAME` | `STRENGTH` | `BATCH` | `EXPIRY`), verbatim text or `null`, polygon / normalized `box_2d`, layer, crop ref, observation state, review state, issue flag.
3. `StripGeometry` — oriented outline, cell polygons (`A–J`), pocket keep-outs, neighbor pairs, seam polylines, loss bands.
4. `ProcessProfile` — layer transforms (registered artwork vs. independent coder), masks, reserved fixtures, repeat bounds, clearances, area allowances.
5. `AuditPlan` — required fields, frozen event IDs, weights, joint scenarios, protected baseline floors, objective mode, target fractions.
6. `ResultBundle` — input digests, per-component field outcomes (`PRESERVED` / `MISSING` / `UNKNOWN`), witnesses, failures, solver proof status (`OPTIMAL` / `FEASIBLE` / `INFEASIBLE` / `UNKNOWN` / `MODEL_INVALID`), deltas, export restrictions.

## 3. Proposed Service API (Report p. 23)
| Endpoint | Owner | Purpose |
|---|---|---|
| `POST /extract` | Pratham + Kesav | Image → `gemini-helium` → validate → optional `gemini-4-neon` retry → draft `Instance[]` + crop refs + issues. |
| `POST /validate` | Shanmukh + Pratham | Validate `SourceRevision` + `ProcessProfile`, return blockers, scale status, evidence level, revision digest. |
| `POST /audit` | Shanmukh | Deterministic separation (rectangular / connected / connected-stock) + joint scenarios + review triage priorities. |
| `POST /replay` | Shanmukh | Sequential multi-step dispensing trace (e.g., `2/3/5`, `ABC → FG → DEIJ → H`), dead-end detection, peak incomplete units. |
| `POST /optimize` | Shanmukh | Constrained placement search (exhaustive for small `2×5` / OR-Tools CP-SAT for field-level templates) with baseline floors preserved. |
| `POST /budget` | Shanmukh | Inverse problem: minimum extra copies/area to reach target % with scarcity/bipartite bounds. |
| `POST /visual-test` | Pratham | Blind Gemini recognition on isolated rendered piece fragments (kept strictly separate from geometric scoring). |
| `GET /health` & Export | Kesav | Readiness check + reproducible JSON/PDF decision bundle export. |

## 4. Exact Reference Fixtures to Lock Down First
From Technical Report pp. 10, 12, 14, 15, 25–28:
- **Grid counts (`2×5`):** `44` rectangles, `274` connected proper sets, `90` connected-stock events, `1,023` nonempty masks, `13` pairs, `10` singletons.
- **Exact packet ceilings (`1..10` packets):**
  - 1 pkt: Rect `17/44`, Pair `3/13`, Outgoing `184/274`, Joint `0/274`
  - 2 pkt: Rect `27/44`, Pair `6/13`, Outgoing `248/274`, Joint `50/274` (`DG`)
  - 3 pkt: Rect `33/44`, Pair `9/13`, Outgoing `261/274`, Joint `126/274` (`AEH`)
  - 4 pkt: Rect `36/44`, Pair `11/13`, Outgoing `265/274`, Joint `166/274` (`BEFI`)
  - 6 pkt: Rect `40/44` (90.9% — min for 90% rect), Joint `228/274`
  - 8 pkt: Joint `251/274` (91.6% — min for 90% joint)
- **Sequential replay (`CG` baseline):** `ABC` (pass, `C`; stock `0/7`) → `FG` (pass, `G`; stock `5/5` fail) → `DEIJ` (fail; stock `1/1` fail) → `H` (fail; empty). Peak incomplete units = `5` (do not double-count `H`).
- **One-copy scarcity bound:** Any unique expiry field forces `0` joint successes on proper splits.
- **Baseline comparisons:** `CG` (`247/48`), `CH` (`248/50`, pair loss), `DG` (`238/50`, outgoing loss), `CGJ` (`258/106`), `BEG` (`250/114`).

## 5. Key Technical Risks
1. **API quota / model ID mismatch:** Verify actual event-provided Gemini API key access to `gemini-helium` and `gemini-4-neon` before committing defaults (Pro UI quota ≠ API quota).
2. **Coordinate mismatch (image ↔ SVG ↔ Python):** Normalize Gemini `box_2d` `[y0, x0, y1, x1]` in `0..1000` with explicit inverse transform, undo padding/crops, and keep raw coordinates.
3. **LLM hallucination on extraction:** Mitigate with strict JSON schema validation, 1 corrective retry with `gemini-4-neon`, explicit `UNKNOWN` state, and zero geometry credit for unverified guesses.
4. **Scope creep before end-to-end demo:** Report p. 31 recommends locking the **5-stage `2×5` demo** first (Capture → Separate → Stress → Decide → Verify) before 3D polish, larger `3×5` grids, or continuous repeating foil.

## 6. Locked Decisions (from `/grill-me`)
- **Q1 (API & Keys):** Both `gemini-helium` and `gemini-4-neon` are live on our event key — route `gemini-helium` first, `gemini-4-neon` retry on validation failure.
- **Q2 (Demo Images):** Generate synthetic `2×5` blister-strip images in Python first (clean, glare, blur, rotated) for exact ground truth and zero privacy risk; also support authorized physical blister-strip captures in a clearly separated observational arm.
- **Q3 (Frontend Scope):** Left open to **Kesav** (suggested default: 2D interactive SVG overlays for exact inspection/triage, optional lightweight 3D flip/preview card — all driven by the shared `shared/schemas/` contract).
- **Q4 (Deploy Target):** Local-first demo first (FastAPI + Vite), then deploy a single container to Cloud Run at **CP4**.
- **Q5 (Repo Docs Privacy):** Commit `AGENTS.md`, RPI docs (`research.md`, `plan.md`, `progress.md`), and `.agents/skills/`; keep `StripLint_Technical_Report_v3.pdf` and `gemini_4_buildathon_playbook.md` local in `.gitignore`.
- **Q6 (Toolchain):** Python with **`uv`** + FastAPI + Pydantic v2 + OR-Tools + Shapely + OpenCV; Frontend with **Vite + React + TypeScript + Tailwind**.
