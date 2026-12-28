# StripLint — Plan & Team Orchestration (`plan.md`)

> Phase 2 of RPI (Research → Plan → Implement). **Locked via `/grill-me` — ready for CP0 (`shared/schemas/`).**

## 0. Locked Stack & Decisions
- **Backend:** Python (`uv`), FastAPI, Pydantic v2, Google OR-Tools CP-SAT, Shapely, OpenCV, `google-genai` (`gemini-helium` → `gemini-4-neon` retry)
- **Frontend:** Vite, React, TypeScript, Tailwind CSS — UI layout/3D choices owned by **Kesav** (suggested: 2D SVG overlays + optional lightweight 3D flip/preview card)
- **Data:** Synthetic `2×5` strips generated in Python (clean, glare, blur, rotated) as the exact `pytest` oracle and fast demo fixture + authorized physical strips in a separate observational arm. All schemas, vision prompts, and engine code stay **grid-agnostic** (arbitrary `r × c` / cell graph, zero hardcoded `10` cells or `A–J`), with automatic mode routing (`exhaustive` / `streamed` / `rectangular` / `sampled`).
- **Deploy:** Local-first (`FastAPI` + `Vite`) → single-container Cloud Run deploy at **CP4**
- **Repo Privacy:** Commit `AGENTS.md`, RPI docs, `.agents/skills/`; keep `StripLint_Technical_Report_v3.pdf` and `gemini_4_buildathon_playbook.md` ignored in `.gitignore`

## 1. Proposed Repository Layout (Conflict-Free Ownership)
```text
StripLint/
├── AGENTS.md                        # Always-on context & invariants (shared)
├── research.md / plan.md / progress.md
├── shared/
│   └── schemas/                     # SHARED CONTRACT (Pydantic + exported JSON Schema / TS types)
│       ├── models.py                # SourceRevision, Instance, StripGeometry, ProcessProfile, AuditPlan, ResultBundle
│       └── fixtures/                # Canonical 2x5 JSON fixtures (CG, CH, DG, CGJ, BEG, synthetic strip)
├── backend/
│   ├── api/                         # [Kesav] FastAPI routes, CORS, error handling, health/export
│   ├── engine/                      # [Shanmukh] Deterministic geometry, separation, replay, CP-SAT, budget bounds
│   └── vision/                      # [Pratham] Gemini extraction (helium→neon), OpenCV rectification, validation, blind test
├── frontend/                        # [Kesav] React + Vite + SVG overlay reviewer UI
├── tests/
│   ├── engine/                      # [Shanmukh] Exact report fixture tests (pp. 10, 14, 22, 25–28)
│   └── vision/                      # [Pratham] Schema, box_2d transform, failure-handling & prompt eval tests
├── deploy/                          # [Kesav] Dockerfile, Cloud Run config, .env.example
└── docs/                            # (Optional) move PDF/playbook/strategy here later
```

## 2. The Golden Coordination Rule: Contract-First Parallelism
Because there are 3 developers working simultaneously, **nobody waits on live integration**:
1. **Step 0 (All 3 together — 30 min):** Freeze `shared/schemas/models.py` + mock JSON fixtures matching the `2×5` `CG` / `CGJ` / `BEG` examples. Export OpenAPI / TypeScript types for Kesav.
2. **Parallel Track (Core Sprint):**
   - **Shanmukh** builds `backend/engine/` purely against `shared/schemas/` + `tests/engine/`.
   - **Pratham** builds `backend/vision/` purely against `shared/schemas/` + `tests/vision/` + synthetic strip images.
   - **Kesav** builds `frontend/` + `backend/api/` stubs against the **mock JSON fixtures** first, so the UI is clickable and testable from Hour 1.
3. **Vertical Slice Checkpoints (Swap mocks for real modules one seam at a time):**
   - **CP1:** `POST /audit` wired to Shanmukh's real engine (UI renders `CG` / `CGJ` / `BEG` + `44/274/90` live).
   - **CP2:** `POST /extract` wired to Pratham's real Gemini pipeline (UI shows `PRESERVED` / `MISSING` / `UNKNOWN` boxes + `gemini-helium` vs `gemini-4-neon` provenance badge).
   - **CP3:** `POST /optimize` + `POST /budget` + `POST /replay` wired end-to-end.
   - **CP4:** Independent verifier check + `POST /visual-test` (blind fragment check) + export bundle + Cloud Run deploy.

## 3. Team Work Split & Model Orchestration

| Member | Owns | Deliverables (MVP 5-Stage Demo) | Antigravity Model & Mode |
|---|---|---|---|
| **Shanmukh** *(Core Algos)* | `backend/engine/`, `tests/engine/` | 1. Cell/seam topology & mask generators (`rect=44`, `conn=274`, `conn_stock=90`)<br>2. Polygon containment & 3-state field scorer (`PRESERVED`/`MISSING`/`UNKNOWN`)<br>3. Joint scenario robustness (Stable / Worst / Mean)<br>4. Sequential replay (`ABC→FG→DEIJ→H`)<br>5. Scarcity bounds + greedy/exhaustive + OR-Tools CP-SAT<br>6. Independent reference verifier | **Carbon** (`high`) for algo design, edge cases & CP-SAT proofs; **Neon** for implementation; **Helium** for exhaustive unit tests. |
| **Pratham** *(AI & CV)* | `backend/vision/`, `tests/vision/` | 1. OpenCV 4-point planar rectification + crop/pad inverse transform<br>2. Strict `box_2d` `[y0,x0,y1,x1]` → polygon validator<br>3. `gemini-helium` first-pass extractor + Pydantic validator + `gemini-4-neon` fallback retry<br>4. Synthetic test-strip generator (clean, glare, blur, rotated)<br>5. Blind visual fragment evaluator (`POST /visual-test`) | **Neon** (`high`) for Gemini `google-genai` pipeline & OpenCV; **Carbon** (`high`) for tricky glare/geometry bugs; **Helium** for test fixtures. |
| **Kesav** *(Frontend, API & Deploy)* | `frontend/`, `backend/api/`, `deploy/` | 1. FastAPI wrapper + OpenAPI export + file upload validation (JPEG/PNG only)<br>2. React + SVG overlay review canvas (source ↔ overlay toggle, hover highlights, `PRESERVED`/`MISSING`/`UNKNOWN`)<br>3. Comparison dashboard (`CG` vs `CH` vs `DG` vs `CGJ` vs `BEG` deltas, lost/gained IDs)<br>4. Triage queue + Replay stepper + JSON/PDF export<br>5. Cloud Run deploy + `.env.example` | **Orchestrator** (**Neon** plans, **Helium** builds UI/CSS fast); **Hydrogen** for boilerplate/docs. |

### Shared Quality Gate (Optional Cross-Review)
- Use **Claude Opus 5.5 (Thinking)** or **Carbon** for independent PR review on `shared/schemas/` changes and final verification against Technical Report p. 22.

## 4. Recommended Git Workflow (3 People, Zero Collisions)
- **Branches:**
  - `main` — always runnable (protected by acceptance tests).
  - `feat/engine-*` (Shanmukh), `feat/vision-*` (Pratham), `feat/ui-*` / `feat/api-*` (Kesav).
- **Sync Rhythm:**
  - Commit small PRs touching only your own directory.
  - Any edit to `shared/schemas/` gets a quick ping + pull/rebase by the other two before continuing.
  - Keep a single `progress.md` entry per completed checkpoint so everyone's Antigravity session sees current repo state immediately.

## 5. End-to-End Workspace Skills (`.agents/skills/`) & Antigravity Commands
All project skills are committed inside `.agents/skills/` so Shanmukh, Kesav, and Pratham get the exact same skill suite on `git clone`:

| Workflow Stage | Owner | Skill(s) / Commands | Source |
| :--- | :--- | :--- | :--- |
| **Spec & Architecture** | All 3 | `/grill-me`, `/plan`, `architect`, `striplint-contract-and-evidence` | Built-in + `backnotprop/pstack` + Custom |
| **Core Algos & CP-SAT** | Shanmukh | `striplint-geometry-and-cpsat`, `test-driven-development`, `systematic-debugging` | Custom + `obra/superpowers` |
| **Vision & Blind Eval** | Pratham | `gemini-api-dev`, `striplint-vision-and-blind-eval`, `security-and-hardening` | `google-gemini/gemini-skills` + Custom + `addyosmani/agent-skills` |
| **FastAPI Backend** | Kesav | `fastapi`, `striplint-contract-and-evidence`, `security-and-hardening` | `fastapi/fastapi` + Custom + `addyosmani/agent-skills` |
| **React + SVG UI** | Kesav | `striplint-review-ui`, `vercel-react-best-practices`, `web-design-guidelines`, `cook-mode`, `good-cop-bad-cop` (+ global `ui-ux-pro-max` / `ui-styling`) | Custom + `vercel-labs/agent-skills` + `lucifertrj/xqcstack` |
| **Review, Proof & Demo** | All 3 | `code-review-and-quality`, `verification-before-completion`, `unslop` | `addyosmani/agent-skills` + `obra/superpowers` + `backnotprop/pstack` |
| **Cloud Run Deploy** | Kesav | `cloud-run-basics` (+ global `gcloud`, `google-cloud-recipe-auth`) | `google/skills` |
| **Session Hygiene** | All 3 | `/swarm` (parallel workers), `/compact` (long threads), `/learn` (save new team rules) | Built-in Antigravity |

## 6. MVP Acceptance Checklist (Report p. 31)
- [ ] **Stage 1 Capture:** Live `gemini-helium` extraction (+ `gemini-4-neon` retry demo) on an unseen synthetic image; unresolved crop stays `UNKNOWN`; edit creates new revision and invalidates prior scores.
- [ ] **Stage 2 Separate:** Reproduce exact `44` / `274` / `90` counts; show `CH` splitting stock into two pieces (`ABFG`, `DEIJ`).
- [ ] **Stage 3 Stress:** Registered layer + coder drift scenario; verify `Stable ≤ Worst ≤ Mean`.
- [ ] **Stage 4 Decide:** 1-copy expiry forces budget route; `CG` wins at 2 packets; `CGJ` meets 35% under pinned successes; `BEG` wins under aggregate floors.
- [ ] **Stage 5 Verify:** Independent evaluator confirms `BEG` and rejects a tampered witness; reproducible JSON bundle exported.
