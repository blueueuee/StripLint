# StripLint — Progress Log (`progress.md`)

> Checkpoint file for **Shanmukh, Kesav, and Pratham**. Update this after every milestone so teammates and fresh agent sessions (after `/compact`) always know the current state.

## Current Phase
**CP0 Complete (`shared/schemas/` frozen & verified) → Ready for Parallel Feature Branches (CP1 / CP2)**

## Completed
- [x] Connected `c:\Projects\StripLint` to `https://github.com/prathamrevanna-arch/StripLint.git` (`main`).
- [x] Reviewed [StripLint_Technical_Report_v3.pdf](StripLint_Technical_Report_v3.pdf), [StripLint_Model_Strategy.md](StripLint_Model_Strategy.md), and [gemini_4_buildathon_playbook.md](gemini_4_buildathon_playbook.md).
- [x] Created [AGENTS.md](AGENTS.md), [.gitignore](.gitignore), [research.md](research.md), [plan.md](plan.md), and `progress.md`.
- [x] Installed vetted end-to-end workspace skills in `.agents/skills/` (from Google, FastAPI, Vercel, Superpowers, Addy Osmani, pstack, xqcstack) and authored 4 custom StripLint domain skills.
- [x] Locked **Q1–Q6** via `/grill-me` (live `gemini-helium`→`gemini-4-neon`, synthetic + physical strip testing, frontend UI left to Kesav, local-first→Cloud Run CP4, PDF/playbook gitignored, `uv`+FastAPI+Pydantic v2+OR-Tools+Shapely+OpenCV / Vite+React+TS+Tailwind).
- [x] **CP0 Complete:** Initialized `uv` workspace (`pyproject.toml`, `.env.example`), implemented grid-agnostic `shared/schemas/` (6 core records, 8 FastAPI request/response contracts, canonical SHA-256 digests, 3-state field & evidence-level invariants), exported `striplint.schema.json` + `striplint.d.ts`, generated canonical `2×5` fixtures (`CG`, `CGJ`, `BEG`, `mock_audit_cg_bundle.json`), and verified with `ruff` + `pytest`.
- [x] **CP2 Vision Subsystem Complete & Hardened (`feat/gemini-perception`, Pratham):**
  - Implemented `backend/vision/` (`errors.py`, `config.py`, `types.py`, `synthetic.py`, `ingestion.py`, `geometry.py`, `prompts.py`, `client.py`, `router.py`, `validation.py`, `evaluation.py`, `service.py`, `__init__.py`) and `tests/vision/` without touching `shared/schemas/**` or teammate directories.
  - **CP2 Hardening (Corrections A–C):** Text-only alpha-mask glyph ground truth (`clean_glyph_polygon_px`, `rendered_glyph_polygon_px`, `rendered_glyph_box_2d`, `visible_glyph_polygon_px`, `glyph_occlusion_fraction`) + `manifest.image_digest`; dual `slot`/`glyph`/`visible_glyph` evaluation at primary `IoU=0.50` + sensitivity sweep; disjoint `dev`/`held_out` split families & seed namespaces + 3-arm deconfounding (`helium_only`, `helium_plus_neon`, `helium_plus_neon_plus_crop`); runtime `VisionConfig.from_env(load_dotenv_file=False)` inside `VisionService()`, fail-closed bool parsing, and repo-root-only `load_local_env()`.
  - **Offline verification & independent Carbon review:** First Carbon audit flagged 18 defects (`C1–C3`, `R1–R6.3`, `O1–O2`), all fixed with TDD regression tests. Second Carbon hardening audit returned `APPROVE` (0 Critical, 0 Required). `282/282` vision tests + `24/24` CP0 schema tests (`306/306` total), `ruff check` & `ruff format --check` clean on all 21 files.
  - **Live Gemini smoke & offline re-scoring (4/4 initial synthetic calls):** `gemini-helium` and `gemini-4-neon` verified via `google-genai 3.12.0` Interactions API (`store=False`, zero tools, `automatic_continuation=False`, `retry_options.attempts=1`). Re-scoring prior verbatim `gemini-helium` outputs (exact SHA-256 match, 0 new calls) against glyph GT at primary `IoU=0.50`: `CG` clean `slot F1=0.000` → **`glyph F1=1.000, exact=1.000, e2e=1.000, mean_iou=0.8287`**; `CG` glare `slot F1=0.250` → **`glyph F1=1.000, exact=1.000, e2e=1.000, mean_iou=0.7700`**. (Call 2 & Call 4 raw Neon box arrays were not persisted verbatim; marked unavailable for re-scoring.)
  - **Still pending for team CP2:** Kesav wiring `backend/api/` `POST /extract` to `backend.vision.service.extract` and end-to-end HTTP testing. CP4 blind visual evaluation proceeds next after merging `origin/main` (Shanmukh's engine `d7c91a3`).

## Next Steps
- [ ] Commit & push **CP0** to `main` so Kesav & Pratham can rebase/pull the frozen contract.
- [ ] Split into parallel feature branches:
  - **Shanmukh:** `feat/engine-topology` → `backend/engine/` (`CP1`)
  - **Pratham:** `feat/gemini-perception` — **Vision implementation complete & verified** (pending PR/handoff to Kesav for `POST /extract` wiring)
  - **Kesav:** `feat/ui-review` / `feat/api-core` → `backend/api/` + `frontend/` (using `shared/schemas/fixtures/` & `striplint.d.ts` immediately; wire `POST /extract` to `backend.vision.service.extract`)

## Integration Checkpoints
- [x] **CP0:** `shared/schemas/` + mock fixtures + TS types frozen and verified.
- [ ] **CP1:** `POST /audit` live with Shanmukh's engine (`44 / 274 / 90` + `CG/CGJ/BEG` verified).
- [ ] **CP2:** `POST /extract` live with Pratham's `gemini-helium → validate → gemini-4-neon` pipeline. *(Vision subsystem complete, offline verified, live smoke verified; awaiting Kesav `backend/api/` integration.)*
- [ ] **CP3:** `POST /optimize`, `POST /budget`, `POST /replay` wired end-to-end.
- [ ] **CP4:** Independent verifier + `POST /visual-test` + export bundle + Cloud Run deploy.
