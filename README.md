# StripLint

StripLint audits pharmaceutical blister-strip artwork for label loss when a strip is cut or torn during dispensing. It checks whether four required fields remain intact on the dispensed piece and on every leftover stock piece: product name, strength, batch number, and expiry date. When moving existing labels cannot meet the survivability target, StripLint calculates the minimum extra printing area required.

## What it does

- Accepts blister-strip photographs or structured strip layouts across arbitrary row-by-column grids and cell graphs.
- Uses OpenCV to rectify foil and front photos, detect tablet pockets, estimate cut seams, and calibrate physical dimensions from a ruler photo or manual scale input.
- Uses the Google GenAI SDK to extract printed text candidates with bounding boxes, then routes missing or low-confidence reads to a fallback model and a human review gate.
- Simulates strip fragmentation, polygon containment, sequential dispensing replay, and label placement optimization in deterministic Python using Shapely and OR-Tools CP-SAT.
- Verifies every candidate placement independently with a separate verifier that does not share the solver's coverage matrix.
- Classifies every required field on every strip fragment as `PRESERVED`, `MISSING`, or `UNKNOWN`. An `UNKNOWN` field never receives pass credit.

## Architecture

StripLint separates perception from deterministic scoring:

1. Vision and calibration in `backend/vision/` handle photo rectification, pocket geometry, ruler calibration, 7-variant OCR crop inspection, and Gemini structured extraction.
2. Human review in `backend/vision/reviewer_workflow.py` and the React interface gates formal audits. Editing any geometry or field value creates a new immutable `SourceRevision` and invalidates downstream results.
3. Deterministic analysis in `backend/engine/` runs graph fragmentation, Shapely polygon containment, sequential dispensing replay, scarcity bounds, CP-SAT placement optimization, and independent verification. Large strips route automatically across `exhaustive`, `streamed`, `rectangular`, and `sampled` evaluation modes.
4. The FastAPI server in `backend/api/` persists uploaded sessions in SQLite with WAL mode and disk blobs, isolates browser sessions with an `HttpOnly` cookie, enforces per-IP rate limits, and serves the built React frontend from `frontend/dist/`.

## Reference benchmarks

The engine test suite verifies these exact values on the `2x5` unrestricted shared-edge reference strip:

| Metric or design | Exact value |
|---|---|
| Nonempty masks | `1,023` |
| Connected proper sets | `274` |
| Rectangular proper sets | `44` |
| Connected-stock events | `90` |
| Adjacent pairs | `13` |
| Singletons | `10` |
| 2-packet baseline `CG` | Outgoing `247/274`, pairs `6/13`, singles `2/10`, joint `48/274` (`17.52%`) |
| 2-packet `CH` | Outgoing `248/274`, pairs `5/13`, joint `50/274` |
| 2-packet `DG` | Outgoing `238/274`, pairs `6/13`, joint `50/274` |
| 3-packet fixed-site `CGJ` | Outgoing `258/274`, pairs `8/13`, singles `3/10`, joint `106/274` (`38.69%`) |
| 3-packet relocated `BEG` | Outgoing `250/274`, pairs `7/13`, singles `3/10`, joint `114/274` (`41.61%`) |

## Repository layout

- `backend/engine/` contains deterministic topology, containment, survivability scoring, replay, scarcity bounds, CP-SAT optimization, and independent verification.
- `backend/vision/` contains OpenCV rectification, pocket and seam detection, ruler calibration, Gemini extraction routing, OCR crop variants, and reviewer confirmation logic.
- `backend/api/` contains the FastAPI application, photo workflow routes, SQLite session storage, and rate limiting.
- `shared/schemas/` contains the Pydantic and TypeScript data contracts.
- `frontend/` contains the React, TypeScript, Vite, and SVG interface.
- `tests/` contains the pytest suite for engine, vision, and API behavior.
- `Dockerfile` builds the frontend and packages the Python runtime into one container image.

## Local development

Prerequisites: Python 3.11 or newer, `uv`, and Node.js 22 or newer.

1. Install Python dependencies:

```bash
uv sync
```

2. Create a local environment file and add your Gemini API key:

```bash
cp .env.example .env
```

3. Build the frontend once so FastAPI can serve it directly:

```bash
cd frontend
npm ci
npm run build
cd ..
```

4. Start the backend server:

```bash
uv run uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

For live frontend reloading during UI development, run `npm run dev` inside `frontend/` alongside the FastAPI server.

### Verification commands

Run linting and the full test suite from the repository root:

```bash
uv run ruff check .
uv run pytest
```

Run the frontend production build check from `frontend/`:

```bash
npm run build
```

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | none | API key for Gemini vision extraction via `google-genai`. |
| `STRIPLINT_ALLOW_CLOUD_EXTRACTION` | `true` | Enables or disables remote Gemini extraction calls. |
| `STRIPLINT_FIRST_PASS_MODEL` | `gemini-helium` | Model used for first-pass label extraction. |
| `STRIPLINT_FALLBACK_MODEL` | `gemini-4-neon` | Model used when first-pass extraction fails validation or misses required fields. |
| `STRIPLINT_REPORT_MODEL` | `gemini-helium` | Model used to summarize deterministic audit JSON. |
| `STRIPLINT_ENV` | `development` | Set to `production` when deployed behind HTTPS. |
| `STRIPLINT_COOKIE_SECURE` | `false` | Set to `true` in production so session cookies require HTTPS. |
| `STRIPLINT_DATA_DIR` | `.striplint_data` | Directory for the SQLite session database and uploaded image blobs. |
| `PORT` | `8000` | HTTP port bound by Uvicorn. The container image defaults this to `8080`. |

Never commit `.env` or real patient or confidential pack photographs.

## Deployment

The root `Dockerfile` runs a two-stage build. Stage 1 compiles the React frontend with `node:22-slim`. Stage 2 installs Python dependencies with `uv` on `python:3.12-slim`, copies the built `frontend/dist/` assets, and runs Uvicorn as a non-root user on port `8080`.

Recommended Google Cloud Run settings:

- Container port: `8080`
- Memory: `2 GiB`
- CPU: `2`
- Maximum instances: `1`, because session blobs and SQLite WAL state live on local container storage
- Environment variables: `GEMINI_API_KEY`, `STRIPLINT_ENV=production`, `STRIPLINT_COOKIE_SECURE=true`, and `STRIPLINT_ALLOW_CLOUD_EXTRACTION=true`

## Scope and limitations

StripLint is an engineering audit and decision-support prototype. It does not provide regulatory approval, clinical advice, stability or seal-integrity assurance, or manufacturing pack release permission.
