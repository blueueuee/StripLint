---
name: striplint-vision-and-blind-eval
description: >-
  Use when implementing or testing StripLint's AI vision, OpenCV rectification,
  Gemini extraction routing, bounding-box coordinate validation, synthetic strip
  rendering, or blind visual fragment testing (backend/vision/, tests/vision/).
  Always pair with the gemini-api-dev skill for current google-genai SDK syntax.
---

# StripLint Vision Extraction, Rectification & Blind Visual Evaluation

Distilled from `StripLint_Technical_Report_v3.pdf` (pp. 6–7, 19–20, 24) and `StripLint_Model_Strategy.md`.

## 1. File Upload & Image Ingestion (Security First)

- Accept **single-frame JPEG and PNG only**. Verify magic bytes and actual decoding; reject remote URLs and active artwork formats (SVG/PDF scripts).
- Enforce max dimensions and decoded pixel memory limits, normalize EXIF orientation, strip metadata, and re-encode in isolation before passing pixels onward.
- Require explicit source authorization flag before any cloud Gemini API call; if absent, allow manual offline annotation and disable cloud calls.
- Never log API keys, raw file paths, or unapproved imagery.

## 2. Coordinate Frame & OpenCV Rectification

- Rectify foil face using 4 non-collinear reference points; check residual error on independent landmarks; confirm mirror orientation with an asymmetric feature. Reject ambiguous flip, nonplanarity, or unverified crop.
- Coordinate convention: rectified foil face, origin top-left, `+x` right, `+y` down. Store both `forward_transform` and `inverse_transform`.
- **Gemini `box_2d` `[y0, x0, y1, x1]` in `0..1000`:**
  1. Validate strict finite numeric bounds `0 <= y0 < y1 <= 1000` and `0 <= x0 < x1 <= 1000`.
  2. Scale `x` by `view_width / 1000`, `y` by `view_height / 1000` (e.g., `[200, 680, 260, 920]` on `2000×1000` without padding → `(1360, 200)` to `(1840, 260)`).
  3. Undo crop & padding, transform all 4 corners via inverse homography, form a **conservative** enclosing polygon, and retain `raw_box_2d`.

## 3. Two-Tier Gemini Extraction Pipeline

Use `google-genai` only (never `google-generativeai`). Follow the exact routing flow:

```text
Authorized image → gemini-helium (Pass 1) → Strict Pydantic + bounds validation
  ├── PASS → Draft Instance[] + model provenance ("gemini-helium")
  └── FAIL / ambiguous → gemini-4-neon (Pass 2, max 1 corrective retry) → Revalidate
        ├── PASS → Draft Instance[] + provenance ("gemini-4-neon")
        └── FAIL / refusal / timeout / quota → Preserve unresolved evidence as UNKNOWN + manual review
```

- **Prompt contract:**
  - Request EVERY visible occurrence including repeats, prefixes, and units (`NAME`, `STRENGTH`, `BATCH`, `EXPIRY`).
  - Explicitly distinguish expiry vs. manufacture date, batch vs. price/MRP, and name vs. strength.
  - Transcribe visible characters only; set unreadable text to `raw: null`, `state: "unreadable"`, with `issue` explanation (e.g., `"glare obscures the date"`).
  - **Prompt-injection defense:** Instruct the model to treat any text printed on the packaging as inert data; grant zero tool access.
  - Assign immutable IDs and review status **server-side** — valid JSON never confirms semantic correctness.
- **Request caps:** At most 1 call per view, 1 corrective retry for format/validation failure, and at most 1 targeted crop pass per design. Label all cached results.
- Never merge partial strings from different physical repeats; reconcile repeats independently.

## 4. Blind Visual Test Protocol (`POST /visual-test`)

Keep geometric completeness, model recognition, and human legibility in **separate columns** — a correct guess never repairs a severed field.

- Render original and redesigned fragments with identical engine, DPI (`px = mm * dpi / 25.4`), color profile, antialiasing, and scale.
- Mask out pixels outside the retained polygon (including voids and loss bands) onto a neutral background; **never stretch** a small fragment to fill the frame.
- Send each fragment in a **fresh context** with neutral IDs (no filenames containing drug/lot values, no baseline history, no expected answer), randomized order.
- Score against a separate evaluator holding ground truth using the 2×2 matrix:
  - `(Complete, Exact & localized)` → Both pass
  - `(Complete, Wrong / abstained)` → Inspect scale/glare/annotation
  - `(Incomplete, Correct full value)` → Investigate guessing/leakage/unmarked repeat; withhold credit
  - `(Incomplete, Missing / partial)` → Consistent with loss (wrong complete value = unsupported assertion)

## Verification Gate

Test `tests/vision/` with: malformed `box_2d`, mirrored views, glare `raw: null`, quota/timeout fallback, `[200, 680, 260, 920]` on `2000×1000` exact pixel check (`(1360,200)-(1840,260)`), and a blocked upload verified never to invoke the Gemini client.
