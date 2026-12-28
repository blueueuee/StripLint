---
name: striplint-review-ui
description: >-
  Use when designing or building StripLint's React + SVG frontend (frontend/):
  blister-strip overlay canvas, side-by-side image and audit views, keyboard
  triage queue, design comparison diffs (CG vs CH vs DG vs CGJ vs BEG),
  sequential replay stepper, or gemini-helium report summaries.
---

# StripLint Reviewer UI & Visualization Guidelines

Distilled from `StripLint_Technical_Report_v3.pdf` (pp. 5, 7, 13, 23, 25–27, 30–32) and `StripLint_Model_Strategy.md`. Pair with `react-best-practices` for clean React state/rendering and `ui-ux-pro-max` / `ui-styling` for design tokens.

## 1. Five-Step Reviewer Flow

Structure the application around the report's canonical flow:
```text
Acquire (Upload / Synthetic Fixture / Manual Import)
  → Confirm (Source + SVG Overlay, Grid & Repeat Review, Revision History)
  → Audit (Separation Maps: Rect 44 / All Connected 274 / Connected Stock 90, Drift Stress)
  → Compare (Baseline vs Equal-Budget vs Extra-Copy Frontier + Lost/Gained Event IDs)
  → Verify (Independent Check Badge, Blind Visual Test Matrix, Replay Stepper, JSON/PDF Export)
```

## 2. Synchronized Source & SVG Overlay Canvas

- Open the rectified strip image and interactive SVG overlay side-by-side or layered with an instant opacity/toggle switch.
- Selecting any instance row or failure event immediately highlights:
  1. Exact field polygon / occurrence on the strip,
  2. Retained component polygon (with exposed seam loss bands visually distinct), and
  3. Explicit reason for failure or exclusion (`severed`, `within_loss_band`, `absent_on_source`, `unreadable`).
- **Accessibility & Three-State Encoding:** Always show `PRESERVED`, `MISSING`, and `UNKNOWN` with **both text labels and color** (never color alone).
- Support keyboard navigation (`j/k` or arrow keys to step triage items, `Enter` to confirm, `u` / revision drawer to undo via immutable `SourceRevision` history).
- Never render raw model HTML or executable SVG strings — escape all transcribed display text.

## 3. Triage Queue, Maps & Honest Comparison Tables

- **Review triage:** Sort ambiguous `UNKNOWN` crops by joint uncertainty impact (blockers first → protected cases → weighted changes; never display invented probabilities).
- **Cell failure heatmap:** Shade each cell by weighted failure share conditional on inclusion; always display numerator, denominator, size stratum, metric (`Stable` / `Worst` / `Mean`), and scenario alongside the map; mark empty strata `N/A`.
- **Population transparency:** Show `All connected (/274)`, `Connected stock (/90)`, and `Rectangular (/44)` side-by-side — never hide denominators or cherry-pick the population that makes a candidate look better.
- **Comparison diff (`What the totals conceal`):** Always show **Outgoing lost / gained** and **Joint lost / gained** event IDs (e.g., `CG → BEG`: `10` outgoing lost, `13` gained; `4` joint lost, `70` gained) plus per-layer area & copy deltas. Keep the original baseline (`CG`) visible throughout.

## 4. Evidence Badges, Provenance & AI Explanations

- Pin the active `evidence_level` badge (`Photo Audit`, `Design Simulation`, or `Engineering Evaluation`) and model provenance (`gemini-helium`, `gemini-4-neon`, or `Manual`) visibly in the header and every export.
- If `evidence_level === "photo_audit"`, explicitly lock/label process relocation recommendations as unavailable until a calibrated profile or synthetic simulation mode is selected.
- When displaying `gemini-helium` natural-language explanations, label them clearly as read-only summaries of deterministic audit JSON — they must never alter or override computed counts, bounds, or solver status.
- For MVP, keep 2D SVG inspection razor-sharp and accurate before adding optional 3D animation polish.
