---
name: striplint-geometry-and-cpsat
description: >-
  Use when implementing or testing StripLint's deterministic Python engine
  (backend/engine/, tests/engine/): blister-strip graph fragmentation, polygon
  containment and loss bands, joint scenario robustness, sequential dispensing
  replay, scarcity/bipartite bounds, OR-Tools CP-SAT placement optimization,
  and the independent reference verifier.
---

# StripLint Deterministic Geometry, Replay & CP-SAT Engine

**Never use an LLM for fragmentation, containment, survivability scoring, replay, or optimization.** Use deterministic Python, integer/exact geometry (micrometres after calibration), and Google OR-Tools CP-SAT. Consult [references/reference-benchmarks.md](./references/reference-benchmarks.md) for all exact numbers that unit tests must reproduce.

## 1. Topology & Separation Generators

- Partition full foil into cells (each cell owns one whole pocket + inter-pocket material).
- **Adjacency:** Two cells share an edge iff they share a **positive-length** boundary. Corner/diagonal contact does NOT connect pieces.
- **Forbidden seams:** A forbidden seam still joins cells internally; do NOT delete that adjacency from the intact graph. Reject any selection whose outgoing-vs-stock interface crosses a forbidden seam or lacks access from an exposed edge.
- **Keep generator separate from stock policy:**
  1. `rectangular` — row/column intervals, excluding intact strip (`44` on `2×5`).
  2. `all_connected` — connected proper nonempty subsets (`274` on `2×5`; cross-check against `2^n - 1 = 1,023` masks).
  3. `connected_stock` — filter accepted events to those leaving exactly 1 connected stock component (`90` on `2×5`).
  4. `custom` / `observed` — explicit pocket set + path; keep separate from exhaustive populations.

## 2. Polygon Containment & Loss Bands

- Build each component's retained polygon as `union(cells) - exposed_seam_loss_bands - earlier_losses`. Never reconstruct lost material; keep untouched outer edges unchanged except declared trim.
- **Conservative integer arithmetic:** After calibration, work in integer micrometres. Enlarge text/exclusion envelopes outward, shrink printable masks inward, round clearances up.
- **Closed containment:** A field survives iff its **entire** verified footprint + required context + clearance is covered by the retained polygon.
  - Reject bounding-box shortcuts (concave L-piece missing corner must NOT get credit).
  - Reject centroid shortcuts (a box straddling a removed seam fails even if its center survives).
  - A boundary within measurement uncertainty stays `UNKNOWN`, never `PRESERVED`.
- **Component & Event Scoring:**
  - `Z(P, u) = 1` iff all 4 required fields are `PRESERVED` on piece `P` in scenario `u`.
  - `Stock(e, u) = AND_i Z(R_i, u)` across all remaining stock components `R_1..R_m` (never pool batch on `R_1` with expiry on `R_2`).
  - `Joint(e, u) = Z(D, u) AND Stock(e, u)`.

## 3. Joint Scenarios & Robustness Metrics

- A scenario `u` is one coherent realization of registered static artwork + coder drift + seam uncertainty held constant across a sequence.
- If coder drift is relative to foil, add foil offset once; if measured against tooling, use tooling offset directly.
- Repeating foil has no privileged origin: check full unclipped tiles across boundaries and verify phase-translation invariance.
- For frozen events `E`, weights `w`, scenarios `U`:
  - `C(u) = sum_e w(e) b(e, u) / W`
  - `Mean = mean_u C(u)`, `Worst = min_u C(u)`, `Stable = sum_e w(e) min_u b(e, u) / W`
  - **Invariant:** Always assert `Stable <= Worst <= Mean` (and reproduce the `2/3` worst vs. `0/3` stable rotating fixture).

## 4. Sequential Replay

- State = `(request_index, sorted_remaining_components, retained_polygons_or_damage_sig, scenario_u, path_restrictions)`.
- Pick one component supplying the requested quantity, split it, carry forward all other components (including earlier orphans), never rejoin pieces.
- Track: issues complete, first stock failure step, **peak** incomplete stock units (never sum across steps and double-count the same pocket), and unreachable suffixes.

## 5. Scarcity Bounds & OR-Tools CP-SAT

- **Always run pre-search bounds first:**
  - Count bound: event `e` needs `r(e, u) <= M(k, u)` copies of every field `k` across disjoint pieces (1 expiry copy → `0` joint successes; 2 packets → count ceiling `90/274 = 32.85%`, ruling out `35%` before search).
  - Bipartite matching bound: max matching from required cells to independent eligible slots.
- **Exact CP-SAT encoding:**
  - Binary `x[p] ∈ {0, 1}`, conflict edges `x[p] + x[q] <= 1`, copy bounds `low[k] <= sum m[p,k] x[p] <= high[k]`, per-layer area `sum area[p,l] x[p] <= budget[l]`.
  - Exact two-sided Boolean equivalences:
    - `y = OR(x[p] for p in L)`: `y >= x[p]` ∀p, `y <= sum_L x[p]` (empty `L` → `y = 0`).
    - `z = AND(y[k] for k in K)`: `z <= y[k]` ∀k, `z >= sum_K y[k] - |K| + 1`.
    - `j[e, u] = AND(z[P, u] for P in pieces(e))`, `h[e] = AND(j[e, u] for u in U)`.
  - Convert rational weights to reduced integers; enforce baseline protections (outgoing, singletons, pairs, batch, expiry, protected IDs) BEFORE optimizing objective; never use unsafe big-M lexicographic multipliers.
  - Report exact solver status (`OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `UNKNOWN`, `MODEL_INVALID`), time limit (default interactive cap `15s`), incumbent, and bound.
- **Mandatory Independent Verifier:** Rebuild footprints from selected templates + original transforms WITHOUT reusing the solver's coverage matrix. Reject any discrepancy even when headline scores match.

## Verification Gate

Run `pytest tests/engine/` and verify every reference check in [references/reference-benchmarks.md](./references/reference-benchmarks.md) passes with exact integer equality (never rounded percentages).
