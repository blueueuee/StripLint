# StripLint Exact Reference Benchmarks (2×5 Unrestricted Strip)

Grid layout: Top row `A B C D E`, bottom row `F G H I J`. Source: `StripLint_Technical_Report_v3.pdf` pp. 10, 12–15, 22, 25–28.

## 1. Enumeration Counts (p. 10)
- Nonempty masks: `1,023` (`2^10 - 1`)
- Rectangular proper sets: `44` (`10, 13, 6, 8, 2, 3, 0, 2, 0` for sizes `1..9`)
- Connected proper sets: `274` (`10, 13, 22, 32, 44, 55, 54, 34, 10` for sizes `1..9`)
- Connected-stock events: `90` (2 pieces total); Disconnected-stock events: `184` (`166` with 3 pieces, `18` with 4 pieces)
- Singletons: `10` | Adjacent pairs: `13` (8 horizontal + 5 vertical)

## 2. Exact Packet Maxima (`1..10` Packets, p. 14)

| Packets | Rect `/44` | Pair `/13` | Outgoing `/274` | Joint `/274` | Joint Witness | Count Ceiling `/274` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 17 | 3 | 184 | 0 | `C` | 0 |
| 2 | 27 | 6 | 248 | 50 | `DG` | 90 (32.85%) |
| 3 | 33 | 9 | 261 | 126 | `AEH` | 256 |
| 4 | 36 | 11 | 265 | 166 | `BEFI` | 274 |
| 5 | 39 | 13 | 269 | 194 | `ACEFI` | 274 |
| 6 | 40 | 13 | 270 | 228 | `ACEFHJ` | 274 |
| 7 | 41 | 13 | 271 | 239 | `ABCEFHJ` | 274 |
| 8 | 42 | 13 | 272 | 251 | `ABCDEFHJ` | 274 |
| 9 | 43 | 13 | 273 | 262 | `ABCDEFGHJ` | 274 |
| 10 | 44 | 13 | 274 | 274 | `ABCDEFGHIJ` | 274 |

## 3. Worked Design Decisions & Population Sensitivity (pp. 25–27)

| Design | Rect `Out/Joint` (`/44`) | All Connected `Out/Joint` (`/274`) | Connected Stock `Out/Joint` (`/90`) | Pairs `/13` | Singles `/10` | Decision vs `CG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `CG` | `27 / 19` | `247 / 48` (17.52%) | `69 / 48` | 6 | 2 | Baseline (wins 2-pkt tie-break) |
| `CH` | — | `248 / 50` (18.25%) | `— / 50` | 5 | 2 | **Rejected** (pair regression: 6 → 5) |
| `DG` | — | `238 / 50` (18.25%) | `— / 50` | 6 | 2 | **Rejected** (outgoing regression: 247 → 238) |
| `CGJ` | `32 / 28` | `258 / 106` (38.69%) | `78 / 66` | 8 | 3 | Best fixed-site 3-pkt (`0` lost, `+11` out, `+58` joint) |
| `BEG` | `29 / 25` | `250 / 114` (41.61%) | `78 / 66` | 7 | 3 | Best relocated 3-pkt under aggregate floors (`10` out lost / `13` gained; `4` joint lost / `70` gained; ties with `ADI`, `BGJ`, `DFI`) |

## 4. Sequential Replay Fixture (`CG` Baseline, p. 12)
- Step 1: Outgoing `ABC` → Complete (`C`), Stock `DEFGHIJ` (`G`), Incomplete `0/7`
- Step 2: Outgoing `FG` → Complete (`G`), Stock `DEHIJ` (none), Incomplete `5/5` (**first stock failure**)
- Step 3: Outgoing `DEIJ` → Incomplete, Stock `H` (none), Incomplete `1/1`
- Step 4: Outgoing `H` → Incomplete, Stock empty, `N/A`
- Totals: `2/4` issues complete, `1/3` proper splits pass jointly, **peak incomplete units = `5`** (do NOT sum `5 + 1 = 6`).

## 5. Stable vs Worst Fixture (p. 13)
- Offset A: `[Yes, Yes, No]` (`2/3`), Offset B: `[No, Yes, Yes]` (`2/3`), Offset C: `[Yes, No, Yes]` (`2/3`)
- `Mean = 2/3`, `Worst = 2/3`, `Stable = 0/3` (zero events pass all offsets).

## 6. Budget Target Minima (p. 15)
- `≥ 60%`: Rect `2`, Conn Out `1`, Conn Joint `4`
- `≥ 75%`: Rect `3`, Conn Out `2`, Conn Joint `6`
- `≥ 90%`: Rect `6` (`40/44`), Conn Out `2`, Conn Joint `8` (`251/274`; 7 gives 239 < 247)
- `100%`: `10` packets across all populations.
- Field-level arithmetic example (p. 15): 10 pockets w/ identity+strength, 2 have `12×3 = 36 mm²` batch/expiry, 8 eligible slots total → 80% singletons requires 6 extra blocks (`+216 mm²`, `+300%`), 100% impossible with 8 slots.
