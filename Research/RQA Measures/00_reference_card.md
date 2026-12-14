# Part 0: reference card and predictions

Written and frozen **before** any run of the descriptive study (plan: `plans/rqa_descriptive_plan.md`). The timestamp and hashes of this file and of the code are in `Research/tables/rqadesc/frozen_card.json`. Anything not predicted here is reported as exploratory.

## The measures

| Measure | What it counts | Plain meaning |
|---|---|---|
| RR | share of recurrent pairs | how often states come back. Fixed by design under fixed density and FAN; it varies under fixed radius and mutual FAN |
| DET | share of recurrent points on diagonal lines (≥ 2) | stretches of the past repeat |
| L, Lmax | mean and longest diagonal line | how long those stretches last |
| ENTR | entropy of diagonal line lengths | how varied the stretches are |
| LAM, TT | share on vertical lines, mean vertical length | the system stays near one state, and for how long |
| LAM_h, TT_h | the same on horizontal lines | equals LAM, TT for symmetric plots. Under FAN, a column lists the states near state *j*, and a row lists the states that have *i* among their nearest |
| ASYM | share of recurrent pairs i→j whose reverse j→i is not recurrent | 0 for symmetric rules; under FAN, how lopsided neighbourhoods are |
| J_raw, J_log | overlap (Jaccard) with the raw-Euclidean / log-Euclidean plot at the same rule and level | how much the geometry changes the plot |

## Two facts the predictions rest on

1. **Scaling.** For every β, S_β(c·x, c·y) = c^β · S_β(x, y). Euclidean distance scales with c, and log-Euclidean does not change. So if a window is multiplied by a constant c, its plot under fixed density, FAN and mutual FAN is **identical** for every dissimilarity. Those rules only use the order of distances. Only the fixed radius can see a level change, and not with log-Euclidean or β = 0, because c^0 = 1.
2. **Level weighting.** For nearby points, S_β(x, y) ≈ ½ · x^(β−2) · (x − y)². β only sets how much a difference counts at a given level: β < 2 favours calm days, β > 2 stressed days. Within one FAN column the reference state is fixed, so the weight is the same for every candidate neighbour. **To first order, FAN does not depend on β.**
   - For far-apart points, such as a jump day against a normal day, S_β grows like y^β when β > 1, but only linearly when β < 1. So jump days become more isolated as β rises.

## Predictions

Separation = AUC of one measure alone for telling regime 1 from regime 0 (0.5 = none). "Band" = 95% simultaneous bootstrap band over the β curve.

**Level generator** (regime 1 = regime 0 × a constant; same dynamics)
- **L1.** Under fixed density, FAN and mutual FAN, separation is 0.5 for every measure, β and level. The bands contain 0.5. This follows from fact 1.
- **L2.** Under fixed radius, log-Euclidean and β = 0 are also at 0.5. For β > 0 (and raw Euclidean) the stressed regime has **lower** RR; for β < 0 it has **higher** RR. The size of the separation grows with |β|.

**Persistence generator** (φ = 0.98 vs 0.5, same level and spread)
- **P1.** Under every rule, the clustered regime has higher DET, L, Lmax, LAM and TT (AUC > 0.5) at every β.
- **P2.** Under fixed density, separation changes smoothly with β and is largest near β = 0. It is lower at β = 2 (raw Euclidean) than at log-Euclidean. *This direction was seen in benchmark Phase A (β ≥ 0.5 only) and is not independent of it.*
- **P3.** Under FAN and mutual FAN, separation is flat in β: a constant fits inside the band.

**Jump generator** (jumps on vs off, same base law)
- **J1.** Under fixed density and fixed radius, the size of the separation |AUC − 0.5| grows with β above β = 1. The direction for each measure is not predicted.
- **J2.** Under FAN, ASYM is higher in the jump regime (AUC > 0.5) at every β.

**FAN track**
- **F1.** FAN plots overlap almost fully with the raw-Euclidean FAN plot near β = 2, and the overlap falls slowly with |β − 2|. Overlap is lower in windows with a larger level range inside their states (negative rank correlation with `range_mean`).
- **F2.** Under fixed density, overlap with raw Euclidean falls faster with |β − 2| than under FAN.

**Timing (Part 2)**
- **T1.** Half of the full change is reached later in the persistence generator than in the jump generator.

**Surrogates (Part 4)**
- **S1.** In simulated single-regime windows, originals match their IAAFT copies: the median IAAFT z-score of every measure is within ±0.5. This is the calibration check: the null is (nearly) true there by construction.
- **S2.** Against shuffled copies, DET, L, LAM and TT of the original are higher (median z > 1) in the clustered persistence regime and on real data.
- **S3.** On real data, most windows (> 80%) sit inside the IAAFT spread (|z| < 2) for DET, L, LAM and TT.

**Real data (Part 5)**
- **R1.** Under fixed radius with raw Euclidean or β > 0, high-volatility windows have lower RR. Separation between high and low states is larger under fixed radius than under fixed density or FAN.
- **R2.** After removing the three HAR terms, the remaining separation is close to 0.5 (|AUC − 0.5| < 0.05) for most measures and settings.
