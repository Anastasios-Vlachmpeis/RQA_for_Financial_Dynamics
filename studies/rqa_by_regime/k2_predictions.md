# Addendum: K₂, added after the main run

Added on 14 Dec 2026 at Anastasios's request (about 18:30 UTC), after the main study had finished. It is **not** part of the frozen card ([00_reference_card.md](../../Research/RQA%20Measures/00_reference_card.md)). The predictions below were written before the full K₂ run. They are not blind, though: a side check on 36 settings had already been seen (`Research/tables/rqadesc/k2_sidecheck/`).

## The measure

**K₂ (line-based).** C_l is the share of off-diagonal pairs that stay recurrent for l consecutive steps along a diagonal (l = 1 … 6). K₂ is minus the slope of ln C_l against l (Thiel et al. 2003). This is the same definition as `recplay.rqa.k2_lines`, used in `DETPredictability` and `K2Forecastability`.
- Points with fewer than 10 counts are dropped.
- If fewer than 3 points remain, K₂ cannot be estimated. Such a window gets the no-structure value −ln RR, as in the `DETPredictability` window sweep, and is counted as "not estimable".
- A high K₂ means recurrent stretches die out fast (short diagonal lines). So K₂ should move opposite to L and DET.

## Why the earlier K₂ results do not carry over directly

- `DETPredictability` used 1,000-point synthetic windows at one sampling rate.
- `K2Forecastability` showed the ranking breaks across sampling rates.
- Here everything is daily, so the sampling problem does not arise. But the windows have only 60 states, so few long lines.

## Predictions

- **K1.** K₂ and L are strongly rank-correlated (|ρ| ≥ 0.8) in at least 80% of the settings where K₂ is estimable in ≥ 90% of windows (Part 1 and Part 5).
- **K2.** K₂ separates regimes about as strongly as L: the strengths |AUC − 0.5| differ by at most 0.05 in at least 80% of settings (Parts 1 and 5).
- **K3.** Under fixed density, FAN and mutual FAN at k ≥ 3, K₂ is estimable in ≥ 95% of windows. Under a fixed threshold at k ≤ 6, it is not estimable in more than 20% of windows in at least half of the settings.
- **K4.** On real data, after removing the HAR terms, |AUC − 0.5| < 0.05 for K₂ in most settings (> 50%), as for the other measures.
- **K5.** On real data, more than 80% of windows sit inside the IAAFT spread for K₂ in at least 95% of settings.
