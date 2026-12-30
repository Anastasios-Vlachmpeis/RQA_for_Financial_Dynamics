# Daily rv5 and log-return recurrence viewer

From the RecPlay root, with NumPy, pandas and Matplotlib installed:

```shell
python tools/rv5_rp_viewer.py
```

The viewer opens a desktop window and reads the local `data/processed/european_indices/train.csv` export. If the file is absent, export it from [the training-panel notebook](../Research/Main/build_european_index_panel.ipynb).

Select an index and a window of 21, 63 or 126 scheduled sessions. Drag the shared date slider or press the left/right arrow keys to advance both panels together. The highlighted bands show the same trailing window on the 2003–2014 histories. Drag either 3D surface to rotate it.

The left panel compares log-`rv5`; the right compares signed daily log returns from the panel export, expressed in percent. Both use scalar states (`m = 1`, so the delay `τ` has no effect). Each ε slider controls only its own panel, including its blue threshold plane, full-resolution binary RP, and metrics. Both sliders start at `ln(1.5)` ≈ 0.405, in log-`rv5` units on the left and percentage points on the right, and span zero to at least the largest distance in their series across the eight indices. Copper marks pairs within ε, black marks pairs outside ε, and gray marks missing pairs. Nonpositive `rv5` is also treated as missing for recurrence; negative and zero returns are valid. Sessions are never dropped or filled.

The banner updates with the current RP: recurrence rate (RR), determinism (DET), laminarity (LAM), diagonal-length entropy (ENTR, in nats), and mean diagonal length (L, in sessions). Self matches on the main diagonal are excluded from all five metrics. Missing pairs are excluded from RR and break lines. DET, LAM, ENTR and L use a minimum line length of two; an em dash means the metric is undefined for the window.

---

# Regime RP Comparator (two independent chunks, 2003–2014 training panel)

From the RecPlay root:

```shell
python tools/regime_plot_comparison.py
```

Reads `data/processed/european_indices/train.csv` (the 8 retained development indices over 2003–2014 only) and compares two independently placed chunks (`Chunk A` and `Chunk B`, overlap allowed) side by side:

- **Financial regimes:** the shared timeline shades the actual 2003–2014 European financial regimes (Iraq/Dot-com tail, Great Moderation, Credit Crunch, 2008–09 GFC, Post-GFC Recovery, Euro Stress I, 2011–12 Euro Crisis, Post-Draghi Calm) behind daily annualized volatility and the index's 75th-percentile 22-day High-Vol cutoff. Each chunk header reports its historical regime(s), High-Vol share, mean annualized volatility, and bipower jump share.
- **Dynamic window `W`:** continuous slider from `15` to `252` sessions (default `63`), with embedding dimension `m ∈ {1, 2, 4}` (`τ = 1`).
- **Independent distance / divergence per chunk:** `Measure A` and `Measure B` can each be set independently to `Euc (log rv5)`, `Euc (raw rv5)`, or directional (asymmetric) `β-div` (`recplay.recurrence.beta_matrix`, $D_{ij} = d_\beta(x_i \mid x_j)$) with its own float slider (`β A`, `β B ∈ [-4, 4]`). For `Euc (raw rv5)` and `β-div`, `rv5` is scaled by the index's training median so distances stay well-conditioned across `β ∈ [-4, 4]` without altering `RR%`, `FAN`, or `Manual ε` comparisons.
- **Thresholding:** `RR%` (per-chunk quantile over all off-diagonal pairs, both triangles), `FAN` (asymmetric `k` nearest valid neighbors per column), or independent `Manual ε A` / `Manual ε B` sliders.
- **Metrics:** off-diagonal `RR`, `DET`, `LAM`, `ENTR`, `L` (asymmetric-safe for directional `β-div` and `FAN`), plus the active `ε` or `k`. Keyboard: `←`/`→` steps Chunk A, `a`/`d` steps Chunk B (`Shift` steps by 5).
