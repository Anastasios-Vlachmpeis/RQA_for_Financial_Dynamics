# RecPlay — Recurrence Geometry for Learning Financial Dynamics

> **Core question:** Does measuring similarity between market states with directional $\beta$-divergence—rather than Euclidean distance—yield recurrence plots (RPs) and recurrence quantification analysis (RQA) features that better capture financial volatility regimes or improve out-of-sample volatility forecasts?

**Status:** Active research · **Standing:** [plans/Research Standing.md](plans/Research%20Standing.md) · **Python:** `>=3.10` · **Core package:** [`src/recplay/`](src/recplay/)

<p align="center">
  <img src="docs/figures/hero_directional_beta_rp.png" alt="Directional beta-divergence vs Euclidean recurrence plot on AEX 2008 GFC realized variance" width="100%">
</p>

*Same 63-day 2008 GFC realized-variance window (`.AEX`, $m = 4, \tau = 1, \text{RR} = 10\%$): Euclidean RP on $\log(\text{rv5})$ (left, symmetric) vs directional $\beta$-RP at $\beta = 0$ (right, Itakura–Saito / QLIKE divergence $D_{ij} = d_0(x_i \mid x_j)$, asymmetric with $\text{LAM} \neq \text{LAM}_h$).*

---

## Key findings at a glance

Results are evaluated on the Oxford–Man 5-minute realized variance (`rv5`) panel across 8 European equity indices (`AEX`, `BFX`, `FCHI`, `FTSE`, `GDAXI`, `IBEX`, `OSEAX`, `SSMI`) over the 2003–2014 development split, with unseen indices held out for final evaluation.

| Study | Status | Key finding | Next step |
| --- | --- | --- | --- |
| **[RQA by regime](studies/rqa_by_regime/)** | Done *(asymmetric $\beta$)* | **Threshold rule matters more than $\beta$.** 91–92% of real windows fall inside their IAAFT linear-spectrum surrogate band; raw regime gaps largely vanish once volatility level is removed. | Confirm on unseen indices |
| **[Geometry benchmark](studies/geometry_benchmark/)** | Done *(2003–14 asymmetric $\beta$)* | Plot geometry matters in simulation, but there is no consistent winner on real equity indices. | Replace arithmetic onset target; run final holdout |
| **[Raw series vs plots](studies/raw_series_vs_plots/)** | Done | Raw series CNN wins in simulation; no clear winner between raw series, Euclidean RP, and $\beta$-RP on real data. | Keep as baseline; add FAN plots |
| **[Parameter selection](studies/parameter_selection/)** | Done | Fixed $(m = 4, \tau = 1)$ beats Ragwitz–Kantz prediction-error, forward lag, Ridge/surrogate, and Bayesian selection methods. | Report as finding; check window length $W$ |
| **[HAR + RQA forecast](studies/har_plus_rqa_forecast/)** | Done *(averaged $\beta$)* | Adding RQA measures to HAR improved 0 of 24 tests under averaged $\beta$. | Select asymmetric pairs (`LAM_h`, `TT_h`) and rerun |
| **[Beta asymmetry](studies/beta_asymmetry/)** | Exploratory | No clear calm-vs-crisis asymmetry gap; one small post-hoc direction-of-time signal. | Single holdout check (on hold) |
| **[Learned $\beta$-plots](studies/learned_beta_plots/)** | Parked | End-to-end differentiable $\beta$-RP collapsed to roughly a constant residual correction on HAR. | Needs redesign |
| **[Change points](studies/change_points/)** | Done | No regime switch detected in `.BFX`; in simulation, no better than tracking volatility level. | Exclude or test gradual drifts |

---

## Empirical highlights

### 1. Threshold rules dominate $\beta$, and real windows largely match IAAFT surrogates

<p align="center">
  <img src="docs/figures/beta_and_threshold_findings.png" alt="Threshold rule vs beta separation and IAAFT surrogate coverage across 8 European indices" width="100%">
</p>

*Left: Crisis-vs-Calm `DET` separation ($|\text{AUC} - 0.5|$) across $\beta \in [-2, 6]$ on the 8 European indices (`Research/tables/rqadesc_twoway/separation_P5.csv.gz`). Solid lines show raw separation; dashed lines show separation after removing volatility level. Right: Share of real windows falling inside the 95% IAAFT surrogate band vs shuffled white-noise band at $\beta = 0$ across diagonal, vertical, and horizontal RQA measures (`surrogates.csv.gz`).*

### 2. Interactive regime & plot comparator

<p align="center">
  <img src="docs/figures/regime_plot_comparison_ui.png" alt="Interactive Regime RP Comparator desktop viewer" width="100%">
</p>

*Desktop comparator (`tools/regime_plot_comparison.py`) inspecting two independently placed chunks over dynamic $W \in [15, 252]$ with per-chunk distance measures (`Euc (log rv5)`, `Euc (raw rv5)`, directional `β-div` for $\beta \in [-4, 4]$), `RR%` / `FAN` / `Manual ε` thresholds, and shaded historical European market regimes.*

---

## Quickstart

### Install & verify

```shell
pip install -e .
python tests/test_selfchecks.py
```

### Minimal Python example (directional $\beta$-RP + asymmetric RQA)

```python
import numpy as np
from recplay.embedding import embed
from recplay.recurrence import beta_matrix, threshold_by_rate
from recplay.rqa import rqa

rv = np.exp(np.random.default_rng(0).normal(0, 0.4, size=80))
X = embed(rv, m=4, tau=1)
D = beta_matrix(X, beta=0.0)                  # directional Itakura-Saito (QLIKE)
R = threshold_by_rate(D, 0.10)                # 10% off-diagonal recurrence rate
vert = rqa(R)                                 # DET, LAM, TT, ENTR, L
horiz = rqa(R.T)                              # LAM_h, TT_h (differs from LAM for beta != 2)
```

### Launch interactive tools & regenerate README figures

```shell
python tools/regime_plot_comparison.py        # two-chunk regime & measure comparator
python tools/rv5_rp_viewer.py                 # 3D delay embedding + RP viewer
python scripts/make_readme_figures.py         # regenerate docs/figures/*.png
```

---

## Data & split discipline

Raw data and derived caches are gitignored under `data/`:

- **Realized variance panel:** built from the archived Oxford–Man Realized Library via [`Research/Main/build_european_index_panel.ipynb`](Research/Main/build_european_index_panel.ipynb) into `data/processed/european_indices/{train,val,test}.csv` (8 European development indices, 2003–2014 training split; non-overlapping chronological evaluation; unseen indices reserved for final evaluation).
- **Volatility loss link:** on strictly positive variance states, the directional $\beta$-divergence $d_\beta(x \mid y)$ coincides with Patton's (2011) robust volatility-loss family ($\beta = 0$ is QLIKE / Itakura–Saito; $\beta = 2$ is squared error).

---

## Repository layout

- [`src/recplay/`](src/recplay/) — import-only math core: delay embedding, Euclidean & directional `beta_matrix`, rate/FAN thresholds, asymmetric RQA, surrogates.
- [`src/`](src/) — unfrozen study code (`learned_beta_plots`, `parameter_selection`, `geobench_twoway`, `rqadesc_twoway`, `rawseries`) and frozen protocol packages (`geobench`, `rqadesc`, `harrqa`, `condpred`, `rpjepa`). Kept flat so SHA-256 freeze records and fingerprinted caches stay valid.
- [`studies/`](studies/) — main research studies in plain lower-case folders ([reading order](studies/README.md)).
- [`tools/`](tools/) — desktop viewers (`regime_plot_comparison.py`, `rv5_rp_viewer.py`, `intraday_3d_viewer.py`; see [`tools/README.md`](tools/README.md)).
- [`scripts/`](scripts/) — figure generation (`make_readme_figures.py`).
- [`tests/`](tests/) — unified self-check runner (`test_selfchecks.py`).
- [`Research/`](Research/) — panel builder, foundations, macro, reproductions (`arratia_sepulveda_2020.ipynb`, `su_2025_stock_trend/`), and frozen reference card (`Research/RQA Measures/00_reference_card.md`).
- [`paper/`](paper/) — curated manuscript drafts, final figures, and tables.
- [`outputs/`](outputs/) — gitignored output root for new studies.
- [`recurrence_fills/`](recurrence_fills/) — isolated missing-data reconstruction side track (own venv and caches).

---

## Key references

- **Recurrence plots & RQA:** Marwan, Romano, Thiel, & Kurths (2007), *Physics Reports* 438, 237–329 ([doi:10.1016/j.physrep.2006.11.001](https://doi.org/10.1016/j.physrep.2006.11.001)).
- **$\beta$-divergence RPs:** Deckert, Dreesen, Marwan, & Boussé (2025), *EUSIPCO*, 291–295 ([doi:10.23919/EUSIPCO63237.2025.11226301](https://doi.org/10.23919/EUSIPCO63237.2025.11226301)); Polakowski-Karol et al. (2026), *EUSIPCO*.
- **Robust volatility loss:** Patton (2011), *Journal of Econometrics* 160, 246–256 ([doi:10.1016/j.jeconom.2010.03.034](https://doi.org/10.1016/j.jeconom.2010.03.034)).
- **Embedding & Bayesian search:** Ragwitz & Kantz (2002), *Phys. Rev. E* 65, 056201; Jones, Schonlau, & Welch (1998), *J. Global Optimization* 13, 455–492.
- **Financial RPs:** Arratia & Sepúlveda (2020), *MIDAS*, 60–69; Shabani et al. (2023), *Neural Comput. Appl.* 35, 18519–18531; Welch & Goyal (2008), *RFS* 21, 1455–1508.

## Citation

```bibtex
@misc{recplay2026,
  author       = {Vlachmpeis, Anastasios},
  title        = {RecPlay: Recurrence Geometry for Learning Financial Dynamics},
  year         = {2026},
  howpublished = {Research repository}
}
```
