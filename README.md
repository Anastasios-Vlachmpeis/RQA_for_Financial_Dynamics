# RecPlay

**Recurrence plots for financial volatility ~ does the way we measure similarity change what we see?**

A recurrence plot marks every pair of days on which a system was in a similar state. What counts as "similar" depends on the distance you choose. Most work uses Euclidean distance. This project asks whether the β-divergence, a family of distances for positive data, shows something about market volatility that Euclidean distance misses.

![Three recurrence plots of one simulated series](docs/figures/example_recurrence_plots.png)

*One simulated series, three ways to measure similarity, each marking the closest 10% of pairs. β-divergence depends on which state comes first, so it can be averaged over both directions (middle) or kept as it is (right).*

**Status ~ active research, started in 2026.** Honours research project (MaRBLe) at Maastricht University. The study notebooks are work in progress. A summary of the results will be added here with the paper, including the comparisons where β-divergence makes no difference.

## What is here

- **`recplay`** ~ a small Python package for delay embedding, Euclidean and β-divergence recurrence plots, recurrence measures (RQA) and surrogate series
- **Studies** ~ notebooks and code that test the question on simulated series and on stock indices
- **Viewers** ~ desktop tools to explore the plots, for example two periods side by side
- **Teaching notebooks** ~ recurrence plots and surrogate series explained step by step

## Try it

```shell
git clone https://github.com/Anastasios-Vlachmpeis/RecPlay.git
cd RecPlay
pip install -e .
python tests/test_selfchecks.py
```

```python
import numpy as np
from recplay.embedding import embed
from recplay.recurrence import beta_matrix, symmetric_beta_matrix, threshold_by_rate
from recplay.rqa import rqa

values = np.exp(np.random.default_rng(0).normal(0, 0.4, size=80))   # any positive series
states = embed(values, m=4, tau=1)

one_direction = threshold_by_rate(beta_matrix(states, beta=0.0), 0.10)        # 10% recurrence rate
averaged = threshold_by_rate(symmetric_beta_matrix(states, beta=0.0), 0.10)

print(rqa(one_direction)["DET"])     # share of points on diagonal lines
print(rqa(one_direction)["LAM"])     # share of points on vertical lines
print(rqa(one_direction.T)["LAM"])   # the same for horizontal lines
```

No market data is needed for this example.

## The question in a bit more detail

1. **Distance** ~ Euclidean distance on volatility, Euclidean distance on its logarithm, and β-divergence over a range of β
2. **Threshold rule** ~ a fixed recurrence rate, a fixed threshold, or a fixed number of nearest neighbours
3. **Test** ~ do the plots separate calm from volatile periods, and do they add anything to standard volatility forecasts?

The main comparisons include simple baselines and shuffled or surrogate series. Their design is written down before the runs, and some indices are kept aside for one final evaluation.

## Studies

| Folder | Question |
| --- | --- |
| [`rqa_by_regime`](studies/rqa_by_regime/) | How does each recurrence measure behave in calm and volatile periods? |
| [`geometry_benchmark`](studies/geometry_benchmark/) | Does the choice of distance change what a model can learn from the plots? |
| [`raw_series_vs_plots`](studies/raw_series_vs_plots/) | Do plots help compared with giving a model the series itself? |
| [`parameter_selection`](studies/parameter_selection/) | How should the embedding and β be chosen? |
| [`har_plus_rqa_forecast`](studies/har_plus_rqa_forecast/) | Do recurrence measures improve HAR, a standard volatility forecast? |
| [`forecasts_on_new_training_indices`](studies/forecasts_on_new_training_indices/) | Do the forecast findings carry over to other stock indices? |
| [`beta_asymmetry`](studies/beta_asymmetry/) | Does the direction of β-divergence carry information? |
| [`learned_beta_plots`](studies/learned_beta_plots/) | Can a model learn the best β and lags by itself? |
| [`change_points`](studies/change_points/) | Can the plots show when a market changes regime? |
| [`predictability_measures`](studies/predictability_measures/) | Do recurrence measures tell us how predictable a series is? |

New here? Start with the [teaching notebooks](Research/Foundations/), then follow the [reading order](studies/README.md).

## Viewers

```shell
python tools/regime_plot_comparison.py   # two periods side by side
python tools/rv5_rp_viewer.py            # daily volatility and returns, with a 3D view
python tools/intraday_3d_viewer.py       # intraday prices, downloaded from Yahoo Finance
```

The first two need the prepared data described below. See [`tools/README.md`](tools/README.md) for the controls.

## Data

The main studies use daily realized variance from the Oxford-Man Realized Library. The data files are **not** included. If you have your own copy, [`build_european_index_panel.ipynb`](Research/Main/build_european_index_panel.ipynb) shows how the European index files are prepared. Without them you can still run the package, its checks and the example above, but not the notebooks that read market data.

## Folders

| Folder | What is in it |
| --- | --- |
| [`src/recplay/`](src/recplay/) | The main package |
| [`src/`](src/) | The main package, plus the code behind each study |
| [`studies/`](studies/) | The studies listed above |
| [`tools/`](tools/) | Desktop viewers |
| [`Research/`](Research/) | Teaching notebooks, data preparation, country and macro notebooks, and reproductions of two published papers |
| [`tests/`](tests/) | Self-checks |
| [`paper/`](paper/) | Place for the manuscript, final figures and tables |

## Background reading

- Marwan, Romano, Thiel & Kurths (2007). Recurrence plots for the analysis of complex systems. *Physics Reports* 438, 237–329. [doi](https://doi.org/10.1016/j.physrep.2006.11.001)
- Deckert, Dreesen, Marwan & Boussé (2025). Beta-divergence-based recurrence plots for audio time-series analysis. *EUSIPCO 2025*, 291–295. [doi](https://doi.org/10.23919/EUSIPCO63237.2025.11226301)
- Patton (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160, 246–256. [doi](https://doi.org/10.1016/j.jeconom.2010.03.034)

## Citing and contact

```bibtex
@misc{recplay,
  author = {Vlachmpeis, Anastasios},
  title  = {RecPlay: recurrence plots for financial volatility},
  year   = {2026},
  url    = {https://github.com/Anastasios-Vlachmpeis/RecPlay}
}
```

Questions ~ open an issue on this repository.
