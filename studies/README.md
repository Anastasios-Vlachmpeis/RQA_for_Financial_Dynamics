# Studies

Self-contained research studies, named in plain lower-case English with underscores (no spaces, commas, Greek letters, or arbitrary numbers).

## Reading order

1. `rqa_by_regime/` — how each RQA measure behaves in calm and volatile periods (`simulated_regimes`, `shuffled_copies`, `real_indices`, `fan_threshold`, `other_windows_and_embeddings`, `k2_measure`, `k2_predictions.md`, `two_directions_comparison`).
2. `geometry_benchmark/` — `01_simulation`, `02_real_data_development`, `03_real_data_holdout` (numbered because holdout runs only after development), and `two_directions_comparison`.
3. `beta_asymmetry/` — `two_directions` (directional asymmetry of $\beta$-RPs).
4. `parameter_selection/` — choosing $m$, $\tau$, lags, and $\beta$ (`embedding_by_prediction_error`, `beta_grid_search`, `beta_bayesian_search`, `fan_vs_fixed_recurrence_rate`, `selection_methods_compared`).
5. `learned_beta_plots/` — differentiable $\beta$-RPs learned end-to-end (`learned_beta_plots_forecast`, `learned_beta_plots_as_selector`).
6. `har_plus_rqa_forecast/` — adding RQA measures or plot images to HAR (`har_plus_rqa_measures`, `har_plus_plot_images`, `why_predict_har_error.md`).
7. `change_points/` — `01_belgium_index_example`, `02_simulated_switches`.
8. `predictability_measures/` — `det_and_predictability`, `k2_and_predictability`.
9. `raw_series_vs_plots/` — `raw_series_vs_plots` (the 63 days given directly to a 1D CNN against plots of the same days).

Write generated tables, figures, and checkpoints for new runs to `outputs/<study>/{tables,figures,checkpoints}/` (gitignored). Frozen code in `src/{geobench,rqadesc,harrqa,condpred}` and `Research/RQA Measures/00_reference_card.md` remain at their original paths so SHA-256 freezes and caches stay valid.
