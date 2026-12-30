# Why predict HAR's error instead of something else?

Context: [har_plus_plot_images.ipynb](har_plus_plot_images.ipynb). HAR forecasts next-session log `rv5`; a CNN sees only the recurrence plot and predicts HAR's error; the final forecast is HAR + CNN.

## The question decides the target

We want to know whether the plot tells us something about tomorrow that standard information does not. HAR's error is the part of tomorrow that standard information misses. The CNN can only reduce that error if the plot carries new information. If it does not, the result is zero gain, or a small loss from overfitting.

## Why not the alternatives

| Target | Problem |
|---|---|
| `rv5` directly, from the plot alone (the earlier setup) | The plot has no level information: every plot marks the same 10% of pairs, calm or crisis. The model cannot forecast a level it cannot see, so it loses badly to persistence (about 2.4× its MSE). Comparing β values then compares broken models, not geometries. |
| `rv5` from plot + level in one model | Reasonable, but a win is ambiguous: the plot may have helped, or the CNN may just be a better curve-fitter on the level inputs. A shuffled-plot control is still needed to tell them apart. Predicting the error answers the same question more simply. |
| The change, log(`rv5` tomorrow / `rv5` today) | The implicit baseline is persistence, which is weak. The plot could "win" just by rediscovering that volatility drifts back to its monthly average, which HAR already captures. A reviewer would ask straight away: does it beat HAR? |

## Known weak spot

The CNN never sees the level. If a plot pattern matters only in combination with it (e.g. "this pattern means trouble, but only when volatility is already high"), the error-only design will miss it. A joint model, with CNN features and the three HAR inputs feeding one output layer, covers that case and should be run as a robustness check.
