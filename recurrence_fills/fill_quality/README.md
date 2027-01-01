# Can a recurrence plot judge a fill when the true data is missing?

**Answer (2027-01-01): yes, but simpler checks without a plot do it better, and the plot did not reliably add to them.**

The idea: look at whether the diagonal lines continue through the gap, and whether the filled part keeps the recurrence structure of the observed data. We hid stretches that we do have, filled them in several ways, scored each fill from its plot only, and compared the scores with the real error.

Final run: 60 VitalDB patients that no earlier run had used, 30 gaps per patient and case. Rules were written first (`rules_fixed_before_final_run.json`). Agreement with the real error is 1 when perfect and 0 when useless. Ranges are over the four cases: ECG gaps of 0.2 s and 0.6 s, PPG gaps of 1 s and 3 s.

| Score | Ranking 5 fills of one gap | Finding badly filled gaps |
|---|---|---|
| Plot: diagonal lines unbroken across the gap | 0.72 to 0.76 | 0.42 to 0.45 |
| Plot: RR, DET, LAM, ENTR close to their usual values | 0.30 to 0.52 | -0.13 to 0.09 |
| No plot: best simple check | 0.81 to 0.86 | 0.49 to 0.58 |
| Plot lines and simple check together | 0.81 to 0.85 | 0.51 to 0.58 |

Best simple check: for ranking, how close the fill is to the average of the 8 closest earlier stretches. For badly filled gaps, two checks together: how much those 8 agree with each other, and the distance to the closest earlier stretch.

| Rule fixed in advance | Result |
|---|---|
| The plot works for ranking / for finding bad gaps | passed / passed |
| The plot adds to the simple check, ranking / bad gaps | failed (worse in 1 of 4) / failed (better in 1 of 4, needed 3) |
| Picking the fill by plot beats always using the average of the 8 closest | failed (0 of 4; slightly worse on 0.2 s ECG gaps) |

**Why.** An unbroken line means the filled stretch follows an earlier stretch of the record. The raw distances say the same thing, and turning them into recurrent or not recurrent throws detail away.

## Limits
- ECG and PPG only, one gap at a time, 8 minutes per patient. Nothing here covers financial data.
- The simple check used for ranking trusts the fill by the 8 closest stretches, which is also the best fill here. Against the neutral check (distance to the closest earlier stretch) the plot is level in three cases and slightly worse in one.
- Distances are Euclidean. β-divergence needs positive values, so neither β version was run.
- Only the recurrence rate (2, 5 or 10 %) was tuned, on the 33 BIDMC patients. Other ways of scoring the plot could do better.
- One patient (case_5755) has a PPG error of about 16, far above everyone else, which inflates mean PPG errors. Leaving that patient out, an extra look after the run, does not change the picking result.

## Files
- `patients_used.json`: the 33 tuning patients and the 60 untouched patients
- `prepare_signals.py`: cuts 8 minutes per patient into `data/`, for the patients in that list
- `fills_and_scores.py`: the eight fills (five real, three deliberately wrong), the plot scores and the simple checks
- `run_patients.py development` or `untouched`: about 5 minutes each on 4 cores
- `evaluate.py`, `make_results.py`: comparisons, tables and figures, saved in `results/` when you run them
- `can_recurrence_plots_judge_a_fill.ipynb`: walk-through with one gap drawn, then the final results

Needs numpy, scipy, pandas, numba and matplotlib.

## Data
The signals are not in this repository. Both sources allow sharing if they are credited:

- **BIDMC PPG and Respiration Dataset** ([PhysioNet](https://physionet.org/content/bidmc/1.0.0/)), Open Data Commons Attribution License v1.0. Pimentel et al. (2016), *IEEE Transactions on Biomedical Engineering* 64(8), 1914–1923, [doi](https://doi.org/10.1109/TBME.2016.2613124). Shared through PhysioNet.
- **VitalDB** ([vitaldb.net](https://vitaldb.net/dataset/)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Lee et al. (2022), *Scientific Data*, [doi](https://doi.org/10.1038/s41597-022-01411-5).

What we changed: 8 minutes cut per patient, VitalDB averaged from 500 to 125 Hz. The notebook shows a short example signal and scores made from these recordings.

**To make the results yourself.** The `data/` and `results/` folders are not in the repository. These steps create them:
1. Download the BIDMC CSV files (`bidmc_01_Signals.csv` and so on) into `../data/raw/bidmc/`.
2. Run `pip install vitaldb`, then `python prepare_signals.py download`. This fetches the 60 VitalDB recordings into `../data/vitaldb/snuadc/` and builds both files in `data/`.
3. Run `python run_patients.py development`, `python run_patients.py untouched` and `python make_results.py`.

Run these steps before the notebook. It reads from both folders. Its saved output can be read without running anything.

## Log
- 2027-01-01: signals prepared (33 tuning patients, 60 untouched patients).
- 2027-01-01: development run. Unbroken lines at a 5 % recurrence rate chosen. On these patients the plot already failed to add to the simple checks.
- 2027-01-01: rules fixed, then one final run with the results above.
- 2027-01-01: after the run, patient list and data credits added for sharing. `prepare_signals.py` now reads that list; the signals and results did not change.
