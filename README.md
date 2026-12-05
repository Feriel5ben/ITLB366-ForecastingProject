# Forecasting daily electricity demand in PJM East (1–7 days ahead)

Group forecasting project: _[Member 1 name]_, _[Member 2 name]_, _[Member 3 name]_.

We forecast the **daily average electricity load (MW) of the PJM East region** one to seven days ahead, using 16.6 years of
hourly PJM data (2002–2018). All three members share one data pipeline, one validation protocol and one baseline;
each member implements a different model type.

| notebook | owner | content |
|---|---|---|
| [`notebooks/01_joint_eda_problem_definition.ipynb`](notebooks/01_joint_eda_problem_definition.ipynb) | group | EDA, preprocessing, problem definition, validation strategy, group comparison and discussion |
| [`notebooks/02_member1_sarimax.ipynb`](notebooks/02_member1_sarimax.ipynb) | Member 1 | SARIMA errors + annual Fourier terms + holiday dummy (dynamic harmonic regression) |
| [`notebooks/03_member2_lightgbm.ipynb`](notebooks/03_member2_lightgbm.ipynb) | Member 2 | LightGBM, direct strategy (one model per horizon) |
| [`notebooks/04_member3_mlp.ipynb`](notebooks/04_member3_mlp.ipynb) | Member 3 | Multilayer perceptron, multi-output (MIMO), seed ensemble |

## Agreed set-up (implemented in `src/common.py`)

* **Target:** daily mean of hourly PJME load (MW). Horizons *h* = 1…7 days.
* **Preprocessing:** sort, average 4 duplicated DST hours, interpolate 30 missing hours, hour-ending → hour-beginning, daily mean, drop the incomplete last day. Outliers (heat waves, Hurricane Sandy) are kept, because they are real demand.
* **Split:** train 2002–2014 · validation 2015–2016 (tuning) · test 2017-01-01 → 2018-08-02 (used once).
* **Evaluation:** expanding-window rolling origin, every day is an origin, parameters re-estimated every 91 days.
* **Metrics:** MAE, RMSE, MAPE, MASE (scaled by the in-sample seasonal-naive MAE), bias; stability by quarter.
* **Baseline:** seasonal naive, ŷ(t+h) = y(t+h−7).
* **Exogenous information:** only calendar features known in advance (weekday, annual Fourier terms, US holidays).

## Repository layout

```
data/PJME_hourly.csv      PJM East hourly load (the series we model)
data/raw/                 the other regional files from the archive (not tracked, see .gitignore)
src/common.py             shared loading, features, rolling-origin evaluation, metrics, plot style
notebooks/                joint + individual notebooks (executed, outputs included)
results/                  test-period forecasts of every model (CSV), read by the joint notebook
```

## How to reproduce

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 02_member1_sarimax.ipynb   # ~15 min
jupyter nbconvert --to notebook --execute --inplace 03_member2_lightgbm.ipynb  # ~20 min
jupyter nbconvert --to notebook --execute --inplace 04_member3_mlp.ipynb       # ~5 min
jupyter nbconvert --to notebook --execute --inplace 01_joint_eda_problem_definition.ipynb
```
Run the individual notebooks before the joint one: section 7 of the joint notebook reads their forecasts from `results/`.
Times are for a 2-core laptop.

## Data and licence

"Hourly Energy Consumption" by Rob Mulla, Kaggle (https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption),
released under CC0 (public domain); original source PJM Interconnection. The PJME file is included in this repository.

## Collaboration

* `main` holds the reviewed versions; each member works on a branch (`eda`, `m1-sarimax`, `m2-lightgbm`, `m3-mlp`) and merges via pull request.
* Changes to `src/common.py` (the agreed protocol) need approval from all three members.
* Notebooks are committed with outputs so that results can be read on GitHub without re-running.
