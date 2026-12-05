"""
Shared, group-agreed utilities for the PJM East (PJME) load forecasting project.

Everything that must be identical across the three individual models lives here:
  * data loading and preprocessing (hourly -> daily average load),
  * the calendar / holiday features that are known in advance,
  * the train / validation / test periods,
  * the rolling-origin evaluation loop,
  * the error metrics (MAE, RMSE, MAPE, MASE).

Each member imports this module so that every model is trained and scored on
exactly the same data, origins and horizons.
"""
from __future__ import annotations

import time
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths and agreed constants
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "PJME_hourly.csv"
RESULTS_DIR = REPO_ROOT / "results"

HORIZON = 7                     # forecast days 1..7 ahead
SEASON = 7                      # weekly seasonality of daily load
TRAIN_END = pd.Timestamp("2014-12-31")
VAL_START, VAL_END = pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31")
TEST_START, TEST_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-02")
REFIT_EVERY = 91                # days between parameter re-estimations (quarterly)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_hourly(path: Path | str = DATA_PATH) -> pd.Series:
    """Load the raw hourly PJME series and fix the timestamp problems found in the EDA.

    * 4 duplicated timestamps (autumn DST change)        -> averaged
    * 30 missing hours (mostly spring DST change)        -> time interpolation
    """
    df = pd.read_csv(path, parse_dates=["Datetime"])
    s = df.groupby("Datetime")["PJME_MW"].mean().sort_index()
    full_index = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(full_index).interpolate(method="time")
    s.index.name = "Datetime"
    s.name = "PJME_MW"
    return s


def load_daily(path: Path | str = DATA_PATH) -> pd.Series:
    """Daily average load (MW). Equivalent to daily energy (MWh) / 24.

    Hour-ending convention: the value stamped 00:00 belongs to the previous day,
    so we shift timestamps back by one hour before aggregating. The final,
    incomplete day (2018-08-03, a single hour) is removed.
    """
    s = load_hourly(path)
    s.index = s.index - pd.Timedelta(hours=1)
    counts = s.resample("D").count()
    daily = s.resample("D").mean()
    daily = daily[counts >= 23]          # keep DST days (23h), drop partial days
    daily = daily.loc[: TEST_END]
    daily.index.freq = "D"
    daily.name = "load_MW"
    return daily


def us_holidays(start_year: int = 2001, end_year: int = 2019) -> set:
    """US federal holidays (observed) plus the commonly 'bridged' days."""
    hol = holidays.US(years=range(start_year, end_year + 1), observed=True)
    days = set(pd.Timestamp(d) for d in hol.keys())
    for y in range(start_year, end_year + 1):
        days.add(pd.Timestamp(f"{y}-12-24"))
        days.add(pd.Timestamp(f"{y}-12-31"))
        # Day after Thanksgiving (4th Thursday of November + 1)
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="D")
        thanksgiving = nov[nov.dayofweek == 3][3]
        days.add(thanksgiving + pd.Timedelta(days=1))
    return days


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic calendar features: known in advance for any forecast horizon."""
    hol = us_holidays()
    out = pd.DataFrame(index=index)
    out["dow"] = index.dayofweek
    out["is_weekend"] = (index.dayofweek >= 5).astype(int)
    out["month"] = index.month
    out["doy"] = index.dayofyear
    out["holiday"] = np.array([d in hol for d in index.normalize()], dtype=int)
    return out


def fourier_terms(index: pd.DatetimeIndex, period: float = 365.25, K: int = 3) -> pd.DataFrame:
    """Sine/cosine pairs for annual seasonality, based on days since a fixed epoch."""
    t = (index - pd.Timestamp("2000-01-01")).days.values.astype(float)
    cols = {}
    for k in range(1, K + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * t / period)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * t / period)
    return pd.DataFrame(cols, index=index)


# --------------------------------------------------------------------------
# Rolling-origin evaluation (group-agreed protocol)
# --------------------------------------------------------------------------
def rolling_origin(y: pd.Series, model, start: pd.Timestamp, end: pd.Timestamp,
                   horizon: int = HORIZON, refit_every: int = REFIT_EVERY,
                   verbose: bool = True) -> pd.DataFrame:
    """Expanding-window rolling-origin evaluation.

    Origins are *every day* from start-1 to end-horizon, so every target day in
    [start, end] is forecast at every horizon 1..7 and each horizon has the same
    number of forecasts. Parameters are re-estimated every `refit_every` days
    using all data up to the origin; between refits the fitted model only
    receives the newly observed data (no re-estimation).

    `model` must implement:
        model.fit(y_hist)                -> estimate parameters on y_hist
        model.forecast(y_hist, horizon)  -> np.array of length `horizon`
                                            for days origin+1 .. origin+horizon
    (y_hist always ends at the origin; no future values are ever passed.)
    """
    origins = pd.date_range(start - pd.Timedelta(days=1), end - pd.Timedelta(days=horizon), freq="D")
    rows, last_fit, fit_times, t0 = [], None, [], time.time()
    for origin in origins:
        y_hist = y.loc[:origin]
        if last_fit is None or (origin - last_fit).days >= refit_every:
            tf = time.time()
            model.fit(y_hist)
            fit_times.append(time.time() - tf)
            last_fit = origin
        preds = np.asarray(model.forecast(y_hist, horizon), dtype=float)
        targets = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")
        for h, (td, p) in enumerate(zip(targets, preds), start=1):
            rows.append((origin, h, td, y.loc[td], p))
    res = pd.DataFrame(rows, columns=["origin", "h", "target_date", "y_true", "y_pred"])
    res.attrs["n_refits"] = len(fit_times)
    res.attrs["mean_fit_seconds"] = float(np.mean(fit_times))
    res.attrs["total_seconds"] = time.time() - t0
    if verbose:
        print(f"{len(origins)} origins, {len(fit_times)} refits, "
              f"mean fit {np.mean(fit_times):.2f}s, total {res.attrs['total_seconds']:.1f}s")
    return res


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def mase_scale(y: pd.Series, end: pd.Timestamp = TRAIN_END, m: int = SEASON) -> float:
    """In-sample MAE of the seasonal-naive (lag-7) forecast on the training period."""
    y_tr = y.loc[:end]
    return float(np.mean(np.abs(y_tr.values[m:] - y_tr.values[:-m])))


def metrics(y_true, y_pred, scale: float) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    e = y_true - y_pred
    return {
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "MAPE": 100 * np.mean(np.abs(e) / np.abs(y_true)),
        "MASE": np.mean(np.abs(e)) / scale,
        "Bias": np.mean(-e),          # positive = over-forecast
    }


def score(res: pd.DataFrame, scale: float, by_horizon: bool = True) -> pd.DataFrame:
    """Metrics overall and (optionally) per horizon for a rolling_origin result."""
    overall = pd.DataFrame([metrics(res.y_true, res.y_pred, scale)], index=["all"])
    if not by_horizon:
        return overall
    per_h = res.groupby("h").apply(lambda g: pd.Series(metrics(g.y_true, g.y_pred, scale)))
    per_h.index = [f"h={h}" for h in per_h.index]
    return pd.concat([per_h, overall])


def stability(res: pd.DataFrame, scale: float, freq: str = "QE") -> pd.DataFrame:
    """MAE per calendar quarter of the target date: used to judge stability over time."""
    g = res.groupby(pd.Grouper(key="target_date", freq=freq))
    return g.apply(lambda d: pd.Series({"MAE": np.mean(np.abs(d.y_true - d.y_pred)),
                                        "MASE": np.mean(np.abs(d.y_true - d.y_pred)) / scale}))


# --------------------------------------------------------------------------
# Shared plot style (same look in every notebook)
# --------------------------------------------------------------------------
COLORS = {"actual": "#52514e", "baseline": "#eb6834", "sarimax": "#2a78d6",
          "lightgbm": "#1baf7a", "mlp": "#6250d6", "neutral": "#9a9890"}


def set_plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.figsize": (11, 4), "figure.dpi": 100, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0",
        "grid.linewidth": 0.6, "axes.edgecolor": "#9a9890", "axes.labelcolor": "#52514e",
        "xtick.color": "#52514e", "ytick.color": "#52514e", "lines.linewidth": 1.4,
        "axes.titleweight": "bold", "axes.titlesize": 12, "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                             "#e87ba4", "#008300", "#6250d6", "#e34948"]),
    })


def save_predictions(res: pd.DataFrame, name: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    res.to_csv(path, index=False)
    return path
