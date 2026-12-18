"""
shedding.py
-----------
Load-shedding forecasting: features, day-by-day forecasting and serving.

Load shedding = demand the grid could not supply (MW), per region and day.
It behaves very differently from demand:
  * on many days it is exactly zero, then it jumps to hundreds of MW;
  * it has no steady upward trend, it comes in spells (a bad week of gas
    shortages, a heat wave) that fade within a few weeks.

So every region gets TWO outputs for every future day:
  1. a probability   - "how likely is any load shedding that day?"  (classifier)
  2. an expected size - "how many MW is expected to be cut?"         (regressor)
The expected size already includes the zero days, so it is an average
outcome, not the size of a single outage.

How the forecast is built:
  1. The regressor predicts one day ahead from recent load shedding, the demand
     forecast for that day, the day of week, the season and holidays. For longer
     forecasts it feeds its own prediction back in, day after day.
  2. Load shedding comes in spells, so for the first weeks "the next days look like
     the last 7 days" is hard to beat. The final expected MW therefore starts at the
     last-7-day level and fades into the model's path with a 20-day time constant:
         expected = w * recent level + (1 - w) * model path,   w = exp(-day / 20)
     (backtests showed this beats both the flat level and the raw model; see README).
  3. The classifier reads the probability of shedding off that same expected path.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from data_cleaning import REGIONS, load_future_holidays
from prediction import recursive_forecast as demand_recursive_forecast

BASE_DIR = Path(__file__).resolve().parent
SHED_MODEL_PATH = BASE_DIR / "models" / "shedding_models.pkl"

HORIZONS = [7, 15, 30, 60, 90]
EVENT_MW = 10.0              # a "load-shedding day" = at least this many MW cut in the region
LOOKBACK = 392               # days of history kept for the long averages
LAGS = [1, 2, 3, 7, 14, 21, 28]
BAND_FLOOR = 20.0            # MW; minimum scale for the likely-range band
BLEND_TAU = 20.0             # days; how fast "same as this week" fades into the model's path
BUCKETS = [("Days 1-7", 1, 7), ("Days 8-30", 8, 30), ("Days 31-90", 31, 90)]

SHED_FEATURES = (
    [f"shed_lag_{k}" for k in LAGS]
    + ["shed_mean_7", "shed_mean_28", "shed_mean_90", "shed_mean_365"]
    + ["demand_mw", "demand_vs_28"]
    + ["dow", "is_friday", "is_saturday"]
    + ["month_sin", "month_cos", "doy_sin", "doy_cos"]
    + ["hol_national", "hol_religious", "hol_ramadan"]
)


def shed_feature_row(sh, dm, date, demand_today, holiday_cat):
    """
    Features for `date`, built only from values BEFORE it.
    sh : numpy array of past load shedding (MW), oldest first
    dm : numpy array of past demand (MW), oldest first
    demand_today : demand for `date` (the real value in training, the demand
                   forecast when forecasting the future)
    """
    row = [sh[-k] for k in LAGS]
    row += [sh[-7:].mean(), sh[-28:].mean(), sh[-90:].mean(), sh[-365:].mean()]
    base = dm[-28:].mean()
    row += [demand_today, demand_today / base if base else 1.0]
    dow = date.dayofweek                      # Monday=0 ... Sunday=6
    row += [dow, int(dow == 4), int(dow == 5)]  # Bangladesh weekend: Fri, Sat
    doy = date.dayofyear
    row += [
        np.sin(2 * np.pi * date.month / 12), np.cos(2 * np.pi * date.month / 12),
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
    ]
    row += [int(holiday_cat == 1), int(holiday_cat == 2), int(holiday_cat == 3)]
    return row


def build_shed_training_frame(shed, demand, holiday_cat):
    """X (features), y (MW) and y_event (1 if >= EVENT_MW) for every day with enough history."""
    s = shed.to_numpy(dtype=float)
    d = demand.to_numpy(dtype=float)
    idx = shed.index
    hol = holiday_cat.reindex(idx).fillna(0).astype(int).to_numpy()
    X, dates = [], []
    for i in range(LOOKBACK, len(s)):
        X.append(shed_feature_row(s[:i], d[:i], idx[i], d[i], hol[i]))
        dates.append(idx[i])
    di = pd.DatetimeIndex(dates)
    X = pd.DataFrame(X, columns=SHED_FEATURES, index=di)
    y = pd.Series(s[LOOKBACK:], index=di, name="shed_mw")
    return X, y, (y >= EVENT_MW).astype(int).rename("event")


def shed_recursive_forecast(model, shed_hist, demand_hist, demand_future, start_date, days,
                            holiday_lookup=None):
    """
    The model's own day-by-day path of expected load shedding (MW), feeding each
    prediction back in as history for the next day.

    shed_hist, demand_hist : pandas Series ending the day before start_date
    demand_future          : array with the demand forecast for each future day
    """
    holiday_lookup = holiday_lookup or {}
    sh = list(shed_hist.to_numpy(dtype=float)[-LOOKBACK:])
    dm = list(demand_hist.to_numpy(dtype=float)[-LOOKBACK:])
    dates = pd.date_range(start_date, periods=days, freq="D")
    preds = []
    for j, d in enumerate(dates):
        dem_today = float(demand_future[j])
        row = shed_feature_row(np.array(sh), np.array(dm), d, dem_today, holiday_lookup.get(d, 0))
        p = max(0.0, float(model.predict(pd.DataFrame([row], columns=SHED_FEATURES))[0]))
        preds.append(p)
        sh.append(p)
        dm.append(dem_today)
        sh.pop(0)
        dm.pop(0)
    return pd.Series(preds, index=dates, name="expected_mw")


def blend_with_recent_level(model_path, shed_hist, tau=BLEND_TAU):
    """Start at the last-7-day level and fade into the model's own path."""
    level = float(shed_hist.iloc[-7:].mean())
    day = np.arange(1, len(model_path) + 1)
    w = np.exp(-day / tau)
    out = w * level + (1 - w) * model_path.to_numpy()
    return pd.Series(np.clip(out, 0, None), index=model_path.index, name="expected_mw")


def path_feature_rows(shed_hist, demand_hist, demand_future, path, holiday_lookup=None):
    """Feature rows for every day of a forecast, using `path` as the shedding history."""
    holiday_lookup = holiday_lookup or {}
    sh = list(shed_hist.to_numpy(dtype=float)[-LOOKBACK:])
    dm = list(demand_hist.to_numpy(dtype=float)[-LOOKBACK:])
    rows = []
    for j, d in enumerate(path.index):
        dem_today = float(demand_future[j])
        rows.append(shed_feature_row(np.array(sh), np.array(dm), d, dem_today,
                                     holiday_lookup.get(d, 0)))
        sh.append(float(path.iloc[j]))
        dm.append(dem_today)
        sh.pop(0)
        dm.pop(0)
    return pd.DataFrame(rows, columns=SHED_FEATURES, index=path.index)


def expected_path(model, shed_hist, demand_hist, demand_future, start_date, days,
                  holiday_lookup=None):
    """
    Final expected load shedding (MW) for each day, plus the feature rows the
    probability model needs. Used for both the website and the backtests.
    """
    own = shed_recursive_forecast(model, shed_hist, demand_hist, demand_future,
                                  start_date, days, holiday_lookup)
    final = blend_with_recent_level(own, shed_hist)
    rows = path_feature_rows(shed_hist, demand_hist, demand_future, final, holiday_lookup)
    return final, rows


def apply_calibration(prob, platt):
    """
    Pull over-confident probabilities back toward what really happened in backtests
    (Platt scaling: a straight line on the log-odds, fitted on all regions' backtests).
    """
    p = np.clip(np.asarray(prob, dtype=float), 1e-3, 1 - 1e-3)
    z = platt["coef"] * np.log(p / (1 - p)) + platt["intercept"]
    return 1 / (1 + np.exp(-z))


def risk_level(prob):
    """Plain-language label for a probability of load shedding."""
    if prob >= 0.60:
        return "High"
    if prob >= 0.30:
        return "Moderate"
    return "Low"


# ----------------------------------------------------------------------------
# Loading models + serving forecasts to the web app
# ----------------------------------------------------------------------------
def load_shed_bundle(path=SHED_MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def forecast_shedding(shed_bundle, demand_bundle, clean_df, region, days):
    """Return a dict ready to be turned into JSON by the web app."""
    info = shed_bundle["regions"][region]
    shed = clean_df[f"{region}_shed"]
    demand = clean_df[f"{region}_demand"]
    start = shed.index.max() + pd.Timedelta(days=1)
    hol = {pd.Timestamp(k): v for k, v in load_future_holidays().items()}

    # Demand forecast for the same days (from the demand models)
    dem_fc = demand_recursive_forecast(demand_bundle["regions"][region]["model"],
                                       demand, start, days, hol)
    exp, rows = expected_path(info["regressor"], shed, demand, dem_fc.to_numpy(),
                              start, days, hol)
    raw_prob = info["classifier"].predict_proba(rows)[:, 1]
    prob = pd.Series(apply_calibration(raw_prob, shed_bundle["platt"]), index=exp.index)

    # Likely range: relative misses seen in backtesting, by how far ahead the day is
    lower, upper = [], []
    for j, v in enumerate(exp.values, start=1):
        half = shed_bundle["bands"][_bucket_name(j)] * max(v, BAND_FLOOR)
        lower.append(max(0.0, v - half))
        upper.append(v + half)
    lower, upper = np.array(lower), np.array(upper)

    peak_i = int(np.argmax(exp.values))
    risk_i = int(np.argmax(prob.values))
    return {
        "region": region,
        "regressor": info["best_regressor"],
        "classifier": info["best_classifier"],
        "start": str(exp.index[0].date()),
        "end": str(exp.index[-1].date()),
        "dates": [str(d.date()) for d in exp.index],
        "expected_mw": [round(float(v), 1) for v in exp.values],
        "lower": [round(float(v), 1) for v in lower],
        "upper": [round(float(v), 1) for v in upper],
        "probability": [round(float(v), 3) for v in prob.values],
        "demand_forecast": [round(float(v), 1) for v in dem_fc.values],
        "peak": {"date": str(exp.index[peak_i].date()),
                 "mw": round(float(exp.values[peak_i]), 1),
                 "mw_upper": round(float(upper[peak_i]), 1)},
        "highest_risk": {"date": str(prob.index[risk_i].date()),
                         "probability": round(float(prob.values[risk_i]), 3)},
        "average_mw": round(float(exp.mean()), 1),
        "expected_days": round(float(prob.sum()), 1),
        "average_probability": round(float(prob.mean()), 3),
        "risk": risk_level(float(prob.mean())),
        "high_risk_days": int((prob >= 0.60).sum()),
        "recent": {
            "last_28_avg_mw": round(float(shed.iloc[-28:].mean()), 1),
            "last_28_days_with_shedding": int((shed.iloc[-28:] >= EVENT_MW).sum()),
            "last_365_days_with_shedding": int((shed.iloc[-365:] >= EVENT_MW).sum()),
            "last_365_peak_mw": round(float(shed.iloc[-365:].max()), 1),
        },
    }


def _bucket_name(day_number):
    for name, lo, hi in BUCKETS:
        if lo <= day_number <= hi:
            return name
    return BUCKETS[-1][0]


if __name__ == "__main__":
    # Quick command-line test:  python shedding.py
    from data_cleaning import clean_data
    from prediction import load_bundle
    clean, _ = clean_data()
    res = forecast_shedding(load_shed_bundle(), load_bundle(), clean, "Dhaka", 7)
    for d, e, p in zip(res["dates"], res["expected_mw"], res["probability"]):
        print(d, f"{e:7.1f} MW   chance {p:.0%}")
