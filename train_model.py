"""
train_model.py
--------------
Step 2: train five models for every region, compare them on held-out history,
keep the best one per region and save everything to models/trained_models.pkl.

Run:  python train_model.py          (takes a few minutes)

Validation method (rolling-origin backtest):
  We pretend today is 270, 180 and 90 days before the end of the data.
  For each pretend-today we train on everything before it, forecast the next
  90 days the same way the website does, and compare against what really
  happened.  The model with the lowest average MAPE wins for that region.
  This avoids "peeking" at the future, which a random train/test split would do.
"""
import pickle
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from data_cleaning import clean_data, REGIONS
from prediction import (MODEL_PATH, build_training_frame, recursive_forecast,
                        MAX_LOOKBACK)

warnings.filterwarnings("ignore")

VALIDATION_HORIZON = 90
VALIDATION_ORIGINS = [270, 180, 90]   # days before the end of the data
SEED = 42


def make_models():
    """The five candidate models. A fresh copy is built for every fit."""
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=SEED),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            colsample_bytree=0.9, random_state=SEED, n_jobs=-1, verbosity=0),
    }


def mape(actual, pred):
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def score(actual, pred):
    return {
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "MAPE": mape(np.asarray(actual), np.asarray(pred)),
        "R2": float(r2_score(actual, pred)),
    }


def naive_forecast(history, dates):
    """Benchmark: average of the last 4 same weekdays before the origin."""
    h = history.iloc[-28:]
    by_dow = h.groupby(h.index.dayofweek).mean()
    return pd.Series([by_dow[d.dayofweek] for d in dates], index=dates)


def train_region(region, series, hol):
    X, y = build_training_frame(series, hol)
    end = series.index.max()
    results = {name: {"preds": [], "actuals": []} for name in make_models()}
    results["Naive weekday average"] = {"preds": [], "actuals": []}
    validation_curve = {}

    for k, back in enumerate(VALIDATION_ORIGINS):
        origin = end - pd.Timedelta(days=back - 1)          # first day to predict
        horizon_dates = pd.date_range(origin, periods=VALIDATION_HORIZON)
        horizon_dates = horizon_dates[horizon_dates <= end]
        train_mask = X.index < origin
        history = series[series.index < origin]
        actual = series.reindex(horizon_dates)

        for name, model in make_models().items():
            model.fit(X[train_mask], y[train_mask])
            # Holidays are known in the past, so use real ones for validation.
            hol_lookup = {d: int(hol.get(d, 0)) for d in horizon_dates}
            pred = recursive_forecast(model, history, origin, len(horizon_dates), hol_lookup)
            results[name]["preds"].append(pred.values)
            results[name]["actuals"].append(actual.values)
            if k == len(VALIDATION_ORIGINS) - 1:
                validation_curve[name] = pred

        nv = naive_forecast(history, horizon_dates)
        results["Naive weekday average"]["preds"].append(nv.values)
        results["Naive weekday average"]["actuals"].append(actual.values)

    metrics = {}
    for name, r in results.items():
        a, p = np.concatenate(r["actuals"]), np.concatenate(r["preds"])
        metrics[name] = score(a, p)

    candidates = {n: m for n, m in metrics.items() if n != "Naive weekday average"}
    best_name = min(candidates, key=lambda n: candidates[n]["MAPE"])

    # Final model: refit the winner on ALL available history
    final_model = make_models()[best_name]
    final_model.fit(X, y)

    last_origin = end - pd.Timedelta(days=VALIDATION_ORIGINS[-1] - 1)
    vdates = pd.date_range(last_origin, periods=VALIDATION_HORIZON)
    vdates = vdates[vdates <= end]
    validation = {
        "dates": [str(d.date()) for d in vdates],
        "actual": [round(float(v), 1) for v in series.reindex(vdates)],
        "predicted": [round(float(v), 1) for v in validation_curve[best_name]],
    }
    return {
        "best_model": best_name,
        "model": final_model,
        "metrics": metrics,
        "rmse": metrics[best_name]["RMSE"],
        "validation": validation,
        "n_train_days": int(len(X)),
    }


def main():
    t0 = time.time()
    clean, report = clean_data(verbose=True)
    hol = clean["holiday_cat"]
    bundle = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "data_start": str(clean.index.min().date()),
        "data_end": str(clean.index.max().date()),
        "cleaning_report": report,
        "validation_setup": {
            "horizon_days": VALIDATION_HORIZON,
            "origins_days_before_end": VALIDATION_ORIGINS,
            "selection_metric": "MAPE",
        },
        "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "regions": {},
    }

    print("\nTraining 5 models x 9 regions ...")
    for region in REGIONS:
        t1 = time.time()
        info = train_region(region, clean[f"{region}_demand"], hol)
        bundle["regions"][region] = info
        m = info["metrics"][info["best_model"]]
        print(f"  {region:11s} best = {info['best_model']:18s} "
              f"MAPE {m['MAPE']:.2f}%  MAE {m['MAE']:.0f} MW  ({time.time()-t1:.0f}s)")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    # Also write a human-readable table of all results
    rows = []
    for region, info in bundle["regions"].items():
        for model, m in info["metrics"].items():
            rows.append({"region": region, "model": model,
                         "selected": model == info["best_model"], **m})
    pd.DataFrame(rows).round(3).to_csv(MODEL_PATH.parent / "model_metrics.csv", index=False)
    print(f"\nSaved {MODEL_PATH}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
