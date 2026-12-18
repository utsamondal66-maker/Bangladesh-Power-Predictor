"""
train_shedding.py
-----------------
Train the load-shedding models for every region, compare them on held-out
history, keep the best of each kind and save everything to
models/shedding_models.pkl.

Run:  python train_shedding.py          (takes several minutes)

Two kinds of model per region
  * Regressor   - expected load shedding in MW (zero days included)
  * Classifier  - probability that the day has load shedding (>= 10 MW)

Validation method (rolling-origin backtest), same idea as the demand models:
  We pretend today is 450, 360, 270, 180 and 90 days before the end of the
  data. For each pretend-today we train on everything before it and forecast
  the next 90 days the way the website does (including a demand forecast made
  only from data before that day), then compare with what really happened.
  Five windows are used because load shedding comes in spells and seasons,
  and one window could be lucky or unlucky.
    - the regressor with the lowest RMSE wins (RMSE punishes missing a big spell)
    - the classifier with the lowest Brier score wins (it rewards honest
      probabilities, not just correct yes/no answers)
  Simple benchmarks are scored too, and they are tough ones for load shedding because
  spells persist: "the next days look like the last 7 days" (MW) and "the next days
  are shedding days as often as the last 14 were" (chance).
  Every regressor is combined with the last-7-day level (see shedding.py), so the
  comparison is between ways of describing what happens AFTER the spell fades.
"""
import pickle
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, brier_score_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from data_cleaning import clean_data, REGIONS
from prediction import build_training_frame, recursive_forecast as demand_forecast
from shedding import (SHED_MODEL_PATH, BUCKETS, EVENT_MW, BLEND_TAU, BAND_FLOOR,
                      build_shed_training_frame, expected_path)

warnings.filterwarnings("ignore")

VALIDATION_HORIZON = 90
VALIDATION_ORIGINS = [450, 360, 270, 180, 90]   # days before the end of the data
SEED = 42
BENCH_REG = "Last-7-day average"
BENCH_CLF = "Last-14-day share of shedding days"


class ConstantClassifier:
    """Used only if a region never (or always) had load shedding in the training data."""
    def __init__(self, p):
        self.p = float(p)

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def make_regressors():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, random_state=SEED, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=SEED),
        "XGBoost": XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.9, random_state=SEED, n_jobs=1, verbosity=0),
    }


def make_classifiers():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=8, random_state=SEED, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.9, random_state=SEED, n_jobs=1, verbosity=0),
    }


def fit_classifier(model, X, y):
    if y.nunique() < 2:
        return ConstantClassifier(float(y.iloc[0]))
    model.fit(X, y)
    return model


def reg_scores(actual, pred):
    return {
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "R2": float(r2_score(actual, pred)),
    }


def clf_scores(actual, prob):
    out = {
        "Brier": float(brier_score_loss(actual, prob)),
        "Accuracy": float(accuracy_score(actual, prob >= 0.5)),
        "AUC": float(roc_auc_score(actual, prob)) if len(set(actual)) > 1 else float("nan"),
    }
    return out


def bucket_masks(n_days):
    """Boolean masks (over day 1..n_days) for each forecast-distance bucket."""
    day = np.arange(1, n_days + 1)
    return {name: (day >= lo) & (day <= hi) for name, lo, hi in BUCKETS}


def train_region(region, clean, hol, demand_bundle=None):
    shed = clean[f"{region}_shed"]
    demand = clean[f"{region}_demand"]
    X, y, y_ev = build_shed_training_frame(shed, demand, hol)
    Xd, yd = build_training_frame(demand, hol)        # features for the demand helper model
    end = shed.index.max()

    # Pass 1: expected MW. Every origin gets its own demand forecast, built only from
    # data before the origin, so the backtest does not peek at future demand.
    reg_res = {n: {"p": [], "a": []} for n in make_regressors()}
    reg_res[BENCH_REG] = {"p": [], "a": []}
    keep = {}                                         # rows/paths kept for pass 2
    for back in VALIDATION_ORIGINS:
        origin = end - pd.Timedelta(days=back - 1)
        dates = pd.date_range(origin, periods=VALIDATION_HORIZON)
        dates = dates[dates <= end]
        hol_lookup = {d: int(hol.get(d, 0)) for d in dates}
        mask = X.index < origin
        dem_model = make_regressors()["Ridge Regression"]
        dem_model.fit(Xd[Xd.index < origin], yd[yd.index < origin])
        dem_fc = demand_forecast(dem_model, demand[demand.index < origin], origin,
                                 len(dates), hol_lookup).to_numpy()
        actual = shed.reindex(dates).to_numpy()
        keep[back] = {"dates": dates, "actual": actual, "paths": {}}
        for name, model in make_regressors().items():
            model.fit(X[mask], y[mask])
            path, rows = expected_path(
                model, shed[shed.index < origin], demand[demand.index < origin],
                dem_fc, origin, len(dates), hol_lookup)
            reg_res[name]["p"].append(path.to_numpy())
            reg_res[name]["a"].append(actual)
            keep[back]["paths"][name] = rows
            keep[back].setdefault("pred", {})[name] = path.to_numpy()
        bench = float(shed[shed.index < origin].iloc[-7:].mean())
        reg_res[BENCH_REG]["p"].append(np.full(len(dates), bench))
        reg_res[BENCH_REG]["a"].append(actual)

    reg_metrics = {n: reg_scores(np.concatenate(r["a"]), np.concatenate(r["p"]))
                   for n, r in reg_res.items()}
    best_reg = min((n for n in reg_metrics if n != BENCH_REG), key=lambda n: reg_metrics[n]["RMSE"])

    # Accuracy by how far ahead the day is (shows honestly how skill fades)
    horizon_table = []
    for name, m in bucket_masks(VALIDATION_HORIZON).items():
        def pool(key, which):
            return np.concatenate([np.asarray(v)[m[:len(v)]] for v in reg_res[which][key]])
        a, p, b = pool("a", best_reg), pool("p", best_reg), pool("p", BENCH_REG)
        horizon_table.append({
            "bucket": name,
            "model_MAE": float(mean_absolute_error(a, p)),
            "bench_MAE": float(mean_absolute_error(a, b)),
            "model_RMSE": float(np.sqrt(mean_squared_error(a, p))),
            "bench_RMSE": float(np.sqrt(mean_squared_error(a, b))),
        })

    # Pass 2: probabilities, read off the selected regressor's day-by-day path
    clf_res = {n: {"p": [], "a": []} for n in make_classifiers()}
    clf_res[BENCH_CLF] = {"p": [], "a": []}
    for back in VALIDATION_ORIGINS:
        origin = end - pd.Timedelta(days=back - 1)
        k = keep[back]
        rows = k["paths"][best_reg]
        actual_ev = (k["actual"] >= EVENT_MW).astype(int)
        mask = X.index < origin
        for name, model in make_classifiers().items():
            model = fit_classifier(model, X[mask], y_ev[mask])
            clf_res[name]["p"].append(model.predict_proba(rows)[:, 1])
            clf_res[name]["a"].append(actual_ev)
        rate = float((shed[shed.index < origin].iloc[-14:] >= EVENT_MW).mean())
        clf_res[BENCH_CLF]["p"].append(np.full(len(rows), rate))
        clf_res[BENCH_CLF]["a"].append(actual_ev)

    clf_metrics = {n: clf_scores(np.concatenate(r["a"]), np.concatenate(r["p"]))
                   for n, r in clf_res.items()}
    best_clf = min((n for n in clf_metrics if n != BENCH_CLF), key=lambda n: clf_metrics[n]["Brier"])

    # Reliability check for the chosen classifier: do "70% chance" days really happen ~70% of the time?
    pa = np.concatenate(clf_res[best_clf]["p"])
    aa = np.concatenate(clf_res[best_clf]["a"])
    calibration = []
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0001)]:
        sel = (pa >= lo) & (pa < hi)
        if sel.sum() >= 10:
            calibration.append({"range": f"{int(lo*100)}-{min(100, int(round(hi*100)))}%",
                                "predicted": float(pa[sel].mean()),
                                "actual": float(aa[sel].mean()), "days": int(sel.sum())})

    backtest = {"reg_actual": [np.asarray(a) for a in reg_res[best_reg]["a"]],
                "reg_pred": [np.asarray(p) for p in reg_res[best_reg]["p"]],
                "clf_prob": [np.asarray(p) for p in clf_res[best_clf]["p"]],
                "clf_actual": [np.asarray(a) for a in clf_res[best_clf]["a"]]}

    # Final models: refit the winners on ALL available history
    final_reg = make_regressors()[best_reg]
    final_reg.fit(X, y)
    final_clf = fit_classifier(make_classifiers()[best_clf], X, y_ev)

    # Latest test window, for the chart on the website
    last = keep[VALIDATION_ORIGINS[-1]]
    validation = {
        "dates": [str(d.date()) for d in last["dates"]],
        "actual": [round(float(v), 1) for v in last["actual"]],
        "predicted": [round(float(v), 1) for v in last["pred"][best_reg]],
    }
    return {
        "best_regressor": best_reg, "regressor": final_reg,
        "best_classifier": best_clf, "classifier": final_clf,
        "reg_metrics": reg_metrics, "clf_metrics": clf_metrics,
        "horizon_table": horizon_table,
        "calibration": calibration, "validation": validation, "backtest": backtest,
        "event_rate": float(y_ev.mean()), "n_train_days": int(len(X)), "blend_tau": BLEND_TAU,
        "n_backtest_days": int(len(np.concatenate(reg_res[best_reg]["a"]))),
    }


def fit_calibration(bundle):
    """
    Probabilities from the models are too extreme (e.g. "90%" days really happen ~65% of the time).
    Fit ONE straight line on the log-odds, pooled over all regions, and check it honestly:
    fit on four of the five backtest windows, score on the fifth, repeat.
    """
    def logit(p):
        p = np.clip(p, 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))

    n_win = len(VALIDATION_ORIGINS)
    regs = list(bundle["regions"].values())
    z = [np.concatenate([i["backtest"]["clf_prob"][w] for i in regs]) for w in range(n_win)]
    a = [np.concatenate([i["backtest"]["clf_actual"][w] for i in regs]) for w in range(n_win)]

    def fit(ws):
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(logit(np.concatenate([z[w] for w in ws])).reshape(-1, 1),
               np.concatenate([a[w] for w in ws]))
        return {"coef": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0])}

    from shedding import apply_calibration
    before, after = [], []
    for hold in range(n_win):
        cal = fit([w for w in range(n_win) if w != hold])
        before.append(brier_score_loss(a[hold], z[hold]))
        after.append(brier_score_loss(a[hold], apply_calibration(z[hold], cal)))
    platt = fit(range(n_win))
    platt.update({"brier_before_cv": float(np.mean(before)), "brier_after_cv": float(np.mean(after))})
    print(f"\nProbability calibration (checked on windows it was not fitted on): "
          f"Brier {platt['brier_before_cv']:.4f} -> {platt['brier_after_cv']:.4f}")

    # Re-score every region's chosen probability model and its reliability table after calibration
    for info in bundle["regions"].values():
        bt = info["backtest"]
        pa = apply_calibration(np.concatenate(bt["clf_prob"]), platt)
        aa = np.concatenate(bt["clf_actual"])
        info["clf_metrics_raw"] = dict(info["clf_metrics"])
        info["clf_metrics"][info["best_classifier"]] = clf_scores(aa, pa)
        info["calibration"] = reliability_table(pa, aa)
    bundle["platt"] = platt


def fit_bands(bundle):
    """
    "Likely range" (about 80%) around the expected MW.
    Load shedding is zero on many days and jumps on others, so a fixed +/- RMSE band does not
    work. Instead the relative miss |actual - expected| / max(expected, 20 MW) is pooled over
    ALL regions and backtest windows, for each forecast distance, and its 80th percentile is the
    half-width. The range therefore scales with the expected level (wider in a severe spell).
    Coverage is checked on windows that were left out of the fit.
    """
    n_win = len(VALIDATION_ORIGINS)
    regs = list(bundle["regions"].values())
    out, coverage = {}, {}
    for name, lo, hi in BUCKETS:
        per_win = []
        for w in range(n_win):
            parts = []
            for info in regs:
                a = info["backtest"]["reg_actual"][w]
                p = info["backtest"]["reg_pred"][w]
                day = np.arange(1, len(a) + 1)
                m = (day >= lo) & (day <= hi)
                parts.append((np.abs(a - p) / np.maximum(p, BAND_FLOOR))[m])
            per_win.append(np.concatenate(parts))
        out[name] = float(np.percentile(np.concatenate(per_win), 80))
        cov = []
        for hold in range(n_win):
            rest = np.concatenate([per_win[w] for w in range(n_win) if w != hold])
            cov.append(float(np.mean(per_win[hold] <= np.percentile(rest, 80))))
        coverage[name] = float(np.mean(cov))
        print(f"  Likely range {name:11s}: half-width {out[name]:.2f} x expected; "
              f"actual fell inside on {coverage[name]:.0%} of unseen days (target 80%)")
    bundle["bands"] = out
    bundle["band_coverage"] = coverage


def reliability_table(p, a):
    out = []
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0001)]:
        sel = (p >= lo) & (p < hi)
        if sel.sum() >= 10:
            out.append({"range": f"{int(lo*100)}-{min(100, int(round(hi*100)))}%",
                        "predicted": float(p[sel].mean()), "actual": float(a[sel].mean()),
                        "days": int(sel.sum())})
    return out


def main(regions=None, save=True, bundle=None):
    t0 = time.time()
    clean, report = clean_data(verbose=False)
    hol = clean["holiday_cat"]
    if bundle is None:
        bundle = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "data_start": str(clean.index.min().date()),
            "data_end": str(clean.index.max().date()),
            "event_mw": EVENT_MW,
            "validation_setup": {
                "horizon_days": VALIDATION_HORIZON,
                "origins_days_before_end": VALIDATION_ORIGINS,
                "regressor_metric": "RMSE", "classifier_metric": "Brier score",
            },
            "versions": {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__},
            "regions": {},
        }
    print("Training load-shedding models (expected MW + chance of shedding) ...")
    for region in (regions or REGIONS):
        t1 = time.time()
        info = train_region(region, clean, hol)
        bundle["regions"][region] = info
        rm, cm = info["reg_metrics"], info["clf_metrics"]
        br, bc = info["best_regressor"], info["best_classifier"]
        print(f"  {region:11s} MW: {br:17s} RMSE {rm[br]['RMSE']:6.0f} (benchmark {rm[BENCH_REG]['RMSE']:6.0f}) | "
              f"chance: {bc:19s} Brier {cm[bc]['Brier']:.3f} (benchmark {cm[BENCH_CLF]['Brier']:.3f})  "
              f"({time.time()-t1:.0f}s)", flush=True)

    if save and len(bundle["regions"]) == len(REGIONS):
        fit_calibration(bundle)
        fit_bands(bundle)
        for info in bundle["regions"].values():
            info.pop("backtest", None)           # no need to store the raw backtest arrays
        SHED_MODEL_PATH.parent.mkdir(exist_ok=True)
        with open(SHED_MODEL_PATH, "wb") as f:
            pickle.dump(bundle, f)
        write_metrics_csv(bundle)
        print(f"\nSaved {SHED_MODEL_PATH}  (total {time.time()-t0:.0f}s)")
    return bundle


def write_metrics_csv(bundle):
    rows = []
    for region, info in bundle["regions"].items():
        for model, m in info["reg_metrics"].items():
            rows.append({"region": region, "kind": "expected MW", "model": model,
                         "selected": model == info["best_regressor"], **m})
        for model, m in info["clf_metrics"].items():
            rows.append({"region": region, "kind": "chance of shedding", "model": model,
                         "selected": model == info["best_classifier"], **m})
    pd.DataFrame(rows).round(3).to_csv(SHED_MODEL_PATH.parent / "shedding_metrics.csv", index=False)


if __name__ == "__main__":
    main()
