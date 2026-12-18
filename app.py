"""
app.py
------
The website. Run with:   python app.py      then open http://127.0.0.1:5000

Pages
  /          load-shedding forecast (chance and expected MW, per region)
  /demand    electricity demand forecast
"""
import io
from functools import lru_cache

import pandas as pd
from flask import Flask, jsonify, render_template, request, Response

from data_cleaning import clean_data, REGIONS
from prediction import MODEL_PATH, HORIZONS, load_bundle, forecast_region
from shedding import (SHED_MODEL_PATH, EVENT_MW, BLEND_TAU, load_shed_bundle,
                      forecast_shedding)

app = Flask(__name__)


def get_bundle():
    """Load trained models; train them first if the file is missing or unreadable."""
    try:
        return load_bundle()
    except Exception as exc:  # missing file, or saved with different library versions
        print(f"Could not load {MODEL_PATH.name} ({exc.__class__.__name__}). Training now ...")
        import train_model
        train_model.main()
        return load_bundle()


def get_shed_bundle():
    """Load the load-shedding models; train them first if missing or unreadable."""
    try:
        return load_shed_bundle()
    except Exception as exc:
        print(f"Could not load {SHED_MODEL_PATH.name} ({exc.__class__.__name__}). Training now "
              "(about 3 minutes) ...")
        import train_shedding
        train_shedding.main()
        return load_shed_bundle()


CLEAN, CLEAN_REPORT = clean_data()
BUNDLE = get_bundle()
SHED_BUNDLE = get_shed_bundle()


@lru_cache(maxsize=128)
def cached_forecast(region, days):
    return forecast_region(BUNDLE, CLEAN, region, days)


@lru_cache(maxsize=128)
def cached_shedding(region, days):
    return forecast_shedding(SHED_BUNDLE, BUNDLE, CLEAN, region, days)


def check_args():
    region = request.args.get("region", "Dhaka")
    days = request.args.get("days", 30, type=int)
    if region not in REGIONS:
        return None, None, (jsonify(error=f"Unknown region '{region}'"), 400)
    if days not in HORIZONS:
        return None, None, (jsonify(error=f"days must be one of {HORIZONS}"), 400)
    return region, days, None


def json_safe(obj):
    """NaN is not valid JSON; turn it into null so the browser can read the response."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


def csv_response(df, filename):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={filename}"})


@app.route("/")
def index():
    return render_template("index.html", regions=REGIONS, horizons=HORIZONS)


@app.route("/demand")
def demand_page():
    return render_template("demand.html", regions=REGIONS, horizons=HORIZONS)


@app.route("/api/meta")
def meta():
    return jsonify(
        regions=REGIONS, horizons=HORIZONS,
        data_start=BUNDLE["data_start"], data_end=BUNDLE["data_end"],
        trained_at=BUNDLE["trained_at"],
        cleaning=CLEAN_REPORT, validation=BUNDLE["validation_setup"],
        best_models={r: BUNDLE["regions"][r]["best_model"] for r in REGIONS},
    )


@app.route("/api/forecast")
def forecast():
    region, days, err = check_args()
    if err:
        return err
    res = dict(cached_forecast(region, days))
    hist = CLEAN[f"{region}_demand"].iloc[-120:]
    res["history"] = {"dates": [str(d.date()) for d in hist.index],
                      "values": [round(float(v), 1) for v in hist.values]}
    info = BUNDLE["regions"][region]
    res["metrics"] = info["metrics"]
    res["validation"] = info["validation"]
    return jsonify(res)


@app.route("/api/compare")
def compare():
    _, days, err = check_args()
    if err:
        return err
    rows = []
    for r in REGIONS:
        f = cached_forecast(r, days)
        last_year = CLEAN[f"{r}_demand"].iloc[-365:]
        rows.append({
            "region": r,
            "forecast_peak_mw": f["peak"]["mw"],
            "forecast_avg_mw": f["average_mw"],
            "last_365_days_peak_mw": float(last_year.max()),
            "last_365_days_avg_mw": round(float(last_year.mean()), 1),
            "best_model": f["model"],
        })
    return jsonify(days=days, rows=rows)


# ---------------------------------------------------------------------------
# Load shedding
# ---------------------------------------------------------------------------
@app.route("/api/shedding/meta")
def shedding_meta():
    return jsonify(
        data_start=SHED_BUNDLE["data_start"], data_end=SHED_BUNDLE["data_end"],
        trained_at=SHED_BUNDLE["trained_at"], event_mw=EVENT_MW, blend_tau=BLEND_TAU,
        cleaning=CLEAN_REPORT, validation=SHED_BUNDLE["validation_setup"],
        band_coverage=SHED_BUNDLE["band_coverage"],
    )


@app.route("/api/shedding")
def shedding():
    region, days, err = check_args()
    if err:
        return err
    res = dict(cached_shedding(region, days))
    hist = CLEAN[f"{region}_shed"].iloc[-120:]
    res["history"] = {"dates": [str(d.date()) for d in hist.index],
                      "values": [round(float(v), 1) for v in hist.values]}
    info = SHED_BUNDLE["regions"][region]
    res["reg_metrics"] = info["reg_metrics"]
    res["clf_metrics"] = info["clf_metrics"]
    res["horizon_table"] = info["horizon_table"]
    res["calibration"] = info["calibration"]
    res["validation"] = info["validation"]
    res["event_mw"] = EVENT_MW
    res["bench_reg"] = "Last-7-day average"
    res["bench_clf"] = "Last-14-day share of shedding days"
    res["band_coverage"] = SHED_BUNDLE["band_coverage"]
    return jsonify(json_safe(res))


@app.route("/api/shedding/compare")
def shedding_compare():
    _, days, err = check_args()
    if err:
        return err
    rows = []
    for r in REGIONS:
        f = cached_shedding(r, days)
        rows.append({
            "region": r,
            "average_mw": f["average_mw"],
            "peak_mw": f["peak"]["mw"],
            "expected_days": f["expected_days"],
            "average_probability": f["average_probability"],
            "risk": f["risk"],
            "last_28_avg_mw": f["recent"]["last_28_avg_mw"],
        })
    total_avg = round(sum(x["average_mw"] for x in rows), 1)
    return jsonify(days=days, rows=rows, total_average_mw=total_avg)


@app.route("/download/shedding_forecast.csv")
def download_shedding():
    region, days, err = check_args()
    if err:
        return err
    f = cached_shedding(region, days)
    df = pd.DataFrame({"date": f["dates"], "region": region,
                       "chance_of_load_shedding": f["probability"],
                       "expected_load_shedding_mw": f["expected_mw"],
                       "likely_low_mw": f["lower"], "likely_high_mw": f["upper"],
                       "forecast_demand_mw": f["demand_forecast"]})
    return csv_response(df, f"{region.lower()}_load_shedding_{days}d.csv")


@app.route("/download/shedding_all_regions.csv")
def download_shedding_all():
    _, days, err = check_args()
    if err:
        return err
    frames = []
    for r in REGIONS:
        f = cached_shedding(r, days)
        frames.append(pd.DataFrame({"date": f["dates"], "region": r,
                                    "chance_of_load_shedding": f["probability"],
                                    "expected_load_shedding_mw": f["expected_mw"],
                                    "likely_low_mw": f["lower"], "likely_high_mw": f["upper"]}))
    return csv_response(pd.concat(frames), f"all_regions_load_shedding_{days}d.csv")


@app.route("/download/shedding_metrics.csv")
def download_shedding_metrics():
    path = SHED_MODEL_PATH.parent / "shedding_metrics.csv"
    return Response(path.read_text(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=shedding_metrics.csv"})


@app.route("/download/shedding_history.csv")
def download_shedding_history():
    region = request.args.get("region", "Dhaka")
    if region not in REGIONS:
        return jsonify(error="Unknown region"), 400
    s = CLEAN[f"{region}_shed"].rename("load_shedding_mw").reset_index()
    return csv_response(s, f"{region.lower()}_load_shedding_history.csv")


@app.route("/download/forecast.csv")
def download_forecast():
    region, days, err = check_args()
    if err:
        return err
    f = cached_forecast(region, days)
    df = pd.DataFrame({"date": f["dates"], "region": region,
                       "predicted_demand_mw": f["predicted"],
                       "lower_80_mw": f["lower"], "upper_80_mw": f["upper"],
                       "model": f["model"]})
    return csv_response(df, f"{region.lower()}_forecast_{days}d.csv")


@app.route("/download/all_regions.csv")
def download_all():
    _, days, err = check_args()
    if err:
        return err
    frames = []
    for r in REGIONS:
        f = cached_forecast(r, days)
        frames.append(pd.DataFrame({"date": f["dates"], "region": r,
                                    "predicted_demand_mw": f["predicted"],
                                    "model": f["model"]}))
    return csv_response(pd.concat(frames), f"all_regions_forecast_{days}d.csv")


@app.route("/download/model_metrics.csv")
def download_metrics():
    rows = []
    for r in REGIONS:
        info = BUNDLE["regions"][r]
        for model, m in info["metrics"].items():
            rows.append({"region": r, "model": model,
                         "selected": model == info["best_model"], **m})
    return csv_response(pd.DataFrame(rows).round(3), "model_metrics.csv")


@app.route("/download/history.csv")
def download_history():
    region = request.args.get("region", "Dhaka")
    if region not in REGIONS:
        return jsonify(error="Unknown region"), 400
    s = CLEAN[f"{region}_demand"].rename("demand_mw").reset_index()
    return csv_response(s, f"{region.lower()}_history.csv")


if __name__ == "__main__":
    app.run(debug=False, port=5000)
