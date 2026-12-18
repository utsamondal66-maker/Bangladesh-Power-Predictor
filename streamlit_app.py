"""
streamlit_app.py
----------------
Streamlit version of the Bangladesh Power Predictor.
Run with:  streamlit run streamlit_app.py

It reuses data_cleaning.py, prediction.py and shedding.py unchanged.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_cleaning import clean_data, REGIONS
from prediction import HORIZONS, load_bundle, forecast_region
from shedding import EVENT_MW, load_shed_bundle, forecast_shedding

st.set_page_config(page_title="Bangladesh Power Predictor", layout="wide")


# ---------------------------------------------------------------------------
# Load data + models once, cache forecasts
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and models ...")
def load_all():
    clean, report = clean_data()
    return clean, report, load_bundle(), load_shed_bundle()


CLEAN, REPORT, BUNDLE, SHED = load_all()


@st.cache_data(show_spinner="Forecasting demand ...")
def get_demand(region, days):
    return forecast_region(BUNDLE, CLEAN, region, days)


@st.cache_data(show_spinner="Forecasting load shedding ...")
def get_shed(region, days):
    return forecast_shedding(SHED, BUNDLE, CLEAN, region, days)


def to_csv(df):
    return df.to_csv(index=False).encode("utf-8")


def band_chart(dates, low, high, mid, mid_name, band_name, y_title, hist=None):
    """Forecast line with a shaded likely range, optional history before it."""
    fig = go.Figure()
    if hist is not None:
        fig.add_scatter(x=hist.index, y=hist.values, name="Last 120 days (actual)",
                        line=dict(color="gray"))
    fig.add_scatter(x=dates, y=high, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=dates, y=low, fill="tonexty", line=dict(width=0),
                    fillcolor="rgba(31,119,180,0.2)", name=band_name, hoverinfo="skip")
    fig.add_scatter(x=dates, y=mid, name=mid_name, line=dict(color="#1f77b4", width=2))
    fig.update_layout(yaxis_title=y_title, hovermode="x unified",
                      margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.08))
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.title("Bangladesh Power Predictor")
page = st.sidebar.radio("Page", ["Load shedding", "Demand"])
region = st.sidebar.selectbox("Region", REGIONS)
days = st.sidebar.selectbox("Forecast days", HORIZONS, index=2)
st.sidebar.caption(
    f"Data: {BUNDLE['data_start']} to {BUNDLE['data_end']}. "
    f"The forecast starts the day after the last row."
)

# ---------------------------------------------------------------------------
# Demand page
# ---------------------------------------------------------------------------
if page == "Demand":
    st.header(f"Electricity demand: {region}, next {days} days")
    f = get_demand(region, days)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expected peak (MW)", f["peak"]["mw"], f["peak"]["date"], delta_color="off")
    c2.metric("Average (MW)", f["average_mw"])
    c3.metric("Lowest (MW)", f["lowest_mw"])
    c4.metric("Model", f["model"])

    hist = CLEAN[f"{region}_demand"].iloc[-120:]
    fig = band_chart(f["dates"], f["lower"], f["upper"], f["predicted"],
                     "Forecast", "Likely range (~80%)", "Demand (MW)", hist)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Likely range = forecast plus or minus {f['band_mw']} MW "
               "(1.28 x the model's backtest RMSE).")

    fc_df = pd.DataFrame({"date": f["dates"], "region": region,
                          "predicted_demand_mw": f["predicted"],
                          "lower_80_mw": f["lower"], "upper_80_mw": f["upper"],
                          "model": f["model"]})
    st.download_button("Download this forecast (CSV)", to_csv(fc_df),
                       f"{region.lower()}_forecast_{days}d.csv", "text/csv")

    with st.expander("Model performance (90-day backtest)"):
        info = BUNDLE["regions"][region]
        m = pd.DataFrame(info["metrics"]).T.round(2)
        m.insert(0, "selected", [n == info["best_model"] for n in m.index])
        st.dataframe(m, use_container_width=True)
        st.caption("MAPE = average % error, MAE/RMSE in MW, R2 = 1.0 is perfect.")

    with st.expander("Compare all regions"):
        rows = []
        for r in REGIONS:
            fr = get_demand(r, days)
            last_year = CLEAN[f"{r}_demand"].iloc[-365:]
            rows.append({"region": r,
                         "forecast_peak_mw": fr["peak"]["mw"],
                         "forecast_avg_mw": fr["average_mw"],
                         "last_365_days_peak_mw": float(last_year.max()),
                         "last_365_days_avg_mw": round(float(last_year.mean()), 1),
                         "model": fr["model"]})
        cmp_df = pd.DataFrame(rows)
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)
        bar = go.Figure()
        bar.add_bar(x=cmp_df["region"], y=cmp_df["forecast_avg_mw"], name="Forecast average")
        bar.add_bar(x=cmp_df["region"], y=cmp_df["last_365_days_avg_mw"], name="Last 365 days average")
        bar.update_layout(barmode="group", yaxis_title="MW", margin=dict(t=10))
        st.plotly_chart(bar, use_container_width=True)

# ---------------------------------------------------------------------------
# Load shedding page
# ---------------------------------------------------------------------------
else:
    st.header(f"Load shedding: {region}, next {days} days")
    f = get_shed(region, days)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Risk", f["risk"])
    c2.metric("Average chance", f"{f['average_probability']:.0%}")
    c3.metric("Expected shedding days", f["expected_days"])
    c4.metric("Average (MW)", f["average_mw"])
    c5.metric("Worst expected day (MW)", f["peak"]["mw"], f["peak"]["date"], delta_color="off")
    st.caption(f"A shedding day = at least {EVENT_MW:.0f} MW cut in the region. "
               f"Highest-risk day: {f['highest_risk']['date']} "
               f"({f['highest_risk']['probability']:.0%}). "
               f"Days with 60%+ chance: {f['high_risk_days']}.")

    hist = CLEAN[f"{region}_shed"].iloc[-120:]
    st.subheader("Expected load shedding (MW)")
    st.plotly_chart(
        band_chart(f["dates"], f["lower"], f["upper"], f["expected_mw"],
                   "Expected MW", "Likely range (~80%)", "Load shedding (MW)", hist),
        use_container_width=True)

    st.subheader("Chance of load shedding each day")
    pfig = go.Figure()
    pfig.add_scatter(x=f["dates"], y=f["probability"], name="Chance",
                     line=dict(color="#d62728"), fill="tozeroy")
    pfig.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%"),
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(pfig, use_container_width=True)

    rec = f["recent"]
    st.info(
        f"Last 28 days: average {rec['last_28_avg_mw']} MW, "
        f"{rec['last_28_days_with_shedding']} days with shedding. "
        f"Last 365 days: {rec['last_365_days_with_shedding']} days with shedding, "
        f"peak {rec['last_365_peak_mw']} MW. "
        "Beyond about a month, read this as a seasonal risk level, not a prediction of particular days."
    )

    fc_df = pd.DataFrame({"date": f["dates"], "region": region,
                          "chance_of_load_shedding": f["probability"],
                          "expected_load_shedding_mw": f["expected_mw"],
                          "likely_low_mw": f["lower"], "likely_high_mw": f["upper"],
                          "forecast_demand_mw": f["demand_forecast"]})
    st.download_button("Download this forecast (CSV)", to_csv(fc_df),
                       f"{region.lower()}_load_shedding_{days}d.csv", "text/csv")

    with st.expander("Model performance"):
        info = SHED["regions"][region]
        st.markdown(f"**Expected MW** (selected: {info['best_regressor']})")
        rm = pd.DataFrame(info["reg_metrics"]).T.round(2)
        st.dataframe(rm, use_container_width=True)
        st.markdown(f"**Chance of shedding** (selected: {info['best_classifier']})")
        cm = pd.DataFrame(info["clf_metrics"]).T.round(3)
        st.dataframe(cm, use_container_width=True)
        st.markdown("**Accuracy by how far ahead the day is**")
        st.dataframe(pd.DataFrame(info["horizon_table"]).round(1),
                     use_container_width=True, hide_index=True)
        st.caption("Lower RMSE and Brier are better. AUC 0.5 = coin flip. "
                   "The benchmarks are 'last 7 days continue' (MW) and "
                   "'last 14 days share' (chance).")

    with st.expander("Compare all regions"):
        rows = []
        for r in REGIONS:
            fr = get_shed(r, days)
            rows.append({"region": r,
                         "average_mw": fr["average_mw"],
                         "peak_mw": fr["peak"]["mw"],
                         "expected_days": fr["expected_days"],
                         "average_probability": fr["average_probability"],
                         "risk": fr["risk"],
                         "last_28_avg_mw": fr["recent"]["last_28_avg_mw"]})
        cmp_df = pd.DataFrame(rows)
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)
        st.caption(f"Sum of regional averages: {round(cmp_df['average_mw'].sum(), 1)} MW "
                   "(regions are forecast separately, so this is not forced to match a national figure).")
        st.download_button("Download all regions (CSV)", to_csv(cmp_df),
                           f"all_regions_load_shedding_{days}d.csv", "text/csv")
