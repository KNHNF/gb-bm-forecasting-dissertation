"""Local read-only NESO daily cost backtest viewer.

Run from the repository root:
    streamlit run src/29_neso_daily_product_app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_parquet(PROC / "neso_daily_model_holdout.parquet")
    intervals = pd.read_parquet(PROC / "neso_daily_interval_holdout.parquet")
    risk = pd.read_parquet(PROC / "neso_daily_spike_risk_holdout.parquet")
    predictions["date"] = pd.to_datetime(predictions["date"])
    intervals["date"] = pd.to_datetime(intervals["date"])
    risk["date"] = pd.to_datetime(risk["date"])
    return predictions, intervals, risk


@st.cache_data
def load_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(RESULTS / "21_neso_daily_interval_metrics.csv"),
        pd.read_csv(RESULTS / "28_neso_daily_spike_risk_metrics.csv"),
    )


def money(value: float) -> str:
    return f"£{value / 1_000_000:.2f}m" if abs(value) >= 1_000_000 else f"£{value:,.0f}"


def main() -> None:
    st.set_page_config(page_title="NESO daily cost backtest", layout="wide")
    st.title("NESO daily balancing-cost backtest")
    st.caption("Read-only research viewer. Historical backtest outputs only, not a live trading or operational forecast.")

    predictions, intervals, risk = load_data()
    interval_metrics, risk_metrics = load_metrics()
    latest_date = predictions["date"].max()
    latest = predictions.loc[predictions["date"] == latest_date].iloc[0]
    latest_risk = risk.loc[risk["date"] == latest_date].iloc[0]
    xgb_90 = interval_metrics.loc[
        (interval_metrics["model"] == "xgb_daily") & (interval_metrics["confidence"] == 0.9)
    ].iloc[0]

    st.warning(
        f"Data cutoff: {latest_date.date()}. This page reports a fixed 365-day backtest, "
        "not a current forecast. This official NESO daily-cost model is the dissertation headline; the DISEBSP work is a supplementary proxy study."
    )
    st.caption(
        "Model version: fixed daily XGBoost, 300 trees, depth 6, learning rate 0.05, "
        "730-day rolling calibration window."
    )

    summary, risk_tab, intervals_tab, evidence_tab = st.tabs(
        ["Latest evaluated day", "Spike-risk alerts", "Uncertainty", "Evidence and limits"]
    )

    with summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Date", str(latest_date.date()))
        c2.metric("Actual daily cost", money(latest["actual_neso_daily_cost_gbp"]))
        c3.metric("XGBoost forecast", money(latest["pred_xgb"]))
        c4.metric("High-cost alert", "Raised" if latest_risk["xgb_alert"] else "Not raised")
        chart = predictions.set_index("date")[["actual_neso_daily_cost_gbp", "pred_xgb", "pred_ridge"]].rename(
            columns={
                "actual_neso_daily_cost_gbp": "actual",
                "pred_xgb": "xgb forecast",
                "pred_ridge": "ridge forecast",
            }
        )
        st.line_chart(chart.tail(60))
        st.caption("Last 60 evaluated days. Actual values are shown only because this is retrospective backtesting.")

    with risk_tab:
        xgb_risk = risk_metrics.loc[risk_metrics["model"] == "xgb_point_alert"].iloc[0]
        lag1_risk = risk_metrics.loc[risk_metrics["model"] == "lag1_point_alert"].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("XGBoost alert precision", f"{xgb_risk['precision']:.1%}")
        c2.metric("Spike-day recall", f"{xgb_risk['recall']:.1%}")
        c3.metric("False-alarm rate", f"{xgb_risk['false_alarm_rate']:.1%}")
        st.dataframe(
            risk_metrics[["model", "actual_spike_days", "alert_days", "precision", "recall", "false_alarm_rate"]],
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            f"XGBoost identified {int(xgb_risk['true_positive_days'])} of {int(xgb_risk['actual_spike_days'])} realised "
            f"spike days. Lag-1 identified {int(lag1_risk['true_positive_days'])}. Alerts are conservative and miss many spikes."
        )

    with intervals_tab:
        selected_date = st.select_slider(
            "Evaluated date", options=list(intervals["date"].dt.date), value=latest_date.date()
        )
        selected = intervals.loc[intervals["date"].dt.date == selected_date].iloc[0]
        interval_chart = pd.DataFrame({
            "actual": [selected["actual_neso_daily_cost_gbp"]],
            "xgb forecast": [selected["pred_xgb"]],
            "90% lower": [selected["xgb_lower_90"]],
            "90% upper": [selected["xgb_upper_90"]],
        }, index=[selected_date])
        st.line_chart(interval_chart)
        st.metric("XGBoost 90% interval", f"{money(selected['xgb_lower_90'])} to {money(selected['xgb_upper_90'])}")
        st.warning(
            f"Nominal 90% interval coverage was {xgb_90['coverage']:.1%}, but coverage on the 37 highest-cost "
            f"days was only {xgb_90['spike_day_coverage']:.1%}. Do not treat this interval as dependable in stress conditions."
        )

    with evidence_tab:
        st.subheader("What this backtest supports")
        st.markdown(
            "- Daily XGBoost materially outperforms lag-1 persistence on average error.\n"
            "- Its high-cost alerts are more precise and less noisy than lag-1 alerts.\n"
            "- Interval coverage degrades on extreme-cost days.\n"
            "- The embedded wind and solar sensitivity and adaptive ensemble are separate 332-day experiments; neither has a statistically significant DM improvement."
        )
        st.subheader("What it does not support")
        st.markdown(
            "- A live forecast, or a replacement for NESO or operator decision-making.\n"
            "- A claim that the current interval reliably protects against extreme-cost risk."
        )


if __name__ == "__main__":
    main()
