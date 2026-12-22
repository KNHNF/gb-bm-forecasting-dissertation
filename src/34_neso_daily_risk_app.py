"""Local read-only viewer for the audited NESO daily risk backtest.

Run from the repository root:
    streamlit run src/34_neso_daily_risk_app.py
"""

from pathlib import Path

import holidays
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    evidence = pd.read_parquet(PROC / "neso_daily_risk_evidence.parquet")
    risk = pd.read_parquet(PROC / "neso_daily_risk_holdout.parquet")
    metrics = pd.read_csv(RESULTS / "32_neso_daily_risk_metrics.csv")
    calibration = pd.read_csv(RESULTS / "32_neso_daily_risk_calibration.csv")
    ranking = pd.read_csv(RESULTS / "35_neso_daily_risk_ranking.csv")
    evidence["date"] = pd.to_datetime(evidence["date"])
    risk["date"] = pd.to_datetime(risk["date"])
    return evidence, risk, metrics, calibration, ranking


def money(value: float) -> str:
    return f"£{value / 1_000_000:.2f}m" if abs(value) >= 1_000_000 else f"£{value:,.0f}"


def calendar_context(date: pd.Timestamp) -> str:
    timestamp = pd.Timestamp(date).normalize()
    england_holidays = holidays.UnitedKingdom(years=[timestamp.year], subdiv="ENG")
    if name := england_holidays.get(timestamp):
        return str(name)
    for month in (3, 10):
        month_end = pd.Timestamp(year=timestamp.year, month=month, day=1) + pd.offsets.MonthEnd(0)
        transition = month_end - pd.Timedelta(days=(month_end.dayofweek + 1) % 7)
        if timestamp == transition:
            return "DST transition"
    return "Ordinary calendar day"


def main() -> None:
    st.set_page_config(page_title="NESO daily cost risk", layout="wide")
    st.title("NESO daily high-cost risk backtest")
    st.warning("Historical backtest only. This is not a live forecast, trading signal or operational instruction.")
    evidence, risk, metrics, calibration, ranking = load_data()
    selected_date = st.select_slider("Evaluated date", options=list(evidence["date"].dt.date), value=evidence["date"].dt.date.max())
    record = evidence.loc[evidence["date"].dt.date == selected_date].iloc[0]
    outcome = risk.loc[risk["date"].dt.date == selected_date].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("High-cost risk", f"{record['risk_probability_xgb']:.1%}")
    c2.metric("Rolling spike threshold", money(record["spike_threshold_gbp"]))
    c3.metric("Point forecast", money(record["point_forecast_gbp"]))
    c4.metric("Actual spike", "Yes" if outcome["actual_spike"] else "No")
    c5.metric("Calendar context", calendar_context(selected_date))

    st.subheader("Analyst-review queue across the fixed backtest")
    ranking_view = ranking.copy()
    ranking_view["review queue"] = (ranking_view["review_share"] * 100).astype(int).astype(str) + "% highest-risk days"
    st.dataframe(ranking_view[["review queue", "review_days", "spikes_captured", "spike_recall", "alert_precision"]], use_container_width=True, hide_index=True)
    st.bar_chart(ranking_view.set_index("review queue")[["spike_recall", "alert_precision"]])
    st.caption("This is a ranked review workload, not an automatic alert or a claim that every spike is predictable.")
    st.caption("Calendar context is a read-only review flag. It does not alter the forecast, probability or alert threshold.")

    st.subheader("Probability calibration")
    calibration_view = calibration.set_index("bin")[["mean_predicted_risk", "observed_spike_rate"]].rename(columns={"mean_predicted_risk": "mean predicted risk", "observed_spike_rate": "observed spike rate"})
    st.line_chart(calibration_view)

    st.subheader("Model evidence for this historical forecast")
    rows = []
    for number in range(1, 4):
        contribution = record[f"top_contribution_{number}"]
        rows.append({
            "feature": record[f"top_feature_{number}"],
            "observed value": record[f"top_value_{number}"],
            "contribution direction": "raises risk" if contribution > 0 else "lowers risk",
            "contribution (log-odds)": contribution,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Contributions describe this model's prediction. They do not establish market causation.")

    st.subheader("Backtest evidence")
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.subheader("Separate extension experiments")
    st.dataframe(pd.read_csv(RESULTS / "41_neso_extension_summary.csv"), use_container_width=True, hide_index=True)
    st.caption("Rows use different matched samples and are not interchangeable. Only the constraint-flow sensitivity is statistically supported.")
    st.info("The probability model ranks risk well, but its fixed 50% alert is not better than the point-forecast alert. Use the probability as context, not an automatic action trigger.")

    st.subheader("Data and model boundary")
    st.markdown(
        "- Fixed 365-day evaluation: 2025-01-29 to 2026-04-23.\n"
        "- Inputs: lagged daily cost, day-ahead wind forecast, generation availability and calendar features.\n"
        "- Risk definition: realised daily cost above the rolling preceding-730-day 90th percentile.\n"
        "- No external service, live market feed or user data is used by this page."
    )


if __name__ == "__main__":
    main()
