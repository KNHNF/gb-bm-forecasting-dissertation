"""
Streamlit demo for the GB BM cost forecasting dissertation artefact.

Loads precomputed model outputs (no training). Run from repo root:
  streamlit run src/10_streamlit_app.py

Inputs:
  results/08_model_comparison_h48.csv
  data/processed/predictions_{lear,xgb,lstm}_h48.parquet
  data/raw/generation_availability/fou2t14d_day_ahead_wide.parquet (optional)
"""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RAW_AVAIL = ROOT / "data" / "raw" / "generation_availability"


@st.cache_data
def load_comparison() -> pd.DataFrame:
    path = RESULTS / "08_model_comparison_h48.csv"
    df = pd.read_csv(path)
    df["MAE"] = df["MAE"].round(0).astype(int)
    df["RMSE"] = df["RMSE"].round(0).astype(int)
    df["rMAE_vs_naive_lag48"] = df["rMAE_vs_naive_lag48"].round(3)
    return df


@st.cache_data
def load_predictions() -> pd.DataFrame:
    keys = ["settlementDate", "settlementPeriod", "approx_cost_gbp"]
    frames = []
    for name, col in [("lear", "pred_lear"), ("xgb", "pred_xgb"), ("lstm", "pred_lstm")]:
        p = PROC / f"predictions_{name}_h48.parquet"
        d = pd.read_parquet(p)[keys + [col]]
        frames.append(d.rename(columns={col: name}))
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=keys, how="inner")
    out["settlementDate"] = pd.to_datetime(out["settlementDate"])
    return out.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)


@st.cache_data
def load_availability_sample() -> pd.DataFrame | None:
    path = RAW_AVAIL / "fou2t14d_day_ahead_wide.parquet"
    if not path.exists():
        return None
    av = pd.read_parquet(path)
    av["settlementDate"] = pd.to_datetime(av["settlementDate"])
    return av.sort_values("settlementDate").tail(30)


def fmt_gbp(x: float) -> str:
    if abs(x) >= 1_000_000:
        return f"£{x / 1_000_000:.2f}M"
    return f"£{x:,.0f}"


def main():
    st.set_page_config(page_title="GB BM Cost Forecast", layout="wide")
    st.title("GB Balancing Mechanism Cost Forecasting")
    st.caption(
        "Day-ahead (h=48) rolling-window evaluation. "
        "Headline metrics from the common-sample comparison (script 08)."
    )

    comp = load_comparison()
    preds = load_predictions()
    av = load_availability_sample()

    tab_metrics, tab_daily, tab_ts, tab_avail = st.tabs(
        ["Headline metrics", "Daily aggregate", "Time series", "Availability"]
    )

    with tab_metrics:
        st.subheader("Model comparison (h=48, common sample)")
        level = st.radio(
            "Metric level",
            ["per_SP", "per_day", "spike_top10pct"],
            horizontal=True,
            format_func=lambda x: {
                "per_SP": "Per settlement period",
                "per_day": "Daily aggregate",
                "spike_top10pct": "Spike (top 10% cost SPs)",
            }[x],
        )
        view = comp[comp["level"] == level].copy()
        view = view.sort_values("MAE")
        st.dataframe(view, use_container_width=True, hide_index=True)

        st.markdown(
            "**Reading:** At per-SP level the three models are statistically "
            "indistinguishable (Diebold-Mariano, script 08). XGBoost leads at "
            "daily aggregate (rMAE 0.896 vs naive). All models lose to naive "
            "persistence on cost spikes."
        )

        chart_df = view[view["model"].isin(["lear", "xgb", "lstm", "naive_lag48"])]
        st.bar_chart(chart_df.set_index("model")["MAE"])

    with tab_daily:
        st.subheader("Actual vs predicted daily BM cost")
        daily = preds.groupby("settlementDate").agg(
            actual=("approx_cost_gbp", "sum"),
            lear=("lear", "sum"),
            xgb=("xgb", "sum"),
            lstm=("lstm", "sum"),
        )
        st.line_chart(daily[["actual", "lear", "xgb", "lstm"]])

        last = daily.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Last day actual", fmt_gbp(last["actual"]))
        c2.metric("LEAR", fmt_gbp(last["lear"]))
        c3.metric("XGBoost", fmt_gbp(last["xgb"]))
        c4.metric("LSTM", fmt_gbp(last["lstm"]))

        st.caption(
            f"Common sample: {len(preds):,} settlement periods, "
            f"{preds['settlementDate'].nunique():,} days "
            f"({preds['settlementDate'].min().date()} to "
            f"{preds['settlementDate'].max().date()})."
        )

    with tab_ts:
        st.subheader("Per-SP actual vs XGBoost (sample window)")
        dates = preds["settlementDate"].dt.date.unique()
        start, end = st.select_slider(
            "Date range (last 14 days in sample)",
            options=list(dates[-14:]),
            value=(dates[-14], dates[-1]),
        )
        mask = (preds["settlementDate"].dt.date >= start) & (
            preds["settlementDate"].dt.date <= end
        )
        window = preds.loc[mask].copy()
        window["sp_label"] = (
            window["settlementDate"].dt.strftime("%Y-%m-%d")
            + " SP"
            + window["settlementPeriod"].astype(str)
        )
        st.line_chart(
            window.set_index("sp_label")[["approx_cost_gbp", "xgb"]].rename(
                columns={"approx_cost_gbp": "actual", "xgb": "xgb_pred"}
            )
        )

    with tab_avail:
        st.subheader("Generation availability (FOU2T14D, sensitivity feature)")
        if av is None:
            st.warning("Availability parquet not found. Run src/09_fetch_fou2t14d_history.py.")
        else:
            st.caption(
                "Day-ahead wide table (latest publish before forecast date). "
                "Archive from 2021-04; pre-2021 stays NULL in features."
            )
            show = av[["settlementDate", "avail_sum", "avail_WIND", "avail_CCGT"]].copy()
            show["settlementDate"] = show["settlementDate"].dt.date
            st.dataframe(show, use_container_width=True, hide_index=True)
            st.line_chart(av.set_index("settlementDate")[["avail_sum", "avail_WIND"]])


if __name__ == "__main__":
    main()
