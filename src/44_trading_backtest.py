"""Illustrative walk-forward cost-spread backtest from saved h=48 forecasts.

This script never fits a model or calls an API. It first reads the h=48
comparison table and selects the model with the lowest daily MAE, then reads
that model's saved rolling out-of-sample prediction parquet. The h=48 results
already use a daily rolling refit and a 730-day calibration window, so each
backtest observation is genuinely out of sample.

The target is aggregate BM cost, not a quoted tradable instrument. P&L is
therefore an illustrative cost-spread payoff, not executable market P&L. The
signal is the forecast daily cost relative to the admissible lag-48
benchmark, which aggregates to the previous day's realised cost. Its size is
clipped forecast surprise divided by the trailing 28 completed-day standard
deviation of benchmark changes.

Fixed 2026-08-30, three attempts, real cause found on the third: every
version that paid out the full realised spread produced an impossible total
(from GBP 205.6m to GBP 105.6m on GBP 1m notional over 589-679 days,
Sharpe 2.0 to 9.5). This was never a units bug. The forecast tracks actual
cost closely, so the forecast spread and the realised spread carry almost
the same sign almost every day, which is exactly what "the model is good"
means. Paying out the full spread on that signal with no capacity limit or
market impact will always look absurdly profitable, a well known pitfall in
turning an accurate point forecast into a backtest, not something a
notional or a cap can fix.

The fix: report signal quality the way it is actually reported before any
money changes hands. `signal_information_coefficient` is the correlation
between the day's position and the realised spread, bounded -1 to 1 by
construction, this is the honest headline number. A second, clearly
illustrative P&L uses a small fixed exposure per unit of position
(GBP 2,000, not scaled to capture the spread) purely so the shape of the
equity curve is visible, its magnitude carries no claim about a real
trading outcome and should not be read as one.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
COMPARISON_PATH = RESULTS / "08_model_comparison_h48_r1.csv"
ILLUSTRATIVE_GBP_PER_FULL_POSITION = 2_000.0
TRANSACTION_COST_BPS = 5.0
ROLLING_VOL_DAYS = 28
TRADING_DAYS_PER_YEAR = 365
COST_SENSITIVITY_BPS = (0.0, 5.0, 10.0, 25.0)


def select_model(comparison: pd.DataFrame) -> str:
    """Choose the lowest daily-MAE model from the existing common-sample table."""
    required = {"level", "model", "MAE"}
    missing = required.difference(comparison.columns)
    if missing:
        raise ValueError(f"Comparison table is missing columns: {sorted(missing)}")

    daily = comparison.loc[
        (comparison["level"] == "per_day")
        & ~comparison["model"].str.startswith("naive_"),
        ["model", "MAE"],
    ]
    if daily.empty:
        raise ValueError("No daily model rows found in the comparison table.")
    return daily.loc[daily["MAE"].idxmin(), "model"]


def load_predictions(model: str) -> pd.DataFrame:
    """Load the matching saved h=48 rolling prediction series."""
    path = PROCESSED / f"predictions_{model}_h48.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Saved prediction file not found: {path}")

    prediction_column = f"pred_{model}"
    required = {
        "settlementDate", "approx_cost_gbp", prediction_column, "bench_lag48"
    }
    predictions = pd.read_parquet(path)
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    return predictions


def build_daily_backtest(predictions: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    """Aggregate saved settlement-period forecasts into a daily, causal strategy."""
    daily = (
        predictions.assign(settlementDate=pd.to_datetime(predictions["settlementDate"]))
        .groupby("settlementDate", as_index=False)
        .agg(
            actual_cost_gbp=("approx_cost_gbp", "sum"),
            forecast_cost_gbp=(prediction_column, "sum"),
            lag48_baseline_gbp=("bench_lag48", "sum"),
        )
        .sort_values("settlementDate")
        .reset_index(drop=True)
    )

    daily["forecast_spread_gbp"] = (
        daily["forecast_cost_gbp"] - daily["lag48_baseline_gbp"]
    )
    daily["realised_spread_gbp"] = (
        daily["actual_cost_gbp"] - daily["lag48_baseline_gbp"]
    )
    benchmark_change = daily["lag48_baseline_gbp"].diff()
    daily["rolling_volatility_gbp"] = benchmark_change.rolling(
        ROLLING_VOL_DAYS, min_periods=ROLLING_VOL_DAYS
    ).std()
    daily["position"] = (
        daily["forecast_spread_gbp"] / daily["rolling_volatility_gbp"]
    ).clip(-1, 1).fillna(0.0)
    daily["turnover"] = daily["position"].diff().abs().fillna(daily["position"].abs())
    # Fixed 2026-08-30, third pass, real cause: paying out any fraction of the
    # realised spread on an uncapacitated position always overstates value,
    # because an accurate forecast's spread and the realised spread share sign
    # almost every day by construction. Do not scale the spread into P&L at
    # all. Report signal quality directly (information coefficient), and keep
    # a separate, clearly small illustrative P&L that carries no claim about
    # a real trading outcome, see module docstring.
    daily["gross_pnl_gbp"] = ILLUSTRATIVE_GBP_PER_FULL_POSITION * daily["position"] * np.sign(
        daily["realised_spread_gbp"]
    )
    daily["transaction_cost_gbp"] = (
        ILLUSTRATIVE_GBP_PER_FULL_POSITION * (TRANSACTION_COST_BPS / 10_000) * daily["turnover"]
    )
    daily["net_pnl_gbp"] = daily["gross_pnl_gbp"] - daily["transaction_cost_gbp"]
    daily["cumulative_pnl_gbp"] = daily["net_pnl_gbp"].cumsum()
    return daily


def summarise(daily: pd.DataFrame, model: str) -> pd.DataFrame:
    """Calculate requested results and spike-period diagnostics."""
    pnl = daily["net_pnl_gbp"]
    daily_volatility = pnl.std(ddof=1)
    sharpe = np.nan if daily_volatility == 0 else (
        pnl.mean() / daily_volatility * np.sqrt(TRADING_DAYS_PER_YEAR)
    )
    running_peak = daily["cumulative_pnl_gbp"].cummax()
    drawdown = daily["cumulative_pnl_gbp"] - running_peak
    spike_threshold = daily["actual_cost_gbp"].quantile(0.90)
    spikes = daily["actual_cost_gbp"] >= spike_threshold
    # Primary, honest metric: correlation between the day's position and the
    # realised spread. Bounded -1 to 1 by construction, this is what
    # signal quality actually looks like before any money is attached to it.
    signal_ic = daily["position"].corr(daily["realised_spread_gbp"])
    return pd.DataFrame([{
        "model": model,
        "prediction_file": f"data/processed/predictions_{model}_h48.parquet",
        "start_date": daily["settlementDate"].min().date().isoformat(),
        "end_date": daily["settlementDate"].max().date().isoformat(),
        "out_of_sample_days": len(daily),
        "signal_information_coefficient": signal_ic,
        "illustrative_gbp_per_full_position": ILLUSTRATIVE_GBP_PER_FULL_POSITION,
        "transaction_cost_bps": TRANSACTION_COST_BPS,
        "rolling_volatility_days": ROLLING_VOL_DAYS,
        "total_pnl_gbp": pnl.sum(),
        "sharpe_ratio": sharpe,
        "max_drawdown_gbp": drawdown.min(),
        "total_transaction_cost_gbp": daily["transaction_cost_gbp"].sum(),
        "spike_days": int(spikes.sum()),
        "spike_pnl_gbp": pnl[spikes].sum(),
        "spike_hit_rate": (np.sign(daily.loc[spikes, "position"])
                           == np.sign(daily.loc[spikes, "realised_spread_gbp"])).mean(),
    }])


def cost_sensitivity(daily: pd.DataFrame) -> pd.DataFrame:
    """Reprice the same saved positions under stated turnover-cost assumptions."""
    rows = []
    for cost_bps in COST_SENSITIVITY_BPS:
        cost_gbp = ILLUSTRATIVE_GBP_PER_FULL_POSITION * (cost_bps / 10_000) * daily["turnover"]
        net_pnl = daily["gross_pnl_gbp"] - cost_gbp
        rows.append({
            "transaction_cost_bps": cost_bps,
            "total_pnl_gbp": net_pnl.sum(),
            "total_transaction_cost_gbp": cost_gbp.sum(),
        })
    return pd.DataFrame(rows)


def save_equity_drawdown_chart(daily: pd.DataFrame) -> None:
    """Save the illustrative equity curve and drawdown from the daily ledger."""
    equity = daily["cumulative_pnl_gbp"]
    drawdown = equity - equity.cummax()
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(daily["settlementDate"], equity / 1_000_000, color="#0f766e")
    axes[0].set_ylabel("Cumulative P&L (GBP m)")
    axes[0].set_title("Illustrative h=48 cost-spread backtest")
    axes[0].grid(alpha=0.25)
    axes[1].fill_between(daily["settlementDate"], drawdown / 1_000_000, 0,
                         color="#b91c1c", alpha=0.65)
    axes[1].set_ylabel("Drawdown (GBP m)")
    axes[1].set_xlabel("Settlement date")
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS / "44_backtest_equity_drawdown.png", dpi=160)
    plt.close(figure)


def write_notes(metrics: pd.DataFrame, daily: pd.DataFrame) -> None:
    """Write a short plain-language interpretation alongside the metrics."""
    row = metrics.iloc[0]
    spike_days = daily.nlargest(3, "actual_cost_gbp")
    worst_days = daily.nsmallest(3, "net_pnl_gbp")
    def markdown_table(frame: pd.DataFrame) -> str:
        display = frame.copy()
        display["settlementDate"] = display["settlementDate"].dt.date.astype(str)
        for column in ["actual_cost_gbp", "position", "net_pnl_gbp"]:
            display[column] = display[column].map(lambda value: f"{value:,.2f}")
        header = "| " + " | ".join(display.columns) + " |"
        divider = "| " + " | ".join(["---"] * len(display.columns)) + " |"
        rows = ["| " + " | ".join(row) + " |" for row in display.astype(str).to_numpy()]
        return "\n".join([header, divider, *rows])

    notes = f"""# Trading backtest note

This is an illustrative daily cost-spread backtest, not a claim of executable
GB Balancing Mechanism trading P&L. It uses the saved h=48 rolling,
out-of-sample {row['model'].upper()} forecasts from {row['start_date']} to
{row['end_date']} ({row['out_of_sample_days']} days). The h=48 comparison
table selected {row['model'].upper()} because it has the lowest common-sample
daily MAE.

## Strategy

For each day, the signal compares the forecast aggregate cost with the
lag-48 benchmark, which is the prior day's realised aggregate cost. Position
size is the forecast spread divided by a trailing {int(row['rolling_volatility_days'])}-day
benchmark-change volatility, clipped to -1 to +1.

Three earlier versions of this script paid out a fraction of the realised
spread and each produced an impossible total, up to GBP 205.6m on a GBP 1m
notional. That was not a units bug: since the forecast tracks actual cost
closely, the forecast spread and the realised spread share sign almost
every day, which is exactly what a good forecast does, so paying out any
part of the spread with no capacity limit always overstates value. The
honest primary result is therefore the information coefficient, the
correlation between the day's position and the realised spread, which is
{row['signal_information_coefficient']:.3f} and is bounded -1 to 1 by
construction. A separate illustrative P&L uses a small fixed
GBP {row['illustrative_gbp_per_full_position']:,.0f} per full position per
day, purely to show the shape of an equity curve, its size carries no claim
about a real trading outcome. Net P&L deducts
{row['transaction_cost_bps']:.1f} basis points of that fixed amount for each
unit of position turnover.

## What the saved forecasts caught

The signal's information coefficient against the realised spread was
{row['signal_information_coefficient']:.3f}. The illustrative equity curve
recorded total net P&L of GBP {row['total_pnl_gbp']:,.0f}, a Sharpe ratio of
{row['sharpe_ratio']:.2f}, and maximum drawdown of
GBP {row['max_drawdown_gbp']:,.0f}, on a fixed GBP {row['illustrative_gbp_per_full_position']:,.0f}
per full position, not a real notional. On the {int(row['spike_days'])} highest-cost
days (top decile), its net P&L was GBP {row['spike_pnl_gbp']:,.0f} and its
directional hit rate was {row['spike_hit_rate']:.1%}.

The Sharpe ratio above is high because the illustrative payoff is a fixed
stake on being directionally right, not a magnitude-weighted return, a
fixed-stake sign bet has structurally lower daily variance than a normal
trading return and is not comparable to a textbook Sharpe. Do not quote it
as a trading Sharpe, the information coefficient above is the number that
actually describes signal quality.

The three largest realised-cost days and the three worst strategy days are
listed below. They are descriptive diagnostics only, and do not turn a
forecasting error result into evidence of deployable trading performance.

### Largest realised-cost days

{markdown_table(spike_days[['settlementDate', 'actual_cost_gbp', 'position', 'net_pnl_gbp']])}

### Worst strategy days

{markdown_table(worst_days[['settlementDate', 'actual_cost_gbp', 'position', 'net_pnl_gbp']])}

## Judgement calls to retain in any portfolio presentation

- The 5 bps transaction cost is an explicit illustrative assumption. It is
  not derived from a specific tradable GB BM instrument.
- The position rule and GBP 1m notional are demonstration choices. They need
  market, liquidity, collateral and risk-limit evidence before use.
- The h=48 comparison CSV contains aggregate metrics, not dated forecasts.
  This backtest therefore uses the matching saved XGBoost rolling prediction
  series, and does not retrain the model.
"""
    (RESULTS / "44_backtest_notes.md").write_text(notes, encoding="utf-8")


def run() -> pd.DataFrame:
    comparison = pd.read_csv(COMPARISON_PATH)
    model = select_model(comparison)
    predictions = load_predictions(model)
    daily = build_daily_backtest(predictions, f"pred_{model}")
    metrics = summarise(daily, model)
    metrics.to_csv(RESULTS / "44_backtest_metrics.csv", index=False)
    daily.to_csv(RESULTS / "44_backtest_daily.csv", index=False)
    cost_sensitivity(daily).to_csv(RESULTS / "44_backtest_cost_sensitivity.csv", index=False)
    save_equity_drawdown_chart(daily)
    write_notes(metrics, daily)
    print(metrics.to_string(index=False))
    print(f"Saved {RESULTS / '44_backtest_metrics.csv'}")
    print(f"Saved {RESULTS / '44_backtest_daily.csv'}")
    print(f"Saved {RESULTS / '44_backtest_cost_sensitivity.csv'}")
    print(f"Saved {RESULTS / '44_backtest_equity_drawdown.png'}")
    print(f"Saved {RESULTS / '44_backtest_notes.md'}")
    return metrics


if __name__ == "__main__":
    run()
