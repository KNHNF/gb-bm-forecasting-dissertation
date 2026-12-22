"""Export a static historical risk dashboard from the saved feature table.

The VaR measure is the realised one-day increase in aggregate BM cost, not a
tradable P&L series. It is a descriptive historical-risk view and does not
produce a live forecast, trade instruction, or new fitted model.

Run:
    venv\\Scripts\\python src\\30_risk_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
FEATURES_PATH = ROOT / "data" / "processed" / "features.parquet"
REGIME_PATH = ROOT / "results" / "11_regime_spike_analysis.csv"
RESULTS_PATH = ROOT / "results" / "45_risk_notes.md"
DASHBOARD_DIR = ROOT / "docs" / "risk-dashboard"
DATA_PATH = DASHBOARD_DIR / "data" / "risk_metrics.json"
HTML_PATH = DASHBOARD_DIR / "index.html"
CONFIDENCE_LEVELS = (0.95, 0.99)
ROLLING_WINDOW_DAYS = 30


def load_daily_data(path: Path = FEATURES_PATH) -> pd.DataFrame:
    """Aggregate the existing settlement-period target and price columns daily."""
    if not path.exists():
        raise FileNotFoundError(f"Run script 04 first: {path}")

    columns = [
        "settlementDate",
        "settlementPeriod",
        "approx_cost_gbp",
        "systemBuyPrice",
        "systemSellPrice",
    ]
    frame = pd.read_parquet(path, columns=columns)
    frame["settlementDate"] = pd.to_datetime(frame["settlementDate"])

    daily = (
        frame.groupby("settlementDate", as_index=False)
        .agg(
            daily_cost_gbp=("approx_cost_gbp", "sum"),
            settlement_periods=("settlementPeriod", "count"),
            system_buy_price_gbp_mwh=("systemBuyPrice", "mean"),
            system_sell_price_gbp_mwh=("systemSellPrice", "mean"),
        )
        .sort_values("settlementDate")
        .reset_index(drop=True)
    )

    # DST days can have 46 or 50 periods. A lower threshold preserves them but
    # excludes partial first or final days from daily-change calculations.
    daily = daily.loc[daily["settlement_periods"] >= 46].copy()
    daily["daily_cost_change_gbp"] = daily["daily_cost_gbp"].diff()
    daily["rolling_volatility_30d_gbp"] = (
        daily["daily_cost_change_gbp"].rolling(ROLLING_WINDOW_DAYS).std(ddof=1)
    )
    return daily.dropna(subset=["daily_cost_change_gbp"]).reset_index(drop=True)


def historical_var_expected_shortfall(changes: pd.Series) -> list[dict[str, float]]:
    """Calculate one-sided historical cost-increase VaR and Expected Shortfall."""
    clean_changes = changes.dropna().astype(float)
    if clean_changes.empty:
        raise ValueError("No daily cost changes are available for risk calculation.")

    metrics = []
    for confidence in CONFIDENCE_LEVELS:
        var = float(clean_changes.quantile(confidence))
        tail = clean_changes.loc[clean_changes >= var]
        metrics.append(
            {
                "confidence_pct": int(confidence * 100),
                "historical_var_gbp": var,
                "expected_shortfall_gbp": float(tail.mean()),
                "tail_observations": len(tail),
            }
        )
    return metrics


def change_correlation(daily: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Return Pearson correlations of daily percentage changes in available series."""
    series = daily.set_index("settlementDate")[
        [
            "daily_cost_gbp",
            "system_buy_price_gbp_mwh",
            "system_sell_price_gbp_mwh",
        ]
    ].pct_change(fill_method=None)
    correlation = series.replace([np.inf, -np.inf], np.nan).corr()
    labels = {
        "daily_cost_gbp": "Aggregate BM cost",
        "system_buy_price_gbp_mwh": "System Buy Price",
        "system_sell_price_gbp_mwh": "System Sell Price",
    }
    return {
        labels[row]: {
            labels[column]: None if pd.isna(value) else float(value)
            for column, value in correlation.loc[row].items()
        }
        for row in correlation.index
    }


def build_stress_scenario(daily: pd.DataFrame) -> dict[str, float | int | str]:
    """Apply the largest observed one-day cost increase to latest daily exposure."""
    worst = daily.loc[daily["daily_cost_change_gbp"].idxmax()]
    current = daily.iloc[-1]
    current_exposure = float(current["daily_cost_gbp"])
    shock = float(worst["daily_cost_change_gbp"])
    stressed_cost = current_exposure + shock
    return {
        "stress_proxy": "Largest observed one-day aggregate-cost increase",
        "worst_historical_date": pd.Timestamp(worst["settlementDate"]).date().isoformat(),
        "historical_cost_increase_gbp": shock,
        "current_exposure_date": pd.Timestamp(current["settlementDate"]).date().isoformat(),
        "assumed_current_daily_exposure_gbp": current_exposure,
        "stressed_daily_cost_gbp": stressed_cost,
        "incremental_stress_cost_gbp": shock,
    }


def regime_metadata(path: Path = REGIME_PATH) -> dict[str, str | int]:
    """Record the existing spike-analysis context without changing its result file."""
    if not path.exists():
        return {"status": "results/11_regime_spike_analysis.csv was not available."}
    regime = pd.read_csv(path)
    spikes = regime.loc[regime["stratum_type"] == "spike_status"]
    return {
        "source": path.name,
        "status": (
            "The existing analysis defines a spike_top10pct stratum, but its "
            "summary table contains no event dates. The stress proxy therefore "
            "uses the largest observed daily cost increase from features.parquet."
        ),
        "spike_summary_rows": len(spikes),
    }


def dashboard_html() -> str:
    """Return the standalone static page, following the existing JSON-fetch pattern."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GB BM Historical Cost Risk Dashboard</title>
  <style>
    :root { --bg: #0f1419; --panel: #1a2332; --text: #e7ecf3; --muted: #94a3b8; --accent: #2dd4bf; --warning: #fbbf24; --line: #2d3a4f; }
    * { box-sizing: border-box; } body { font-family: system-ui, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.5; }
    h1 { font-size: 1.35rem; margin: 0 0 4px; } h2 { color: var(--accent); font-size: .98rem; margin: 0 0 12px; }
    .sub, .note { color: var(--muted); font-size: .88rem; } section { background: var(--panel); border-radius: 12px; padding: 16px 18px; margin: 16px 0; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; } .card { border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
    .label { color: var(--muted); font-size: .8rem; } .value { font-size: 1.15rem; font-variant-numeric: tabular-nums; } table { width: 100%; border-collapse: collapse; font-size: .86rem; }
    th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--line); } th { color: var(--muted); font-weight: 500; } .warning { color: var(--warning); }
  </style>
</head>
<body>
  <h1>GB BM Historical Cost Risk Dashboard</h1>
  <p class="sub">Read-only historical analysis. It is not a live price forecast, investment recommendation, or trading signal. See the <a href="AUDIT.md">audit note</a> for verified outputs and claim boundaries.</p>
  <section><h2>Historical VaR and Expected Shortfall</h2><div id="risk">Loading...</div></section>
  <section><h2>Stress scenario</h2><div id="stress"></div></section>
  <section><h2>30-day rolling volatility</h2><div id="volatility"></div></section>
  <section><h2>Correlation of daily changes</h2><div id="correlation"></div></section>
  <section><h2>Method and judgement calls</h2><div id="notes" class="note"></div></section>
  <script>
    const money = value => Number(value).toLocaleString("en-GB", { style: "currency", currency: "GBP", maximumFractionDigits: 0 });
    const number = value => Number(value).toLocaleString("en-GB", { maximumFractionDigits: 2 });
    const table = (headers, rows) => `<table><thead><tr>${headers.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
    fetch("data/risk_metrics.json").then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(data => {
      document.getElementById("risk").innerHTML = table(["Confidence", "Historical VaR", "Expected Shortfall", "Tail days"], data.risk_metrics.map(r => `<tr><td>${r.confidence_pct}%</td><td>${money(r.historical_var_gbp)}</td><td>${money(r.expected_shortfall_gbp)}</td><td>${r.tail_observations}</td></tr>`));
      const s = data.stress_scenario;
      document.getElementById("stress").innerHTML = `<div class="cards"><div class="card"><div class="label">Historical shock date</div><div class="value">${s.worst_historical_date}</div></div><div class="card"><div class="label">Historical cost increase</div><div class="value">${money(s.historical_cost_increase_gbp)}</div></div><div class="card"><div class="label">Assumed current exposure</div><div class="value">${money(s.assumed_current_daily_exposure_gbp)}</div></div><div class="card"><div class="label">Incremental stressed cost</div><div class="value">${money(s.incremental_stress_cost_gbp)}</div></div></div><p class="note warning">Assumption: current one-day exposure equals the latest complete observed aggregate BM cost. This is a scenario input, not a measured position.</p>`;
      const v = data.latest_rolling_volatility;
      document.getElementById("volatility").innerHTML = `<div class="cards"><div class="card"><div class="label">Latest 30-day standard deviation</div><div class="value">${money(v.latest_30d_volatility_gbp)}</div></div><div class="card"><div class="label">Highest 30-day standard deviation</div><div class="value">${money(v.maximum_30d_volatility_gbp)}</div></div><div class="card"><div class="label">Date of maximum</div><div class="value">${v.maximum_30d_volatility_date}</div></div></div>`;
      const corr = data.change_correlation; const labels = Object.keys(corr);
      document.getElementById("correlation").innerHTML = table(["Series", ...labels], labels.map(row => `<tr><td>${row}</td>${labels.map(col => `<td>${corr[row][col] === null ? "n/a" : number(corr[row][col])}</td>`).join("")}</tr>`));
      document.getElementById("notes").innerHTML = `<p>${data.methodology.var_definition}</p><p>${data.regime_metadata.status}</p><p>Source data: ${data.source.features_file}, ${data.source.start_date} to ${data.source.end_date}.</p>`;
    }).catch(error => { document.getElementById("risk").innerHTML = `<p class="warning">Could not load data/risk_metrics.json. Run src/30_risk_dashboard.py first. (${error})</p>`; });
  </script>
</body>
</html>
"""


def notes_markdown(payload: dict[str, object]) -> str:
    metrics = payload["risk_metrics"]
    stress = payload["stress_scenario"]
    volatility = payload["latest_rolling_volatility"]
    lines = [
        "# Historical GB BM cost risk note",
        "",
        "## What the measures show",
        "",
        "The dashboard uses daily aggregate `approx_cost_gbp`, summed from the existing settlement-period feature table. A positive daily change is treated as a cost increase. Historical VaR is the observed change at the stated percentile. Expected Shortfall is the average increase on days at or above that VaR threshold.",
        "",
    ]
    for metric in metrics:
        lines.append(
            f"- {metric['confidence_pct']}%: VaR GBP {metric['historical_var_gbp']:,.0f}; "
            f"Expected Shortfall GBP {metric['expected_shortfall_gbp']:,.0f}; "
            f"{metric['tail_observations']} historical tail days."
        )
    lines += [
        "",
        f"The latest 30-day standard deviation of daily cost changes is GBP {volatility['latest_30d_volatility_gbp']:,.0f}. The largest observed 30-day value was GBP {volatility['maximum_30d_volatility_gbp']:,.0f} on {volatility['maximum_30d_volatility_date']}.",
        "",
        "## Stress scenario and exposure judgement",
        "",
        f"The existing script 11 output identifies a top-decile spike regime but does not retain event dates. The dashboard therefore uses the largest observed one-day daily-cost increase in the feature history, on {stress['worst_historical_date']}, as a reproducible proxy for the worst historical spike period.",
        "",
        f"Exposure is an explicit assumption: it equals the latest complete observed daily aggregate BM cost on {stress['current_exposure_date']}, GBP {stress['assumed_current_daily_exposure_gbp']:,.0f}. Adding the historical GBP {stress['historical_cost_increase_gbp']:,.0f} shock gives a stressed daily cost of GBP {stress['stressed_daily_cost_gbp']:,.0f}. This is not a measured commercial position and should be replaced with an authorised position or procurement-volume assumption before operational use.",
        "",
        "## Judgement calls and limitations",
        "",
        "- VaR commodity definition: aggregate BM cost is used because it is the dissertation target and is already available at settlement-period level. System Buy Price and System Sell Price remain separate price series in the correlation view, rather than being silently substituted for the cost target.",
        "- Confidence levels: both 95% and 99% are shown. The 99% result uses fewer tail observations and may be less stable, but it describes more severe historical cost increases.",
        "- Correlations use daily percentage changes, not price levels. They describe co-movement in this historical sample and do not establish cause or predict future relationships.",
        "- The result is a historical descriptive risk view. It does not estimate a future distribution, include hedges, account for a contractual position, or provide a trading instruction.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    daily = load_daily_data()
    risk_metrics = historical_var_expected_shortfall(daily["daily_cost_change_gbp"])
    stress = build_stress_scenario(daily)
    volatility = daily.dropna(subset=["rolling_volatility_30d_gbp"])
    latest_volatility = volatility.iloc[-1]
    maximum_volatility = volatility.loc[volatility["rolling_volatility_30d_gbp"].idxmax()]
    payload = {
        "source": {
            "features_file": "data/processed/features.parquet",
            "start_date": daily["settlementDate"].min().date().isoformat(),
            "end_date": daily["settlementDate"].max().date().isoformat(),
            "daily_observations": len(daily),
        },
        "methodology": {
            "var_definition": "Historical one-sided VaR and Expected Shortfall of positive daily changes in aggregate BM cost, in GBP.",
            "rolling_window_days": ROLLING_WINDOW_DAYS,
        },
        "risk_metrics": risk_metrics,
        "stress_scenario": stress,
        "latest_rolling_volatility": {
            "latest_30d_volatility_gbp": float(latest_volatility["rolling_volatility_30d_gbp"]),
            "maximum_30d_volatility_gbp": float(maximum_volatility["rolling_volatility_30d_gbp"]),
            "maximum_30d_volatility_date": maximum_volatility["settlementDate"].date().isoformat(),
        },
        "change_correlation": change_correlation(daily),
        "regime_metadata": regime_metadata(),
    }
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    HTML_PATH.write_text(dashboard_html(), encoding="utf-8")
    RESULTS_PATH.write_text(notes_markdown(payload), encoding="utf-8")
    print(f"Wrote {DATA_PATH}")
    print(f"Wrote {HTML_PATH}")
    print(f"Wrote {RESULTS_PATH}")
    for metric in risk_metrics:
        print(
            f"{metric['confidence_pct']}% VaR: GBP {metric['historical_var_gbp']:,.0f}; "
            f"ES: GBP {metric['expected_shortfall_gbp']:,.0f}"
        )


if __name__ == "__main__":
    main()
