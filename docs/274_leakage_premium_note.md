# 274: Leakage premium and perfect-prognosis ceiling (Development, post-hoc descriptive)

Date: 25 October 2026. Script `src/274_leakage_premium_dev.py`; outputs `results/274_leakage_premium_*` (write-once).
Label: Development, post-hoc descriptive. Delivery dates 2 July 2023 to 27 September 2025 only (779 scored days).
This analysis was designed after the development results were known. It selects nothing, changes no protocol and
does not read or score any prospective file, NESO poll snapshot or `docs/261_*`. It cannot support a final
performance claim.

## Question

The retired holdout (docs/229, docs/230) showed that latest-only Elexon inputs had leaked into an earlier backtest.
This note measures two things on development data: how much a backtest built from revised or late inputs flatters
the clean daily Ridge (the leakage premium), and how much of the clean model's error would remain if wind, solar and
demand were known exactly (the perfect-prognosis ceiling).

## Arms

All arms use the wider feature set of docs/234, the same 1,162 eligible rows, the same 28 refits every 30 days and the
same 15-day label embargo. Only the input values change.

| arm | what it means |
|---|---|
| A clean | The docs/234 wider Ridge on first-vintage inputs. Refitted here and identical to `results/234` (maximum difference GBP 0.00), so the 234 predictions are used. |
| B leaky (headline) | A backtest that ignores vintages: latest WINDFOR issue, latest stored DGWS row, latest NDF issue before each settlement period, plus Elexon EBOCF (offers plus bids) and DISBSAD for D-1 in their current version. |
| B vintage only | The three forecast swaps of B, without the D-1 cost columns. |
| B plus NESO lag | B plus the official NESO cost for D-1. |
| C perfect prognosis | WINDFOR replaced by FUELHH wind outturn, DGWS by AGWS wind and solar outturn, NDF by INDO demand outturn, all for D, in training and scoring. |
| C demand only (supplementary) | Only NDF replaced by INDO. |
| C plus forecasts (supplementary) | All clean forecasts kept, all outturns added. |

## Which inputs change in B, and why each is leaky

| input | clean (A) | leaky (B) | why it is leaky |
|---|---|---|---|
| WINDFOR `wind_da_earliest_mw` | earliest issue, published before the D0 cut-off | latest issue (`audit_wind_latest_mw_NOT_ASOF`) | 76% of latest issues are published after 00:00 London on D; mean change 1,074 MW (18%). |
| NDF `ndf_mean/peak/min_mw` | last whole issue before the cut-off | per settlement period, the last issue published before that period starts, from `data/raw/demand_forecast/ndf_publish_chunks` | 98% of periods use an issue published during D; median lead 15 minutes. Mean change 188 MW (0.7%). |
| DGWS solar and wind | latest row before the cut-off | latest stored row | Leaky vintage effectively unavailable: the repo holds only the day-ahead process type, 0.11% of stored rows post-date the cut-off, and the swap changes a single day. Intraday DGWS issues were never stored. |
| EBOCF D-1 (added) | excluded | settlement date D-1, current API version | D-1 is not complete at the D0 cut-off (its final periods end at the cut-off and EBOCF runs finish about 23:15 UTC on S+1): on all 1,162 rows the latest EBOCF creation time is after the cut-off. The current version also carries later recomputations (for example 13 to 29 August 2025, recomputed in December 2025). |
| DISBSAD D-1 (added) | excluded | settlement date D-1, current version | Same incompleteness at the cut-off; no publication timestamp, so only the current version exists. |
| NESO cost D-1 (B plus NESO lag only) | excluded | official daily cost for D-1 | Published about 6 to 13 days after the settlement date, never before the D0 cut-off. |

Unchanged in B because the repo has no later vintage of them: DC four-day requirement, interconnector trades,
National Gas SAP (first-published only) and school holidays. Elexon system prices and NIV were not added.

## Results (MAE in GBP million per day; ratio to Arm A with moving-block bootstrap 95% interval, block 14, 10,000 draws)

Fixed-b Diebold-Mariano: Bartlett kernel, b = 1.0, one-sided, critical value 3.77, d = |e_A| minus |e_arm|, so a
positive t means the arm beats A. No comparison reaches 3.77.

| subset | days | A MAE | B MAE | B/A (95% CI) | DM t, B vs A | C MAE | C/A (95% CI) |
|---|---:|---:|---:|---|---:|---:|---|
| All | 779 | 2.636 | 2.384 | 0.904 (0.861 to 0.945) | 2.49 | 2.918 | 1.107 (1.061 to 1.151) |
| Top-decile cost days | 78 | 4.924 | 4.845 | 0.984 (0.916 to 1.075) | 0.27 | 6.336 | 1.287 (1.205 to 1.380) |
| Other 90% | 701 | 2.381 | 2.110 | 0.886 (0.836 to 0.935) | 1.84 | 2.538 | 1.066 (1.015 to 1.118) |
| Winter (DJF) | 179 | 3.097 | 2.781 | 0.898 (0.800 to 1.003) | 1.63 | 3.313 | 1.070 (0.984 to 1.162) |
| Spring (MAM) | 182 | 1.751 | 1.545 | 0.882 (0.811 to 0.958) | 2.64 | 1.906 | 1.088 (0.924 to 1.279) |
| Summer (JJA) | 211 | 2.887 | 2.523 | 0.874 (0.799 to 0.936) | 3.37 | 3.250 | 1.126 (1.055 to 1.200) |
| Autumn (SON) | 207 | 2.760 | 2.637 | 0.955 (0.890 to 1.022) | 3.28 | 3.129 | 1.134 (1.072 to 1.204) |

Decomposition, all 779 days:

| arm | ratio to A (95% CI) | DM t vs A |
|---|---|---:|
| B vintage only | 1.007 (0.994 to 1.018) | -2.44 |
| B leaky | 0.904 (0.861 to 0.945) | 2.49 |
| B plus NESO lag | 0.904 (0.857 to 0.950) | 2.43 |
| C perfect prognosis | 1.107 (1.061 to 1.151) | -6.46 |
| C demand only | 0.989 (0.977 to 0.998) | 2.34 |
| C plus forecasts | 0.991 (0.962 to 1.024) | 0.75 |

Top-decile threshold: GBP 12.91 million, taken from the realised costs of the scored days, so this split is
descriptive only. Full table, including every arm by subset: `results/274_leakage_premium_metrics.csv`.

## What it means

1. Leakage premium. Ignoring vintages makes the clean Ridge look about 10% better (MAE ratio 0.904, interval 0.861 to
   0.945, about GBP 0.25 million per day). Almost all of it comes from the D-1 Elexon cost columns. Revised weather and
   demand vintages add nothing (1.007), and the NESO D-1 lag adds nothing beyond the Elexon D-1 cost. The premium sits on
   ordinary days (0.886) and not on the top-decile days (0.984, interval spans 1), so a leaky backtest flatters the easy
   days. The fixed-b test (t = 2.49 against 3.77) does not reject, consistent with its known conservatism.
2. Perfect-prognosis ceiling. Replacing the forecasts with metered outturns makes the model worse (1.107), worst on
   top-decile days (1.287). This is not a coding error. Metered wind is recorded after curtailment: AGWS wind averages
   6.7 GW against 10.0 GW forecast by DGWS, and FUELHH wind 7.2 GW against 8.3 GW from WINDFOR. Curtailment is a balancing
   action and a cost driver, so outturn wind is partly a result of the very actions being costed, and it correlates less
   with cost (0.49) than the forecast does (0.62). Metered outturn is therefore not a valid "perfect input" for wind on
   this target. Demand, which is not curtailed, gives the cleaner ceiling: exact demand removes about 1.1% of the error
   (0.989, interval 0.977 to 0.998). Giving the model the forecasts and all outturns together removes about 0.9%
   (0.991, interval 0.962 to 1.024).
3. Irreducible share. With this model and these inputs, at least about 96% of the clean model's error remains even with
   exact knowledge of wind, solar and demand (0.962 is the lowest interval bound of any C arm on all days). The remaining error is driven by
   things these inputs do not describe, such as network constraints, prices and the actions themselves. One exception:
   on top-decile days, forecasts plus outturns cut the error by 12% (0.879, interval 0.823 to 0.937, t = 3.73), which
   reflects the curtailment signal in the forecast minus outturn gap, not a better weather forecast.

## Caveats

- Post-hoc and descriptive. The arms and splits were chosen after the development results were known.
- INDO and AGWS were fetched from Elexon on 25 October 2026 for settlement dates 1 April 2022 to 27 September 2025 and
  are cached in `results/274_leakage_premium_outturn_raw.parquet` (hash in the manifest). INDO is the initial demand
  outturn. AGWS is missing on 30 eligible days; Arm C keeps the clean forecast on those days.
- Subset DM statistics are computed on the subset in date order, ignoring gaps. Subset bootstrap intervals resample
  the full series in blocks and recompute each subset, which keeps the dependence but lets subset sizes vary.
- The result concerns the Ridge of docs/234 only. A nonlinear model could use outturns or D-1 costs differently.
