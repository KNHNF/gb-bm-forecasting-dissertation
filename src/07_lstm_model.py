"""LSTM with the same rolling-window out-of-sample scheme as scripts 05 and 06.

Reuses 05_lear_baseline's add_benchmarks(), diebold_mariano() and evaluate()
so all three models are scored on identical terms (Lago et al. 2021 protocol).

WHAT DIFFERS FROM 05/06, and why:

1. Input representation. LEAR and XGBoost consume the precomputed tabular lag
   columns. Feeding those same columns to an LSTM would make it an MLP with a
   length-1 sequence, which defeats the point of using a recurrent model. This
   script instead builds a genuine sequence: the LOOKBACK settlement periods
   ending at t-h, over SEQ_CHANNELS. At h=48 that window is exactly the 48 SPs
   of day D-1, so nothing from day D enters, matching the admissibility
   argument in 05's admissible_features() docstring. Deterministic calendar
   features of the TARGET period are concatenated to the LSTM's final hidden
   state, since those are known in advance.

2. Refit cadence. 05 and 06 refit once per day. A daily LSTM refit over the
   679 test days costs hours on CPU, so this refits every REFIT_EVERY days
   (default 7) and forecasts the following REFIT_EVERY days from that fit.
   This is a compute concession, not a modelling preference, and it mildly
   DISADVANTAGES the LSTM relative to LEAR/XGBoost (its parameters are on
   average staler). State it that way in the report rather than presenting
   the three as an exactly like-for-like comparison. --refit-every 1
   reproduces the daily protocol if the compute is available.

3. Target transform. Same arcsinh after median/MAD normalisation as LEAR
   (Uniejewski & Weron 2018); neural nets need it for this heavy-tailed
   target. Predictions are clipped to the calibration range in transformed
   space, as in 05, with the same consequence: the model structurally cannot
   predict a cost above the calibration maximum, so new spikes are
   under-predicted. Reported via the spike-conditional metric.

Prior expectation: O'Connor et al. (2024) found LEAR beat deep learning in the
Irish balancing market. If the LSTM loses here that is a reportable finding
consistent with that literature, not a failed experiment.

Inputs:  data/processed/features.parquet
Outputs: data/processed/predictions_lstm_h{H}.parquet
         results/07_lstm_metrics_h{H}.csv
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import mlflow_utils

ROOT = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location(
    "lear_baseline", Path(__file__).parent / "05_lear_baseline.py")
lear = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lear)

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TARGET = lear.TARGET
CALIB_DAYS = lear.CALIB_DAYS
TEST_YEARS = lear.TEST_YEARS
SP_PER_DAY = lear.SP_PER_DAY
CALENDAR_FEATURES = lear.CALENDAR_FEATURES

SEED = 42
LOOKBACK = 48            # SPs of history fed to the LSTM
REFIT_EVERY = 7          # days between refits (see docstring note 2)

# Realised outturns only. Each is observed within the input window, which ends
# h SPs before the target, so none of them leaks forecast-time information.
SEQ_CHANNELS = [TARGET, "netImbalanceVolume", "systemBuyPrice",
                "demand_mw", "wind_mw"]

HIDDEN = 32
LAYERS = 1
DROPOUT = 0.0
EPOCHS = 30
PATIENCE = 3
BATCH = 256
LR = 1e-3
VAL_FRAC = 0.1           # last 10% of the calibration window, chronological


class LSTMForecaster(nn.Module):
    """LSTM over the input window, calendar features joined at the head."""

    def __init__(self, n_channels: int, n_calendar: int):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, HIDDEN, num_layers=LAYERS,
                            batch_first=True,
                            dropout=DROPOUT if LAYERS > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN + n_calendar, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, cal):
        _, (h_n, _) = self.lstm(seq)
        return self.head(torch.cat([h_n[-1], cal], dim=1)).squeeze(-1)


def build_arrays(df: pd.DataFrame, horizon: int):
    """Sequence tensors, calendar matrix and target aligned on one row order.

    Rows are ordered by (settlementDate, settlementPeriod). For target row i
    the input window is rows [i-horizon-LOOKBACK+1, i-horizon]. The data has
    gaps (missing dates), so a window is rejected unless its calendar span
    matches what a contiguous window would span, which stops a gap from being
    silently treated as adjacent history.

    Returns (seq, cal, y, dates, periods, valid) with seq shape
    (n, LOOKBACK, len(SEQ_CHANNELS)).
    """
    df = df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)

    # The generation-mix archive has a small number of missing rows.
    chan = df[SEQ_CHANNELS].ffill().bfill().to_numpy(dtype=np.float32)
    cal = df[CALENDAR_FEATURES].to_numpy(dtype=np.float32)
    y = df[TARGET].to_numpy(dtype=np.float64)
    dates = df["settlementDate"].to_numpy()
    periods = df["settlementPeriod"].to_numpy()

    n = len(df)
    start = np.arange(n) - horizon - LOOKBACK + 1
    end = np.arange(n) - horizon
    valid = start >= 0

    # gap guard: a contiguous window spans (horizon + LOOKBACK) SPs, i.e. at
    # most that many half-hours of calendar time
    span_days = np.full(n, np.inf)
    idx = np.where(valid)[0]
    span_days[idx] = (dates[idx] - dates[start[idx]]).astype("timedelta64[D]").astype(float)
    max_span = np.ceil((horizon + LOOKBACK) / SP_PER_DAY) + 1
    valid &= span_days <= max_span

    seq = np.zeros((n, LOOKBACK, len(SEQ_CHANNELS)), dtype=np.float32)
    for i in idx:
        if valid[i]:
            seq[i] = chan[start[i]:end[i] + 1]

    return seq, cal, y, dates, periods, valid


def _fit_window(seq_tr, cal_tr, y_tr, n_cal, verbose=False):
    """Fit one LSTM on a calibration window. Returns (model, scalers, transform)."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # standardise inputs on the calibration window only
    seq_mu = seq_tr.reshape(-1, seq_tr.shape[2]).mean(axis=0)
    seq_sd = seq_tr.reshape(-1, seq_tr.shape[2]).std(axis=0) + 1e-8
    cal_mu, cal_sd = cal_tr.mean(axis=0), cal_tr.std(axis=0) + 1e-8

    med = np.median(y_tr)
    mad = np.median(np.abs(y_tr - med))
    mad = mad if mad > 0 else 1.0
    y_t = np.arcsinh((y_tr - med) / mad).astype(np.float32)

    Xs = torch.from_numpy((seq_tr - seq_mu) / seq_sd)
    Xc = torch.from_numpy((cal_tr - cal_mu) / cal_sd)
    Yt = torch.from_numpy(y_t)

    n_val = max(int(len(Yt) * VAL_FRAC), BATCH)
    tr_idx = slice(0, len(Yt) - n_val)
    va_idx = slice(len(Yt) - n_val, len(Yt))

    model = LSTMForecaster(seq_tr.shape[2], n_cal)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.L1Loss()   # MAE loss, matches the headline evaluation metric

    best, best_state, stale = np.inf, None, 0
    n_tr = tr_idx.stop
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr)
        for b in range(0, n_tr, BATCH):
            j = perm[b:b + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xs[j], Xc[j]), Yt[j])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vloss = lossf(model(Xs[va_idx], Xc[va_idx]), Yt[va_idx]).item()
        if vloss < best - 1e-5:
            best, stale = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
        if verbose:
            print(f"    epoch {epoch}: val L1={vloss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, (seq_mu, seq_sd, cal_mu, cal_sd), (med, mad, y_t.min(), y_t.max())


def run_lstm(df: pd.DataFrame, horizon: int, calib_days: int = CALIB_DAYS,
             refit_every: int = REFIT_EVERY, max_days: int | None = None) -> pd.DataFrame:
    seq, cal, y, dates, periods, valid = build_arrays(df, horizon)

    all_dates = np.unique(dates)
    test_start = pd.Timestamp(all_dates[-1]) - pd.DateOffset(years=TEST_YEARS)
    test_dates = all_dates[all_dates > np.datetime64(test_start)]
    if max_days is not None:
        test_dates = test_dates[:max_days]

    print(f"Horizon h={horizon}, lookback {LOOKBACK} SPs, "
          f"{len(SEQ_CHANNELS)} channels + {len(CALENDAR_FEATURES)} calendar")
    print(f"Test period: {pd.Timestamp(test_dates[0]).date()} to "
          f"{pd.Timestamp(test_dates[-1]).date()} ({len(test_dates)} days), "
          f"refit every {refit_every} day(s)")

    preds = []
    t0 = time.time()
    blocks = list(range(0, len(test_dates), refit_every))
    for bi, b in enumerate(blocks):
        block_dates = test_dates[b:b + refit_every]
        fit_day = block_dates[0]
        calib_start = fit_day - np.timedelta64(calib_days, "D")

        tr = valid & (dates >= calib_start) & (dates < fit_day)
        te = valid & np.isin(dates, block_dates)
        if tr.sum() < 1000 or te.sum() == 0:
            continue

        model, (smu, ssd, cmu, csd), (med, mad, lo, hi) = _fit_window(
            seq[tr], cal[tr], y[tr], cal.shape[1])

        with torch.no_grad():
            p_t = model(torch.from_numpy((seq[te] - smu) / ssd),
                        torch.from_numpy((cal[te] - cmu) / csd)).numpy()
        p_t = np.clip(p_t, lo, hi)
        y_hat = np.sinh(p_t.astype(np.float64)) * mad + med

        preds.append(pd.DataFrame({
            "settlementDate": dates[te],
            "settlementPeriod": periods[te],
            TARGET: y[te],
            "pred_lstm": y_hat,
        }))

        if (bi + 1) % 5 == 0:
            rate = (time.time() - t0) / (bi + 1)
            left = rate * (len(blocks) - bi - 1) / 60
            print(f"  block {bi + 1}/{len(blocks)} "
                  f"({rate:.1f} s/fit, ~{left:.0f} min left)", flush=True)

    return pd.concat(preds, ignore_index=True)


def run(horizon: int, calib_days: int = CALIB_DAYS,
        refit_every: int = REFIT_EVERY, max_days: int | None = None):
    df = pd.read_parquet(PROC / "features.parquet")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    print(f"Loaded {len(df)} rows, calib window {calib_days} days")

    params = {"horizon": horizon, "calib_days": calib_days,
              "test_years": TEST_YEARS, "refit_every": refit_every,
              "max_days": max_days, "lookback": LOOKBACK, "hidden": HIDDEN,
              "layers": LAYERS, "dropout": DROPOUT, "epochs": EPOCHS,
              "patience": PATIENCE, "batch": BATCH, "lr": LR,
              "val_frac": VAL_FRAC, "seed": SEED}
    with mlflow_utils.tracked_run("lstm", params):
        preds = run_lstm(df, horizon, calib_days, refit_every, max_days)
        preds = lear.add_benchmarks(preds, df)

        tag = f"h{horizon}"
        if calib_days != CALIB_DAYS:
            tag += f"_c{calib_days}"
        if refit_every != REFIT_EVERY:
            tag += f"_r{refit_every}"
        if max_days is not None:
            tag += f"_smoke{max_days}"
        pred_path = PROC / f"predictions_lstm_{tag}.parquet"
        preds.to_parquet(pred_path, index=False)
        print(f"\nSaved {len(preds)} predictions to {pred_path}")

        metrics, dm_results = lear.evaluate(preds, horizon, model_name="lstm", pred_col="pred_lstm")
        met_path = RESULTS / f"07_lstm_metrics_{tag}.csv"
        metrics.to_csv(met_path, index=False)
        print(f"Saved metrics to {met_path}")

        mlflow_utils.log_eval_results(metrics, dm_results)
        mlflow_utils.log_output_files([pred_path, met_path])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=48, choices=[1, 48])
    ap.add_argument("--calib", type=int, default=CALIB_DAYS)
    ap.add_argument("--refit-every", type=int, default=REFIT_EVERY,
                    help="days between refits (1 = daily, matching 05/06)")
    ap.add_argument("--max-days", type=int, default=None,
                    help="smoke test: use only the first N test days")
    args = ap.parse_args()
    run(args.horizon, args.calib, args.refit_every, args.max_days)
