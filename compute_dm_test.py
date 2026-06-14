"""
Diebold-Mariano Test — NS-Residual LSTM (Variant B) vs Baselines
=================================================================
Author : G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Tests whether the NS-Residual LSTM's forecast errors are statistically
significantly smaller than those of:
  1. Random Walk (RW)
  2. Static Nelson-Siegel / DNS (no LSTM correction)

Uses the Harvey-Leybourne-Newbold (1997) small-sample correction:
  • Loss differential per step: d_t = loss(model_t) − loss(baseline_t)
  • Long-run variance via Newey-West HAC with h−1 lags
  • DM statistic scaled by sqrt((T+1−2h+h(h-1)/T)/T)
  • p-value from t-distribution with T−1 degrees of freedom

H0: equal predictive accuracy (d̄ = 0)
H1: model is significantly better (d̄ < 0, one-sided left-tail)
"""

import os, glob, json, warnings
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader
warnings.filterwarnings("ignore")

# ── Import shared utilities from training scripts ─────────────────────────────
from train_hybrid_model import (
    TRAIN_RATIO, BATCH_SIZE, FORECAST_HORIZONS, HORIZON_CONFIGS,
    cubic_spline_impute, ns_loadings, optimize_lambda, fit_ns_factors,
)
from train_ns_augmented import (
    NSAugDataset, NSAugModel, load_all_data, h_step_operator,
    MATURITY_ORDER,
)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR  = os.path.join(DATA_DIR, "model_output_ns")   # w30 trained models
OUT_JSON   = os.path.join(DATA_DIR, "model_output_ns", "dm_test_results.json")
WINDOW     = 30        # optimal window (w30)
LAMBDA     = 0.4276
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
N_MAT      = len(MATURITY_ORDER)
N_NS       = 3


# ── DM Test (Harvey-Leybourne-Newbold 1997) ───────────────────────────────────

def newey_west_lrv(d, h):
    """
    Long-run variance of d using Newey-West HAC with h-1 lags.
    For h=1 this reduces to the sample variance.
    """
    T    = len(d)
    d_dm = d - d.mean()
    gamma_0 = np.mean(d_dm ** 2)
    lrv = gamma_0
    for k in range(1, h):
        gamma_k = np.mean(d_dm[k:] * d_dm[:-k])
        lrv    += 2 * (1 - k / h) * gamma_k   # Bartlett kernel
    return lrv


def dm_test(e_model, e_base, h):
    """
    One-sided (left-tail) Diebold-Mariano test with HLN correction.

    e_model : (T,) per-step loss of our model (mean squared error over maturities)
    e_base  : (T,) per-step loss of the baseline
    h       : forecast horizon (trading days)

    Returns: dm_stat, p_value, mean_diff
      dm_stat  — positive means model is better (model loss < base loss)
      p_value  — one-sided p (H1: model is better)
    """
    d   = e_base - e_model          # positive when model wins
    T   = len(d)
    d_bar = d.mean()

    lrv = newey_west_lrv(d, h)
    if lrv <= 0:
        return np.nan, np.nan, float(d_bar)

    # Standard DM
    dm = d_bar / np.sqrt(lrv / T)

    # HLN small-sample correction
    correction = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_hln     = dm * correction

    # One-sided p-value from t(T-1): H1 is dm_hln > 0 (model better)
    p_val = 1 - stats.t.cdf(dm_hln, df=T - 1)

    return float(dm_hln), float(p_val), float(d_bar)


# ── Data preparation (self-contained, uses WINDOW=30) ─────────────────────────

def build_test_arrays(raw_data, ns_factors_all, maturities, horizon):
    """
    Returns arrays needed to compute per-step errors on the test split.
    All in % (basis-point) space.

    model_input  : (N_test, WINDOW, N_MAT+N_NS)  — scaled input tensor
    dns_arr      : (N_test, N_MAT)  — h-step DNS forecast
    res_true_arr : (N_test, N_MAT)  — true residual (= actual − DNS)
    rw_pred_arr  : (N_test, N_MAT)  — random walk prediction (last yield in window)
    actual_arr   : (N_test, N_MAT)  — actual future yield
    res_scaler   : fitted on training residuals (to unscale model output)
    yield_scaler : fitted on training yields (to unscale RW prediction)
    X_y_t, X_ns_t: input tensors for model inference
    """
    clean     = cubic_spline_impute(raw_data)
    n         = len(clean)
    split_day = int(n * TRAIN_RATIO)

    yield_scaler = MinMaxScaler(feature_range=(-1, 1))
    yield_scaler.fit(clean[:split_day])
    scaled_y = yield_scaler.transform(clean)

    ns_scaler = StandardScaler()
    ns_scaler.fit(ns_factors_all[:split_day])
    scaled_ns = ns_scaler.transform(ns_factors_all)

    A_var, c_var = fit_ns_varparam(ns_factors_all[:split_day])
    A_h,   c_h   = h_step_operator(A_var, c_var, horizon)
    A_ns          = ns_loadings(maturities, LAMBDA)

    X_y_list, X_ns_list = [], []
    dns_list, res_true_list, rw_list, actual_list = [], [], [], []

    for i in range(n - WINDOW - horizon + 1):
        f_start  = ns_factors_all[i + WINDOW - 1]
        f_hat    = A_h @ f_start + c_h
        y_dns    = A_ns @ f_hat
        y_actual = clean[i + WINDOW + horizon - 1]
        residual = y_actual - y_dns
        rw_pred  = clean[i + WINDOW - 1]               # last observed yield

        X_y_list.append(scaled_y[i : i + WINDOW])
        X_ns_list.append(scaled_ns[i : i + WINDOW])
        dns_list.append(y_dns)
        res_true_list.append(residual)
        actual_list.append(y_actual)
        rw_list.append(rw_pred)

    X_y_arr      = np.array(X_y_list,      dtype=np.float32)
    X_ns_arr     = np.array(X_ns_list,     dtype=np.float32)
    dns_arr      = np.array(dns_list,      dtype=np.float32)
    res_true_arr = np.array(res_true_list, dtype=np.float32)
    actual_arr   = np.array(actual_list,   dtype=np.float32)
    rw_arr       = np.array(rw_list,       dtype=np.float32)

    split_s = int(len(res_true_arr) * TRAIN_RATIO)

    res_scaler = StandardScaler()
    res_scaler.fit(res_true_arr[:split_s])
    scaled_res = res_scaler.transform(res_true_arr)

    # Return only test-set arrays
    return {
        "X_y"       : X_y_arr[split_s:],
        "X_ns"      : X_ns_arr[split_s:],
        "dns"       : dns_arr[split_s:],
        "res_true"  : res_true_arr[split_s:],
        "actual"    : actual_arr[split_s:],
        "rw"        : rw_arr[split_s:],
        "res_scaler": res_scaler,
    }


def fit_ns_varparam(ns_factors_train):
    """Fit VAR(1) on training NS factors (same as train_ns_augmented main)."""
    F  = ns_factors_train           # (T, 3)
    Y  = F[1:]                      # targets
    X  = np.hstack([F[:-1], np.ones((len(F)-1, 1))])   # design matrix with intercept
    # OLS
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]        # (4, 3)
    A    = coef[:3].T                                   # (3, 3)
    c    = coef[3]                                      # (3,)
    return A, c


# ── Model inference → per-step errors ────────────────────────────────────────

def get_model_errors(model, arrays, res_scaler):
    """
    Run model on test set, return per-step MSE (averaged over maturities).
    model_error_t = mean_j( (full_pred_{t,j} - full_true_{t,j})² )
    """
    model.eval()
    X_y  = torch.tensor(arrays["X_y"])
    X_ns = torch.tensor(arrays["X_ns"])
    dns  = arrays["dns"]
    res_true = arrays["res_true"]

    batch_size = 256
    all_res_pred = []
    with torch.no_grad():
        for i in range(0, len(X_y), batch_size):
            xb_y  = X_y[i:i+batch_size].to(DEVICE)
            xb_ns = X_ns[i:i+batch_size].to(DEVICE)
            res_hat, _ = model(xb_y, xb_ns)
            all_res_pred.append(res_hat.cpu().numpy())

    res_pred_scaled = np.concatenate(all_res_pred, axis=0)
    res_pred        = res_scaler.inverse_transform(res_pred_scaled)

    full_pred = dns + res_pred
    full_true = dns + res_true

    # Per-step MSE averaged over maturities
    return np.mean((full_pred - full_true) ** 2, axis=1)   # (T_test,)


def get_rw_errors(arrays):
    """Random Walk per-step MSE: last observed yield vs actual."""
    return np.mean((arrays["rw"] - arrays["actual"]) ** 2, axis=1)


def get_ns_errors(arrays):
    """Static NS/DNS per-step MSE: DNS forecast vs actual (= residual_true²)."""
    return np.mean(arrays["res_true"] ** 2, axis=1)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 68)
    print("  Diebold-Mariano Test — NS-Residual LSTM vs Baselines")
    print("  Harvey-Leybourne-Newbold (1997) small-sample correction")
    print("=" * 68)

    print("\n[1] Loading data...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    print(f"  {len(dates):,} trading days  ·  {dates[0].date()} → {dates[-1].date()}")

    clean        = cubic_spline_impute(raw_data)
    split_day    = int(len(clean) * TRAIN_RATIO)
    ns_factors   = fit_ns_factors(clean, maturities, LAMBDA)
    print(f"  Train/test split: {split_day} / {len(clean)-split_day} days")

    results   = {}
    sep = "─" * 68

    cfg_default = HORIZON_CONFIGS[1]   # architecture config (same across horizons)

    header = (f"{'H':>4}  {'Baseline':12}  {'DM stat':>8}  "
              f"{'p-val':>8}  {'Sig':>5}  {'Δ MSE (model wins)':>20}")
    print(f"\n{sep}")
    print(header)
    print(sep)

    for horizon in FORECAST_HORIZONS:
        cfg = HORIZON_CONFIGS[horizon]

        # ── Build test arrays ───────────────────────────────────────────────
        arrays = build_test_arrays(raw_data, ns_factors, maturities, horizon)
        T_test = len(arrays["X_y"])

        # ── Load trained model ──────────────────────────────────────────────
        model_path = os.path.join(MODEL_DIR, f"model_res_h{horizon}.pt")
        if not os.path.exists(model_path):
            print(f"  h={horizon:2d}d  Model not found: {model_path}")
            continue

        model = NSAugModel(
            n_maturities=N_MAT, n_factors_ns=N_NS,
            lstm_hidden=64, lstm_layers=2, n_latent=3,
            decoder_hidden=32, dropout=cfg["dropout"],
        ).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))

        # ── Per-step losses ─────────────────────────────────────────────────
        loss_model = get_model_errors(model, arrays, arrays["res_scaler"])
        loss_rw    = get_rw_errors(arrays)
        loss_ns    = get_ns_errors(arrays)

        # ── DM test ─────────────────────────────────────────────────────────
        dm_rw,  p_rw,  d_rw  = dm_test(loss_model, loss_rw,  horizon)
        dm_ns,  p_ns,  d_ns  = dm_test(loss_model, loss_ns,  horizon)

        def sig(p):
            if np.isnan(p): return "  —"
            if p < 0.01:    return "***"
            if p < 0.05:    return " **"
            if p < 0.10:    return "  *"
            return "   "

        print(f"  h={horizon:2d}d  {'vs RW':12}  {dm_rw:+8.3f}  "
              f"{p_rw:8.4f}  {sig(p_rw)}  Δ={d_rw:+.4f}")
        print(f"       {'vs Static NS':12}  {dm_ns:+8.3f}  "
              f"{p_ns:8.4f}  {sig(p_ns)}  Δ={d_ns:+.4f}")
        print()

        results[str(horizon)] = {
            "T_test"    : T_test,
            "vs_rw"     : {"dm_stat": dm_rw,  "p_value": p_rw,  "mean_delta_mse": d_rw},
            "vs_ns"     : {"dm_stat": dm_ns,  "p_value": p_ns,  "mean_delta_mse": d_ns},
        }

    print(sep)
    print("  Significance: *** p<0.01  ** p<0.05  * p<0.10")
    print("  H1 (one-sided): NS-Res VB has significantly LOWER MSE than baseline")
    print(f"  Positive DM stat = model wins  |  T-distribution df = T_test − 1")
    print(sep)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {OUT_JSON}")