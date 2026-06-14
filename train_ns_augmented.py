"""
NS-Augmented Hybrid LSTM  ·  Two Variants
==========================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Motivation
----------
The original Hybrid LSTM model tries to learn the full cross-maturity yield
structure from scratch.  The Dynamic Nelson-Siegel (DNS) model already captures
that structure analytically via the Level / Slope / Curvature factor decomposition.
This script implements two improvements that exploit the NS structure:

  Variant A — NS-Augmented Input
      Concatenate pre-computed NS factors alongside raw yields at every time step
      of the 30-day input window.  Input size: 9 yields + 3 NS factors = 12.
      The LSTM now receives the cross-maturity structure "for free" and only
      needs to learn residual dynamics on top.
      Target: full yield curve at t+h  (same as original model).

  Variant B — NS-Residual Prediction
      Train the LSTM to predict only the residual
          r[t+h]  =  y_actual[t+h]  −  ŷ_DNS[t+h]
      and reconstruct the final forecast as
          ŷ[t+h]  =  ŷ_DNS[t+h]  +  r̂_LSTM[t+h]
      This cleanly separates what the parametric model explains from what the
      LSTM needs to correct.  Input is same as Variant A (12-dim).

Both variants share the same NS-augmented LSTM Encoder + Neural Decoder
architecture.  Results are compared against:
  • Original Hybrid LSTM  (loaded from model_output/training_results.json)
  • Random Walk baseline
  • Dynamic Nelson-Siegel (DNS) baseline with VAR(1) factor dynamics

Run from the project folder:
    venv/bin/python train_ns_augmented.py
"""

import os
import copy
import json
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Import shared utilities from the original model ───────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hybrid_model import (
    DATA_DIR, WINDOW, TRAIN_RATIO, BATCH_SIZE,
    FORECAST_HORIZONS, HORIZON_CONFIGS,
    cubic_spline_impute,
    ns_loadings, optimize_lambda, fit_ns_factors, ns_forecast_rmse,
)
import glob
import pandas as pd

WINDOW = 30

OUTPUT_DIR   = os.path.join(DATA_DIR, "model_output_ns")
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_FACTORS_NS = 3   # Nelson-Siegel Level / Slope / Curvature

# 9 maturities aligned with Dayarathne & Thayasivam (2024) PCA paper.
# Data filtered from Jan 2010 — pre-2010 civil war distortion excluded.
START_DATE = "2010-01-01"
MATURITY_ORDER = {
    "3-Month": 0.25, "6-Month": 0.50, "1-Year": 1.0,
    "2-Year":  2.0,  "3-Year":  3.0,  "4-Year": 4.0,
    "5-Year":  5.0,  "6-Year":  6.0,  "10-Year": 10.0,
}


def load_all_data(data_dir):
    """Load the 9 PCA-paper maturities, filtered to START_DATE onwards."""
    csvs = [f for f in glob.glob(os.path.join(data_dir, "*.csv"))
            if "Sri Lanka" in os.path.basename(f)]
    series_dict = {}
    for fp in csvs:
        for label, val in MATURITY_ORDER.items():
            if label in os.path.basename(fp):
                df = pd.read_csv(fp, encoding="utf-8-sig")
                df.columns = [c.strip().strip('"') for c in df.columns]
                df["Date"]  = pd.to_datetime(df["Date"], format="%m/%d/%Y")
                df["Price"] = pd.to_numeric(
                    df["Price"].astype(str).str.replace(",", ""), errors="coerce")
                series_dict[val] = df.set_index("Date")["Price"]
                break
    sorted_mats = sorted(series_dict.keys())
    merged = pd.concat([series_dict[m] for m in sorted_mats], axis=1, join="outer")
    merged.columns = sorted_mats
    merged = merged.sort_index()
    merged = merged[merged.index >= pd.Timestamp(START_DATE)]
    print(f"  Date range  : {merged.index[0].date()} → {merged.index[-1].date()}")
    print(f"  Maturities  : {sorted_mats}")
    print(f"  Missing     : {merged.isna().mean().mean()*100:.1f}%")
    return merged.values.astype(np.float32), sorted_mats, merged.index

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATASET
# ─────────────────────────────────────────────────────────────────────────────

class NSAugDataset(Dataset):
    """
    Stores per-sample tensors for both variants.

    Variant A:  returns (X_yield, X_ns, y_yield)
    Variant B:  returns (X_yield, X_ns, y_residual, dns_pred)

    X_yield  : (window, n_maturities)  — MinMaxScaler-scaled yield windows
    X_ns     : (window, 3)             — StandardScaler-scaled NS factor windows
    y_yield  : (n_maturities,)         — scaled target yield (Variant A)
    y_res    : (n_maturities,)         — StandardScaler-scaled residual (Variant B)
    dns_pred : (n_maturities,)         — DNS forecast in % space (Variant B only)
    """
    def __init__(self, X_yield, X_ns, y, dns_pred=None):
        self.X_yield  = torch.tensor(X_yield, dtype=torch.float32)
        self.X_ns     = torch.tensor(X_ns,    dtype=torch.float32)
        self.y        = torch.tensor(y,        dtype=torch.float32)
        self.dns_pred = (torch.tensor(dns_pred, dtype=torch.float32)
                         if dns_pred is not None else None)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if self.dns_pred is not None:
            return self.X_yield[idx], self.X_ns[idx], self.y[idx], self.dns_pred[idx]
        return self.X_yield[idx], self.X_ns[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class NSAugEncoder(nn.Module):
    """
    2-layer LSTM encoder with NS-augmented input (yields + NS factors).
    Input at each time step: [y_0.25Y, ..., y_15Y, L, S, C]  — 15-dimensional.
    Output: 3 latent factors in (−1, 1) via Tanh bottleneck.
    """
    def __init__(self, n_input, hidden_size=64, n_layers=2,
                 n_latent=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_input,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.factor_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, n_latent),
            nn.Tanh(),   # bounds factors in (−1, 1); matches scaled input space
        )

    def forward(self, x):
        # x: (batch, window, n_input)
        lstm_out, _ = self.lstm(x)
        last_h       = lstm_out[:, -1, :]          # (batch, hidden_size)
        return self.factor_proj(last_h)             # (batch, n_latent)


class NeuralDecoder(nn.Module):
    """
    Neural loading decoder: latent factors → full yield curve (or residual).
    Linear output layer — allows predictions across the full [−1, 1] range for
    scaled yields, and across (−∞, +∞) for residuals.
    """
    def __init__(self, n_latent=3, hidden_size=32, n_output=9, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_latent, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_output),   # Linear — no activation
        )

    def forward(self, factors):
        return self.net(factors)


class NSAugModel(nn.Module):
    """
    Variant A & B share the same architecture.
    Difference is in the training target — the dataset handles that distinction.
    """
    def __init__(self, n_maturities=9, n_factors_ns=3,
                 lstm_hidden=64, lstm_layers=2, n_latent=3,
                 decoder_hidden=32, dropout=0.3):
        super().__init__()
        n_input      = n_maturities + n_factors_ns
        self.encoder = NSAugEncoder(n_input, lstm_hidden, lstm_layers,
                                    n_latent, dropout)
        self.decoder = NeuralDecoder(n_latent, decoder_hidden,
                                     n_maturities, dropout)

    def forward(self, x_yield, x_ns):
        # x_yield: (batch, window, n_maturities)
        # x_ns:    (batch, window, n_factors_ns)
        x       = torch.cat([x_yield, x_ns], dim=-1)   # (batch, window, 12)
        factors = self.encoder(x)                       # (batch, n_latent)
        out     = self.decoder(factors)                 # (batch, n_maturities)
        return out, factors


# ─────────────────────────────────────────────────────────────────────────────
# 3.  VAR(1) HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def fit_var1(ns_factors_train):
    """
    Fit VAR(1) on training NS factors.
    Returns:  A_var (3×3 transition matrix),  c_var (3, intercept vector)
    """
    F     = ns_factors_train
    X_var = np.column_stack([F[:-1], np.ones(len(F) - 1)])
    Y_var = F[1:]
    W, _, _, _ = np.linalg.lstsq(X_var, Y_var, rcond=None)
    return W[:3, :].T, W[3, :]   # A_var, c_var


def h_step_operator(A_var, c_var, horizon):
    """
    Compute h-step forecast operator for VAR(1):
        F[t+h] = A^h @ F[t]  +  (I + A + ... + A^{h-1}) @ c
    Returns:  A_h, c_h
    """
    A_h   = np.linalg.matrix_power(A_var, horizon)
    A_sum = np.zeros((3, 3))
    A_pow = np.eye(3)
    for _ in range(horizon):
        A_sum += A_pow
        A_pow  = A_pow @ A_var
    return A_h, A_sum @ c_var


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

def prepare_aug_data(raw_data, ns_factors_all, window, horizon,
                     train_ratio, batch_size):
    """
    Variant A pipeline.

    Scales:
      yields   : MinMaxScaler → [−1, 1]  (fit on train split only)
      NS factors: StandardScaler          (fit on train split only)

    Returns:
      train_loader, test_loader, yield_scaler, ns_scaler, clean_data
    """
    clean        = cubic_spline_impute(raw_data)
    n            = len(clean)
    split_day    = int(n * train_ratio)

    yield_scaler = MinMaxScaler(feature_range=(-1, 1))
    yield_scaler.fit(clean[:split_day])
    scaled_y     = yield_scaler.transform(clean)

    ns_scaler    = StandardScaler()
    ns_scaler.fit(ns_factors_all[:split_day])
    scaled_ns    = ns_scaler.transform(ns_factors_all)

    X_y, X_ns, targets = [], [], []
    for i in range(n - window - horizon + 1):
        X_y.append(scaled_y[i : i + window])
        X_ns.append(scaled_ns[i : i + window])
        targets.append(scaled_y[i + window + horizon - 1])

    X_y     = np.array(X_y,     dtype=np.float32)
    X_ns    = np.array(X_ns,    dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)

    split_s  = int(len(targets) * train_ratio)
    train_ds = NSAugDataset(X_y[:split_s], X_ns[:split_s], targets[:split_s])
    test_ds  = NSAugDataset(X_y[split_s:], X_ns[split_s:], targets[split_s:])

    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False),
            yield_scaler, ns_scaler, clean)


def prepare_residual_data(raw_data, ns_factors_all, window, horizon,
                          train_ratio, batch_size, A_var, c_var,
                          maturities, lam):
    """
    Variant B pipeline.

    For each sample i:
      dns_forecast  = NS_loadings @ (A^h @ ns_factors[i+window−1] + c_h)  [% space]
      residual      = actual_yield[i+window+h−1]  −  dns_forecast          [% space]

    Residuals are StandardScaler-scaled for training.
    dns_forecast is stored raw (% space) for reconstruction at eval time.

    Returns:
      train_loader, test_loader, yield_scaler, ns_scaler, res_scaler
    """
    clean        = cubic_spline_impute(raw_data)
    n            = len(clean)
    split_day    = int(n * train_ratio)

    yield_scaler = MinMaxScaler(feature_range=(-1, 1))
    yield_scaler.fit(clean[:split_day])
    scaled_y     = yield_scaler.transform(clean)

    ns_scaler    = StandardScaler()
    ns_scaler.fit(ns_factors_all[:split_day])
    scaled_ns    = ns_scaler.transform(ns_factors_all)

    A_h, c_h     = h_step_operator(A_var, c_var, horizon)
    A_ns         = ns_loadings(maturities, lam)   # (n_mat, 3)

    X_y_list, X_ns_list, residuals_list, dns_list = [], [], [], []

    for i in range(n - window - horizon + 1):
        # DNS h-step forecast starting from last day of input window
        f_start  = ns_factors_all[i + window - 1]          # (3,)
        f_hat    = A_h @ f_start + c_h                      # (3,) — h-step NS factors
        y_dns    = A_ns @ f_hat                             # (n_mat,) in % space
        y_actual = clean[i + window + horizon - 1]          # (n_mat,) in % space
        residual = y_actual - y_dns                         # (n_mat,) in % space

        X_y_list.append(scaled_y[i : i + window])
        X_ns_list.append(scaled_ns[i : i + window])
        residuals_list.append(residual)
        dns_list.append(y_dns)

    X_y_arr   = np.array(X_y_list,       dtype=np.float32)
    X_ns_arr  = np.array(X_ns_list,      dtype=np.float32)
    res_arr   = np.array(residuals_list,  dtype=np.float32)   # (N, n_mat)
    dns_arr   = np.array(dns_list,        dtype=np.float32)   # (N, n_mat)

    split_s   = int(len(res_arr) * train_ratio)

    # Scale residuals — fit only on training split
    res_scaler = StandardScaler()
    res_scaler.fit(res_arr[:split_s])
    scaled_res = res_scaler.transform(res_arr)

    train_ds = NSAugDataset(X_y_arr[:split_s], X_ns_arr[:split_s],
                            scaled_res[:split_s], dns_arr[:split_s])
    test_ds  = NSAugDataset(X_y_arr[split_s:],  X_ns_arr[split_s:],
                            scaled_res[split_s:], dns_arr[split_s:])

    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False),
            yield_scaler, ns_scaler, res_scaler)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def _train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for batch in loader:
        # Works for both 3-element (Variant A) and 4-element (Variant B) batches
        X_y, X_ns, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        optimizer.zero_grad()
        y_hat, _ = model(X_y, X_ns)
        loss = nn.functional.mse_loss(y_hat, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def _eval_epoch(model, loader, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            X_y, X_ns, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            y_hat, _ = model(X_y, X_ns)
            total += nn.functional.mse_loss(y_hat, y).item()
    return total / len(loader)


def train_model(model, train_loader, test_loader, cfg, device):
    """
    Full training loop with AdamW, ReduceLROnPlateau scheduler, gradient
    clipping, and early stopping.  Restores best weights on completion.
    Returns: (loss_history dict, number of epochs actually run)
    """
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    history      = {"train_loss": [], "test_loss": []}
    best_loss    = float("inf")
    best_weights = None
    patience_cnt = 0

    for epoch in range(1, cfg["n_epochs"] + 1):
        tr  = _train_epoch(model, train_loader, optimizer, device)
        te  = _eval_epoch(model, test_loader, device)
        scheduler.step(te)
        history["train_loss"].append(tr)
        history["test_loss"].append(te)

        if te < best_loss:
            best_loss    = te
            best_weights = copy.deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:4d}  |  train: {tr:.6f}  |  "
                  f"test: {te:.6f}  |  best: {best_loss:.6f}")

        if patience_cnt >= cfg["patience"]:
            print(f"    Early stopping at epoch {epoch}.")
            break

    if best_weights:
        model.load_state_dict(best_weights)
    return history, len(history["train_loss"])


# ─────────────────────────────────────────────────────────────────────────────
# 6.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def rw_rmse(loader, yield_scaler):
    """
    Random Walk RMSE from the NSAugDataset loader.
    Prediction: last day of the yield input window (unchanged forecast).
    Both prediction and target are inverse-scaled to % space before RMSE.
    """
    preds, targets = [], []
    for batch in loader:
        X_y, _, y = batch[0], batch[1], batch[2]
        preds.append(X_y[:, -1, :].numpy())   # last yield day in window
        targets.append(y.numpy())
    preds   = yield_scaler.inverse_transform(np.concatenate(preds,   axis=0))
    targets = yield_scaler.inverse_transform(np.concatenate(targets, axis=0))
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def aug_rmse(model, loader, yield_scaler, device):
    """
    Variant A RMSE: inverse-scale predictions and targets to % space.
    """
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            X_y, X_ns, y = batch[0].to(device), batch[1].to(device), batch[2]
            y_hat, _ = model(X_y, X_ns)
            preds.append(y_hat.cpu().numpy())
            targets.append(y.numpy())
    preds   = yield_scaler.inverse_transform(np.concatenate(preds,   axis=0))
    targets = yield_scaler.inverse_transform(np.concatenate(targets, axis=0))
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def residual_rmse(model, loader, res_scaler, device):
    """
    Variant B RMSE: reconstruct full yield forecast as dns_forecast + lstm_residual.

    Both dns_forecast and residual are in % space.
    residual_scaled  = res_scaler.transform(residual)          ← what model predicts
    residual_pred    = res_scaler.inverse_transform(lstm_out)  ← unscale
    full_pred        = dns_forecast + residual_pred            ← final yield forecast
    full_true        = dns_forecast + res_scaler.inverse_transform(y_scaled)
    """
    model.eval()
    all_res_pred, all_res_true, all_dns = [], [], []
    with torch.no_grad():
        for X_y, X_ns, y_res, dns in loader:
            res_hat, _ = model(X_y.to(device), X_ns.to(device))
            all_res_pred.append(res_hat.cpu().numpy())
            all_res_true.append(y_res.numpy())
            all_dns.append(dns.numpy())

    res_pred_scaled = np.concatenate(all_res_pred, axis=0)
    res_true_scaled = np.concatenate(all_res_true, axis=0)
    dns_preds       = np.concatenate(all_dns,       axis=0)

    res_pred = res_scaler.inverse_transform(res_pred_scaled)
    res_true = res_scaler.inverse_transform(res_true_scaled)

    full_pred = dns_preds + res_pred
    full_true = dns_preds + res_true
    return float(np.sqrt(np.mean((full_pred - full_true) ** 2)))


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss(history, label, horizon, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history["train_loss"], label="Train (MSE)", linewidth=1.5)
    ax.plot(history["test_loss"],  label="Test (MSE)",  linewidth=1.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss (scaled)")
    ax.set_title(f"Training — {label} — {horizon}-Day Horizon")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_comparison(results, original_results, path):
    """
    5-line RMSE chart (Original LSTM, NS-Aug, NS-Res, RW, DNS)
    + bar chart showing improvement of each NS model over Random Walk.
    """
    horizons    = [r["horizon"]   for r in results]
    aug_rmse_l  = [r["aug_rmse"]  for r in results]
    res_rmse_l  = [r["res_rmse"]  for r in results]
    rw_rmse_l   = [r["rw_rmse"]   for r in results]
    ns_rmse_l   = [r["ns_rmse"]   for r in results]
    orig_dict   = {r["horizon"]: r["model_rmse"] for r in original_results}
    orig_rmse_l = [orig_dict.get(h) for h in horizons]

    imp_aug = [(rw - aug) / rw * 100
               for rw, aug in zip(rw_rmse_l, aug_rmse_l)]
    imp_res = [(rw - res) / rw * 100
               for rw, res in zip(rw_rmse_l, res_rmse_l)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9),
                                   gridspec_kw={"height_ratios": [2, 1]})

    # ── RMSE lines ────────────────────────────────────────────────────────────
    ax1.plot(horizons, orig_rmse_l,  "o--", color="gray",
             linewidth=1.8, markersize=6, label="Original Hybrid LSTM")
    ax1.plot(horizons, aug_rmse_l,   "o-",  color="steelblue",
             linewidth=2.5, markersize=8, label="NS-Augmented LSTM (Variant A)")
    ax1.plot(horizons, res_rmse_l,   "D-",  color="darkorchid",
             linewidth=2.5, markersize=8, label="NS-Residual LSTM (Variant B)")
    ax1.plot(horizons, rw_rmse_l,    "s--", color="darkorange",
             linewidth=2,   markersize=7, label="Random Walk baseline")
    ax1.plot(horizons, ns_rmse_l,    "^:",  color="mediumseagreen",
             linewidth=2,   markersize=7, label="Nelson-Siegel DNS baseline")

    for h, a, r in zip(horizons, aug_rmse_l, res_rmse_l):
        ax1.annotate(f"{a:.2f}%", (h, a), textcoords="offset points",
                     xytext=(0, 9), ha="center", fontsize=7.5,
                     color="steelblue", fontweight="bold")
        ax1.annotate(f"{r:.2f}%", (h, r), textcoords="offset points",
                     xytext=(0, -14), ha="center", fontsize=7.5,
                     color="darkorchid", fontweight="bold")

    ax1.set_ylabel("RMSE (%)", fontsize=11)
    ax1.set_title("NS-Augmented Variants vs Baselines — Multi-Horizon RMSE\n"
                  "Sri Lanka Government Bond Yields (2010–2026)", fontsize=13)
    ax1.legend(fontsize=9, loc="upper left")
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"{h}d" for h in horizons])

    # ── Improvement bars vs Random Walk ──────────────────────────────────────
    x = np.array(horizons, dtype=float)
    w = 1.2
    b1 = ax2.bar(x - w / 2, imp_aug, w, label="NS-Augmented vs RW",
                 color=["seagreen"   if v > 0 else "tomato"     for v in imp_aug],
                 alpha=0.85, zorder=3)
    b2 = ax2.bar(x + w / 2, imp_res, w, label="NS-Residual vs RW",
                 color=["darkorchid" if v > 0 else "lightcoral" for v in imp_res],
                 alpha=0.85, zorder=3)
    ax2.axhline(0, color="black", linewidth=1.2)
    ax2.set_ylabel("Improvement vs RW (%)", fontsize=10)
    ax2.set_xlabel("Forecast Horizon (trading days)", fontsize=11)
    ax2.set_xticks(horizons)
    ax2.set_xticklabels([f"{h}d" for h in horizons])
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(list(b1) + list(b2), imp_aug + imp_res):
        va  = "bottom" if val >= 0 else "top"
        off = 0.2     if val >= 0 else -0.2
        ax2.text(bar.get_x() + bar.get_width() / 2, val + off,
                 f"{val:+.1f}%", ha="center", va=va,
                 fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  NS-Augmented Hybrid LSTM  ·  Variant A (NS-Aug) & B (NS-Residual)")
    print("  Sri Lanka Government Bond Yield Curve Forecasting")
    print(f"  Horizons: {FORECAST_HORIZONS} trading days")
    print("=" * 70)

    # ── Load original results for comparison chart ────────────────────────────
    orig_path = os.path.join(DATA_DIR, "model_output", "training_results.json")
    with open(orig_path) as f:
        original_results = json.load(f)["horizons"]

    # ── Load & pre-process data ───────────────────────────────────────────────
    print("\n[1] Loading data...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    n_mat  = len(maturities)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device      : {device}")
    print(f"  Maturities  : {n_mat}  {maturities}")
    print(f"  Date range  : {dates[0].date()} → {dates[-1].date()}")

    clean_data = cubic_spline_impute(raw_data)
    train_end  = int(len(clean_data) * TRAIN_RATIO)

    # ── Fit Nelson-Siegel model (shared across horizons) ─────────────────────
    print("\n[2] Fitting Nelson-Siegel model...")
    clean_train = clean_data[:train_end]
    clean_test  = clean_data[train_end:]

    lam = optimize_lambda(clean_train, maturities)
    print(f"  Optimal λ : {lam:.4f}  "
          f"(max curvature loading at τ ≈ {lam * 1.7936:.2f}Y)")

    ns_factors_all   = fit_ns_factors(clean_data,  maturities, lam)
    ns_factors_train = ns_factors_all[:train_end]
    ns_factors_test  = ns_factors_all[train_end:]

    # ── Fit VAR(1) for residual variant ──────────────────────────────────────
    print("\n[3] Fitting VAR(1) on NS factors (for Variant B)...")
    A_var, c_var = fit_var1(ns_factors_train)
    print(f"  VAR(1) fitted on {train_end} training days.")
    print(f"  A_var (diagonal): {np.diag(A_var).round(4)}")

    # ── Per-horizon training loop ─────────────────────────────────────────────
    horizon_results = []

    for horizon in FORECAST_HORIZONS:
        print(f"\n{'─' * 70}")
        print(f"  HORIZON : {horizon}-day ahead forecast")
        print(f"{'─' * 70}")
        cfg = HORIZON_CONFIGS[horizon]

        # DNS baseline (done once per horizon, shared)
        ns_rmse_val = ns_forecast_rmse(
            ns_factors_train, ns_factors_test,
            clean_test, maturities, lam, horizon)

        # ══ Variant A — NS-Augmented Input ════════════════════════════════════
        print(f"\n  [A] NS-Augmented LSTM  (input dim = {n_mat + N_FACTORS_NS})")
        (train_a, test_a, y_scaler_a,
         ns_scaler_a, _) = prepare_aug_data(
            raw_data, ns_factors_all, WINDOW, horizon, TRAIN_RATIO, BATCH_SIZE)

        rw_rmse_val = rw_rmse(test_a, y_scaler_a)

        model_a = NSAugModel(
            n_maturities=n_mat, n_factors_ns=N_FACTORS_NS,
            lstm_hidden=64, lstm_layers=2, n_latent=3,
            decoder_hidden=32, dropout=cfg["dropout"])
        params = sum(p.numel() for p in model_a.parameters() if p.requires_grad)
        print(f"    Parameters : {params:,}")
        print(f"    Training (max {cfg['n_epochs']} epochs, patience={cfg['patience']})...")

        hist_a, ep_a = train_model(model_a, train_a, test_a, cfg, device)
        rmse_a       = aug_rmse(model_a, test_a, y_scaler_a, device)

        print(f"\n    RMSE: {rmse_a:.4f}%  |  RW: {rw_rmse_val:.4f}%  |  "
              f"DNS: {ns_rmse_val:.4f}%  |  "
              f"Δ_RW={rmse_a - rw_rmse_val:+.4f}  "
              f"Δ_NS={rmse_a - ns_rmse_val:+.4f}")
        print(f"    vs RW: {'✓ beats' if rmse_a < rw_rmse_val else '✗ trails'}  "
              f"| vs NS: {'✓ beats' if rmse_a < ns_rmse_val else '✗ trails'}")

        tag = f"h{horizon}"
        plot_loss(hist_a, "NS-Augmented", horizon,
                  os.path.join(OUTPUT_DIR, f"loss_aug_{tag}.png"))
        torch.save(model_a.state_dict(),
                   os.path.join(OUTPUT_DIR, f"model_aug_{tag}.pt"))

        # ══ Variant B — NS-Residual Prediction ════════════════════════════════
        print(f"\n  [B] NS-Residual LSTM  (predicts DNS correction)")
        (train_b, test_b, y_scaler_b, ns_scaler_b,
         res_scaler_b) = prepare_residual_data(
            raw_data, ns_factors_all, WINDOW, horizon,
            TRAIN_RATIO, BATCH_SIZE, A_var, c_var, maturities, lam)

        model_b = NSAugModel(
            n_maturities=n_mat, n_factors_ns=N_FACTORS_NS,
            lstm_hidden=64, lstm_layers=2, n_latent=3,
            decoder_hidden=32, dropout=cfg["dropout"])
        print(f"    Parameters : {params:,}")
        print(f"    Training (max {cfg['n_epochs']} epochs, patience={cfg['patience']})...")

        hist_b, ep_b = train_model(model_b, train_b, test_b, cfg, device)
        rmse_b       = residual_rmse(model_b, test_b, res_scaler_b, device)

        print(f"\n    RMSE: {rmse_b:.4f}%  |  RW: {rw_rmse_val:.4f}%  |  "
              f"DNS: {ns_rmse_val:.4f}%  |  "
              f"Δ_RW={rmse_b - rw_rmse_val:+.4f}  "
              f"Δ_NS={rmse_b - ns_rmse_val:+.4f}")
        print(f"    vs RW: {'✓ beats' if rmse_b < rw_rmse_val else '✗ trails'}  "
              f"| vs NS: {'✓ beats' if rmse_b < ns_rmse_val else '✗ trails'}")

        plot_loss(hist_b, "NS-Residual", horizon,
                  os.path.join(OUTPUT_DIR, f"loss_res_{tag}.png"))
        torch.save(model_b.state_dict(),
                   os.path.join(OUTPUT_DIR, f"model_res_{tag}.pt"))

        # ── Record results ────────────────────────────────────────────────────
        horizon_results.append({
            "horizon":     horizon,
            "aug_rmse":    round(rmse_a,       4),
            "res_rmse":    round(rmse_b,       4),
            "rw_rmse":     round(rw_rmse_val,  4),
            "ns_rmse":     round(ns_rmse_val,  4),
            "aug_epochs":  ep_a,
            "res_epochs":  ep_b,
            "aug_beats_rw": bool(rmse_a < rw_rmse_val),
            "aug_beats_ns": bool(rmse_a < ns_rmse_val),
            "res_beats_rw": bool(rmse_b < rw_rmse_val),
            "res_beats_ns": bool(rmse_b < ns_rmse_val),
        })

    # ── Save results JSON ─────────────────────────────────────────────────────
    out_json = os.path.join(OUTPUT_DIR, "ns_results.json")
    with open(out_json, "w") as f:
        json.dump({"horizons": horizon_results}, f, indent=2)
    print(f"\n  Results JSON saved → {out_json}")

    # ── Comparison chart ──────────────────────────────────────────────────────
    plot_comparison(horizon_results, original_results,
                    os.path.join(OUTPUT_DIR, "ns_model_comparison.png"))

    # ── Final summary table ───────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 78)
    orig_dict = {r["horizon"]: r["model_rmse"] for r in original_results}
    header = (f"  {'H':>4} | {'Orig':>8} | {'NS-Aug':>8} | {'NS-Res':>8} | "
              f"{'RW':>8} | {'DNS':>8}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in horizon_results:
        h    = r["horizon"]
        orig = orig_dict.get(h, float("nan"))
        aug_m  = "✓" if r["aug_beats_rw"] else "✗"
        res_m  = "✓" if r["res_beats_rw"] else "✗"
        print(f"  {h:>3}d | {orig:>7.4f}% | "
              f"{r['aug_rmse']:>6.4f}%{aug_m} | "
              f"{r['res_rmse']:>6.4f}%{res_m} | "
              f"{r['rw_rmse']:>7.4f}% | {r['ns_rmse']:>7.4f}%")
    print("=" * 78)
    print(f"\n  Outputs saved to: {OUTPUT_DIR}")
    print("  Done.")
