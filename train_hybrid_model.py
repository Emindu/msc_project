"""
Hybrid LSTM Encoder + Neural Loading Decoder
Multi-Horizon Forecasting on Sri Lanka Government Bond Yield Data
=================================================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Trains one model per forecast horizon (1-day, 5-day, 30-day ahead)
using the "direct" strategy: each model learns to predict y[t+h]
directly from the 30-day input window x[t-30:t].

Run from your project folder:
    venv/bin/python train_hybrid_model.py
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR     = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(DATA_DIR, "model_output")
WINDOW       = 30
TRAIN_RATIO  = 0.8
BATCH_SIZE   = 32

# Horizons to train and compare (trading days ahead).
# Each horizon gets its own hyperparameters because:
#   - Short horizons (1d, 5d) need heavier regularisation to avoid memorising noise
#   - Long horizons (30d) need more capacity & lighter regularisation to learn
#     gradual macro trends and yield curve regime shifts
HORIZON_CONFIGS = {
    1:  {"n_epochs": 150, "lr": 3e-4, "weight_decay": 1e-3,  "patience": 25, "dropout": 0.40},
    5:  {"n_epochs": 150, "lr": 3e-4, "weight_decay": 5e-4,  "patience": 25, "dropout": 0.35},
    10: {"n_epochs": 150, "lr": 4e-4, "weight_decay": 3e-4,  "patience": 25, "dropout": 0.33},
    15: {"n_epochs": 150, "lr": 4e-4, "weight_decay": 2e-4,  "patience": 25, "dropout": 0.32},
    20: {"n_epochs": 150, "lr": 5e-4, "weight_decay": 1.5e-4,"patience": 25, "dropout": 0.31},
    30: {"n_epochs": 150, "lr": 5e-4, "weight_decay": 1e-4,  "patience": 25, "dropout": 0.30},
}
FORECAST_HORIZONS = list(HORIZON_CONFIGS.keys())

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD & MERGE DATA
# ─────────────────────────────────────────────────────────────────────────────

# NOTE: 5-Year has only ~148 rows of real data (from Oct 2025).
# For all prior dates, cubic_spline_impute interpolates it from real same-day
# 4Y and 6Y observations — well-conditioned interior interpolation, not
# extrapolation. This is standard yield curve construction practice.
MATURITY_ORDER = {
    "3-Month": 0.25, "6-Month": 0.5,  "1-Year":  1.0,
    "2-Year":  2.0,  "3-Year":  3.0,  "4-Year":  4.0,
    "5-Year":  5.0,  "6-Year":  6.0,  "7-Year":  7.0,
    "8-Year":  8.0,  "9-Year":  9.0,  "10-Year": 10.0,
    "15-Year": 15.0,
}

def extract_maturity_label(filename):
    for label in MATURITY_ORDER:
        if label in os.path.basename(filename):
            return label
    return None

def load_csv(filepath):
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    df.columns = [c.strip().strip('"') for c in df.columns]
    df["Date"]  = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df["Price"] = pd.to_numeric(
        df["Price"].astype(str).str.replace(",", ""), errors="coerce"
    )
    return df.set_index("Date")["Price"]

def load_all_data(data_dir):
    csvs = [f for f in glob.glob(os.path.join(data_dir, "*.csv"))
            if "Sri Lanka" in os.path.basename(f)]

    series_dict = {}
    for fp in csvs:
        label = extract_maturity_label(fp)
        if label is None:
            continue
        series_dict[MATURITY_ORDER[label]] = load_csv(fp)

    sorted_maturities = sorted(series_dict.keys())
    merged = pd.concat([series_dict[m] for m in sorted_maturities],
                       axis=1, join="outer")
    merged.columns = sorted_maturities
    merged = merged.sort_index()

    # ── Clip to valid date range ──────────────────────────────────────────────
    # Each maturity file has a different start date. Using outer join creates
    # rows where some maturities are NaN and cubic_spline_impute would have to
    # extrapolate — producing synthetic data that corrupts training.
    #
    # Specifically (checked from raw CSV files):
    #   9Y  starts Jul 2016  ← binding start constraint (latest-starting maturity)
    #   3M/6M now extended to May 2026 (updated files)
    #
    # Without this clip, ~62% of training samples contain partially synthetic
    # long-maturity data (extrapolated from only 2–7 real maturities), and the
    # 2022 Sri Lanka sovereign crisis falls entirely in the test set, causing
    # severe distribution shift for all models.
    #
    # After clipping to Jul 2016 → ~May 2026:
    #   • All anchor maturities have real data throughout
    #   • The 2022 crisis moves into the training set
    #   • Distribution shift is substantially reduced
    #
    # SPECIAL CASE — 5Y: the 5Y tenor was not a standard CBSL benchmark until
    # Oct 2025 (only 148 real rows). It is deliberately EXCLUDED from the
    # date-boundary calculation below. For all earlier dates, cubic_spline_impute
    # interpolates 5Y from the real same-day 4Y and 6Y observations — a well-
    # conditioned interior interpolation that is standard yield-curve practice.

    # Maturities used for date-range constraints (exclude 5Y — see note above)
    INTERP_ONLY = {5.0}   # maturities whose NaN is OK to interpolate over the full range
    anchor_cols = [col for col in merged.columns if col not in INTERP_ONLY]

    # Start: first date when ALL anchor maturities have their first real observation
    first_valid_per_col = {col: merged[col].first_valid_index()
                           for col in anchor_cols}
    valid_start = max(first_valid_per_col.values())

    # End: last date when ALL anchor maturities have their last real observation
    last_valid_per_col  = {col: merged[col].last_valid_index()
                           for col in anchor_cols}
    valid_end = min(last_valid_per_col.values())

    raw_start  = merged.index[0].date()
    raw_end    = merged.index[-1].date()
    merged     = merged[(merged.index >= valid_start) &
                        (merged.index <= valid_end)]

    dates = merged.index

    print(f"\n  Raw date range   : {raw_start} → {raw_end}")
    print(f"  Clipped range    : {valid_start.date()} → {valid_end.date()}  "
          f"(all {len(sorted_maturities)} maturities present)")
    print(f"  Binding start    : {max(first_valid_per_col, key=first_valid_per_col.get)}Y "
          f"first appears {valid_start.date()}")
    print(f"  Binding end      : {min(last_valid_per_col, key=last_valid_per_col.get)}Y "
          f"last appears {valid_end.date()}")
    print(f"  Total rows       : {len(merged)}  (was {(raw_end.year - raw_start.year + 1) * 252:.0f} est. raw)")
    print(f"  Maturities       : {[str(m)+'Y' for m in sorted_maturities]}")
    print(f"  Missing vals     : {merged.isna().sum().sum():,} / {merged.size:,} "
          f"({merged.isna().mean().mean()*100:.1f}%)")

    return merged.values.astype(np.float32), sorted_maturities, dates


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def cubic_spline_impute(data: np.ndarray) -> np.ndarray:
    data    = data.copy()
    mat_idx = np.arange(data.shape[1])
    for day in range(len(data)):
        row   = data[day]
        known = ~np.isnan(row)
        if known.sum() < 2:
            data[day] = np.where(known, row, np.nanmean(row) if known.any() else 0.0)
            continue
        cs = CubicSpline(mat_idx[known], row[known])
        data[day] = cs(mat_idx)
    return data


def build_sliding_windows(data: np.ndarray, window: int = 30, horizon: int = 1):
    """
    Build (X, y) pairs for h-step-ahead direct forecasting.

    Direct strategy: each model is trained to predict the yield h days
    ahead in one shot — no recursive chaining, no error accumulation.

        X[i] = data[i : i+window]          # 30-day look-back window
        y[i] = data[i + window + horizon-1] # target h days after window end

    The random walk baseline predicts y[i] ≈ data[i+window-1] (last known
    day), so RW error = actual change over h days, which grows with h.
    """
    X, y = [], []
    for i in range(len(data) - window - horizon + 1):
        X.append(data[i : i + window])
        y.append(data[i + window + horizon - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


class YieldCurveDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def prepare_data(raw_data, window=30, horizon=1, train_ratio=0.8):
    """Full pipeline for a given forecast horizon."""
    clean  = cubic_spline_impute(raw_data)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaled = scaler.fit_transform(clean)

    X, y  = build_sliding_windows(scaled, window, horizon)
    split = int(len(X) * train_ratio)

    train_ds = YieldCurveDataset(X[:split], y[:split])
    test_ds  = YieldCurveDataset(X[split:],  y[split:])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader, scaler, clean


# ─────────────────────────────────────────────────────────────────────────────
# 3.  NELSON-SIEGEL BASELINE
# ─────────────────────────────────────────────────────────────────────────────
#
# The Dynamic Nelson-Siegel (DNS) model is the standard academic benchmark
# for yield curve forecasting. It fits three factors — Level (β₀), Slope (β₁),
# Curvature (β₂) — to each observed curve using the closed-form loadings:
#
#   y(τ) = β₀  +  β₁·[(1−e^{−τ/λ})/(τ/λ)]  +  β₂·[(1−e^{−τ/λ})/(τ/λ) − e^{−τ/λ}]
#
# Factors are then forecast h-steps ahead using a VAR(1) process fit to
# the training history. This is a much stronger baseline than the random
# walk because it exploits the cross-maturity structure of the yield curve.

def ns_loadings(maturities, lam):
    """
    Compute the (n_maturities × 3) Nelson-Siegel factor loading matrix.
    Columns: Level, Slope, Curvature.
    """
    tau      = np.array(maturities, dtype=float)
    exp_term = np.exp(-tau / lam)
    slope_loading     = (1 - exp_term) / (tau / lam)
    curvature_loading = slope_loading - exp_term
    return np.column_stack([np.ones_like(tau), slope_loading, curvature_loading])


def optimize_lambda(clean_train, maturities, n_grid=30):
    """
    Find λ that minimises average in-sample NS fit RMSE on the training set.
    λ controls which maturity gets the highest curvature loading.
    Typical values: 0.5–3.0 years for government bond markets.
    """
    lam_grid   = np.linspace(0.3, 4.0, n_grid)
    best_lam   = lam_grid[0]
    best_err   = float("inf")

    for lam in lam_grid:
        A     = ns_loadings(maturities, lam)
        errs  = []
        for row in clean_train:
            if np.any(np.isnan(row)):
                continue
            betas, _, _, _ = np.linalg.lstsq(A, row, rcond=None)
            errs.append(np.mean((row - A @ betas) ** 2))
        if errs:
            mean_err = np.mean(errs)
            if mean_err < best_err:
                best_err = mean_err
                best_lam = lam

    return float(best_lam)


def fit_ns_factors(clean_data, maturities, lam):
    """
    Fit NS factors (β₀, β₁, β₂) to every date via OLS.
    Returns array of shape (n_days, 3).
    Missing rows are forward-filled from the previous day.
    """
    A       = ns_loadings(maturities, lam)
    factors = np.zeros((len(clean_data), 3))

    for i, row in enumerate(clean_data):
        if np.any(np.isnan(row)):
            factors[i] = factors[i - 1] if i > 0 else np.zeros(3)
        else:
            betas, _, _, _ = np.linalg.lstsq(A, row, rcond=None)
            factors[i]     = betas

    return factors


def ns_forecast_rmse(ns_factors_train, ns_factors_test,
                     clean_test, maturities, lam, horizon):
    """
    Dynamic NS forecast using VAR(1) on the three NS factors.

    Steps:
      1. Fit VAR(1):  F[t] = A_var @ F[t-1] + c  (OLS on training factors)
      2. Compute A^h  and the h-step intercept accumulation
      3. For each test date t, forecast F[t+h] and reconstruct the yield curve
      4. Compare to actual yield curve at t+h — compute RMSE in original % units

    This is strictly stronger than the random walk baseline because it uses
    the cross-maturity dynamics of all three factors simultaneously.
    """
    # ── Fit VAR(1) on training factor history ──────────────────────
    F     = ns_factors_train                # (T_train, 3)
    X_var = np.column_stack([F[:-1],        # lagged factors
                              np.ones(len(F) - 1)])  # intercept column
    Y_var = F[1:]                           # current factors

    # OLS: solve Y = X @ W^T  →  W has shape (4, 3)
    W, _, _, _ = np.linalg.lstsq(X_var, Y_var, rcond=None)
    A_var = W[:3, :].T   # (3, 3) transition matrix
    c_var = W[3,  :]     # (3,)   intercept

    # ── Compute h-step ahead forecast operator ────────────────────
    # F[t+h] = A^h @ F[t]  +  (I + A + ... + A^{h-1}) @ c
    A_h   = np.linalg.matrix_power(A_var, horizon)
    A_sum = np.zeros((3, 3))
    A_pow = np.eye(3)
    for _ in range(horizon):
        A_sum += A_pow
        A_pow  = A_pow @ A_var
    c_h = A_sum @ c_var

    # ── Forecast on test set ──────────────────────────────────────
    A_ns   = ns_loadings(maturities, lam)
    preds, targets = [], []

    n_test = len(ns_factors_test) - horizon
    for i in range(n_test):
        f_hat  = A_h @ ns_factors_test[i] + c_h   # forecast factors at t+h
        y_hat  = A_ns @ f_hat                      # reconstruct yield curve (%)
        y_true = clean_test[i + horizon]            # actual yield curve (%)
        preds.append(y_hat)
        targets.append(y_true)

    preds   = np.array(preds)
    targets = np.array(targets)

    # Both are already in original % space — no inverse transform needed
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    def __init__(self, n_maturities=12, hidden_size=64, n_layers=2,
                 n_factors=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_maturities, hidden_size=hidden_size,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )
        # Tanh keeps factors in (-1,1), matching the scaled input space.
        # Prevents the ELU saturation collapse from the original design.
        self.factor_projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, n_factors),
            nn.Tanh()
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden  = lstm_out[:, -1, :]
        return self.factor_projection(last_hidden)


class NeuralLoadingDecoder(nn.Module):
    def __init__(self, n_factors=3, hidden_size=32, n_maturities=12, dropout=0.3):
        super().__init__()
        # Linear output — correct for scaled [-1,1] targets.
        # Softplus was wrong here: it cannot predict negative scaled values
        # (i.e., below-average yields), causing the 40%+ prediction bug.
        self.decoder = nn.Sequential(
            nn.Linear(n_factors, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_maturities)
        )

    def forward(self, factors):
        return self.decoder(factors)


class HybridYieldCurveModel(nn.Module):
    def __init__(self, n_maturities=12, lstm_hidden=64, lstm_layers=2,
                 n_factors=3, decoder_hidden=32, dropout=0.3):
        super().__init__()
        self.encoder = LSTMEncoder(n_maturities, lstm_hidden, lstm_layers,
                                   n_factors, dropout)
        self.decoder = NeuralLoadingDecoder(n_factors, decoder_hidden,
                                            n_maturities, dropout)

    def forward(self, x):
        factors = self.encoder(x)
        y_hat   = self.decoder(factors)
        return y_hat, factors


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        y_hat, _ = model(X_batch)
        loss = nn.functional.mse_loss(y_hat, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_hat, _ = model(X_batch)
            total_loss += nn.functional.mse_loss(y_hat, y_batch).item()
    return total_loss / len(loader)


def compute_rmse(model, loader, device, scaler=None):
    model.eval()
    preds_list, targets_list = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            y_hat, _ = model(X_batch.to(device))
            preds_list.append(y_hat.cpu().numpy())
            targets_list.append(y_batch.numpy())
    preds   = np.concatenate(preds_list,   axis=0)
    targets = np.concatenate(targets_list, axis=0)
    if scaler is not None:
        preds   = scaler.inverse_transform(preds)
        targets = scaler.inverse_transform(targets)
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def random_walk_rmse(test_loader, scaler=None):
    """
    RW baseline: predict yield[t+h] ≈ yield[t]  (last day of input window).
    At h=1 this is very accurate. At h=30 the curve can drift significantly,
    so the RW baseline degrades — giving the model room to outperform.
    """
    preds_list, targets_list = [], []
    for X_batch, y_batch in test_loader:
        preds_list.append(X_batch[:, -1, :].numpy())   # last known day
        targets_list.append(y_batch.numpy())
    preds   = np.concatenate(preds_list,   axis=0)
    targets = np.concatenate(targets_list, axis=0)
    if scaler is not None:
        preds   = scaler.inverse_transform(preds)
        targets = scaler.inverse_transform(targets)
    return float(np.sqrt(np.mean((preds - targets) ** 2)))


def extract_factors(model, loader, device):
    model.eval()
    all_factors = []
    with torch.no_grad():
        for X_batch, _ in loader:
            _, factors = model(X_batch.to(device))
            all_factors.append(factors.cpu().numpy())
    return np.concatenate(all_factors, axis=0)


def train(model, train_loader, test_loader,
          n_epochs=50, lr=1e-3, weight_decay=1e-4,
          device="cpu", patience=15):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    history      = {"train_loss": [], "test_loss": []}
    best_loss    = float("inf")
    best_weights = None
    patience_cnt = 0

    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        test_loss  = evaluate(model, test_loader, device)
        scheduler.step(test_loss)
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)

        if test_loss < best_loss:
            best_loss    = test_loss
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch {epoch:4d}  |  train: {train_loss:.6f}  |  "
                  f"test: {test_loss:.6f}  |  best: {best_loss:.6f}")

        if patience_cnt >= patience:
            print(f"    Early stopping at epoch {epoch}.")
            break

    if best_weights:
        model.load_state_dict(best_weights)
    return history


# ─────────────────────────────────────────────────────────────────────────────
# 5.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_loss(history, horizon, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history["train_loss"], label="Train Loss (MSE)", linewidth=1.5)
    ax.plot(history["test_loss"],  label="Test Loss (MSE)",  linewidth=1.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss (scaled)")
    ax.set_title(f"Training Loss — {horizon}-Day Ahead Forecast")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_predictions(model, test_loader, scaler, maturities, device,
                     horizon, path, n_samples=5):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            y_hat, _ = model(X_batch.to(device))
            all_preds.append(y_hat.cpu().numpy())
            all_targets.append(y_batch.numpy())
    preds   = scaler.inverse_transform(np.concatenate(all_preds,   axis=0))
    targets = scaler.inverse_transform(np.concatenate(all_targets, axis=0))

    n_samples = min(n_samples, len(preds))
    indices   = np.linspace(0, len(preds)-1, n_samples, dtype=int)
    fig, axes = plt.subplots(1, n_samples, figsize=(4*n_samples, 4), sharey=True)
    if n_samples == 1: axes = [axes]
    for ax, idx in zip(axes, indices):
        ax.plot(maturities, targets[idx], "o-",  label="Actual",    linewidth=2)
        ax.plot(maturities, preds[idx],   "s--", label="Predicted", linewidth=2)
        ax.set_title(f"Sample {idx}"); ax.set_xlabel("Maturity (years)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Yield (%)")
    plt.suptitle(f"Predicted vs Actual — {horizon}-Day Ahead (Sri Lanka)",
                 fontsize=13)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_latent_factors(factors, horizon, path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    labels = ["Level (L)", "Slope (S)", "Curvature (C)"]
    colors = ["steelblue", "darkorange", "seagreen"]
    for i, (ax, lbl, col) in enumerate(zip(axes, labels, colors)):
        ax.plot(factors[:, i], color=col, linewidth=0.8)
        ax.set_ylabel(lbl)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.grid(True, alpha=0.2)
    axes[-1].set_xlabel("Test sample index")
    plt.suptitle(f"Latent Factors — {horizon}-Day Ahead (test set)", fontsize=13)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_horizon_comparison(horizon_results, path):
    """
    Three-model crossover chart: Hybrid LSTM vs Random Walk vs Nelson-Siegel.

    Top panel  — RMSE lines for all three models across horizons.
                 Green shading where LSTM beats both baselines.
    Bottom panel — LSTM improvement % over RW (blue) and NS (purple).
    """
    horizons   = [r["horizon"]    for r in horizon_results]
    model_rmse = [r["model_rmse"] for r in horizon_results]
    rw_rmse    = [r["rw_rmse"]    for r in horizon_results]
    ns_rmse    = [r["ns_rmse"]    for r in horizon_results]
    imp_rw     = [r["improvement_vs_rw"] for r in horizon_results]
    imp_ns     = [r["improvement_vs_ns"] for r in horizon_results]

    h_arr  = np.array(horizons,   dtype=float)
    m_arr  = np.array(model_rmse, dtype=float)
    rw_arr = np.array(rw_rmse,    dtype=float)
    ns_arr = np.array(ns_rmse,    dtype=float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9),
                                   gridspec_kw={"height_ratios": [2, 1]})

    # ── Top panel: three RMSE lines ───────────────────────────────
    ax1.plot(horizons, model_rmse, "o-",  color="steelblue",  linewidth=2.5,
             markersize=8, label="Hybrid LSTM",      zorder=4)
    ax1.plot(horizons, rw_rmse,    "s--", color="darkorange", linewidth=2.5,
             markersize=8, label="Random Walk",       zorder=3)
    ax1.plot(horizons, ns_rmse,    "^:",  color="mediumseagreen", linewidth=2.5,
             markersize=8, label="Nelson-Siegel DNS", zorder=3)

    # Shade where LSTM beats both baselines simultaneously
    beats_both = (m_arr < rw_arr) & (m_arr < ns_arr)
    beats_rw   = (m_arr < rw_arr) & ~beats_both
    ax1.fill_between(h_arr, m_arr, np.minimum(rw_arr, ns_arr),
                     where=beats_both, alpha=0.15, color="green",
                     label="LSTM beats both baselines")
    ax1.fill_between(h_arr, m_arr, rw_arr,
                     where=beats_rw,   alpha=0.10, color="lightblue",
                     label="LSTM beats RW only")

    # Annotate LSTM points
    for h, mr in zip(horizons, model_rmse):
        ax1.annotate(f"{mr:.2f}%", (h, mr), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=8, color="steelblue",
                     fontweight="bold")

    ax1.set_ylabel("RMSE (%)", fontsize=11)
    ax1.set_title("Hybrid LSTM vs Random Walk vs Nelson-Siegel — Multi-Horizon RMSE\n"
                  "Sri Lanka Government Bond Yields (2002–2026)", fontsize=13)
    ax1.legend(fontsize=9, loc="upper left"); ax1.grid(True, alpha=0.3)
    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"{h}d" for h in horizons])

    # ── Bottom panel: improvement % over each baseline ───────────
    x   = np.array(horizons, dtype=float)
    w   = 1.0
    bars_rw = ax2.bar(x - w/2, imp_rw, w, label="vs Random Walk",
                      color=["seagreen" if v > 0 else "tomato" for v in imp_rw],
                      alpha=0.8, zorder=3)
    bars_ns = ax2.bar(x + w/2, imp_ns, w, label="vs Nelson-Siegel",
                      color=["mediumpurple" if v > 0 else "lightcoral" for v in imp_ns],
                      alpha=0.8, zorder=3)

    ax2.axhline(0, color="black", linewidth=1.2)
    ax2.set_ylabel("Improvement (%)", fontsize=10)
    ax2.set_xlabel("Forecast Horizon (trading days)", fontsize=11)
    ax2.set_xticks(horizons)
    ax2.set_xticklabels([f"{h}d" for h in horizons])
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(list(bars_rw) + list(bars_ns),
                        imp_rw + imp_ns):
        va   = "bottom" if val >= 0 else "top"
        yoff = 0.15 if val >= 0 else -0.15
        ax2.text(bar.get_x() + bar.get_width()/2, val + yoff,
                 f"{val:+.1f}%", ha="center", va=va, fontsize=7.5,
                 fontweight="bold")

    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")

def plot_yield_surface(clean_data, dates, maturities, path):
    from mpl_toolkits.mplot3d import Axes3D
    step    = max(1, len(dates) // 200)
    Z       = clean_data[::step]
    X       = np.array(maturities)
    Y       = np.arange(len(Z))
    Xg, Yg  = np.meshgrid(X, Y)
    fig     = plt.figure(figsize=(13, 6))
    ax      = fig.add_subplot(111, projection="3d")
    surf    = ax.plot_surface(Xg, Yg, Z, cmap="plasma", linewidth=0,
                              antialiased=False, alpha=0.85)
    ax.set_xlabel("Maturity (years)"); ax.set_ylabel("Time (subsampled)")
    ax.set_zlabel("Yield (%)"); ax.set_title("Sri Lanka Yield Curve Surface")
    fig.colorbar(surf, ax=ax, shrink=0.4, label="Yield %")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  MAIN — train one model per horizon, then compare
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  Hybrid LSTM + Neural Loading Decoder")
    print("  Sri Lanka Government Bond Yield Curve")
    print(f"  Forecast horizons: {FORECAST_HORIZONS} trading days")
    print("=" * 65)

    # ── Load & impute once (shared across horizons) ───────────────
    print("\n[1] Loading data...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    n_maturities = len(maturities)
    device       = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device : {device}")

    # Impute & scale once — clean_data is in original % space (unscaled)
    _, _, _, clean_data = prepare_data(raw_data, WINDOW, horizon=1,
                                       train_ratio=TRAIN_RATIO)

    # ── Fit Nelson-Siegel model (done once, shared across horizons) ──
    print("\n[2] Fitting Nelson-Siegel baseline...")
    train_end        = int(len(clean_data) * TRAIN_RATIO)
    clean_train_ns   = clean_data[:train_end]
    clean_test_ns    = clean_data[train_end:]

    lam = optimize_lambda(clean_train_ns, maturities)
    print(f"  Optimal λ : {lam:.4f}  "
          f"(max curvature loading at τ ≈ {lam*1.7936:.2f}Y)")

    ns_factors_all   = fit_ns_factors(clean_data,      maturities, lam)
    ns_factors_train = ns_factors_all[:train_end]
    ns_factors_test  = ns_factors_all[train_end:]
    print(f"  NS factors fitted for {len(ns_factors_all)} dates.")

    # ── Train one LSTM model per horizon ─────────────────────────
    horizon_results = []

    for horizon in FORECAST_HORIZONS:
        print(f"\n{'─'*65}")
        print(f"  HORIZON: {horizon}-day ahead forecast")
        print(f"{'─'*65}")

        # Prepare data for this horizon
        train_loader, test_loader, scaler, _ = prepare_data(
            raw_data, window=WINDOW, horizon=horizon, train_ratio=TRAIN_RATIO)

        n_train = len(train_loader.dataset)
        n_test  = len(test_loader.dataset)
        print(f"  Samples  : {n_train} train / {n_test} test")

        # Per-horizon hyperparameters
        cfg = HORIZON_CONFIGS[horizon]
        print(f"  Config  : lr={cfg['lr']}, wd={cfg['weight_decay']}, "
              f"dropout={cfg['dropout']}, patience={cfg['patience']}, "
              f"max_epochs={cfg['n_epochs']}")

        # Build fresh model for each horizon
        model = HybridYieldCurveModel(
            n_maturities=n_maturities, lstm_hidden=64, lstm_layers=2,
            n_factors=3, decoder_hidden=32, dropout=cfg["dropout"])
        total_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
        print(f"  Parameters : {total_params:,}")

        # Train
        print(f"  Training (max {cfg['n_epochs']} epochs, patience={cfg['patience']})...")
        history = train(model, train_loader, test_loader,
                        n_epochs=cfg["n_epochs"], lr=cfg["lr"],
                        weight_decay=cfg["weight_decay"],
                        device=device, patience=cfg["patience"])

        # Evaluate
        model_rmse  = compute_rmse(model, test_loader, device, scaler=scaler)
        rw_rmse_val = random_walk_rmse(test_loader, scaler=scaler)
        ns_rmse_val = ns_forecast_rmse(ns_factors_train, ns_factors_test,
                                       clean_test_ns, maturities, lam, horizon)

        improvement_vs_rw = (rw_rmse_val - model_rmse) / rw_rmse_val * 100
        improvement_vs_ns = (ns_rmse_val - model_rmse) / ns_rmse_val * 100
        factors           = extract_factors(model, test_loader, device)

        print(f"\n  ── Results ({horizon}-day) ──────────────────────")
        print(f"  Hybrid Model RMSE : {model_rmse:.4f} %")
        print(f"  Random Walk RMSE  : {rw_rmse_val:.4f} %  "
              f"({'✓ beats' if model_rmse < rw_rmse_val else '✗ trails'} RW)")
        print(f"  Nelson-Siegel RMSE: {ns_rmse_val:.4f} %  "
              f"({'✓ beats' if model_rmse < ns_rmse_val else '✗ trails'} NS)")
        print(f"  Epochs run        : {len(history['train_loss'])}")
        print(f"  Level     : {factors[:,0].mean():.4f} ± {factors[:,0].std():.4f}")
        print(f"  Slope     : {factors[:,1].mean():.4f} ± {factors[:,1].std():.4f}")
        print(f"  Curvature : {factors[:,2].mean():.4f} ± {factors[:,2].std():.4f}")

        # Save checkpoint per horizon
        ckpt = os.path.join(OUTPUT_DIR, f"model_h{horizon}.pt")
        torch.save(model.state_dict(), ckpt)

        # Per-horizon charts
        tag = f"h{horizon}"
        plot_training_loss(history, horizon,
                           os.path.join(OUTPUT_DIR, f"training_loss_{tag}.png"))
        plot_predictions(model, test_loader, scaler, maturities, device,
                         horizon, os.path.join(OUTPUT_DIR, f"predicted_curves_{tag}.png"))
        plot_latent_factors(factors, horizon,
                            os.path.join(OUTPUT_DIR, f"latent_factors_{tag}.png"))

        horizon_results.append({
            "horizon":            horizon,
            "model_rmse":         round(model_rmse,          4),
            "rw_rmse":            round(rw_rmse_val,          4),
            "ns_rmse":            round(ns_rmse_val,          4),
            "improvement_vs_rw":  round(improvement_vs_rw,   2),
            "improvement_vs_ns":  round(improvement_vs_ns,   2),
            # keep backward-compat key for summary print
            "improvement":        round(improvement_vs_rw,   2),
            "epochs_run":         len(history["train_loss"]),
            "beats_rw":           model_rmse < rw_rmse_val,
            "beats_ns":           model_rmse < ns_rmse_val,
            "factors": {
                "level":     {"mean": round(float(factors[:,0].mean()), 4),
                              "std":  round(float(factors[:,0].std()),  4)},
                "slope":     {"mean": round(float(factors[:,1].mean()), 4),
                              "std":  round(float(factors[:,1].std()),  4)},
                "curvature": {"mean": round(float(factors[:,2].mean()), 4),
                              "std":  round(float(factors[:,2].std()),  4)},
            }
        })

    # ── Multi-horizon comparison chart ────────────────────────────
    print(f"\n{'='*65}")
    print("  MULTI-HORIZON SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Horizon':<10} {'LSTM':>8} {'RW':>8} {'NS':>8} "
          f"{'vs RW':>8} {'vs NS':>8} {'Beats?':>14}")
    print(f"  {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*14}")
    for r in horizon_results:
        rw_v  = "✓RW" if r["beats_rw"] else "✗RW"
        ns_v  = "✓NS" if r["beats_ns"] else "✗NS"
        print(f"  {str(r['horizon'])+'-day':<10} "
              f"{r['model_rmse']:>7.2f}% "
              f"{r['rw_rmse']:>7.2f}% "
              f"{r['ns_rmse']:>7.2f}% "
              f"{r['improvement_vs_rw']:>+7.1f}% "
              f"{r['improvement_vs_ns']:>+7.1f}% "
              f"  {rw_v} {ns_v}")

    comparison_path = os.path.join(OUTPUT_DIR, "horizon_comparison.png")
    plot_horizon_comparison(horizon_results, comparison_path)

    plot_yield_surface(clean_data, dates, maturities,
                       os.path.join(OUTPUT_DIR, "yield_surface.png"))

    # Save full results JSON
    results_path = os.path.join(OUTPUT_DIR, "training_results.json")
    with open(results_path, "w") as f:
        json.dump({"horizons": horizon_results}, f, indent=2)
    print(f"\n  Results JSON → {results_path}")
    print(f"  All outputs  → {OUTPUT_DIR}/")
    print("\nDone.")
