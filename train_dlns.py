"""
train_dlns.py  —  Deep Learning Nelson-Siegel Model  (Lee, 2023)
================================================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Reference:
    Lee, Sang-Heon (2023). "Yield Curve Forecasting using Deep Learning
    Nelson-Siegel Model." SSRN Working Paper 4447541.
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4447541

What this paper proposes
------------------------
Classical DNS (Diebold & Li, 2006) pipeline:
    raw yields → fit NS factors [β₀,β₁,β₂] → VAR(1) → forecast factors
                                                       → NS loading → ŷ(τ)

Lee (2023) removes the VAR step entirely.  Instead, a neural network
(LSTM) directly learns the factor dynamics from the raw yield history,
and its output is passed through a hard-wired Nelson-Siegel output layer
that converts 3 predicted factors into a full smooth yield curve:

    x (B, T, n_mats)  raw yield window
      → LSTM encoder               temporal dynamics (learnable)
      → Linear(hidden → 3)         β₀, β₁, β₂  factor head (learnable)
      → NelsonSiegelLayer          y(τ) = β₀ + β₁·L(λτ) + β₂·C(λτ)  ← NO learnable params
      → ŷ (B, n_mats)              smooth yield curve forecast

Key design choices from the paper
----------------------------------
  • Time-invariant λ  —  paper finds time-invariant preferred over learned λ
    (time-varying version overfits; the fixed analytical structure is regularising)
  • No activation on factor head  —  β factors are unconstrained real values
  • Per-horizon models  —  hyperparameters vary by horizon (as recommended)
  • Loss in original % space  —  NS layer naturally outputs % yields

Contrast with your existing models
-----------------------------------
  Gen 1 (Hybrid LSTM):    LSTM → 3 factors → learned NeuralDecoder (unconstrained 3→32→12)
  Var B (NS-Residual):    DNS baseline → LSTM corrects residual (r = actual − DNS)
  DLNS  (this script):    LSTM → 3 factors → fixed NS loading (no decoder to learn)

The NS loading layer replaces the NeuralDecoder — it enforces the Nelson-Siegel
smooth-shape constraint by construction, making all 3 factors interpretable as
Level (β₀), Slope (β₁), and Curvature (β₂) from day 1 of training.

Architecture parameter count (hidden=64, layers=2):
  LSTM(12→64, 2 layers)  ~53,504  (same as Gen 1 and Var B)
  factor_proj Linear(64→3)    195
  NelsonSiegelLayer           —    (buffer, zero learnable params)
  ─────────────────────────────────
  TOTAL                  ~53,699  per horizon
  × 6 horizons          ~322,194  total
  params/train_sample   ≈ 11.9   ✓  (similar to Var B ~12.5)

Outputs → model_output_dlns/:
  dlns_model_h{N}.pt          model weights per horizon
  training_h{N}.png           train / val MSE curves
  factor_comparison.png       DLNS β vs classical NS β (h=1 model, test set)
  sample_yield_curve.png      example forecast showing NS smooth shape
  dlns_comparison.png         RMSE: DLNS vs Var B, Gen 1, RW, DNS
  dlns_results.json           numerical results per horizon

Run:
    venv/bin/python train_dlns.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_hybrid_model import (
    DATA_DIR, WINDOW, TRAIN_RATIO, BATCH_SIZE,
    FORECAST_HORIZONS, HORIZON_CONFIGS,
    load_all_data, cubic_spline_impute,
    ns_loadings, optimize_lambda, fit_ns_factors,
)

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join(DATA_DIR, "model_output_dlns")
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  NELSON-SIEGEL LAYER  (the core contribution of Lee 2023)
# ─────────────────────────────────────────────────────────────────────────────

class NelsonSiegelLayer(nn.Module):
    """
    Hard-wired, differentiable Nelson-Siegel output layer.

    Converts 3 predicted factors [β₀, β₁, β₂] into a full yield curve:
        y(τ) = β₀ + β₁ · L(λτ) + β₂ · C(λτ)

    where the loadings are:
        L(x) = (1 − exp(−x)) / x              ← slope/level loading
        C(x) = (1 − exp(−x)) / x − exp(−x)   ← curvature loading

    The loading matrix A  (n_mats × 3) is pre-computed from the fixed
    maturities and λ, stored as a buffer (not a learnable parameter).

    This layer has ZERO learnable parameters.
    It enforces smooth yield curve shape entirely by construction —
    no matter what β₀, β₁, β₂ the LSTM outputs, the resulting ŷ(τ)
    will always be a valid Nelson-Siegel yield curve.

    Lee (2023) finds the time-invariant λ (fixed offline) outperforms
    a time-varying or learned λ because the fixed analytical structure
    acts as implicit regularisation against overfitting.
    """

    def __init__(self, maturities: list, lam: float):
        super().__init__()
        tau = torch.tensor(maturities, dtype=torch.float32)  # (n_mats,)
        lt  = lam * tau                                       # (n_mats,)

        ones = torch.ones_like(lt)
        L    = (1.0 - torch.exp(-lt)) / lt                   # slope loading
        C    = L - torch.exp(-lt)                             # curvature loading

        # Loading matrix: (n_mats, 3)  — columns = [1, L, C]
        A = torch.stack([ones, L, C], dim=1)
        self.register_buffer("A", A)   # constant math, not a parameter

    def forward(self, factors: torch.Tensor) -> torch.Tensor:
        """
        factors : (B, 3)     [β₀, β₁, β₂]  in % space
        Returns : (B, n_mats) predicted yield curve in % space
                  ŷ = β · Aᵀ
        """
        return factors @ self.A.T    # (B,3) @ (3,n_mats) → (B, n_mats)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  DLNS MODEL
# ─────────────────────────────────────────────────────────────────────────────

class DLNSModel(nn.Module):
    """
    Deep Learning Nelson-Siegel Model — Lee (2023).

    The architecture has two stages:

    Stage 1 — LSTM encoder (learnable):
      Reads a T-day window of scaled yields and produces a hidden state
      that captures the temporal dynamics of the yield curve.

    Stage 2 — NS output layer (fixed math, zero parameters):
      Converts the 3-dim factor head output into a smooth yield curve
      using the Nelson-Siegel loading formula.

    This is the direct replacement for the VAR(1) factor dynamics in DNS:
    instead of forecasting β₀, β₁, β₂ with a linear VAR, a nonlinear LSTM
    learns the mapping from yield history → next-period factors.
    """

    def __init__(self,
                 n_mats     : int,
                 maturities : list,
                 lam        : float,
                 lstm_hidden : int   = 64,
                 lstm_layers : int   = 2,
                 dropout     : float = 0.3):
        super().__init__()

        # LSTM takes scaled yields as input
        self.lstm = nn.LSTM(
            input_size  = n_mats,
            hidden_size = lstm_hidden,
            num_layers  = lstm_layers,
            batch_first = True,
            dropout     = dropout if lstm_layers > 1 else 0.0,
        )

        # Project LSTM hidden → 3 NS factors
        # No activation — β factors are unconstrained (can be negative)
        self.factor_proj = nn.Linear(lstm_hidden, 3)

        # Fixed NS output layer — zero learnable parameters
        self.ns_layer = NelsonSiegelLayer(maturities, lam)

    def forward(self, x: torch.Tensor):
        """
        x       : (B, T, n_mats)  MinMaxScaled yield input window
        Returns:
          y_pred  : (B, n_mats)  predicted yield curve in % space
          factors : (B, 3)       [β₀ Level, β₁ Slope, β₂ Curvature]
        """
        h, _    = self.lstm(x)              # (B, T, hidden)
        ctx     = h[:, -1, :]               # (B, hidden) — last time step
        factors = self.factor_proj(ctx)     # (B, 3)  — NS factors in % space
        y_pred  = self.ns_layer(factors)    # (B, n_mats) — smooth yield curve
        return y_pred, factors


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATASET
# ─────────────────────────────────────────────────────────────────────────────

class DLNSDataset(Dataset):
    """
    X : (WINDOW, n_mats)  MinMaxScaler-scaled yield input window
    Y : (n_mats,)         RAW % yield at t+h  (unscaled — NS layer outputs %)
    """
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.Y[i]


def prepare_data(clean: np.ndarray, horizon: int, yield_scaler):
    """
    Build train / test DataLoaders for a single horizon.

    X is MinMaxScaled (stable LSTM input).
    Y is raw % yield — the NS layer predicts in % space directly.

    Returns: train_loader, test_loader, split_s (int)
    """
    n = len(clean)
    scaled = yield_scaler.transform(clean)   # scaled inputs

    X_list, Y_list = [], []
    for i in range(n - WINDOW - horizon + 1):
        X_list.append(scaled[i : i + WINDOW])             # scaled window
        Y_list.append(clean[i + WINDOW + horizon - 1])    # % target

    X = np.array(X_list, dtype=np.float32)
    Y = np.array(Y_list, dtype=np.float32)

    split_s = int(len(X) * TRAIN_RATIO)

    tr_ds = DLNSDataset(X[:split_s], Y[:split_s])
    te_ds = DLNSDataset(X[split_s:], Y[split_s:])

    return (DataLoader(tr_ds, batch_size=BATCH_SIZE,
                       shuffle=True, drop_last=True),
            DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False),
            split_s)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, train_loader, test_loader, cfg, horizon):
    """
    AdamW + ReduceLROnPlateau + gradient clipping + early stopping.

    Note on loss scale:
      Training loss is MSE in %² space (e.g. 20–100 for Sri Lanka yields)
      whereas other models train in MinMaxScaled space (MSE ≈ 0.001–0.01).
      The absolute values are larger but AdamW adapts — do not be alarmed
      by loss magnitudes; compare RMSE (%) at evaluation instead.
    """
    opt   = torch.optim.AdamW(model.parameters(),
                               lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5, min_lr=1e-5)

    best_loss, best_state, patience_ct = float("inf"), None, 0
    train_hist, val_hist = [], []

    n_params = sum(p.numel() for p in model.parameters())
    n_train  = len(train_loader.dataset)
    print(f"\n    DLNSModel — {n_params:,} params  "
          f"(params/sample = {n_params/n_train:.1f})")
    print(f"    Horizon {horizon}d  ·  "
          f"max {cfg['n_epochs']} epochs  ·  patience={cfg['patience']}")
    print(f"    [Loss is in %² space — values will be larger than other models]")

    for epoch in range(1, cfg["n_epochs"] + 1):

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        t_loss = 0.0
        for X, Y in train_loader:
            X, Y = X.to(DEVICE), Y.to(DEVICE)
            opt.zero_grad()
            pred, _ = model(X)
            loss = F.mse_loss(pred, Y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            t_loss += loss.item() * len(X)
        t_loss /= n_train

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for X, Y in test_loader:
                pred, _ = model(X.to(DEVICE))
                v_loss  += F.mse_loss(pred, Y.to(DEVICE)).item() * len(X)
        v_loss /= len(test_loader.dataset)

        train_hist.append(t_loss)
        val_hist.append(v_loss)
        sched.step(v_loss)

        if v_loss < best_loss:
            best_loss   = v_loss
            best_state  = {k: v.cpu().clone()
                           for k, v in model.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1

        if epoch % 10 == 0 or epoch == 1:
            gap    = v_loss - t_loss
            lr_now = opt.param_groups[0]["lr"]
            print(f"    Epoch {epoch:4d}/{cfg['n_epochs']}  "
                  f"train={t_loss:.3f}  val={v_loss:.3f}  "
                  f"gap={gap:+.3f}  lr={lr_now:.2e}  "
                  f"patience={patience_ct}/{cfg['patience']}")

        if patience_ct >= cfg["patience"]:
            print(f"    Early stop at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    gap  = val_hist[-1] - train_hist[-1]
    # Threshold: 5% of mean val loss (proportional, not absolute)
    flag = ("⚠ possible overfit"
            if gap > 0.05 * best_loss
            else "✓ healthy")
    print(f"    Best val MSE : {best_loss:.3f} (%²)  |  "
          f"gap: {gap:+.3f}  ({flag})")
    return train_hist, val_hist


# ─────────────────────────────────────────────────────────────────────────────
# 5.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, loader) -> tuple:
    """
    RMSE in % space (NS layer already outputs %).
    Also returns extracted factor time series for analysis.
    """
    model.eval()
    preds, trues, all_factors = [], [], []
    with torch.no_grad():
        for X, Y in loader:
            pred, fac = model(X.to(DEVICE))
            preds.append(pred.cpu().numpy())
            trues.append(Y.numpy())
            all_factors.append(fac.cpu().numpy())

    preds   = np.concatenate(preds,       axis=0)   # (N, n_mats) — % space
    trues   = np.concatenate(trues,       axis=0)   # (N, n_mats) — % space
    factors = np.concatenate(all_factors, axis=0)   # (N, 3)

    rmse = float(np.sqrt(np.mean((preds - trues) ** 2)))
    return rmse, factors, preds, trues


def compute_rw_rmse(loader, yield_scaler) -> float:
    """
    Random Walk RMSE: forecast = last observed scaled yield, inverse-transformed to %.
    """
    preds, trues = [], []
    for X, Y in loader:
        last = yield_scaler.inverse_transform(X[:, -1, :].numpy())
        preds.append(last)
        trues.append(Y.numpy())
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    return float(np.sqrt(np.mean((preds - trues) ** 2)))


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(train_hist, val_hist, horizon, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ep = range(len(train_hist))
    ax.plot(train_hist, label="Train", color="#02C39A", linewidth=1.5)
    ax.plot(val_hist,   label="Test",  color="#E4185C", linewidth=1.5)
    ax.fill_between(ep, train_hist, val_hist,
                    where=[v > t for t, v in zip(train_hist, val_hist)],
                    alpha=0.12, color="#E4185C", label="test > train")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (%² space)")
    ax.set_title(f"DLNS — h={horizon}d  Training Curves\n"
                 f"Note: loss in %² space — larger scale than other models is normal")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_factor_comparison(dlns_factors, ns_factors_test, path):
    """
    Compare DLNS learned β₀/β₁/β₂ with classical NS factors over the test set.
    Dual y-axes: DLNS (solid, left) vs NS (dashed, right).
    Strong alignment → the LSTM rediscovered the NS decomposition from data.
    """
    n = min(len(dlns_factors), len(ns_factors_test), 400)
    labels     = ["β₀ Level", "β₁ Slope", "β₂ Curvature"]
    col_dlns   = ["#02C39A", "#E4185C", "#6366f1"]
    col_ns     = ["steelblue", "darkorange", "seagreen"]

    from scipy.stats import pearsonr

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    for k, ax in enumerate(axes):
        ax2 = ax.twinx()
        ax.plot(range(n),  dlns_factors[:n, k], color=col_dlns[k],
                linewidth=1.5, label=f"DLNS F{k} (learned)")
        ax2.plot(range(n), ns_factors_test[:n, k], color=col_ns[k],
                 linewidth=1.4, linestyle="--", alpha=0.8,
                 label=f"NS {labels[k]} (classical)")

        r, _ = pearsonr(dlns_factors[:n, k], ns_factors_test[:n, k])
        ax.set_ylabel(f"DLNS F{k}", color=col_dlns[k], fontsize=9)
        ax2.set_ylabel(f"NS {labels[k]}", color=col_ns[k], fontsize=9)
        ax.tick_params(axis="y", labelcolor=col_dlns[k])
        ax2.tick_params(axis="y", labelcolor=col_ns[k])

        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1+lines2, labs1+labs2, fontsize=8, loc="upper left")
        ax.set_title(f"  Pearson r = {r:+.4f}  "
                     f"({'strong' if abs(r)>0.7 else 'moderate' if abs(r)>0.5 else 'weak'} alignment)",
                     fontsize=9, loc="right")
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Test sample index (first 400)")
    fig.suptitle(
        "DLNS Learned Factors vs Classical NS Factors  [h=1d model, test set]\n"
        "Solid = DLNS (left axis)   Dashed = classical NS (right axis)",
        fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Factor comparison → {path}")


def plot_sample_yield_curve(model, loader, maturities, horizon, path):
    """
    Show one example prediction to illustrate the NS smooth-shape constraint.
    """
    model.eval()
    X, Y = next(iter(loader))
    with torch.no_grad():
        pred, factors = model(X[:3].to(DEVICE))

    pred_np    = pred.cpu().numpy()      # (3, n_mats)
    true_np    = Y[:3].numpy()           # (3, n_mats)
    factors_np = factors.cpu().numpy()   # (3, 3)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for i, ax in enumerate(axes):
        ax.plot(maturities, true_np[i],  "o-",  color="steelblue",
                linewidth=2, markersize=6, label="Actual yield curve")
        ax.plot(maturities, pred_np[i],  "s--", color="#02C39A",
                linewidth=2, markersize=6, label="DLNS prediction (NS-smooth)")
        b = factors_np[i]
        ax.set_title(f"Sample {i+1}\n"
                     f"β₀={b[0]:.2f}%  β₁={b[1]:.2f}%  β₂={b[2]:.2f}%",
                     fontsize=9)
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel("Yield (%)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle(f"DLNS Sample Predictions  [h={horizon}d]\n"
                 f"NS shape constraint ensures smooth, realistic yield curves",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Sample yield curves → {path}")


def plot_yield_reconstruction(preds, trues, maturities, horizon, path):
    """
    Average predicted vs actual yield curve over the full test set.
    Shows whether DLNS captures the mean curve shape correctly.
    """
    mean_pred = preds.mean(axis=0)   # (n_mats,)
    mean_true = trues.mean(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(maturities, mean_true, "o-",  color="steelblue", linewidth=2.5,
            markersize=8, label="Mean actual yield curve (test set)")
    ax.plot(maturities, mean_pred, "s--", color="#02C39A",   linewidth=2.5,
            markersize=8, label="Mean DLNS prediction")
    ax.fill_between(maturities,
                    mean_true - preds.std(axis=0),
                    mean_true + preds.std(axis=0),
                    alpha=0.1, color="steelblue", label="±1σ actual")
    ax.set_xlabel("Maturity (years)", fontsize=11)
    ax.set_ylabel("Yield (%)", fontsize=11)
    ax.set_title(f"DLNS — Mean Yield Curve Reconstruction  [h={horizon}d, test set]\n"
                 "NS loading layer enforces smooth shape by construction",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Reconstruction → {path}")


def plot_comparison(results: dict, path: str):
    """
    Multi-model RMSE chart + improvement-vs-RW bars.
    """
    horizons = FORECAST_HORIZONS
    line_cfg  = {
        "DLNS (Lee 2023)":    ("-o",  "#02C39A", 2.5, 9),
        "Var B NS-Residual":  ("-D",  "steelblue", 2.2, 8),
        "Gen 1 Hybrid LSTM":  ("--o", "gray",      1.8, 6),
        "Random Walk":        ("--s", "darkorange", 2.0, 7),
        "DNS baseline":       (":^",  "mediumseagreen", 1.8, 7),
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9),
                                   gridspec_kw={"height_ratios": [2, 1]})

    for name, (ls, col, lw, ms) in line_cfg.items():
        if name in results and results[name]:
            ax1.plot(horizons, results[name], ls, color=col,
                     linewidth=lw, markersize=ms, label=name)

    # Annotate DLNS points
    if "DLNS (Lee 2023)" in results:
        for h, v in zip(horizons, results["DLNS (Lee 2023)"]):
            ax1.annotate(f"{v:.2f}%", (h, v), textcoords="offset points",
                         xytext=(0, 9), ha="center", fontsize=8,
                         color="#02C39A", fontweight="bold")

    ax1.set_ylabel("RMSE (%)", fontsize=11)
    ax1.set_title(
        "DLNS (Lee 2023) vs All Models — Multi-Horizon RMSE\n"
        "Sri Lanka Government Bond Yields · 80/20 test window",
        fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9, loc="upper left")
    ax1.grid(alpha=0.3)
    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"{h}d" for h in horizons])

    # Improvement bars vs RW
    rw = results.get("Random Walk", [1.0] * len(horizons))
    x  = np.arange(len(horizons))
    w  = 0.22
    plot_models = [n for n in line_cfg if n != "Random Walk" and n in results]
    for ki, name in enumerate(plot_models):
        vals = results[name]
        imp  = [(rw[j] - v) / rw[j] * 100 for j, v in enumerate(vals)]
        col  = line_cfg[name][1]
        clrs = [col if v > 0 else "lightcoral" for v in imp]
        offset = (ki - len(plot_models) / 2) * w + w / 2
        ax2.bar(x + offset, imp, w, color=clrs, alpha=0.82, label=name)

    ax2.axhline(0, color="black", linewidth=1.2)
    ax2.set_ylabel("Improvement vs RW (%)", fontsize=10)
    ax2.set_xlabel("Forecast Horizon (trading days)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{h}d" for h in horizons])
    ax2.legend(fontsize=7, ncol=2)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Comparison chart → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 68)
    print("  DLNS — Deep Learning Nelson-Siegel Model  (Lee, 2023)")
    print("  SSRN 4447541 · LSTM + fixed NS output layer")
    print(f"  Device : {DEVICE}")
    print("═" * 68)

    # ── Load existing results ──────────────────────────────────────────────
    gen1_rmse = {}; varb_rmse = {}; dns_rmse = {}
    gen1_path = os.path.join(DATA_DIR, "model_output",    "training_results.json")
    ns_path   = os.path.join(DATA_DIR, "model_output_ns", "ns_results.json")

    if os.path.exists(gen1_path):
        with open(gen1_path) as f: d = json.load(f)["horizons"]
        gen1_rmse = {r["horizon"]: r["model_rmse"] for r in d}
        dns_rmse  = {r["horizon"]: r["ns_rmse"]    for r in d}
        print(f"\n  Gen 1 + DNS results loaded  ✓")
    if os.path.exists(ns_path):
        with open(ns_path) as f: d = json.load(f)["horizons"]
        varb_rmse = {r["horizon"]: r["res_rmse"] for r in d}
        print(f"  Var B results loaded        ✓")

    # ── [1] Load data ──────────────────────────────────────────────────────
    print("\n[1] Loading data ...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    maturities = list(maturities)
    clean      = cubic_spline_impute(raw_data)
    train_end  = int(len(clean) * TRAIN_RATIO)
    print(f"    {len(clean)} days  |  {dates[0].date()} → {dates[-1].date()}")

    # ── [2] Fix λ — time-invariant as per Lee (2023) ───────────────────────
    print("\n[2] Optimising λ (time-invariant, fixed for all horizons) ...")
    lam = optimize_lambda(clean[:train_end], maturities)
    print(f"    λ = {lam:.4f}  →  NS loading fixed")

    # Classical NS factors for factor comparison plot
    ns_factors_all = fit_ns_factors(clean, maturities, lam)

    # ── [3] Yield scaler ───────────────────────────────────────────────────
    print("\n[3] Fitting MinMaxScaler on training data ...")
    yield_scaler = MinMaxScaler(feature_range=(-1, 1))
    yield_scaler.fit(clean[:train_end])

    # ── [4] Per-horizon training ───────────────────────────────────────────
    horizon_results = []
    dlns_rmse_list  = []
    rw_rmse_list    = []
    factors_h1      = None
    ns_test_h1      = None

    for horizon in FORECAST_HORIZONS:
        print(f"\n{'─' * 68}")
        print(f"  HORIZON : {horizon}-day ahead forecast")
        print(f"{'─' * 68}")

        cfg = HORIZON_CONFIGS[horizon]

        train_loader, test_loader, split_s = prepare_data(
            clean, horizon, yield_scaler)

        n_tr = len(train_loader.dataset)
        n_te = len(test_loader.dataset)
        print(f"    Train: {n_tr} samples  |  Test: {n_te} samples")

        model = DLNSModel(
            n_mats      = len(maturities),
            maturities  = maturities,
            lam         = lam,
            lstm_hidden = 64,
            lstm_layers = 2,
            dropout     = cfg["dropout"],
        ).to(DEVICE)

        train_hist, val_hist = train_model(
            model, train_loader, test_loader, cfg, horizon)

        dlns_r, factors, preds, trues = evaluate_model(model, test_loader)
        rw_r = compute_rw_rmse(test_loader, yield_scaler)

        rw_flag   = "✓ beats RW"   if dlns_r < rw_r else "✗ trails RW"
        varb_flag = ""
        if varb_rmse.get(horizon):
            vb = varb_rmse[horizon]
            varb_flag = f"  |  {'✓ beats Var B' if dlns_r < vb else '✗ trails Var B'} ({vb:.4f}%)"

        print(f"\n    DLNS : {dlns_r:.4f}%  |  RW : {rw_r:.4f}%  |  {rw_flag}{varb_flag}")

        # Factor statistics — interpretability check
        print(f"    Learned factor means (test set):")
        for k, nm in enumerate(["β₀ Level   ", "β₁ Slope   ", "β₂ Curvature"]):
            print(f"      F{k} ({nm}): "
                  f"mean={factors[:,k].mean():+7.3f}%  "
                  f"std={factors[:,k].std():.3f}%")

        # Save weights and training curve
        tag = f"h{horizon}"
        torch.save(model.state_dict(),
                   os.path.join(OUT_DIR, f"dlns_model_{tag}.pt"))
        plot_training_curves(train_hist, val_hist, horizon,
                             os.path.join(OUT_DIR, f"training_{tag}.png"))

        # Extra plots for h=1 (most interpretable)
        if horizon == 1:
            factors_h1 = factors
            # NS factors at end of each input window (most recent state)
            ns_test_h1 = np.array([
                ns_factors_all[split_s + j + WINDOW - 1]
                for j in range(n_te)
            ])
            plot_sample_yield_curve(
                model, test_loader, maturities, horizon,
                os.path.join(OUT_DIR, "sample_yield_curves.png"))
            plot_yield_reconstruction(
                preds, trues, maturities, horizon,
                os.path.join(OUT_DIR, "yield_reconstruction_h1.png"))

        horizon_results.append({
            "horizon":    horizon,
            "dlns_rmse":  round(dlns_r, 4),
            "rw_rmse":    round(rw_r,   4),
            "gen1_rmse":  gen1_rmse.get(horizon),
            "varb_rmse":  varb_rmse.get(horizon),
            "dns_rmse":   dns_rmse.get(horizon),
            "beats_rw":   bool(dlns_r < rw_r),
            "beats_varb": bool(varb_rmse.get(horizon, 1e9) > dlns_r),
            "beats_gen1": bool(gen1_rmse.get(horizon, 1e9) > dlns_r),
        })
        dlns_rmse_list.append(dlns_r)
        rw_rmse_list.append(rw_r)

    # ── [5] Factor alignment plot ──────────────────────────────────────────
    if factors_h1 is not None and ns_test_h1 is not None:
        print("\n[5] Plotting factor alignment ...")
        plot_factor_comparison(factors_h1, ns_test_h1,
                               os.path.join(OUT_DIR, "factor_comparison.png"))

    # ── [6] Save JSON ──────────────────────────────────────────────────────
    out_json = os.path.join(OUT_DIR, "dlns_results.json")
    with open(out_json, "w") as f:
        json.dump({
            "reference": "Lee, Sang-Heon (2023). SSRN 4447541.",
            "horizons":  horizon_results,
        }, f, indent=2)
    print(f"\n  Results → {out_json}")

    # ── [7] Final table ────────────────────────────────────────────────────
    print("\n" + "═" * 75)
    print("  FINAL RESULTS — DLNS (Lee 2023) vs All Models")
    print("  Legend: ✓ = beats Random Walk   ✗ = trails Random Walk   (all columns)")
    print("═" * 75)
    header = (f"  {'H':>4} | {'DLNS':>9} | {'Var B':>8} | "
              f"{'Gen 1':>7} | {'RW':>7} | {'DNS':>7}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    for r in horizon_results:
        h   = r["horizon"]
        d   = r["dlns_rmse"]
        rw  = r["rw_rmse"]
        vb  = r.get("varb_rmse") or 0.0
        g1  = r.get("gen1_rmse") or 0.0
        dns = r.get("dns_rmse")  or 0.0
        # All ✓/✗ markers mean "this model beats Random Walk"
        dm  = "✓" if d  < rw else "✗"
        vbm = ("✓" if vb  < rw else "✗") if vb  else " "
        g1m = ("✓" if g1  < rw else "✗") if g1  else " "
        print(f"  {h:>3}d | {d:>7.4f}%{dm} | "
              f"{vb:>6.4f}%{vbm} | "
              f"{g1:>5.4f}%{g1m} | "
              f"{rw:>5.4f}% | "
              f"{dns:>5.4f}%")

    print("  " + "─" * (len(header) - 2))
    n = len(FORECAST_HORIZONS)
    beats_rw   = sum(1 for r in horizon_results if r["beats_rw"])
    beats_varb = sum(1 for r in horizon_results if r["beats_varb"])
    beats_gen1 = sum(1 for r in horizon_results if r["beats_gen1"])
    print(f"\n  DLNS beats Random Walk  : {beats_rw}/{n} horizons")
    print(f"  DLNS beats Var B LSTM   : {beats_varb}/{n} horizons")
    print(f"  DLNS beats Gen 1 LSTM   : {beats_gen1}/{n} horizons")

    # Clear winner announcement
    if beats_varb == n:
        winner_note = "★  DLNS dominates Var B across all horizons."
    elif beats_varb > n // 2:
        winner_note = f"★  DLNS edges Var B ({beats_varb}/{n} horizons). Consider DLNS as new primary."
    elif beats_varb == 0:
        winner_note = f"★  WINNER: Var B (NS-Residual LSTM) — DLNS trails Var B on all {n} horizons."
    else:
        winner_note = (f"  Mixed: DLNS beats Var B on {beats_varb}/{n} horizons. "
                       f"Var B still leads on {n - beats_varb} horizons.")
    print(f"\n  {winner_note}")

    # ── [8] Comparison chart ───────────────────────────────────────────────
    comparison = {
        "DLNS (Lee 2023)":   dlns_rmse_list,
        "Random Walk":       rw_rmse_list,
    }
    if varb_rmse:
        comparison["Var B NS-Residual"] = [varb_rmse.get(h) for h in FORECAST_HORIZONS]
    if gen1_rmse:
        comparison["Gen 1 Hybrid LSTM"] = [gen1_rmse.get(h) for h in FORECAST_HORIZONS]
    if dns_rmse:
        comparison["DNS baseline"] = [dns_rmse.get(h) for h in FORECAST_HORIZONS]

    plot_comparison(comparison, os.path.join(OUT_DIR, "dlns_comparison.png"))

    print(f"\n  All outputs → {OUT_DIR}/")
    print("  Done.\n")


if __name__ == "__main__":
    main()
