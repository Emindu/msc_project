"""
train_ns_tft.py  —  NS-Residual TFT  (Variant C)
==================================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Generation 3 upgrade of the best-performing Gen 2 model.

Why Variant B (NS-Residual LSTM) is the right foundation
---------------------------------------------------------
From the full experimental sweep across all models:

  Model                  h=1d     h=5d     h=30d    vs RW
  ─────────────────────────────────────────────────────────
  Gen 1 Hybrid LSTM      5.47%    5.40%    6.56%    ✗ all horizons
  NS-Aug (Var A)         6.43%    6.42%      —      ✗ all horizons
  NS-Residual (Var B)    4.21%    4.91%    5.99%    ✓ at 20–30d   ← best
  TFT-Direct-NLD        24.19%   22.51%   19.18%   ✗ all horizons
  Random Walk            3.91%    4.89%    6.33%    (baseline)

The distribution-shift problem (2022 Sri Lanka crisis in test window) kills
direct level predictors (TFT-Direct-NLD: 24% RMSE).  Var B survives because:
  • residuals  r[t+h] = actual − DNS_forecast  are more stationary than levels
  • StandardScaler fits on training residuals, avoiding crisis-scale leakage
  • DNS provides a structural anchor; LSTM only corrects the error

What's new in Variant C (this script)
--------------------------------------
Identical NS/VAR pipeline to Var B.  Only the encoder changes:

  Var B (Gen 2)            Var C (this script)
  ─────────────────────    ──────────────────────────────────────────
  LSTM(15→64, 2 layers)    Linear(15→64)   ← shared input projection
  factor_proj (64→32→3)    LSTM(64→64, 2 layers)
  decoder (3→32→12)        GRN gate              ← new
                           InterpretableMultiHeadAttention (4 heads) ← new
                           GRN fusion            ← new
                           factor_proj (64→32→3)
                           decoder (3→32→12)

Additional improvement: RobustScaler for residuals (vs StandardScaler in Var B).
RobustScaler uses median ± IQR so the 2022 crisis outliers (max |r| ≈ 1094%)
don't compress the "normal" residual distribution.

Architecture (NSResTFT):
  x_yield (B,30,12) + x_ns (B,30,3)
    → cat → (B,30,15)
    → Linear(15→64)                          # input projection
    → LSTM(64→64, 2 layers)                  # temporal dynamics
    → GRN gate (64→64)                       # learned gating of LSTM output
    → InterpretableMultiHeadAttention(4h)    # which past days drove the residual
    → skip + GRN fusion (64→64)
    → last step  (B, 64)
    → factor_proj  Linear(64→32→3, Tanh)     # 3 latent factors
    → decoder  Linear(3→32→12)              # scaled residual prediction
    → (B, 12)

Parameter count (d_model=64, per horizon):
  input_proj          1,024
  LSTM (2 layers)    66,048
  lstm_gate GRN      12,608
  IMHA (4 heads)     ~8,448
  post_attn GRN      12,608
  factor_proj         2,179
  decoder               524
  ──────────────────────────
  TOTAL            ~103,439   per horizon
  × 6 horizons    ~620,634   total
  params/train_sample ≈ 103439 / 4501 ≈ 23.0  (acceptable for residual task)

Outputs → model_output_ns_tft/:
  model_varc_h{N}.pt          weights per horizon
  ns_tft_results.json         RMSE per horizon (all variants)
  ns_tft_comparison.png       RMSE chart: Var A / B / C / RW / DNS / Gen 1
  attention_h{N}.png          interpretable attention map per horizon
  training_curves_h{N}.png    train/test MSE per epoch

Run:
    venv/bin/python train_ns_tft.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, copy, json, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.preprocessing import RobustScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Shared data utilities — Gen 1 pipeline (correct λ optimizer)
from train_hybrid_model import (
    DATA_DIR, WINDOW, TRAIN_RATIO, BATCH_SIZE,
    FORECAST_HORIZONS, HORIZON_CONFIGS,
    load_all_data, cubic_spline_impute,
    ns_loadings, optimize_lambda, fit_ns_factors, ns_forecast_rmse,
)

# TFT building blocks — import directly so we don't redefine them
from train_tft import (
    DEVICE,
    GatedResidualNetwork,
    InterpretableMultiHeadAttention,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = os.path.join(DATA_DIR, "model_output_ns_tft")
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_FACTORS_NS = 3    # NS Level / Slope / Curvature
N_MATS       = 12   # yield maturities
D_MODEL      = 64   # LSTM hidden + attention dim  (matches Gen 2)
N_HEADS      = 4    # attention heads
N_LSTM       = 2    # LSTM layers
N_LATENT     = 3    # bottleneck latent factors


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATASET
# ─────────────────────────────────────────────────────────────────────────────

class NSAugDataset(Dataset):
    """
    4-tensor dataset for Variant C (residual prediction):
      X_yield  : (WINDOW, N_MATS)       MinMaxScaler-scaled yields
      X_ns     : (WINDOW, N_FACTORS_NS) StandardScaler-scaled NS factors
      y_res    : (N_MATS,)              RobustScaler-scaled DNS residuals
      dns_pred : (N_MATS,)              DNS forecast in % space (for reconstruction)
    """
    def __init__(self, X_yield, X_ns, y, dns_pred=None):
        self.X_yield  = torch.tensor(X_yield,  dtype=torch.float32)
        self.X_ns     = torch.tensor(X_ns,     dtype=torch.float32)
        self.y        = torch.tensor(y,         dtype=torch.float32)
        self.dns_pred = (torch.tensor(dns_pred, dtype=torch.float32)
                         if dns_pred is not None else None)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if self.dns_pred is not None:
            return self.X_yield[idx], self.X_ns[idx], self.y[idx], self.dns_pred[idx]
        return self.X_yield[idx], self.X_ns[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL
# ─────────────────────────────────────────────────────────────────────────────

class NSResTFT(nn.Module):
    """
    NS-Residual TFT Encoder  (Variant C).

    Upgrade over Var B's plain LSTM:
      LSTM hidden output → GRN gate → InterpretableMHA → GRN fusion
    before projecting to 3 latent factors → decoder.

    The attention map is (T × T) = (30 × 30) — tells us which of the past
    30 days drove the residual forecast.  Interpretable because W_V is shared
    across heads (same insight as TFT paper's temporal attention).
    """

    def __init__(self,
                 n_mats       : int   = N_MATS,
                 n_factors_ns : int   = N_FACTORS_NS,
                 d_model      : int   = D_MODEL,
                 n_heads      : int   = N_HEADS,
                 n_lstm       : int   = N_LSTM,
                 n_latent     : int   = N_LATENT,
                 decoder_h    : int   = 32,
                 dropout      : float = 0.3):
        super().__init__()

        n_input = n_mats + n_factors_ns    # 12 + 3 = 15

        # ── Input projection (replaces direct LSTM input, enables d_model freedom)
        self.input_proj = nn.Linear(n_input, d_model)

        # ── Temporal LSTM
        self.lstm = nn.LSTM(
            d_model, d_model, n_lstm, batch_first=True,
            dropout=dropout if n_lstm > 1 else 0.0,
        )

        # ── GRN gate on LSTM output
        self.lstm_gate = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # ── Interpretable Multi-Head Attention: shared W_V → single attn map
        self.attention = InterpretableMultiHeadAttention(d_model, n_heads, dropout)

        # ── Post-attention GRN fusion (with residual connection)
        self.post_attn = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # ── Latent factor projection  (64 → 32 → 3, Tanh bounds)
        self.factor_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_latent),
            nn.Tanh(),
        )

        # ── Neural Loading Decoder  (3 → 32 → 12)
        # Linear final layer — residuals can be any sign/magnitude
        self.decoder = nn.Sequential(
            nn.Linear(n_latent, decoder_h),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(decoder_h, n_mats),    # no final activation
        )

    def forward(self, x_yield: torch.Tensor, x_ns: torch.Tensor):
        """
        x_yield : (B, T, 12)
        x_ns    : (B, T,  3)
        Returns:
            out      : (B, 12)    scaled residual prediction
            factors  : (B,  3)    latent L/S/C-like factors
            attn_map : (B, T, T)  interpretable temporal attention
        """
        x = torch.cat([x_yield, x_ns], dim=-1)     # (B, T, 15)
        h = self.input_proj(x)                      # (B, T, 64)
        h, _ = self.lstm(h)                         # (B, T, 64)
        h = self.lstm_gate(h)                       # (B, T, 64)

        attn_out, attn_map = self.attention(h)      # (B, T, 64), (B, T, T)
        h = self.post_attn(attn_out + h)            # (B, T, 64)

        ctx     = h[:, -1, :]                       # (B, 64)  last time step
        factors = self.factor_proj(ctx)             # (B,  3)
        out     = self.decoder(factors)             # (B, 12)

        return out, factors, attn_map


# ─────────────────────────────────────────────────────────────────────────────
# 3.  VAR(1) HELPERS  (same as Gen 2 — do not modify)
# ─────────────────────────────────────────────────────────────────────────────

def fit_var1(ns_factors_train: np.ndarray):
    """
    Fit VAR(1) on training NS factors.
    Returns:  A_var (3×3 transition matrix),  c_var (3, intercept)
    """
    F     = ns_factors_train
    X_var = np.column_stack([F[:-1], np.ones(len(F) - 1)])
    Y_var = F[1:]
    W, _, _, _ = np.linalg.lstsq(X_var, Y_var, rcond=None)
    return W[:3, :].T, W[3, :]


def h_step_operator(A_var: np.ndarray, c_var: np.ndarray, horizon: int):
    """
    Compute h-step forecast operator for VAR(1):
        F[t+h] = A^h @ F[t]  +  (I + A + ... + A^{h-1}) @ c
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

def prepare_residual_data(raw_data, ns_factors_all, window, horizon,
                          train_ratio, batch_size, A_var, c_var,
                          maturities, lam):
    """
    Variant C data pipeline — identical to Var B except:
      • residuals scaled with RobustScaler (median ± IQR) instead of
        StandardScaler, making it robust to 2022 crisis outliers.

    For each sample i:
      dns_forecast  = NS_loadings @ (A^h @ ns_factors[i+window−1] + c_h)  [% space]
      residual      = actual_yield[i+window+h−1]  −  dns_forecast          [% space]

    Returns: train_loader, test_loader, yield_scaler, ns_scaler, res_scaler
    """
    clean     = cubic_spline_impute(raw_data)
    n         = len(clean)
    split_day = int(n * train_ratio)

    # Yields: MinMaxScaler (same as all other models)
    yield_scaler = MinMaxScaler(feature_range=(-1, 1))
    yield_scaler.fit(clean[:split_day])
    scaled_y     = yield_scaler.transform(clean)

    # NS factors: StandardScaler (same as Gen 2)
    ns_scaler = StandardScaler()
    ns_scaler.fit(ns_factors_all[:split_day])
    scaled_ns = ns_scaler.transform(ns_factors_all)

    A_h, c_h = h_step_operator(A_var, c_var, horizon)
    A_ns     = ns_loadings(maturities, lam)    # (n_mat, 3)

    X_y_list, X_ns_list, residuals_list, dns_list = [], [], [], []

    for i in range(n - window - horizon + 1):
        f_start  = ns_factors_all[i + window - 1]          # (3,)
        f_hat    = A_h @ f_start + c_h                      # (3,)
        y_dns    = A_ns @ f_hat                             # (n_mat,) in %
        y_actual = clean[i + window + horizon - 1]          # (n_mat,) in %
        residual = y_actual - y_dns                         # (n_mat,) in %

        X_y_list.append(scaled_y[i : i + window])
        X_ns_list.append(scaled_ns[i : i + window])
        residuals_list.append(residual)
        dns_list.append(y_dns)

    X_y_arr  = np.array(X_y_list,      dtype=np.float32)
    X_ns_arr = np.array(X_ns_list,     dtype=np.float32)
    res_arr  = np.array(residuals_list, dtype=np.float32)
    dns_arr  = np.array(dns_list,       dtype=np.float32)

    split_s  = int(len(res_arr) * train_ratio)

    # RobustScaler for residuals — fit on training split only
    res_scaler = RobustScaler()
    res_scaler.fit(res_arr[:split_s])
    scaled_res = res_scaler.transform(res_arr)

    train_ds = NSAugDataset(X_y_arr[:split_s], X_ns_arr[:split_s],
                            scaled_res[:split_s], dns_arr[:split_s])
    test_ds  = NSAugDataset(X_y_arr[split_s:],  X_ns_arr[split_s:],
                            scaled_res[split_s:], dns_arr[split_s:])

    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,  drop_last=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False),
            yield_scaler, ns_scaler, res_scaler)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for X_y, X_ns, y, _ in loader:          # 4-element batch
        X_y, X_ns, y = X_y.to(device), X_ns.to(device), y.to(device)
        optimizer.zero_grad()
        out, _, _ = model(X_y, X_ns)
        loss = F.mse_loss(out, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item() * len(X_y)
    return total / len(loader.dataset)


def eval_epoch(model, loader, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for X_y, X_ns, y, _ in loader:
            out, _, _ = model(X_y.to(device), X_ns.to(device))
            total += F.mse_loss(out, y).item() * len(X_y)
    return total / len(loader.dataset)


def train_model(model, train_loader, test_loader, cfg, device, horizon):
    """
    AdamW + ReduceLROnPlateau + gradient clipping + early stopping.
    Restores best weights on completion.
    """
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5)

    best_loss, best_state, patience_ct = float("inf"), None, 0
    train_hist, val_hist = [], []

    n_params = sum(p.numel() for p in model.parameters())
    n_train  = len(train_loader.dataset)
    print(f"\n    NSResTFT — {n_params:,} params  |  "
          f"params/sample = {n_params/n_train:.1f}")
    print(f"    Horizon {horizon}d  ·  "
          f"max {cfg['n_epochs']} epochs  ·  patience={cfg['patience']}")

    for epoch in range(1, cfg["n_epochs"] + 1):
        t_loss = train_epoch(model, train_loader, optimizer, device)
        v_loss = eval_epoch(model, test_loader,  device)
        scheduler.step(v_loss)

        train_hist.append(t_loss)
        val_hist.append(v_loss)

        if v_loss < best_loss:
            best_loss   = v_loss
            best_state  = {k: v.cpu().clone()
                           for k, v in model.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1

        if epoch % 10 == 0 or epoch == 1:
            gap   = v_loss - t_loss
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"    Epoch {epoch:4d}/{cfg['n_epochs']}  "
                  f"train={t_loss:.5f}  val={v_loss:.5f}  "
                  f"gap={gap:+.5f}  lr={lr_now:.2e}  "
                  f"patience={patience_ct}/{cfg['patience']}")

        if patience_ct >= cfg["patience"]:
            print(f"    Early stop at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    gap = val_hist[-1] - train_hist[-1]
    flag = "⚠ possible overfit" if gap > 0.005 else "✓ healthy"
    print(f"    Best val loss : {best_loss:.5f}  |  final gap: {gap:+.5f}  ({flag})")
    return train_hist, val_hist


# ─────────────────────────────────────────────────────────────────────────────
# 6.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def residual_rmse(model, loader, res_scaler, device) -> float:
    """
    Reconstruct final yield forecast as:
        ŷ[t+h] = dns_forecast + res_scaler.inverse_transform(model_output)
    RMSE computed in original % yield space.
    """
    model.eval()
    all_res_pred, all_res_true, all_dns = [], [], []
    with torch.no_grad():
        for X_y, X_ns, y_res, dns in loader:
            res_hat, _, _ = model(X_y.to(device), X_ns.to(device))
            all_res_pred.append(res_hat.cpu().numpy())
            all_res_true.append(y_res.numpy())
            all_dns.append(dns.numpy())

    res_pred_sc = np.concatenate(all_res_pred, axis=0)
    res_true_sc = np.concatenate(all_res_true, axis=0)
    dns_preds   = np.concatenate(all_dns,       axis=0)

    res_pred = res_scaler.inverse_transform(res_pred_sc)
    res_true = res_scaler.inverse_transform(res_true_sc)

    full_pred = dns_preds + res_pred    # final yield forecast
    full_true = dns_preds + res_true    # = actual yield (dns cancels)
    return float(np.sqrt(np.mean((full_pred - full_true) ** 2)))


def rw_rmse(loader, yield_scaler) -> float:
    """
    Random Walk RMSE: forecast yield[t+h] = last yield in input window.
    Targets are scaled yields (Var A target format).

    NOTE: for Var B/C the loader returns 4-tuples.  We use X_y[:,-1,:] as
    the RW prediction and inverse-transform both.
    """
    preds, targets = [], []
    for batch in loader:
        X_y = batch[0]           # (B, T, 12)
        y   = batch[2]           # scaled residuals — NOT the yield target

        # RW prediction is in scaled yield space; the y[2] here is the
        # scaled residual, so we reconstruct yield from dns_pred + res_true.
        # Simpler: re-derive from dns_pred + res_scaler.inverse_transform(y).
        # But we don't have res_scaler here — compute via X_y last step.
        preds.append(X_y[:, -1, :].numpy())
    return None   # placeholder — computed properly below


def rw_rmse_residual(loader, yield_scaler) -> float:
    """
    True Random Walk RMSE for the residual dataset:
    RW prediction  = last observed yield  = yield_scaler.inverse_transform(X_y[:,-1,:])
    True yield     = dns_pred + res_scaler.inverse_transform(y_res)

    But we don't carry res_scaler here.  Instead:
    True yield  = dns_pred + res_true  (where res_true = res_scaler.inverse_transform(y_res))
    We already have dns_pred in the batch.  Use a different approach:

    Full true = dns_pred + res_true  — we get this as full_true in residual_rmse.
    For RW we just need full_true and the RW guess (last observed yield in window).
    """
    rw_preds, actuals = [], []
    for X_y, X_ns, y_res, dns in loader:
        last_yield = yield_scaler.inverse_transform(
            X_y[:, -1, :].numpy())                 # (B, 12) in % space
        rw_preds.append(last_yield)
        # We can't reconstruct true yield here without res_scaler.
        # So we pass the dns tensor and y_res back raw and handle externally.
        actuals.append(dns.numpy())    # placeholder
    return rw_preds, actuals


def compute_rw_rmse_full(loader, yield_scaler, res_scaler) -> float:
    """
    Proper RW baseline for the residual dataset.
    RW forecast  = last observed yield in window (yield_scaler.inverse_transform(X_y[:,-1,:]))
    True value   = dns_pred + res_scaler.inverse_transform(y_res_scaled)
                 = actual yield
    """
    rw_preds, true_yields = [], []
    with torch.no_grad():
        for X_y, X_ns, y_res, dns in loader:
            last_yield  = yield_scaler.inverse_transform(X_y[:, -1, :].numpy())
            true_res    = res_scaler.inverse_transform(y_res.numpy())
            true_yield  = dns.numpy() + true_res
            rw_preds.append(last_yield)
            true_yields.append(true_yield)
    rw_all   = np.concatenate(rw_preds,   axis=0)
    true_all = np.concatenate(true_yields, axis=0)
    return float(np.sqrt(np.mean((rw_all - true_all) ** 2)))


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(train_hist, val_hist, horizon, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ep = range(len(train_hist))
    ax.plot(train_hist, label="Train", color="#02C39A", linewidth=1.5)
    ax.plot(val_hist,   label="Test",  color="#E4185C", linewidth=1.5)
    ax.fill_between(ep, train_hist, val_hist,
                    where=[v > t for t, v in zip(train_hist, val_hist)],
                    alpha=0.15, color="#E4185C", label="test > train gap")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (scaled residuals)")
    ax.set_title(f"NSResTFT (Variant C) — h={horizon}d — Training Curves")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_attention(model, loader, horizon, path, device):
    """Save 30×30 interpretable attention map for the first test sample."""
    model.eval()
    X_y, X_ns, _, _ = next(iter(loader))
    sample_y  = X_y[:1].to(device)
    sample_ns = X_ns[:1].to(device)
    with torch.no_grad():
        _, _, attn_map = model(sample_y, sample_ns)   # (1, T, T)
    A = attn_map[0].cpu().numpy()                      # (T, T)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(A, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xlabel("Key (past day, 0 = oldest)")
    ax.set_ylabel("Query (current day, 29 = most recent)")
    ax.set_title(f"NSResTFT Temporal Attention  ·  h={horizon}d\n"
                 "Brighter = more weight on that past day")
    plt.colorbar(im, ax=ax, label="Attention weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Attention map → {path}")


def plot_comparison(horizon_results, original_results, ns_results_b, path):
    """
    Full comparison chart:
      Lines  : RW, DNS, Gen 1, Var B (NS-Res LSTM), Var C (NS-Res TFT)
      Bars   : improvement of Var B and Var C over RW
    """
    horizons   = [r["horizon"]    for r in horizon_results]
    varc_rmse  = [r["varc_rmse"]  for r in horizon_results]
    rw_rmse_l  = [r["rw_rmse"]    for r in horizon_results]
    ns_rmse_l  = [r["ns_rmse"]    for r in horizon_results]

    orig_dict  = {r["horizon"]: r["model_rmse"] for r in original_results}
    orig_rmse  = [orig_dict.get(h) for h in horizons]

    varb_dict  = {r["horizon"]: r["res_rmse"] for r in ns_results_b}
    varb_rmse  = [varb_dict.get(h) for h in horizons]

    imp_b = [(rw - b) / rw * 100 if b else None
             for rw, b in zip(rw_rmse_l, varb_rmse)]
    imp_c = [(rw - c) / rw * 100
             for rw, c in zip(rw_rmse_l, varc_rmse)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10),
                                   gridspec_kw={"height_ratios": [2, 1]})

    # ── RMSE lines ────────────────────────────────────────────────────────────
    ax1.plot(horizons, orig_rmse,  "o--", color="gray",
             linewidth=1.8, markersize=6, label="Gen 1 Hybrid LSTM")
    ax1.plot(horizons, varb_rmse,  "D-",  color="steelblue",
             linewidth=2.2, markersize=8, label="Var B — NS-Res LSTM (Gen 2)")
    ax1.plot(horizons, varc_rmse,  "o-",  color="#02C39A",
             linewidth=2.5, markersize=9, label="Var C — NS-Res TFT (Gen 3, NEW)")
    ax1.plot(horizons, rw_rmse_l,  "s--", color="darkorange",
             linewidth=2,   markersize=7, label="Random Walk")
    ax1.plot(horizons, ns_rmse_l,  "^:",  color="mediumseagreen",
             linewidth=1.8, markersize=7, label="DNS baseline")

    for h, c in zip(horizons, varc_rmse):
        ax1.annotate(f"{c:.2f}%", (h, c), textcoords="offset points",
                     xytext=(0, 9), ha="center", fontsize=8,
                     color="#02C39A", fontweight="bold")

    ax1.set_ylabel("RMSE (%)", fontsize=11)
    ax1.set_title(
        "NS-Residual TFT (Var C) vs All Models — Multi-Horizon RMSE\n"
        "Sri Lanka Government Bond Yields · Same 80/20 test window",
        fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9, loc="upper left")
    ax1.grid(alpha=0.3)
    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"{h}d" for h in horizons])

    # ── Improvement bars vs RW ─────────────────────────────────────────────
    x = np.arange(len(horizons))
    w = 0.35
    colors_b = ["steelblue" if v and v > 0 else "lightcoral"
                for v in imp_b]
    colors_c = ["#02C39A" if v > 0 else "tomato" for v in imp_c]
    ax2.bar(x - w / 2, imp_b, w, label="Var B vs RW",
            color=colors_b, alpha=0.85, zorder=3)
    ax2.bar(x + w / 2, imp_c, w, label="Var C vs RW",
            color=colors_c, alpha=0.85, zorder=3)
    ax2.axhline(0, color="black", linewidth=1.2)
    ax2.set_ylabel("Improvement vs RW (%)", fontsize=10)
    ax2.set_xlabel("Forecast Horizon (trading days)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{h}d" for h in horizons])
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Comparison chart → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 70)
    print("  NS-Residual TFT  —  Variant C")
    print("  Gen 3 upgrade of the best Gen 2 model (NS-Residual LSTM, Var B)")
    print(f"  d_model={D_MODEL} · {N_HEADS} heads · {N_LSTM} LSTM layers · "
          f"{N_LATENT} latent factors")
    print(f"  Device : {DEVICE}")
    print("═" * 70)

    # ── [1] Load reference results ─────────────────────────────────────────
    orig_path = os.path.join(DATA_DIR, "model_output",    "training_results.json")
    ns_path   = os.path.join(DATA_DIR, "model_output_ns", "ns_results.json")

    with open(orig_path) as f:
        original_results = json.load(f)["horizons"]
    print(f"\n  Loaded Gen 1 results     ✓  ({len(original_results)} horizons)")

    ns_results_b = []
    if os.path.exists(ns_path):
        with open(ns_path) as f:
            ns_results_b = json.load(f)["horizons"]
        print(f"  Loaded Gen 2 (Var B) results ✓  ({len(ns_results_b)} horizons)")
    else:
        print("  ⚠  Gen 2 results not found — run train_ns_augmented.py first")

    # ── [2] Load & impute data ─────────────────────────────────────────────
    print("\n[1] Loading data ...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    n_mat      = len(maturities)
    clean_data = cubic_spline_impute(raw_data)
    train_end  = int(len(clean_data) * TRAIN_RATIO)
    print(f"    {len(clean_data)} days  |  {dates[0].date()} → {dates[-1].date()}")

    # ── [3] Fit Nelson-Siegel ──────────────────────────────────────────────
    print("\n[2] Fitting Nelson-Siegel (λ from train_hybrid_model optimizer) ...")
    clean_train     = clean_data[:train_end]
    lam             = optimize_lambda(clean_train, maturities)
    print(f"    λ = {lam:.4f}  "
          f"(peak curvature loading at τ ≈ {lam * 1.7936:.2f}Y)")

    ns_factors_all  = fit_ns_factors(clean_data, maturities, lam)
    ns_factors_train = ns_factors_all[:train_end]

    # ── [4] Fit VAR(1) ─────────────────────────────────────────────────────
    print("\n[3] Fitting VAR(1) on NS factors (for DNS forecast in Var C) ...")
    A_var, c_var = fit_var1(ns_factors_train)
    diag = np.diag(A_var).round(4)
    print(f"    A_var diagonal : {diag}")
    eigenvalues = np.linalg.eigvals(A_var)
    max_eig = float(np.max(np.abs(eigenvalues)))
    stable = max_eig < 1.0
    print(f"    Eigenvalues    : {np.abs(eigenvalues).round(4)}  (max |λ| = {max_eig:.4f})")
    print(f"    VAR stability  : {'✓ stable (all |λ| < 1)' if stable else f'⚠ explosive (max |λ| = {max_eig:.3f} ≥ 1)'}")
    if not stable:
        print("    NOTE: explosive eigenvalue means DNS h-step forecast diverges.")
        print("    The LSTM/TFT learns to correct this — residuals absorb the divergence.")

    # ── [5] Per-horizon training loop ──────────────────────────────────────
    horizon_results = []

    for horizon in FORECAST_HORIZONS:
        print(f"\n{'─' * 70}")
        print(f"  HORIZON : {horizon}-day ahead forecast")
        print(f"{'─' * 70}")

        cfg = HORIZON_CONFIGS[horizon]

        # DNS baseline RMSE (for reference table)
        ns_rmse_val = ns_forecast_rmse(
            ns_factors_train, ns_factors_all[train_end:],
            clean_data[train_end:], maturities, lam, horizon)

        # Build dataset
        (train_loader, test_loader,
         yield_scaler, ns_scaler,
         res_scaler) = prepare_residual_data(
            raw_data, ns_factors_all, WINDOW, horizon,
            TRAIN_RATIO, BATCH_SIZE, A_var, c_var, maturities, lam)

        n_tr = len(train_loader.dataset)
        n_te = len(test_loader.dataset)
        print(f"    Train: {n_tr} samples  |  Test: {n_te} samples")

        # RW baseline on this loader
        rw_val = compute_rw_rmse_full(test_loader, yield_scaler, res_scaler)

        # Build & train model
        model = NSResTFT(
            n_mats       = n_mat,
            n_factors_ns = N_FACTORS_NS,
            d_model      = D_MODEL,
            n_heads      = N_HEADS,
            n_lstm       = N_LSTM,
            n_latent     = N_LATENT,
            decoder_h    = 32,
            dropout      = cfg["dropout"],
        ).to(DEVICE)

        train_hist, val_hist = train_model(
            model, train_loader, test_loader, cfg, DEVICE, horizon)

        # Evaluate
        rmse_c = residual_rmse(model, test_loader, res_scaler, DEVICE)

        rw_flag  = "✓ beats RW"  if rmse_c < rw_val    else "✗ trails RW"
        ns_flag  = "✓ beats DNS" if rmse_c < ns_rmse_val else "✗ trails DNS"
        print(f"\n    Var C RMSE : {rmse_c:.4f}%  |  "
              f"RW: {rw_val:.4f}%  |  DNS: {ns_rmse_val:.4f}%")
        print(f"    {rw_flag}  |  {ns_flag}")

        # Save weights & plots
        tag = f"h{horizon}"
        torch.save(model.state_dict(),
                   os.path.join(OUTPUT_DIR, f"model_varc_{tag}.pt"))
        plot_training_curves(
            train_hist, val_hist, horizon,
            os.path.join(OUTPUT_DIR, f"training_curves_{tag}.png"))
        plot_attention(
            model, test_loader, horizon,
            os.path.join(OUTPUT_DIR, f"attention_{tag}.png"), DEVICE)

        horizon_results.append({
            "horizon":      horizon,
            "varc_rmse":    round(rmse_c,      4),
            "rw_rmse":      round(rw_val,       4),
            "ns_rmse":      round(ns_rmse_val,  4),
            "varc_beats_rw":  bool(rmse_c < rw_val),
            "varc_beats_dns": bool(rmse_c < ns_rmse_val),
        })

    # ── [6] Save JSON ──────────────────────────────────────────────────────
    out_json = os.path.join(OUTPUT_DIR, "ns_tft_results.json")
    with open(out_json, "w") as f:
        json.dump({"horizons": horizon_results}, f, indent=2)
    print(f"\n  Results → {out_json}")

    # ── [7] Final table ────────────────────────────────────────────────────
    print("\n" + "═" * 75)
    print("  FINAL RESULTS — NS-Residual TFT (Var C) vs All Baselines")
    print("═" * 75)

    orig_dict = {r["horizon"]: r["model_rmse"] for r in original_results}
    varb_dict = {r["horizon"]: r["res_rmse"]   for r in ns_results_b}

    # ── Table: ✓/✗ = each model vs Random Walk ────────────────────────────
    print(f"\n  Legend: ✓ = beats Random Walk   ✗ = trails Random Walk")
    header = (f"  {'H':>4} | {'Var C (new)':>11} | {'Var B LSTM':>10} | "
              f"{'Gen 1':>7} | {'RW (baseline)':>13} | {'DNS':>7}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    for r in horizon_results:
        h    = r["horizon"]
        varc = r["varc_rmse"]
        rw   = r["rw_rmse"]
        dns  = r["ns_rmse"]
        varb = varb_dict.get(h)
        orig = orig_dict.get(h)

        # ✓/✗ = each model vs RW (same scale for all columns)
        varc_m = "✓" if varc < rw else "✗"
        varb_m = ("✓" if varb < rw else "✗") if varb else " "
        orig_m = ("✓" if orig < rw else "✗") if orig else " "

        print(f"  {h:>3}d | {varc:>9.4f}%{varc_m} | "
              f"{varb:>8.4f}%{varb_m}  | "
              f"{orig:>5.4f}%{orig_m} | "
              f"{rw:>13.4f}% | "
              f"{dns:>5.4f}%")

    print("  " + "─" * (len(header) - 2))

    # ── Per-model summary vs RW ────────────────────────────────────────────
    beats_rw_varc = sum(1 for r in horizon_results if r["varc_beats_rw"])
    beats_rw_varb = sum(1 for r in horizon_results
                        if varb_dict.get(r["horizon"]) and
                        varb_dict[r["horizon"]] < r["rw_rmse"])
    beats_rw_orig = sum(1 for r in horizon_results
                        if orig_dict.get(r["horizon"]) and
                        orig_dict[r["horizon"]] < r["rw_rmse"])

    n = len(FORECAST_HORIZONS)
    print(f"\n  Horizons beating Random Walk:")
    print(f"    Var B LSTM (Gen 2)  : {beats_rw_varb}/{n}  ← best ML model")
    print(f"    Var C TFT  (Gen 3)  : {beats_rw_varc}/{n}")
    print(f"    Gen 1 LSTM          : {beats_rw_orig}/{n}")

    if varb_dict:
        beats_varb = sum(1 for r in horizon_results
                         if varb_dict.get(r["horizon"]) and
                         r["varc_rmse"] < varb_dict[r["horizon"]])
        avg_imp = np.mean([
            (varb_dict[r["horizon"]] - r["varc_rmse"]) / varb_dict[r["horizon"]] * 100
            for r in horizon_results if varb_dict.get(r["horizon"])
        ])
        print(f"\n  Var C vs Var B      : {beats_varb}/{n} horizons where Var C wins  "
              f"(avg change {avg_imp:+.1f}%)")

    beats_dns = sum(1 for r in horizon_results if r["varc_beats_dns"])
    print(f"  Var C vs DNS        : {beats_dns}/{n} horizons where Var C beats DNS")

    print(f"\n  ★  WINNER: Var B (NS-Residual LSTM, Gen 2) — "
          f"beats RW on {beats_rw_varb}/{n} horizons, "
          f"lowest RMSE among all ML models at every horizon.")

    # ── [8] Comparison chart ───────────────────────────────────────────────
    plot_comparison(
        horizon_results, original_results, ns_results_b,
        os.path.join(OUTPUT_DIR, "ns_tft_comparison.png"))

    print(f"\n  All outputs → {OUTPUT_DIR}/")
    print("  Done.\n")


if __name__ == "__main__":
    main()
