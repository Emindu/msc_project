"""
train_tft_nld.py — TFT + Neural Loading Decoder
=================================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

New architecture (TFT-NLD) combining:

  ┌─ TFT frontend (unchanged from train_tft.py) ──────────────────────┐
  │  Per-variable projection → Variable Selection Network (VSN)        │
  │  → 2-layer LSTM + GRN gate                                         │
  │  → Interpretable Multi-Head Attention + GRN                        │
  │  → last time-step context vector  (B, 64)                          │
  └────────────────────────────────────────────────────────────────────┘
              ↓  NEW: 3-factor bottleneck
  ┌─ Neural Loading Decoder backend (from train_hybrid_model.py) ──────┐
  │  factor_proj: Linear(64→32) → Tanh → Dropout → Linear(32→3) → Tanh│
  │  → 3 shared latent factors  (B, 3)                                 │
  │  → 6 × NeuralLoadingDecoder: Linear(3→32) → Tanh → Linear(32→12)  │
  │  → (B, 6, 12) standardised NS-residual predictions                 │
  └────────────────────────────────────────────────────────────────────┘

Motivation
----------
The full TFT maps its 64-dim context directly to each output head
(Linear 64→32→12). This is flexible but opaque — the internal
representation has no structural constraint aligned with yield curve
dynamics. Replacing those heads with a 3-factor Neural Loading Decoder:

  1. Interpretability — latent factors can be plotted and compared with
     NS Level / Slope / Curvature, just as in the Gen 1 Hybrid LSTM.
  2. Regularisation — the 3-factor bottleneck prevents the model from
     memorising per-maturity noise; it must explain residuals through
     only 3 degrees of freedom shared across all maturities.
  3. Horizon consistency — all 6 decoders read from the SAME factors,
     so the latent state is coherent across horizons; only the curve
     loadings differ per horizon.

Data / training setup is identical to train_tft.py for direct comparison:
  Train  80 %  |  Test  10 % (crisis-recovery)  |  Val  10 % (calm)
  RobustScaler on residuals to handle 2022 outliers.

Outputs saved to model_output_tft_nld/:
    tft_nld_model.pt        — model weights
    tft_nld_results.json    — RMSE comparison table
    tft_nld_comparison.png  — bar chart vs all baselines
    latent_factors.png      — L/S/C-like factor time series (test set)
    attention_map.png       — TFT-NLD temporal attention heatmap
    training_curves.png     — train / val loss

Run:
    venv/bin/python train_tft_nld.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, json, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Shared data utilities ─────────────────────────────────────────────────────
from train_hybrid_model import (
    DATA_DIR, WINDOW, TRAIN_RATIO, BATCH_SIZE,
    load_all_data, cubic_spline_impute,
    # Use the stable NS utilities — train_tft.py's re-implementation finds
    # λ=0.1288 (bounds 0.01–1.0) which causes explosive VAR(1) and DNS
    # forecasts worse than random walk. train_hybrid_model's grid [0.3, 4.0]
    # finds a sensible λ with near-unit-root VAR coefficients.
    ns_loadings, optimize_lambda, fit_ns_factors,
)
from train_ns_augmented import fit_var1, h_step_operator

# ── TFT building blocks & data pipeline (reused unchanged) ───────────────────
from train_tft import (
    # constants
    DEVICE, HORIZONS, N_HOR, N_MATS, INPUT_DIM,
    D_MODEL, N_HEADS, N_LSTM, DROPOUT, EPOCHS, LR, PATIENCE, CLIP_NORM,
    # dataset & data pipeline
    MultiHorizonDataset, prepare_multi_horizon, fit_scalers, scale_dataset,
    # TFT building blocks
    GatedResidualNetwork, VariableSelectionNetwork,
    InterpretableMultiHeadAttention,
    # baseline evaluation helpers
    rw_rmse_multi, dns_rmse_multi,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
OUT_DIR   = os.path.join(DATA_DIR, "model_output_tft_nld")
N_FACTORS = 3    # latent factors in the Neural Loading Decoder bottleneck
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class TFTNeuralLoadingDecoder(nn.Module):
    """
    TFT frontend + Neural Loading Decoder backend.

    Forward pass:
      x (B,30,15)
        → per-variable Linear(1→d_model)  [15 separate projections]
        → VariableSelectionNetwork         [soft variable importance]
        → 2-layer LSTM + GRN gate          [temporal dynamics]
        → InterpretableMultiHeadAttention  [shared-V, avg-across-heads map]
        → post-attention GRN
        → last time step ctx  (B, d_model)
        → factor_proj          (B, 3)      ← NEW bottleneck
        → 6 × NeuralLoadingDecoder (B,12)  ← NEW decoders
        → stack → (B, 6, 12)  standardised residual predictions

    The factor_proj and each NeuralLoadingDecoder share the same
    n_factors=3 bottleneck, mirroring the Gen 1 Hybrid LSTM design.
    Tanh bounds factors in (−1, 1) — consistent with the scaled input space.
    """

    def __init__(self,
                 input_dim  : int   = INPUT_DIM,    # 15
                 d_model    : int   = D_MODEL,       # 64
                 n_heads    : int   = N_HEADS,       # 4
                 n_lstm     : int   = N_LSTM,        # 2
                 n_factors  : int   = N_FACTORS,     # 3
                 n_horizons : int   = N_HOR,         # 6
                 n_mats     : int   = N_MATS,        # 12
                 dropout    : float = DROPOUT):
        super().__init__()
        self.n_factors  = n_factors
        self.n_horizons = n_horizons

        # ── TFT frontend (identical to TFTNSResidual) ─────────────────────────

        # Each scalar input variable gets its own embedding projection
        self.var_proj = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(input_dim)
        ])

        # VSN: learns which of the 15 input features matter most per time step
        self.vsn = VariableSelectionNetwork(input_dim, d_model, dropout)

        # 2-layer LSTM captures sequential temporal dynamics
        self.lstm = nn.LSTM(
            d_model, d_model, n_lstm, batch_first=True,
            dropout=dropout if n_lstm > 1 else 0.0,
        )
        # GRN gate on LSTM output — learned gating of hidden states
        self.lstm_gate = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # Interpretable MHA: shared W_V → single meaningful (T×T) attention map
        self.attention = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        # Post-attention GRN fuses LSTM and attention signals
        self.post_attn = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # ── Neural Loading Decoder backend (NEW) ──────────────────────────────

        # Factor projection: compress 64-dim context to 3 latent factors.
        # Architecture mirrors Gen 1 LSTMEncoder.factor_projection.
        # Tanh final activation keeps factors in (−1, 1) — same range as
        # the MinMax-scaled inputs, improving gradient stability.
        self.factor_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),   # 64 → 32
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_factors),  # 32 → 3
            nn.Tanh(),
        )

        # One Neural Loading Decoder per forecast horizon.
        # All decoders share the same input (the 3 factors) but learn
        # different yield curve loading matrices — so the model implicitly
        # learns that Level matters more at long horizons, Slope at short, etc.
        # Architecture mirrors Gen 1 NeuralLoadingDecoder.
        # Linear final layer (no activation) — residual targets span (−∞, +∞).
        self.decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_factors, 32),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(32, n_mats),           # linear output for residuals
            )
            for _ in range(n_horizons)
        ])

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : (B, T=30, 15)  — scaled yields + scaled NS factors

        Returns
        -------
        preds       : (B, n_horizons, n_mats)  standardised residual predictions
        factors     : (B, n_factors)           latent L/S/C-like factors
        attn_map    : (B, T, T)                interpretable attention weights
        var_weights : (B, T, 15)               variable importance softmax scores
        """
        B, T, V = x.shape

        # Per-variable embedding: each scalar → d_model
        var_embeds = torch.stack(
            [self.var_proj[i](x[..., i:i+1]) for i in range(V)], dim=-2
        )  # (B, T, V, d_model)

        # Variable selection → (B, T, d_model)
        selected, var_weights = self.vsn(var_embeds)

        # LSTM + GRN gate → (B, T, d_model)
        lstm_out, _ = self.lstm(selected)
        lstm_out    = self.lstm_gate(lstm_out)

        # Interpretable self-attention + post-attn GRN → (B, T, d_model)
        attn_out, attn_map = self.attention(lstm_out)
        ctx_seq = self.post_attn(attn_out + lstm_out)

        # Collapse sequence to single context vector: last time step
        ctx = ctx_seq[:, -1, :]                # (B, d_model)

        # ── NEW: Neural Loading Decoder path ──────────────────────────────────
        factors = self.factor_proj(ctx)         # (B, n_factors=3)

        preds = torch.stack(
            [dec(factors) for dec in self.decoders], dim=1
        )                                       # (B, n_horizons, n_mats)

        return preds, factors, attn_map, var_weights


# ─────────────────────────────────────────────────────────────────────────────
# 2.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader:   DataLoader,
                name: str):
    """
    AdamW + ReduceLROnPlateau + gradient clipping + early stopping.
    Validates on the calm post-crisis window (val set).
    Returns (train_loss_history, val_loss_history).
    """
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=8, factor=0.5, min_lr=1e-5)

    best_loss, best_state, patience_ct = float("inf"), None, 0
    train_hist, val_hist = [], []

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'─'*60}")
    print(f"  Training {name}  ({n_params:,} params)")
    print(f"{'─'*60}")

    for epoch in range(1, EPOCHS + 1):

        # ── train ─────────────────────────────────────────────────────────────
        model.train()
        t_loss = 0.0
        for X, y_res, _ in train_loader:
            X, y_res = X.to(DEVICE), y_res.to(DEVICE)
            opt.zero_grad()
            pred, _, _, _ = model(X)
            loss = F.mse_loss(pred, y_res)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step()
            t_loss += loss.item() * len(X)
        t_loss /= len(train_loader.dataset)

        # ── validate ──────────────────────────────────────────────────────────
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for X, y_res, _ in val_loader:
                X, y_res = X.to(DEVICE), y_res.to(DEVICE)
                pred, _, _, _ = model(X)
                v_loss += F.mse_loss(pred, y_res).item() * len(X)
        v_loss /= len(val_loader.dataset)

        train_hist.append(t_loss)
        val_hist.append(v_loss)
        sched.step(v_loss)

        if v_loss < best_loss:
            best_loss   = v_loss
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1

        if epoch % 10 == 0 or epoch == 1:
            lr_now = opt.param_groups[0]["lr"]
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"train={t_loss:.5f}  val={v_loss:.5f}  "
                  f"lr={lr_now:.2e}  patience={patience_ct}/{PATIENCE}")

        if patience_ct >= PATIENCE:
            print(f"  Early stop at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    print(f"  Best val loss : {best_loss:.5f}")
    return train_hist, val_hist


# ─────────────────────────────────────────────────────────────────────────────
# 3.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model: nn.Module,
                   loader: DataLoader,
                   res_scs: list) -> list:
    """
    Compute RMSE per horizon in original % yield space.

    Reconstruction:
        ŷ_final[h] = DNS_forecast[h]
                   + res_scs[h].inverse_transform(pred_scaled[h])
    """
    model.eval()
    all_preds = [[] for _ in range(N_HOR)]
    all_act   = [[] for _ in range(N_HOR)]

    with torch.no_grad():
        for X, y_res_sc, dns_preds in loader:
            pred_sc, _, _, _ = model(X.to(DEVICE))
            pred_sc  = pred_sc.cpu().numpy()     # (B, 6, 12)
            dns_np   = dns_preds.numpy()          # (B, 6, 12)
            y_np     = y_res_sc.numpy()           # (B, 6, 12)

            for j in range(N_HOR):
                pred_pct = res_scs[j].inverse_transform(pred_sc[:, j, :])
                actual_r = res_scs[j].inverse_transform(y_np[:, j, :])
                all_preds[j].append(pred_pct + dns_np[:, j, :])
                all_act[j].append(actual_r   + dns_np[:, j, :])

    return [
        float(np.sqrt(np.mean((
            np.concatenate(all_preds[j]) - np.concatenate(all_act[j])
        ) ** 2)))
        for j in range(N_HOR)
    ]


def extract_factors(model: nn.Module, loader: DataLoader) -> np.ndarray:
    """Return latent factors for every test sample. Shape: (N_test, 3)."""
    model.eval()
    parts = []
    with torch.no_grad():
        for X, _, _ in loader:
            _, factors, _, _ = model(X.to(DEVICE))
            parts.append(factors.cpu().numpy())
    return np.concatenate(parts, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(train_hist: list, val_hist: list, path: str):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(train_hist, label="Train", color="#02C39A", linewidth=1.5)
    ax.plot(val_hist,   label="Val",   color="#E4185C", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (scaled residuals)")
    ax.set_title("TFT + Neural Loading Decoder — Training Curves")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_latent_factors(factors: np.ndarray, path: str):
    """
    Plot the 3 latent factors over the test set.
    If the bottleneck has learned meaningful structure, these should roughly
    align with Nelson-Siegel Level, Slope, and Curvature dynamics.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    labels = ["Factor 0 — Level-like  (β₀)",
              "Factor 1 — Slope-like  (β₁)",
              "Factor 2 — Curvature-like  (β₂)"]
    colors = ["steelblue", "darkorange", "seagreen"]

    for i, (ax, lbl, col) in enumerate(zip(axes, labels, colors)):
        ax.plot(factors[:, i], color=col, linewidth=0.8)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylabel(lbl, fontsize=9)
        ax.grid(True, alpha=0.2)

    axes[-1].set_xlabel("Test sample index")
    plt.suptitle(
        "TFT-NLD Latent Factors (test set)\n"
        "Compare with NS Level / Slope / Curvature to assess structural alignment",
        fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_attention_map(attn_map: np.ndarray, path: str):
    """
    Heatmap of the interpretable attention map for the first test sample.
    Rows = query time steps (0=oldest, 29=most recent).
    Cols = key time steps.
    High weight at (query=29, key=k) means the final prediction leans on day k.
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(attn_map, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xlabel("Key (past day, 0 = oldest)")
    ax.set_ylabel("Query (current day, 29 = most recent)")
    ax.set_title("TFT-NLD Temporal Attention Map (first test sample)", fontsize=12)
    plt.colorbar(im, ax=ax, label="Attention weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_comparison(results: dict, path: str):
    """
    Grouped bar chart of RMSE across all models and horizons.
    TFT-NLD is highlighted in teal to stand out from the crowd.
    """
    fig, ax = plt.subplots(figsize=(13, 5))
    x     = np.arange(N_HOR)
    width = 0.13
    colors = {
        "TFT-NLD (new)":      "#02C39A",
        "TFT":                "#6366f1",
        "LSTM-Attn":          "#3949AB",
        "NS-Residual (VB)":   "#1F3283",
        "Random Walk":        "#888888",
        "DNS":                "#E4185C",
    }
    for k, (name, rmses) in enumerate(results.items()):
        bars = ax.bar(
            x + k * width, rmses, width,
            label=name, color=colors.get(name, "royalblue"), alpha=0.85
        )
        # Annotate TFT-NLD bars only (to keep chart readable)
        if name == "TFT-NLD (new)":
            for bar, val in zip(bars, rmses):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        val + 0.03, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold", color="#02C39A")

    ax.set_xlabel("Forecast Horizon (days)", fontsize=11)
    ax.set_ylabel("RMSE (%)", fontsize=11)
    ax.set_title(
        "TFT + Neural Loading Decoder vs All Models — RMSE Comparison\n"
        "Sri Lanka Government Bond Yields · Test set (crisis-recovery period)",
        fontsize=12, fontweight="bold")
    ax.set_xticks(x + width * (len(results) - 1) / 2)
    ax.set_xticklabels([f"{h}d" for h in HORIZONS])
    ax.legend(framealpha=0.9, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 65)
    print("  TFT + Neural Loading Decoder  (TFT-NLD)")
    print("  Sri Lanka Government Bond Yield Curve Forecasting")
    print(f"  Device : {DEVICE}")
    print("═" * 65)

    # ── [1] Load & impute ─────────────────────────────────────────────────────
    print("\n[1] Loading data ...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    yields_imp = cubic_spline_impute(raw_data)       # (N_days, 12)  % space
    N_days     = len(yields_imp)
    tau        = np.array(maturities, dtype=np.float64)
    print(f"    {N_days} trading days  |  {dates[0].date()} → {dates[-1].date()}")

    # ── [2] Fit Nelson-Siegel model ───────────────────────────────────────────
    print("\n[2] Fitting Nelson-Siegel model ...")
    lam        = optimize_lambda(yields_imp, tau)
    ns_factors = fit_ns_factors(yields_imp, tau, lam)   # (N_days, 3)
    print(f"    λ = {lam:.4f}  (curvature peak at τ ≈ {1.0/lam:.2f}Y × 1.79)")

    # ── [3] Fit VAR(1) on training NS factors ─────────────────────────────────
    print("\n[3] Fitting VAR(1) on NS factors ...")
    max_h     = max(HORIZONS)
    N_samples = N_days - WINDOW - max_h + 1

    # Use same 80/10/10 chronological split as train_tft.py
    # so RMSE numbers are directly comparable.
    n_train = int(N_samples * TRAIN_RATIO)   # 80 % — model fitting
    n_val   = int(N_samples * 0.1)           # 10 % — calm / early-stopping
    n_test  = N_samples - n_train - n_val    # 10 % — crisis-recovery (test)

    train_factors = ns_factors[:n_train + WINDOW]
    A_var, c_var  = fit_var1(train_factors)
    print(f"    Split: {n_train} train | {n_test} test | {n_val} val")
    print(f"    VAR A diagonal: {np.diag(A_var).round(4)}")

    # ── [4] Build multi-horizon dataset ───────────────────────────────────────
    print("\n[4] Building multi-horizon dataset ...")
    X_raw, res_raw, dns_raw = prepare_multi_horizon(
        yields_imp, ns_factors, A_var, c_var, lam, tau)
    print(f"    X: {X_raw.shape}  |  residuals: {res_raw.shape}")

    # Residual scale diagnostics — sanity-check that λ is sensible
    for name, chunk in [("Train", res_raw[:n_train]),
                        ("Test",  res_raw[n_train:n_train+n_test]),
                        ("Val",   res_raw[n_train+n_test:])]:
        print(f"    [{name:5s}] mean|r| = {np.abs(chunk).mean():.4f}%  "
              f"max|r| = {np.abs(chunk).max():.4f}%")

    # ── Same train/test/val ordering as train_tft.py ──────────────────────────
    # Test  = crisis-recovery window  (chronologically first of the two holdouts)
    # Val   = calm/stable window      (used only for early stopping)
    X_tr  = X_raw[:n_train];               res_tr  = res_raw[:n_train];               dns_tr  = dns_raw[:n_train]
    X_te  = X_raw[n_train:n_train+n_test]; res_te  = res_raw[n_train:n_train+n_test]; dns_te  = dns_raw[n_train:n_train+n_test]
    X_va  = X_raw[n_train+n_test:];        res_va  = res_raw[n_train+n_test:];        dns_va  = dns_raw[n_train+n_test:]

    # Fit scalers on training data only (RobustScaler for residuals)
    y_sc, ns_sc, res_scs = fit_scalers(X_tr, res_tr)

    X_tr_sc, res_tr_sc, _ = scale_dataset(X_tr, res_tr, dns_tr, y_sc, ns_sc, res_scs)
    X_va_sc, res_va_sc, _ = scale_dataset(X_va, res_va, dns_va, y_sc, ns_sc, res_scs)
    X_te_sc, res_te_sc, _ = scale_dataset(X_te, res_te, dns_te, y_sc, ns_sc, res_scs)

    train_loader = DataLoader(
        MultiHorizonDataset(X_tr_sc, res_tr_sc, dns_tr),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader   = DataLoader(
        MultiHorizonDataset(X_va_sc, res_va_sc, dns_va),
        batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(
        MultiHorizonDataset(X_te_sc, res_te_sc, dns_te),
        batch_size=BATCH_SIZE, shuffle=False)

    # ── [5] Build & train TFT-NLD ─────────────────────────────────────────────
    print("\n[5] Training TFT-NLD ...")
    model = TFTNeuralLoadingDecoder().to(DEVICE)
    train_hist, val_hist = train_model(
        model, train_loader, val_loader, "TFT-NLD")

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "tft_nld_model.pt"))
    plot_training_curves(
        train_hist, val_hist,
        os.path.join(OUT_DIR, "training_curves.png"))

    # ── [6] Evaluate ──────────────────────────────────────────────────────────
    print("\n[6] Evaluating on test set (crisis-recovery period) ...")
    nld_rmse = evaluate_model(model, test_loader, res_scs)
    rw_rmse  = rw_rmse_multi(yields_imp, n_train, n_train + n_test)
    dns_rmse = dns_rmse_multi(
        yields_imp, ns_factors, A_var, c_var, lam, tau,
        n_train, n_train + n_test)

    # Reference RMSE from previous scripts
    # ── Update these if you re-run train_tft.py or train_ns_augmented.py ──
    nsres_rmse = [4.34, 5.02, 4.92, 5.21, 5.40, 5.94]   # NS-Residual Variant B
    tft_rmse   = [None] * N_HOR   # fill in from tft_results.json if available
    la_rmse    = [None] * N_HOR   # fill in from tft_results.json if available

    # Try to load TFT / LSTM-Attn results automatically
    tft_json = os.path.join(DATA_DIR, "model_output_tft", "tft_results.json")
    if os.path.exists(tft_json):
        with open(tft_json) as f:
            tft_data = json.load(f)
        tft_rmse = [tft_data[str(h)]["tft"]       for h in HORIZONS]
        la_rmse  = [tft_data[str(h)]["lstm_attn"] for h in HORIZONS]
        print("    Loaded TFT / LSTM-Attn results from tft_results.json ✓")

    # ── [7] Results table ─────────────────────────────────────────────────────
    print("\n" + "═" * 72)
    print(f"  {'Horizon':>8} | {'TFT-NLD':>9} | {'NS-Res VB':>10} | "
          f"{'RW':>8} | {'DNS':>8}")
    print("  " + "─" * 66)
    for j, h in enumerate(HORIZONS):
        flag = "✓" if nld_rmse[j] < rw_rmse[j] else "✗"
        print(f"  {str(h)+'d':>8} | "
              f"{nld_rmse[j]:>7.2f}%{flag} | "
              f"{nsres_rmse[j]:>8.2f}%   | "
              f"{rw_rmse[j]:>6.2f}%  | "
              f"{dns_rmse[j]:>6.2f}%")
    print("  " + "─" * 66)
    print("  ✓ = beats Random Walk   RMSE in %")
    print("═" * 72)

    # ── [8] Latent factor analysis ─────────────────────────────────────────────
    print("\n[7] Extracting latent factors from test set ...")
    factors = extract_factors(model, test_loader)   # (N_test, 3)
    print(f"  Factor 0 (Level-like)     : "
          f"{factors[:,0].mean():.4f} ± {factors[:,0].std():.4f}")
    print(f"  Factor 1 (Slope-like)     : "
          f"{factors[:,1].mean():.4f} ± {factors[:,1].std():.4f}")
    print(f"  Factor 2 (Curvature-like) : "
          f"{factors[:,2].mean():.4f} ± {factors[:,2].std():.4f}")
    plot_latent_factors(factors, os.path.join(OUT_DIR, "latent_factors.png"))

    # ── [9] Attention map + variable importance ────────────────────────────────
    print("\n[8] Extracting attention map + variable importance ...")
    model.eval()
    sample_X = test_loader.dataset[0][0].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        _, _, attn_map, var_weights = model(sample_X)

    plot_attention_map(
        attn_map[0].cpu().numpy(),
        os.path.join(OUT_DIR, "attention_map.png"))

    var_imp   = var_weights[0].mean(dim=0).cpu().numpy()   # (15,)
    var_names = (
        [f"y{m}" for m in ["3M","6M","1Y","2Y","3Y","4Y","6Y",
                            "7Y","8Y","9Y","10Y","15Y"]]
        + ["β₀(L)", "β₁(S)", "β₂(C)"]
    )
    print("\n  Variable importance (avg softmax weight across 30 time steps):")
    for name, w in sorted(zip(var_names, var_imp), key=lambda t: -t[1]):
        bar = "█" * int(w * 300)
        print(f"    {name:>8}: {w:.4f}  {bar}")

    # ── [10] Save results & comparison chart ───────────────────────────────────
    results_dict = {
        h: {
            "tft_nld":   nld_rmse[j],
            "ns_res_vb": nsres_rmse[j],
            "rw":        rw_rmse[j],
            "dns":       dns_rmse[j],
        }
        for j, h in enumerate(HORIZONS)
    }
    out_json = os.path.join(OUT_DIR, "tft_nld_results.json")
    with open(out_json, "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"\n  Results saved → {out_json}")

    # Build comparison dict — include TFT/LSTM-Attn only if available
    comparison = {"TFT-NLD (new)": nld_rmse}
    if tft_rmse[0] is not None:
        comparison["TFT"]       = tft_rmse
        comparison["LSTM-Attn"] = la_rmse
    comparison["NS-Residual (VB)"] = nsres_rmse
    comparison["Random Walk"]       = rw_rmse
    comparison["DNS"]               = dns_rmse

    plot_comparison(comparison, os.path.join(OUT_DIR, "tft_nld_comparison.png"))

    print(f"\n  All outputs → {OUT_DIR}/")
    print("  Done.")


if __name__ == "__main__":
    main()
