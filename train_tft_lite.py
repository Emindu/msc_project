"""
train_tft_lite.py — Lightweight TFT + Neural Loading Decoder
=============================================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Problem with TFT-NLD (train_tft_nld.py)
----------------------------------------
376,614 params on ~4,740 training samples → 79 params per sample.
The Variable Selection Network (VSN) alone consumed 267K params (71 %).
The VSN was built for industrial datasets with millions of samples.
For Sri Lanka's ~6,000 trading days it is severe overkill and a
significant overfitting risk regardless of dropout / early stopping.

This script (TFT-Lite-NLD)
---------------------------
Two targeted cuts:

  1. Remove the VSN.
       Replace 15 separate per-variable projections + 15 GRNs + weight GRN
       with a single  Linear(15 → 32).  We already know all 15 inputs
       matter (12 yields + 3 NS factors), so learned soft-weighting adds
       cost without benefit at this data scale.

  2. Halve d_model  64 → 32.
       Every subsequent layer (LSTM hidden, GRN widths, attention heads)
       shrinks proportionally.

What is kept from TFT-NLD (unchanged):
  • 2-layer LSTM — temporal dynamics
  • GRN gate on LSTM output — learned gating
  • Interpretable Multi-Head Attention (shared-V) — which past days matter
  • Post-attention GRN — signal fusion
  • 3-factor Neural Loading Decoder bottleneck — interpretability + regularisation
  • 6 horizon-specific Neural Loading Decoders — horizon-aware curve loadings

Parameter budget (d_model=32, no VSN):
  ┌──────────────────────────────────────────────┬──────────┐
  │ Input projection  Linear(15→32)              │      512 │
  │ LSTM(32→32, 2 layers)                        │   16,896 │
  │ lstm_gate  GRN(32→32→32)                     │    3,232 │
  │ IMHA  (d=32, 4 heads, dk=8)                  │    2,728 │
  │ post_attn  GRN(32→32→32)                     │    3,232 │
  │ factor_proj  Linear(32→16→3)                 │      579 │
  │ 6 × NeuralLoadingDecoder  Linear(3→32→12)    │    3,144 │
  ├──────────────────────────────────────────────┼──────────┤
  │ TOTAL                                        │  ~30,323 │
  └──────────────────────────────────────────────┴──────────┘

  Params / training sample ≈ 30,323 / 4,740 ≈ 6.4  ✓ (healthy range)

Data / training setup identical to train_tft.py and train_tft_nld.py:
  Train 80 % | Test 10 % (crisis-recovery) | Val 10 % (calm)
  RobustScaler on per-horizon residuals.
  Same HORIZONS = [1, 5, 10, 15, 20, 30].

Outputs → model_output_tft_lite/:
  tft_lite_model.pt         model weights
  tft_lite_results.json     RMSE per horizon
  tft_lite_comparison.png   bar chart vs all previous models
  latent_factors.png        L/S/C-like factor time series (test set)
  attention_map.png         30×30 interpretable attention heatmap
  training_curves.png       train / val MSE loss

Run:
    venv/bin/python train_tft_lite.py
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

from train_hybrid_model import (
    DATA_DIR, WINDOW, TRAIN_RATIO, BATCH_SIZE,
    load_all_data, cubic_spline_impute,
)
from train_ns_augmented import fit_var1, h_step_operator   # noqa: F401

from train_tft import (
    # runtime
    DEVICE, HORIZONS, N_HOR, N_MATS, INPUT_DIM,
    EPOCHS, LR, PATIENCE, CLIP_NORM,
    # dataset + data pipeline
    MultiHorizonDataset, prepare_multi_horizon,
    fit_scalers, scale_dataset,
    # TFT building block — GRN and IMHA are the only ones we keep
    GatedResidualNetwork, InterpretableMultiHeadAttention,
    # baseline helpers
    rw_rmse_multi, dns_rmse_multi,
)

# ── Use the stable NS utilities from train_hybrid_model ───────────────────────
# train_tft.py re-implements optimize_lambda with bounds (0.01, 1.0) which
# finds λ=0.1288 — too small, causing explosive VAR(1) coefficients (Level=5.1)
# and DNS forecasts worse than random walk at every horizon.
# train_hybrid_model uses a grid on [0.3, 4.0] which finds a sensible λ and
# produces a stable VAR with coefficients near 1 (near unit root, as expected
# for government bond yields).
from train_hybrid_model import (
    ns_loadings, optimize_lambda, fit_ns_factors,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
OUT_DIR   = os.path.join(DATA_DIR, "model_output_tft_lite")
D_MODEL   = 32      # halved from TFT-NLD's 64
N_HEADS   = 4       # dk = D_MODEL // N_HEADS = 8  (sufficient for 30-step sequences)
N_LSTM    = 2
DROPOUT   = 0.10
N_FACTORS = 3
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  MODEL
# ─────────────────────────────────────────────────────────────────────────────

class TFTLiteNLD(nn.Module):
    """
    Lightweight TFT + Neural Loading Decoder.

    Forward pass:
      x (B, 30, 15)
        → Linear(15 → 32)                  single shared input projection
        → LSTM(32→32, 2 layers)            temporal dynamics
        → GRN gate                         learned gating of hidden states
        → InterpretableMultiHeadAttention  shared-V, interpretable (30×30) map
        → GRN fusion
        → last time step  (B, 32)
        → factor_proj  Linear(32→16→3)     Tanh bottleneck  → (B, 3)
        → 6 × NeuralLoadingDecoder  (3→32→12)               → (B, 6, 12)

    ~30,323 trainable parameters.
    Params / training sample ≈ 6.4  (healthy for ~4,740 samples).
    """

    def __init__(self,
                 input_dim  : int   = INPUT_DIM,   # 15
                 d_model    : int   = D_MODEL,      # 32
                 n_heads    : int   = N_HEADS,      # 4
                 n_lstm     : int   = N_LSTM,       # 2
                 n_factors  : int   = N_FACTORS,    # 3
                 n_horizons : int   = N_HOR,        # 6
                 n_mats     : int   = N_MATS,       # 12
                 dropout    : float = DROPOUT):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_factors  = n_factors
        self.n_horizons = n_horizons

        # ── Input projection (replaces per-var projections + entire VSN) ──────
        # One shared linear: all 15 features projected jointly.
        # Simple, parameter-efficient, appropriate when all inputs are known
        # to be informative (12 yields + 3 NS factors).
        self.input_proj = nn.Linear(input_dim, d_model)   # 15 → 32

        # ── Temporal encoder ──────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            d_model, d_model, n_lstm, batch_first=True,
            dropout=dropout if n_lstm > 1 else 0.0,
        )
        # GRN gate: learns which parts of the LSTM hidden state to pass forward
        self.lstm_gate = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # ── Interpretable Multi-Head Attention ────────────────────────────────
        # Shared W_V across all heads → average attention maps → single (30×30)
        # interpretable heatmap showing which past days drove the forecast.
        self.attention = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        # Post-attention GRN: fuses LSTM signal + attention-reweighted signal
        self.post_attn = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # ── Neural Loading Decoder ────────────────────────────────────────────
        # factor_proj: compress 32-dim context to 3 latent factors.
        # Intermediate layer halved (32→16) relative to TFT-NLD (64→32)
        # to stay proportional with the reduced d_model.
        self.factor_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),    # 32 → 16
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_factors),  # 16 → 3
            nn.Tanh(),                            # bound in (−1, 1)
        )

        # One Neural Loading Decoder per horizon.
        # Decoder hidden size kept at 32 (independent of d_model) so that the
        # yield curve reconstruction capacity is the same across model sizes.
        self.decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_factors, 32),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(32, n_mats),    # linear output — residuals ∈ (−∞,+∞)
            )
            for _ in range(n_horizons)
        ])

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : (B, T=30, 15)

        Returns
        -------
        preds       : (B, n_horizons, n_mats)  standardised residual predictions
        factors     : (B, n_factors)            latent L/S/C-like factors
        attn_map    : (B, T, T)                 interpretable attention weights
        """
        # Shared input projection → (B, T, d_model)
        h = self.input_proj(x)

        # LSTM + GRN gate → (B, T, d_model)
        h, _ = self.lstm(h)
        h     = self.lstm_gate(h)

        # Interpretable self-attention + post-attn GRN → (B, T, d_model)
        attn_out, attn_map = self.attention(h)
        h = self.post_attn(attn_out + h)        # residual skip from LSTM

        # Collapse to context vector: last time step → (B, d_model)
        ctx = h[:, -1, :]

        # Factor bottleneck → (B, 3)
        factors = self.factor_proj(ctx)

        # Neural Loading Decoders → (B, n_horizons, n_mats)
        preds = torch.stack([dec(factors) for dec in self.decoders], dim=1)

        return preds, factors, attn_map


# ─────────────────────────────────────────────────────────────────────────────
# 2.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader:   DataLoader,
                name: str):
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
            pred, _, _ = model(X)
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
                pred, _, _ = model(X)
                v_loss += F.mse_loss(pred, y_res).item() * len(X)
        v_loss /= len(val_loader.dataset)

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
            lr_now = opt.param_groups[0]["lr"]
            gap    = v_loss - t_loss
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"train={t_loss:.5f}  val={v_loss:.5f}  "
                  f"gap={gap:+.5f}  "       # positive gap = overfitting signal
                  f"lr={lr_now:.2e}  patience={patience_ct}/{PATIENCE}")

        if patience_ct >= PATIENCE:
            print(f"  Early stop at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    final_gap = val_hist[-1] - train_hist[-1]
    print(f"  Best val loss : {best_loss:.5f}  |  final train-val gap: {final_gap:+.5f}")
    return train_hist, val_hist


# ─────────────────────────────────────────────────────────────────────────────
# 3.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model: nn.Module,
                   loader: DataLoader,
                   res_scs: list) -> list:
    """RMSE per horizon in original % yield space."""
    model.eval()
    all_preds = [[] for _ in range(N_HOR)]
    all_act   = [[] for _ in range(N_HOR)]

    with torch.no_grad():
        for X, y_res_sc, dns_preds in loader:
            pred_sc, _, _ = model(X.to(DEVICE))
            pred_sc  = pred_sc.cpu().numpy()
            dns_np   = dns_preds.numpy()
            y_np     = y_res_sc.numpy()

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
    model.eval()
    parts = []
    with torch.no_grad():
        for X, _, _ in loader:
            _, factors, _ = model(X.to(DEVICE))
            parts.append(factors.cpu().numpy())
    return np.concatenate(parts, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(train_hist, val_hist, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_hist, label="Train", color="#02C39A", linewidth=1.5)
    ax.plot(val_hist,   label="Val",   color="#E4185C", linewidth=1.5)
    # Shade train-val gap — useful overfitting diagnostic
    ep = range(len(train_hist))
    ax.fill_between(ep, train_hist, val_hist,
                    where=[v > t for t, v in zip(train_hist, val_hist)],
                    alpha=0.12, color="#E4185C", label="val > train (overfit gap)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (scaled residuals)")
    ax.set_title("TFT-Lite-NLD — Training Curves  (gap shaded where val > train)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_latent_factors(factors, path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for i, (ax, lbl, col) in enumerate(zip(
            axes,
            ["Factor 0 — Level-like (β₀)",
             "Factor 1 — Slope-like (β₁)",
             "Factor 2 — Curvature-like (β₂)"],
            ["steelblue", "darkorange", "seagreen"])):
        ax.plot(factors[:, i], color=col, linewidth=0.8)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylabel(lbl, fontsize=9)
        ax.grid(True, alpha=0.2)
    axes[-1].set_xlabel("Test sample index")
    plt.suptitle("TFT-Lite-NLD Latent Factors (test set)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_attention_map(attn_map, path):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(attn_map, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xlabel("Key (past day, 0 = oldest)")
    ax.set_ylabel("Query (current day, 29 = most recent)")
    ax.set_title("TFT-Lite-NLD Temporal Attention Map (first test sample)")
    plt.colorbar(im, ax=ax, label="Attention weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_comparison(results: dict, path: str):
    fig, ax = plt.subplots(figsize=(13, 5))
    x     = np.arange(N_HOR)
    n_mdl = len(results)
    width = min(0.13, 0.8 / n_mdl)
    colors = {
        "TFT-Lite-NLD (new)":  "#02C39A",
        "TFT-NLD":             "#a855f7",
        "TFT":                 "#6366f1",
        "LSTM-Attn":           "#3949AB",
        "NS-Residual (VB)":    "#1F3283",
        "Random Walk":         "#888888",
        "DNS":                 "#E4185C",
    }
    for k, (name, rmses) in enumerate(results.items()):
        bars = ax.bar(x + k * width, rmses, width,
                      label=name, color=colors.get(name, "royalblue"), alpha=0.85)
        if name == "TFT-Lite-NLD (new)":
            for bar, val in zip(bars, rmses):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        val + 0.03, f"{val:.2f}",
                        ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold", color="#02C39A")

    ax.set_xlabel("Forecast Horizon (days)", fontsize=11)
    ax.set_ylabel("RMSE (%)", fontsize=11)
    ax.set_title(
        "TFT-Lite-NLD (~30K params) vs All Models\n"
        "Sri Lanka Government Bond Yields · Test set (crisis-recovery period)",
        fontsize=12, fontweight="bold")
    ax.set_xticks(x + width * (n_mdl - 1) / 2)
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
    print("  TFT-Lite + Neural Loading Decoder  (TFT-Lite-NLD)")
    print("  ~30K params · No VSN · d_model=32")
    print(f"  Device : {DEVICE}")
    print("═" * 65)

    # ── [1] Load & impute ─────────────────────────────────────────────────────
    print("\n[1] Loading data ...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    yields_imp = cubic_spline_impute(raw_data)
    N_days     = len(yields_imp)
    tau        = np.array(maturities, dtype=np.float64)
    print(f"    {N_days} trading days  |  {dates[0].date()} → {dates[-1].date()}")

    # ── [2] Fit Nelson-Siegel ─────────────────────────────────────────────────
    print("\n[2] Fitting Nelson-Siegel model ...")
    lam        = optimize_lambda(yields_imp, tau)
    ns_factors = fit_ns_factors(yields_imp, tau, lam)
    print(f"    λ = {lam:.4f}")

    # ── [3] Fit VAR(1) ────────────────────────────────────────────────────────
    print("\n[3] Fitting VAR(1) on NS factors ...")
    max_h     = max(HORIZONS)
    N_samples = N_days - WINDOW - max_h + 1
    n_train   = int(N_samples * TRAIN_RATIO)
    n_val     = int(N_samples * 0.1)
    n_test    = N_samples - n_train - n_val

    from train_ns_augmented import fit_var1
    train_factors = ns_factors[:n_train + WINDOW]
    A_var, c_var  = fit_var1(train_factors)
    print(f"    Split — train: {n_train}  test: {n_test}  val: {n_val}")

    # ── [4] Build dataset ─────────────────────────────────────────────────────
    print("\n[4] Building multi-horizon dataset ...")
    X_raw, res_raw, dns_raw = prepare_multi_horizon(
        yields_imp, ns_factors, A_var, c_var, lam, tau)
    print(f"    X: {X_raw.shape}  |  residuals: {res_raw.shape}")

    # Residual diagnostics
    for name, chunk in [("Train", res_raw[:n_train]),
                        ("Test",  res_raw[n_train:n_train+n_test]),
                        ("Val",   res_raw[n_train+n_test:])]:
        print(f"    [{name:5s}]  mean|r|={np.abs(chunk).mean():.4f}%  "
              f"max|r|={np.abs(chunk).max():.4f}%")

    # ── Same chronological split as train_tft.py ──────────────────────────────
    X_tr  = X_raw[:n_train];                res_tr  = res_raw[:n_train];                dns_tr  = dns_raw[:n_train]
    X_te  = X_raw[n_train:n_train+n_test];  res_te  = res_raw[n_train:n_train+n_test];  dns_te  = dns_raw[n_train:n_train+n_test]
    X_va  = X_raw[n_train+n_test:];         res_va  = res_raw[n_train+n_test:];         dns_va  = dns_raw[n_train+n_test:]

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

    # ── [5] Train ─────────────────────────────────────────────────────────────
    print("\n[5] Training TFT-Lite-NLD ...")
    model = TFTLiteNLD().to(DEVICE)
    train_hist, val_hist = train_model(
        model, train_loader, val_loader, "TFT-Lite-NLD")

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "tft_lite_model.pt"))
    plot_training_curves(
        train_hist, val_hist,
        os.path.join(OUT_DIR, "training_curves.png"))

    # ── [6] Evaluate ──────────────────────────────────────────────────────────
    print("\n[6] Evaluating on test set ...")
    lite_rmse = evaluate_model(model, test_loader, res_scs)
    rw_rmse   = rw_rmse_multi(yields_imp, n_train, n_train + n_test)
    dns_rmse  = dns_rmse_multi(
        yields_imp, ns_factors, A_var, c_var, lam, tau,
        n_train, n_train + n_test)

    # Reference results from previous scripts
    nsres_rmse = [4.34, 5.02, 4.92, 5.21, 5.40, 5.94]   # NS-Residual Variant B

    # Auto-load TFT / LSTM-Attn / TFT-NLD results if available
    tft_rmse = nld_rmse = la_rmse = None
    tft_json = os.path.join(DATA_DIR, "model_output_tft", "tft_results.json")
    nld_json = os.path.join(DATA_DIR, "model_output_tft_nld", "tft_nld_results.json")

    if os.path.exists(tft_json):
        with open(tft_json) as f:
            d = json.load(f)
        tft_rmse = [d[str(h)]["tft"]       for h in HORIZONS]
        la_rmse  = [d[str(h)]["lstm_attn"] for h in HORIZONS]
        print("    Loaded TFT / LSTM-Attn results ✓")

    if os.path.exists(nld_json):
        with open(nld_json) as f:
            d = json.load(f)
        nld_rmse = [d[str(h)]["tft_nld"] for h in HORIZONS]
        print("    Loaded TFT-NLD results ✓")

    # ── [7] Results table ─────────────────────────────────────────────────────
    print("\n" + "═" * 72)
    print(f"  {'Horizon':>8} | {'TFT-Lite':>10} | {'NS-Res VB':>10} | "
          f"{'RW':>8} | {'DNS':>8}")
    print("  " + "─" * 66)
    for j, h in enumerate(HORIZONS):
        flag    = "✓" if lite_rmse[j] < rw_rmse[j] else "✗"
        vs_ns   = "✓" if lite_rmse[j] < nsres_rmse[j] else "✗"
        print(f"  {str(h)+'d':>8} | "
              f"{lite_rmse[j]:>8.2f}%{flag} | "
              f"{nsres_rmse[j]:>8.2f}%{vs_ns} | "
              f"{rw_rmse[j]:>6.2f}%  | "
              f"{dns_rmse[j]:>6.2f}%")
    print("  " + "─" * 66)
    print("  ✓/✗ vs Random Walk (first col)  |  ✓/✗ vs NS-Residual VB (second col)")
    print("═" * 72)

    # Overfitting diagnostic
    final_train = train_hist[-1]
    final_val   = val_hist[min(
        len(val_hist)-1,
        next((i for i, _ in enumerate(val_hist)), len(val_hist)-1)
    )]
    print(f"\n  Overfitting check:")
    print(f"    Final train loss : {train_hist[-1]:.5f}")
    print(f"    Final val loss   : {val_hist[-1]:.5f}")
    gap = val_hist[-1] - train_hist[-1]
    print(f"    Gap (val−train)  : {gap:+.5f}  "
          f"({'⚠ possible overfit' if gap > 0.01 else '✓ healthy'})")

    # ── [8] Latent factors ─────────────────────────────────────────────────────
    print("\n[7] Extracting latent factors ...")
    factors = extract_factors(model, test_loader)
    for i, name in enumerate(["Level-like", "Slope-like", "Curvature-like"]):
        print(f"    Factor {i} ({name:15s}): "
              f"{factors[:,i].mean():.4f} ± {factors[:,i].std():.4f}")
    plot_latent_factors(factors, os.path.join(OUT_DIR, "latent_factors.png"))

    # ── [9] Attention map ─────────────────────────────────────────────────────
    print("\n[8] Extracting attention map ...")
    model.eval()
    sample_X = test_loader.dataset[0][0].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        _, _, attn_map = model(sample_X)
    plot_attention_map(
        attn_map[0].cpu().numpy(),
        os.path.join(OUT_DIR, "attention_map.png"))

    # ── [10] Save results ─────────────────────────────────────────────────────
    out = {h: {"tft_lite": lite_rmse[j], "ns_res_vb": nsres_rmse[j],
               "rw": rw_rmse[j], "dns": dns_rmse[j]}
           for j, h in enumerate(HORIZONS)}
    with open(os.path.join(OUT_DIR, "tft_lite_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results → {OUT_DIR}/tft_lite_results.json")

    # Build comparison — include previous models if results exist
    comparison: dict = {"TFT-Lite-NLD (new)": lite_rmse}
    if nld_rmse:
        comparison["TFT-NLD"] = nld_rmse
    if tft_rmse:
        comparison["TFT"]       = tft_rmse
        comparison["LSTM-Attn"] = la_rmse
    comparison["NS-Residual (VB)"] = nsres_rmse
    comparison["Random Walk"]       = rw_rmse
    comparison["DNS"]               = dns_rmse

    plot_comparison(comparison, os.path.join(OUT_DIR, "tft_lite_comparison.png"))

    print(f"\n  All outputs → {OUT_DIR}/")
    print("  Done.")


if __name__ == "__main__":
    main()
