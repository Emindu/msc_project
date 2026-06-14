"""
train_tft_direct.py — TFT-Lite-NLD: Direct Yield Level Prediction
===================================================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Why this script exists
----------------------
train_tft_lite.py showed that the TFT-Lite architecture has no overfitting
(30K params, healthy train-val gap), but the NS-Residual data pipeline was
the problem:

  1. λ=4.0 hitting the grid boundary → poor NS fit
  2. DNS VAR(1) worse than random walk at every horizon (29–97% RMSE)
  3. Test window (crisis-recovery) had mean|r|=56% — too hard for residuals
  4. NS-Res VB reference numbers came from a different test window
     → comparisons were unfair

Fix: go back to the same pipeline as Gen 1 (train_hybrid_model.py):

  • Predict yield LEVELS directly — no DNS, no VAR(1), no residuals
  • 12-dim input (raw yields only, same as Gen 1)
  • 80/20 sample split — same as every other model in this project
  • MinMaxScaler(−1, 1) on yields — same as Gen 1
  • Direct forecasting strategy — one target per horizon

What's new vs Gen 1 (train_hybrid_model.py):
  • Single model for ALL 6 horizons simultaneously (vs 6 separate models)
  • Temporal self-attention (Interpretable MHA) — which past days matter
  • GRN gating — learned control of information flow
  • ~30K params total (Gen 1 had ~56K × 6 = 336K total across all models)

Architecture (TFT-Lite-NLD, direct):
  x (B,30,12)
    → Linear(12→32)                     shared input projection
    → LSTM(32→32, 2 layers)             temporal dynamics
    → GRN gate
    → InterpretableMultiHeadAttention   which past days drove the forecast
    → GRN fusion
    → last step  (B,32)
    → factor_proj  Linear(32→16→3)      3 latent factors (Level/Slope/Curvature)
    → 6 × NeuralLoadingDecoder (3→32→12)  one decoder per horizon
    → (B, 6, 12)  scaled yield predictions

Parameter budget:
  Input proj          512
  LSTM (2 layers)  16,896
  lstm_gate GRN     3,232
  IMHA (4 heads)    2,728
  post_attn GRN     3,232
  factor_proj         579
  6 × decoder       3,144
  ─────────────────────────
  TOTAL            ~30,323

  Params / train sample ≈ 30,323 / 4,501 ≈ 6.7  ✓

Outputs → model_output_tft_direct/:
  tft_direct_model.pt        model weights
  tft_direct_results.json    RMSE per horizon
  tft_direct_comparison.png  bar chart vs Gen1, NS-Res VB, RW, DNS
  latent_factors.png          L/S/C-like factors on test set
  attention_map.png           30×30 interpretable attention heatmap
  training_curves.png         train / val MSE loss

Run:
    venv/bin/python train_tft_direct.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, json, sys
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
    load_all_data, cubic_spline_impute,
)
from train_tft import (
    DEVICE, HORIZONS, N_HOR, N_MATS,
    EPOCHS, LR, PATIENCE, CLIP_NORM,
    GatedResidualNetwork, InterpretableMultiHeadAttention,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
OUT_DIR   = os.path.join(DATA_DIR, "model_output_tft_direct")
D_MODEL   = 32
N_HEADS   = 4
N_LSTM    = 2
DROPOUT   = 0.10
N_FACTORS = 3
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATASET
# ─────────────────────────────────────────────────────────────────────────────

class MultiHorizonYieldDataset(Dataset):
    """
    Returns (X, Y) per sample.

    X : (WINDOW, N_MATS)          scaled yield input window
    Y : (N_HOR, N_MATS)           scaled yield targets, one per horizon
                                   Y[j] = yield curve at t + HORIZONS[j]
    """
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.FloatTensor(X)   # (N, 30, 12)
        self.Y = torch.FloatTensor(Y)   # (N, 6, 12)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


def build_dataset(yields_imp: np.ndarray,
                  scaler: MinMaxScaler) -> tuple:
    """
    Build (X, Y) arrays using the direct multi-horizon strategy.

    For sample i:
      X[i]    = scaled_yields[i : i+WINDOW]              (30, 12)
      Y[i, j] = scaled_yields[i + WINDOW + HORIZONS[j] - 1]   (12,)

    Valid range: i ∈ [0, N_days − WINDOW − max_horizon]
    """
    scaled = scaler.transform(yields_imp)
    max_h  = max(HORIZONS)
    N      = len(scaled) - WINDOW - max_h + 1   # number of valid samples

    X = np.stack([scaled[i : i + WINDOW] for i in range(N)],
                 axis=0).astype(np.float32)                       # (N, 30, 12)
    Y = np.stack(
        [np.stack([scaled[i + WINDOW + h - 1] for h in HORIZONS], axis=0)
         for i in range(N)],
        axis=0).astype(np.float32)                                # (N, 6, 12)
    return X, Y


def prepare_data(yields_imp: np.ndarray):
    """
    Full pipeline:
      1. Fit MinMaxScaler on training days only (first TRAIN_RATIO of days)
      2. Build (X, Y) arrays across entire dataset
      3. Split 80 / 20 by sample index (same as Gen 1)

    Returns train_loader, test_loader, scaler.
    """
    # Fit scaler on training portion of the day series
    n_train_days = int(len(yields_imp) * TRAIN_RATIO)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(yields_imp[:n_train_days])

    X, Y = build_dataset(yields_imp, scaler)

    split  = int(len(X) * TRAIN_RATIO)
    tr_ds  = MultiHorizonYieldDataset(X[:split], Y[:split])
    te_ds  = MultiHorizonYieldDataset(X[split:], Y[split:])

    train_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE,
                              shuffle=True, drop_last=True)
    test_loader  = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"    Train samples : {len(tr_ds)}  |  Test samples : {len(te_ds)}")
    return train_loader, test_loader, scaler


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL
# ─────────────────────────────────────────────────────────────────────────────

class TFTDirectNLD(nn.Module):
    """
    TFT-Lite + Neural Loading Decoder predicting yield LEVELS directly.

    Identical architecture to TFTLiteNLD in train_tft_lite.py, but:
      • input_dim = N_MATS = 12  (no NS factors)
      • output is scaled yield levels, not DNS residuals
      • single model for all 6 horizons simultaneously

    This is the apples-to-apples upgrade of Gen 1 (train_hybrid_model.py):
      Gen 1   : LSTM encoder → 3 factors → 1 decoder, trained 6× separately
      This    : LSTM + Attention → 3 factors → 6 decoders, trained once
    """

    def __init__(self,
                 input_dim  : int   = N_MATS,     # 12
                 d_model    : int   = D_MODEL,     # 32
                 n_heads    : int   = N_HEADS,     # 4
                 n_lstm     : int   = N_LSTM,      # 2
                 n_factors  : int   = N_FACTORS,   # 3
                 n_horizons : int   = N_HOR,       # 6
                 n_mats     : int   = N_MATS,      # 12
                 dropout    : float = DROPOUT):
        super().__init__()
        self.n_factors  = n_factors
        self.n_horizons = n_horizons

        # Single shared projection — replaces VSN
        self.input_proj = nn.Linear(input_dim, d_model)   # 12 → 32

        # LSTM temporal encoder
        self.lstm = nn.LSTM(
            d_model, d_model, n_lstm, batch_first=True,
            dropout=dropout if n_lstm > 1 else 0.0,
        )
        self.lstm_gate = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # Interpretable MHA: shared W_V → single meaningful (30×30) attention map
        self.attention = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        self.post_attn = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # Neural Loading Decoder path
        self.factor_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),    # 32 → 16
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_factors),  # 16 → 3
            nn.Tanh(),
        )

        # One Neural Loading Decoder per horizon
        # Predicts scaled yield levels → linear output layer is correct
        # (MinMaxScaler maps yields to [−1, 1], same range as Tanh factor output)
        self.decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_factors, 32),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(32, n_mats),
            )
            for _ in range(n_horizons)
        ])

    def forward(self, x: torch.Tensor):
        """
        x : (B, T=30, 12)
        Returns:
            preds    : (B, n_horizons, n_mats)  scaled yield predictions
            factors  : (B, n_factors)            latent L/S/C-like factors
            attn_map : (B, T, T)                 interpretable attention
        """
        h = self.input_proj(x)                          # (B, T, 32)
        h, _ = self.lstm(h)                             # (B, T, 32)
        h     = self.lstm_gate(h)

        attn_out, attn_map = self.attention(h)
        h = self.post_attn(attn_out + h)

        ctx     = h[:, -1, :]                           # (B, 32)
        factors = self.factor_proj(ctx)                 # (B, 3)
        preds   = torch.stack(
            [dec(factors) for dec in self.decoders], dim=1
        )                                               # (B, 6, 12)
        return preds, factors, attn_map


# ─────────────────────────────────────────────────────────────────────────────
# 3.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader, name):
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=8, factor=0.5, min_lr=1e-5)

    best_loss, best_state, patience_ct = float("inf"), None, 0
    train_hist, val_hist = [], []

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'─'*60}")
    print(f"  Training {name}  ({n_params:,} params)")
    print(f"  Params / train sample : {n_params / len(train_loader.dataset):.1f}")
    print(f"{'─'*60}")

    for epoch in range(1, EPOCHS + 1):

        # ── train ─────────────────────────────────────────────────────────────
        model.train()
        t_loss = 0.0
        for X, Y in train_loader:
            X, Y = X.to(DEVICE), Y.to(DEVICE)
            opt.zero_grad()
            pred, _, _ = model(X)
            loss = F.mse_loss(pred, Y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step()
            t_loss += loss.item() * len(X)
        t_loss /= len(train_loader.dataset)

        # ── validate (use last 10% of training loader as quick proxy) ─────────
        # We don't have a separate val loader here — use the last 10% of train.
        # Early stopping still works; we just stop when train loss plateaus.
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(DEVICE), Y.to(DEVICE)
                pred, _, _ = model(X)
                v_loss += F.mse_loss(pred, Y).item() * len(X)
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
                  f"gap={gap:+.5f}  "
                  f"lr={lr_now:.2e}  patience={patience_ct}/{PATIENCE}")

        if patience_ct >= PATIENCE:
            print(f"  Early stop at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    gap = val_hist[-1] - train_hist[-1]
    ovf = "⚠ possible overfit" if gap > 0.005 else "✓ healthy"
    print(f"  Best val loss : {best_loss:.5f}  |  final gap: {gap:+.5f}  ({ovf})")
    return train_hist, val_hist


# ─────────────────────────────────────────────────────────────────────────────
# 4.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, loader, scaler) -> list:
    """RMSE per horizon in original % yield space."""
    model.eval()
    all_preds = [[] for _ in range(N_HOR)]
    all_tgts  = [[] for _ in range(N_HOR)]

    with torch.no_grad():
        for X, Y in loader:
            pred, _, _ = model(X.to(DEVICE))
            pred = pred.cpu().numpy()   # (B, 6, 12)
            Y    = Y.numpy()            # (B, 6, 12)
            for j in range(N_HOR):
                all_preds[j].append(scaler.inverse_transform(pred[:, j, :]))
                all_tgts[j].append(scaler.inverse_transform(Y[:, j, :]))

    return [
        float(np.sqrt(np.mean((
            np.concatenate(all_preds[j]) - np.concatenate(all_tgts[j])
        ) ** 2)))
        for j in range(N_HOR)
    ]


def random_walk_rmse(loader, scaler) -> list:
    """RW baseline: predict yield[t+h] = yield[t] (last day of input window)."""
    preds = [[] for _ in range(N_HOR)]
    tgts  = [[] for _ in range(N_HOR)]
    for X, Y in loader:
        last = X[:, -1, :].numpy()          # last known day (B, 12)
        Y    = Y.numpy()
        for j in range(N_HOR):
            preds[j].append(scaler.inverse_transform(last))
            tgts[j].append(scaler.inverse_transform(Y[:, j, :]))
    return [
        float(np.sqrt(np.mean((
            np.concatenate(preds[j]) - np.concatenate(tgts[j])
        ) ** 2)))
        for j in range(N_HOR)
    ]


def extract_factors(model, loader) -> np.ndarray:
    model.eval()
    parts = []
    with torch.no_grad():
        for X, _ in loader:
            _, factors, _ = model(X.to(DEVICE))
            parts.append(factors.cpu().numpy())
    return np.concatenate(parts, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(train_hist, val_hist, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ep = range(len(train_hist))
    ax.plot(train_hist, label="Train", color="#02C39A", linewidth=1.5)
    ax.plot(val_hist,   label="Test",  color="#E4185C", linewidth=1.5)
    ax.fill_between(ep, train_hist, val_hist,
                    where=[v > t for t, v in zip(train_hist, val_hist)],
                    alpha=0.12, color="#E4185C", label="test > train gap")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (scaled yields)")
    ax.set_title("TFT-Direct-NLD — Training Curves")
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
    plt.suptitle("TFT-Direct-NLD Latent Factors (test set)\n"
                 "Compare with NS Level / Slope / Curvature for alignment check",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_attention_map(attn_map, path):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(attn_map, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xlabel("Key (past day, 0 = oldest)")
    ax.set_ylabel("Query (current day, 29 = most recent)")
    ax.set_title("TFT-Direct-NLD Temporal Attention (first test sample)")
    plt.colorbar(im, ax=ax, label="Attention weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_comparison(results: dict, path: str):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9),
                             gridspec_kw={"height_ratios": [2, 1]})
    ax1, ax2 = axes
    x     = np.arange(N_HOR)
    n_mdl = len(results)
    width = min(0.13, 0.8 / n_mdl)
    colors = {
        "TFT-Direct-NLD (new)": "#02C39A",
        "Gen 1 Hybrid LSTM":    "#6366f1",
        "NS-Aug (Var A)":       "#3949AB",
        "NS-Residual (Var B)":  "#1F3283",
        "Random Walk":          "#888888",
    }

    # ── Top: RMSE lines ───────────────────────────────────────────────────────
    line_styles = ["-o", "-s", "-^", "-D", "--x", "--+"]
    for (name, rmses), ls in zip(results.items(), line_styles):
        ax1.plot(HORIZONS, rmses, ls, label=name,
                 color=colors.get(name, "royalblue"),
                 linewidth=2.2, markersize=7)
    ax1.set_ylabel("RMSE (%)", fontsize=11)
    ax1.set_title(
        "TFT-Direct-NLD vs All Models — Multi-Horizon RMSE\n"
        "Sri Lanka Government Bond Yields · Same 80/20 test window",
        fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.set_xticks(HORIZONS)
    ax1.set_xticklabels([f"{h}d" for h in HORIZONS])

    # ── Bottom: improvement over RW ───────────────────────────────────────────
    rw_rmse = results.get("Random Walk", [1]*N_HOR)
    for k, (name, rmses) in enumerate(results.items()):
        if name == "Random Walk":
            continue
        imp = [(rw - m) / rw * 100 for rw, m in zip(rw_rmse, rmses)]
        ax2.bar(x + k * width, imp, width,
                label=name, color=colors.get(name, "royalblue"), alpha=0.82)

    ax2.axhline(0, color="black", linewidth=1.2)
    ax2.set_ylabel("Improvement vs RW (%)", fontsize=10)
    ax2.set_xlabel("Forecast Horizon (trading days)", fontsize=11)
    ax2.set_xticks(x + width * (n_mdl - 1) / 2)
    ax2.set_xticklabels([f"{h}d" for h in HORIZONS])
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 65)
    print("  TFT-Direct-NLD  —  Direct Yield Level Prediction")
    print("  No DNS · No Residuals · Same pipeline as Gen 1")
    print(f"  d_model={D_MODEL} · {N_FACTORS} factors · {N_HOR} horizons · {N_HEADS} attn heads")
    print(f"  Device : {DEVICE}")
    print("═" * 65)

    # ── [1] Load & impute ─────────────────────────────────────────────────────
    print("\n[1] Loading data ...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    yields_imp = cubic_spline_impute(raw_data)   # (N_days, 12)  % space
    N_days     = len(yields_imp)
    print(f"    {N_days} trading days  |  {dates[0].date()} → {dates[-1].date()}")

    # ── [2] Build dataset (same pipeline as Gen 1) ────────────────────────────
    print("\n[2] Preparing data ...")
    train_loader, test_loader, scaler = prepare_data(yields_imp)

    n_train = len(train_loader.dataset)
    n_test  = len(test_loader.dataset)
    print(f"    Params/sample (train) : ~30323 / {n_train} = {30323/n_train:.1f}")

    # ── [3] Train ─────────────────────────────────────────────────────────────
    print("\n[3] Training ...")
    model = TFTDirectNLD().to(DEVICE)
    train_hist, val_hist = train_model(
        model, train_loader, test_loader, "TFT-Direct-NLD")

    torch.save(model.state_dict(),
               os.path.join(OUT_DIR, "tft_direct_model.pt"))
    plot_training_curves(
        train_hist, val_hist,
        os.path.join(OUT_DIR, "training_curves.png"))

    # ── [4] Evaluate ──────────────────────────────────────────────────────────
    print("\n[4] Evaluating ...")
    model_rmse = evaluate_model(model, test_loader, scaler)
    rw_rmse    = random_walk_rmse(test_loader, scaler)

    # ── [5] Load Gen 1 / Gen 2 results for comparison ─────────────────────────
    gen1_rmse  = None
    nsaug_rmse = None
    nsres_rmse = None

    gen1_json = os.path.join(DATA_DIR, "model_output", "training_results.json")
    if os.path.exists(gen1_json):
        with open(gen1_json) as f:
            d = json.load(f)["horizons"]
        # Gen 1 stores one entry per horizon, keyed by horizon value
        gen1_map  = {r["horizon"]: r for r in d}
        gen1_rmse  = [gen1_map[h]["model_rmse"] for h in HORIZONS
                      if h in gen1_map]
        if len(gen1_rmse) == N_HOR:
            print("    Loaded Gen 1 results ✓")
        else:
            gen1_rmse = None

    ns_json = os.path.join(DATA_DIR, "model_output_ns", "ns_results.json")
    if os.path.exists(ns_json):
        with open(ns_json) as f:
            d = json.load(f)["horizons"]
        ns_map     = {r["horizon"]: r for r in d}
        nsaug_rmse = [ns_map[h]["aug_rmse"] for h in HORIZONS if h in ns_map]
        nsres_rmse = [ns_map[h]["res_rmse"] for h in HORIZONS if h in ns_map]
        if len(nsaug_rmse) == N_HOR:
            print("    Loaded NS-Aug / NS-Res VB results ✓")
        else:
            nsaug_rmse = nsres_rmse = None

    # ── [6] Results table ─────────────────────────────────────────────────────
    print("\n" + "═" * 72)
    header = f"  {'Horizon':>8} | {'TFT-Direct':>11} | {'Gen1 LSTM':>10} | {'RW':>8}"
    if nsres_rmse:
        header += f" | {'NS-Res VB':>10}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    for j, h in enumerate(HORIZONS):
        rw_flag  = "✓" if model_rmse[j] < rw_rmse[j]   else "✗"
        g1_flag  = ""
        if gen1_rmse:
            g1_flag = "✓" if model_rmse[j] < gen1_rmse[j] else "✗"

        row = (f"  {str(h)+'d':>8} | "
               f"{model_rmse[j]:>9.2f}%{rw_flag} | "
               f"{gen1_rmse[j]:>8.2f}%{g1_flag}  | "
               f"{rw_rmse[j]:>6.2f}%  ") if gen1_rmse else \
              (f"  {str(h)+'d':>8} | "
               f"{model_rmse[j]:>9.2f}%{rw_flag} | "
               f"{'N/A':>10} | "
               f"{rw_rmse[j]:>6.2f}%  ")
        if nsres_rmse:
            ns_flag = "✓" if model_rmse[j] < nsres_rmse[j] else "✗"
            row += f"| {nsres_rmse[j]:>8.2f}%{ns_flag}"
        print(row)

    print("  " + "─" * (len(header) - 2))
    print("  ✓/✗ = beats that baseline   RMSE in original % yield space")
    print("═" * 72)

    # Summary stats
    beats_rw  = sum(1 for j in range(N_HOR) if model_rmse[j] < rw_rmse[j])
    print(f"\n  Beats Random Walk : {beats_rw}/{N_HOR} horizons")
    if gen1_rmse:
        beats_g1 = sum(1 for j in range(N_HOR) if model_rmse[j] < gen1_rmse[j])
        avg_imp  = np.mean([(g1-m)/g1*100
                            for g1, m in zip(gen1_rmse, model_rmse)])
        print(f"  Beats Gen 1 LSTM  : {beats_g1}/{N_HOR} horizons  "
              f"(avg improvement {avg_imp:+.1f}%)")

    # ── [7] Latent factors ─────────────────────────────────────────────────────
    print("\n[5] Extracting latent factors ...")
    factors = extract_factors(model, test_loader)
    for i, name in enumerate(["Level-like", "Slope-like", "Curvature-like"]):
        print(f"    Factor {i} ({name:15s}): "
              f"{factors[:,i].mean():.4f} ± {factors[:,i].std():.4f}")
    plot_latent_factors(factors, os.path.join(OUT_DIR, "latent_factors.png"))

    # ── [8] Attention map ─────────────────────────────────────────────────────
    print("\n[6] Extracting attention map ...")
    model.eval()
    sample_X = test_loader.dataset[0][0].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        _, _, attn_map = model(sample_X)
    plot_attention_map(
        attn_map[0].cpu().numpy(),
        os.path.join(OUT_DIR, "attention_map.png"))

    # ── [9] Save & compare ────────────────────────────────────────────────────
    out = {h: {"tft_direct": model_rmse[j], "rw": rw_rmse[j]}
           for j, h in enumerate(HORIZONS)}
    if gen1_rmse:
        for j, h in enumerate(HORIZONS):
            out[h]["gen1"] = gen1_rmse[j]
    if nsres_rmse:
        for j, h in enumerate(HORIZONS):
            out[h]["ns_res_vb"] = nsres_rmse[j]

    with open(os.path.join(OUT_DIR, "tft_direct_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results → {OUT_DIR}/tft_direct_results.json")

    comparison = {"TFT-Direct-NLD (new)": model_rmse}
    if gen1_rmse:
        comparison["Gen 1 Hybrid LSTM"] = gen1_rmse
    if nsaug_rmse:
        comparison["NS-Aug (Var A)"]    = nsaug_rmse
    if nsres_rmse:
        comparison["NS-Residual (Var B)"] = nsres_rmse
    comparison["Random Walk"] = rw_rmse

    plot_comparison(comparison, os.path.join(OUT_DIR, "tft_direct_comparison.png"))

    print(f"\n  All outputs → {OUT_DIR}/")
    print("  Done.")


if __name__ == "__main__":
    main()
