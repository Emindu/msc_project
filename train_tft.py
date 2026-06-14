"""
train_tft.py — Temporal Fusion Transformer for Sri Lanka Yield Curve Forecasting
=================================================================================

Two architectures, both predicting DNS residuals (NS-Residual decomposition):

  1. TFTNSResidual
       Full TFT: Variable Selection → LSTM Encoder → Interpretable Multi-Head
       Attention → 6 output heads.  ONE model → all 6 horizons simultaneously.

  2. LSTMAttnNSResidual
       Lighter upgrade: project → LSTM → standard MHA → factor projection →
       6 decoders.  Ablation between pure attention gain vs full TFT.

Key improvements over train_ns_augmented.py Variant B:
  ┌─────────────────────────────────────────────────────────────────────┐
  │  • Single model for all 6 horizons (vs 6 separate LSTM models)     │
  │  • Self-attention weights specific past days more heavily           │
  │  • TFT variable selection learns which of 15 inputs matter most    │
  │  • Interpretable attention map shows which history days drove each  │
  │    forecast — useful for identifying rate-announcement sensitivity  │
  └─────────────────────────────────────────────────────────────────────┘

Data split design (v2 — fair comparison):
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Train  80 %  — model fitting (same as NS-Res VB)                  │
  │  Test   10 %  — crisis-recovery period; SAME window as NS-Res VB   │
  │                  test set → direct RMSE comparison is valid         │
  │  Val    10 %  — calm/stable period; used only for early-stopping    │
  │                                                                     │
  │  Scaler change: RobustScaler (median/IQR) for residuals             │
  │    → 2022 crisis outliers (max|r| ~126 %) no longer inflate σ      │
  └─────────────────────────────────────────────────────────────────────┘

Usage:
    python train_tft.py

Outputs saved to model_output_tft/:
    tft_model.pt          — TFT weights
    lstm_attn_model.pt    — LSTM-Attention weights
    tft_results.json      — full RMSE comparison table
    tft_comparison.png    — 5-model RMSE chart
    attention_map.png     — TFT temporal attention heatmap (last test sample)
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS & CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
import os, json, math, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse data-loading and NS utilities from the existing project scripts
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hybrid_model import (
    DATA_DIR, WINDOW, TRAIN_RATIO, BATCH_SIZE,
    load_all_data, cubic_spline_impute,
)
from train_ns_augmented import (
    fit_var1, h_step_operator,
)

# ── Local NS utilities ────────────────────────────────────────────────────────
# We re-implement these here because the imported optimize_lambda uses a coarse
# grid that hits the upper bound (λ=4.0) when a 15Y maturity is present.
# scipy minimize_scalar with tight bounds (0.01, 1.0) finds the correct solution.
from scipy.optimize import minimize_scalar
from scipy.linalg import lstsq as sp_lstsq

def ns_loadings(tau: np.ndarray, lam: float) -> np.ndarray:
    """Nelson-Siegel loading matrix  A  (n_mats × 3) for given λ."""
    lt = lam * tau
    L  = (1.0 - np.exp(-lt)) / lt
    C  = L - np.exp(-lt)
    return np.column_stack([np.ones_like(tau), L, C])

def optimize_lambda(yields_imp: np.ndarray, tau: np.ndarray,
                    bounds: tuple = (0.01, 1.0)) -> float:
    """
    Find λ that minimises total OLS residual across all days.
    Bounds (0.01, 1.0) are appropriate for maturities in the 0.25–15Y range.
    λ = 0.08 → curvature peak at ~12Y (what the earlier experiment found).
    λ = 1.00 → curvature peak at  ~1Y (too steep for long-end data).
    """
    def sse(lam):
        if lam <= 0:
            return 1e9
        A = ns_loadings(tau, lam)
        return sum(np.sum((y - A @ sp_lstsq(A, y)[0]) ** 2)
                   for y in yields_imp)
    result = minimize_scalar(sse, bounds=bounds, method="bounded")
    return float(result.x)

def fit_ns_factors(yields_imp: np.ndarray, tau: np.ndarray,
                   lam: float) -> np.ndarray:
    """Fit OLS NS factors [β₀,β₁,β₂] for every day. Returns (N,3)."""
    A = ns_loadings(tau, lam)
    factors = np.array([sp_lstsq(A, y)[0] for y in yields_imp])
    return factors.astype(np.float32)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR   = os.path.join(DATA_DIR, "model_output_tft")
os.makedirs(OUT_DIR, exist_ok=True)

# ── TFT hyper-parameters ─────────────────────────────────────────────────────
D_MODEL   = 64      # hidden width throughout the TFT
N_HEADS   = 4       # attention heads  (D_MODEL must be divisible by N_HEADS)
N_LSTM    = 2       # stacked LSTM layers
DROPOUT   = 0.10
EPOCHS    = 150
LR        = 1e-3
PATIENCE  = 25      # early-stopping patience
CLIP_NORM = 1.0

HORIZONS  = [1, 5, 10, 15, 20, 30]   # all handled by ONE model
N_HOR     = len(HORIZONS)
N_MATS    = 12      # bond maturities
INPUT_DIM = 15      # 12 yields + 3 NS factors per time step


# ─────────────────────────────────────────────────────────────────────────────
# 1.  TFT BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────────────────────

class GatedResidualNetwork(nn.Module):
    """
    GRN — the universal building block of TFT.

    GRN(x) = LayerNorm( skip(x) + GLU( ELU( W1·x [+ W2·ctx] ) ) )

    Where GLU halves the channel dim via a sigmoid gate:
        GLU([a, b]) = a ⊙ σ(b)

    The optional `context` argument lets static features condition the GRN
    (not used here, kept for completeness).
    """

    def __init__(self, d_in: int, d_hidden: int, d_out: int,
                 dropout: float = 0.1,
                 use_context: bool = False, d_context: int = None):
        super().__init__()
        self.d_out = d_out
        self.use_context = use_context

        self.fc1   = nn.Linear(d_in, d_hidden)
        self.fc_glu= nn.Linear(d_hidden, d_out * 2)   # GLU needs 2× width
        if use_context:
            self.ctx = nn.Linear(d_context or d_in, d_hidden, bias=False)
        self.skip  = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm  = nn.LayerNorm(d_out)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None):
        h = self.fc1(x)
        if self.use_context and context is not None:
            h = h + self.ctx(context)
        h = F.elu(h)
        h = self.fc_glu(h)
        # GLU gate
        h = h[..., :self.d_out] * torch.sigmoid(h[..., self.d_out:])
        h = self.drop(h)
        return self.norm(self.skip(x) + h)


class VariableSelectionNetwork(nn.Module):
    """
    VSN — learns a soft importance weight for each of the 15 input variables.

    For each time step the network:
      1. Transforms each variable independently through its own GRN
      2. Computes a softmax weight vector from the concatenated raw inputs
      3. Returns the weighted sum (selection) + the weight vector for logging

    Input  : (B, T, n_vars, d_model)  — each var already projected to d_model
    Output : (B, T, d_model), (B, T, n_vars)
    """

    def __init__(self, n_vars: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.var_grns = nn.ModuleList([
            GatedResidualNetwork(d_model, d_model, d_model, dropout)
            for _ in range(n_vars)
        ])
        # Weight GRN takes flattened vars → n_vars softmax scores
        self.weight_grn = GatedResidualNetwork(
            n_vars * d_model, d_model, n_vars, dropout
        )

    def forward(self, x: torch.Tensor):
        # x: (B, T, V, D)
        B, T, V, D = x.shape
        xi = torch.stack(
            [self.var_grns[i](x[..., i, :]) for i in range(V)], dim=-2
        )  # (B, T, V, D)
        flat    = x.reshape(B, T, V * D)
        weights = torch.softmax(self.weight_grn(flat), dim=-1)   # (B, T, V)
        out     = (xi * weights.unsqueeze(-1)).sum(dim=-2)        # (B, T, D)
        return out, weights


class InterpretableMultiHeadAttention(nn.Module):
    """
    Interpretable MHA from the TFT paper (Lim et al., 2021).

    Key difference from standard MHA: a *shared* value projection W_V is used
    across all heads.  Averaging attention maps across heads then yields a
    single interpretable (T × T) map — one entry per past time step per
    current time step.

    Input  : (B, T, D)
    Output : (B, T, D),  attn_map (B, T, T)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_k     = d_model // n_heads
        self.n_heads = n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, self.d_k)  # shared — interpretable
        self.W_o = nn.Linear(self.d_k, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        H, dk   = self.n_heads, self.d_k

        Q = self.W_q(x).view(B, T, H, dk).transpose(1, 2)   # (B, H, T, dk)
        K = self.W_k(x).view(B, T, H, dk).transpose(1, 2)
        V = self.W_v(x)                                       # (B, T, dk) shared

        # Scaled dot-product per head
        scale = math.sqrt(dk)
        attn  = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (B, H, T, T)
        attn  = torch.softmax(attn, dim=-1)
        attn  = self.drop(attn)

        # Average across heads → interpretable map
        attn_mean = attn.mean(dim=1)                          # (B, T, T)
        out = torch.matmul(attn_mean, V)                      # (B, T, dk)
        out = self.W_o(out)                                    # (B, T, D)
        out = self.norm(x + self.drop(out))
        return out, attn_mean


# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODEL A — FULL TFT
# ─────────────────────────────────────────────────────────────────────────────

class TFTNSResidual(nn.Module):
    """
    Full Temporal Fusion Transformer predicting DNS residuals for all horizons.

    Forward pass:
      x (B,30,15) → per-variable projection → VSN → LSTM → IMHA → GRN
                  → last time-step ctx → 6 × output_head → (B,6,12)

    The model is trained on standardised residuals
        r_scaled[h] = (actual_yield[t+h] − ŷ_DNS[t+h]) / σ_h
    and at inference the prediction is un-scaled and added back to ŷ_DNS.
    """

    def __init__(self,
                 input_dim : int   = INPUT_DIM,
                 d_model   : int   = D_MODEL,
                 n_heads   : int   = N_HEADS,
                 n_lstm    : int   = N_LSTM,
                 n_horizons: int   = N_HOR,
                 n_mats    : int   = N_MATS,
                 dropout   : float = DROPOUT):
        super().__init__()
        self.n_horizons = n_horizons

        # Project each scalar input variable to d_model
        self.var_proj = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(input_dim)
        ])

        # Variable selection (learns which of 15 features matter most)
        self.vsn = VariableSelectionNetwork(input_dim, d_model, dropout)

        # Temporal encoder
        self.lstm = nn.LSTM(d_model, d_model, n_lstm, batch_first=True,
                            dropout=dropout if n_lstm > 1 else 0.0)
        self.lstm_gate = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # Temporal self-attention
        self.attention = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        self.post_attn = GatedResidualNetwork(d_model, d_model, d_model, dropout)

        # One output head per horizon: d_model → 32 → n_mats
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, n_mats),
            )
            for _ in range(n_horizons)
        ])

    def forward(self, x: torch.Tensor):
        """
        x : (B, T=30, 15)
        Returns
            preds     : (B, n_horizons, n_mats)  — standardised residuals
            attn_map  : (B, T, T)
            var_weights: (B, T, 15)
        """
        B, T, V = x.shape

        # Per-variable embedding
        var_embeds = torch.stack(
            [self.var_proj[i](x[..., i:i+1]) for i in range(V)], dim=-2
        )  # (B, T, V, d_model)

        # Variable selection
        selected, var_weights = self.vsn(var_embeds)   # (B, T, d_model)

        # LSTM with gated residual
        lstm_out, _ = self.lstm(selected)              # (B, T, d_model)
        lstm_out    = self.lstm_gate(lstm_out)

        # Self-attention with skip from LSTM
        attn_out, attn_map = self.attention(lstm_out)
        ctx_seq = self.post_attn(attn_out + lstm_out)

        # Use last time step as context vector
        ctx = ctx_seq[:, -1, :]                        # (B, d_model)

        # Multi-horizon output
        preds = torch.stack([head(ctx) for head in self.heads], dim=1)   # (B,6,12)
        return preds, attn_map, var_weights


# ─────────────────────────────────────────────────────────────────────────────
# 3.  MODEL B — LSTM + SELF-ATTENTION  (lighter ablation)
# ─────────────────────────────────────────────────────────────────────────────

class LSTMAttnNSResidual(nn.Module):
    """
    LSTM with a standard multi-head self-attention layer.

    Directly comparable to train_ns_augmented.py Variant B, but with an
    attention mechanism inserted between the LSTM encoder and the factor
    projection.  Lighter than TFT — no GRN or variable selection.

    Forward:
      x (B,30,15) → proj → LSTM → MHA+AddNorm → last step
                  → factor_proj (→3) → 6×decoder (→12) → (B,6,12)
    """

    def __init__(self,
                 input_dim : int   = INPUT_DIM,
                 d_model   : int   = D_MODEL,
                 n_heads   : int   = N_HEADS,
                 n_lstm    : int   = N_LSTM,
                 n_factors : int   = 3,
                 n_horizons: int   = N_HOR,
                 n_mats    : int   = N_MATS,
                 dropout   : float = DROPOUT):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)

        self.lstm = nn.LSTM(d_model, d_model, n_lstm, batch_first=True,
                            dropout=dropout if n_lstm > 1 else 0.0)

        # Standard PyTorch MHA (not the shared-V interpretable version)
        self.mha  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        # Compress to 3 latent factors (mirrors original architecture)
        self.factor_proj = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(32, n_factors),
            nn.Tanh(),
        )

        # One decoder per horizon (3 → 32 → 12)
        self.decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_factors, 32),
                nn.ReLU(),
                nn.Linear(32, n_mats),
            )
            for _ in range(n_horizons)
        ])

    def forward(self, x: torch.Tensor):
        """
        x : (B, 30, 15)
        Returns preds : (B, n_horizons, n_mats)
        """
        h = self.input_proj(x)                          # (B, T, D)
        h, _ = self.lstm(h)                             # (B, T, D)
        attn_out, _ = self.mha(h, h, h)
        h = self.norm(h + self.drop(attn_out))          # residual + norm
        ctx = h[:, -1, :]                               # last step (B, D)
        factors = self.factor_proj(ctx)                 # (B, 3)
        preds = torch.stack(
            [dec(factors) for dec in self.decoders], dim=1
        )  # (B, 6, 12)
        return preds


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DATASET
# ─────────────────────────────────────────────────────────────────────────────

class MultiHorizonDataset(Dataset):
    """
    Returns (X, y_res_scaled, dns_preds) per sample.

    X            : (30, 15)   scaled yields + scaled NS factors
    y_res_scaled : (6, 12)    standardised residuals for each horizon
    dns_preds    : (6, 12)    raw DNS forecasts in % space (for reconstruction)
    """

    def __init__(self,
                 X        : np.ndarray,         # (N, 30, 15)
                 y_res_sc : np.ndarray,         # (N, 6, 12)
                 dns_preds: np.ndarray):         # (N, 6, 12)
        self.X         = torch.FloatTensor(X)
        self.y_res_sc  = torch.FloatTensor(y_res_sc)
        self.dns_preds = torch.FloatTensor(dns_preds)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y_res_sc[i], self.dns_preds[i]


# ─────────────────────────────────────────────────────────────────────────────
# 5.  DATA PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

def prepare_multi_horizon(yields_imp   : np.ndarray,   # (N_days, 12)
                           ns_factors  : np.ndarray,   # (N_days, 3)
                           A_var       : np.ndarray,   # VAR(1) A matrix (3,3)
                           c_var       : np.ndarray,   # VAR(1) intercept (3,)
                           lam         : float,
                           tau         : np.ndarray):
    """
    Build the full multi-horizon sample array in one pass.

    For each window ending at day t (0-indexed):
      X[i]         = scaled [yields, NS_factors] for days t-29 … t
      dns_preds[i] = VAR(1) h-step forecasts for all 6 horizons (in % space)
      residuals[i] = actual_yield[t+h] − dns_pred  for each horizon

    Returns (X_raw, residuals_raw, dns_preds_raw) — unscaled, as numpy.
    N = N_days − WINDOW − max_horizon + 1
    """
    max_h  = max(HORIZONS)
    N_days = len(yields_imp)
    A_mat  = ns_loadings(tau, lam)   # (12, 3)

    X_list   = []
    res_list = []
    dns_list = []

    for i in range(N_days - WINDOW - max_h + 1):
        y_win  = yields_imp[i : i + WINDOW]        # (30, 12)
        ns_win = ns_factors[i : i + WINDOW]        # (30, 3)
        f_t    = ns_factors[i + WINDOW - 1]        # NS factors at end of window

        X_list.append(np.concatenate([y_win, ns_win], axis=1))  # (30, 15)

        res_h = []
        dns_h = []
        for h in HORIZONS:
            Ah, ch  = h_step_operator(A_var, c_var, h)
            f_hat   = Ah @ f_t + ch                         # (3,) predicted factors
            y_dns   = A_mat @ f_hat                         # (12,) DNS forecast %
            y_actual = yields_imp[i + WINDOW + h - 1]       # (12,) actual yield
            res_h.append(y_actual - y_dns)                  # residual
            dns_h.append(y_dns)

        res_list.append(np.array(res_h))  # (6, 12)
        dns_list.append(np.array(dns_h))  # (6, 12)

    X_raw   = np.array(X_list,   dtype=np.float32)   # (N, 30, 15)
    res_raw = np.array(res_list, dtype=np.float32)   # (N, 6, 12)
    dns_raw = np.array(dns_list, dtype=np.float32)   # (N, 6, 12)
    return X_raw, res_raw, dns_raw


def fit_scalers(X_train, res_train):
    """
    Fit MinMaxScaler on yields, StandardScaler on NS factors and residuals.
    Scalers are fit on training data only — applied to val/test.
    """
    N, T, _ = X_train.shape

    # Yield scaler: columns 0-11
    y_sc = MinMaxScaler(feature_range=(-1, 1))
    y_sc.fit(X_train[:, :, :12].reshape(-1, 12))

    # NS scaler: columns 12-14
    ns_sc = StandardScaler()
    ns_sc.fit(X_train[:, :, 12:].reshape(-1, 3))

    # Residual scalers: one per horizon, fit across all maturities jointly.
    # RobustScaler (median/IQR) is used instead of StandardScaler because the
    # 2022 rate-shock crisis produces outlier residuals (~126% max) that inflate
    # σ and push in-distribution crisis-era samples into the tails.
    res_scs = []
    for j in range(N_HOR):
        sc = RobustScaler()
        sc.fit(res_train[:, j, :])
        res_scs.append(sc)

    return y_sc, ns_sc, res_scs


def scale_dataset(X_raw, res_raw, dns_raw, y_sc, ns_sc, res_scs):
    """Apply fitted scalers to a split (train/val/test)."""
    N, T, _ = X_raw.shape

    # Scale yields and NS factors
    yields_sc = y_sc.transform(X_raw[:, :, :12].reshape(-1, 12)).reshape(N, T, 12)
    ns_sc_arr = ns_sc.transform(X_raw[:, :, 12:].reshape(-1, 3)).reshape(N, T, 3)
    X_sc = np.concatenate([yields_sc, ns_sc_arr], axis=-1)   # (N, 30, 15)

    # Scale residuals per horizon
    res_sc = np.stack([
        res_scs[j].transform(res_raw[:, j, :]) for j in range(N_HOR)
    ], axis=1)  # (N, 6, 12)

    return X_sc.astype(np.float32), res_sc.astype(np.float32), dns_raw


# ─────────────────────────────────────────────────────────────────────────────
# 6.  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader, name: str):
    """
    Train with AdamW + ReduceLROnPlateau + early stopping.
    Returns (best_val_loss, loss history).
    """
    is_tft = isinstance(model, TFTNSResidual)
    opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=8, factor=0.5, min_lr=1e-5
    )

    best_loss, best_state, patience_ct = float("inf"), None, 0
    train_hist, val_hist = [], []

    print(f"\n{'─'*60}")
    print(f"  Training {name}  ({sum(p.numel() for p in model.parameters()):,} params)")
    print(f"{'─'*60}")

    for epoch in range(1, EPOCHS + 1):
        # ── train ──
        model.train()
        t_loss = 0.0
        for X, y_res, _ in train_loader:
            X, y_res = X.to(DEVICE), y_res.to(DEVICE)
            opt.zero_grad()
            if is_tft:
                pred, _, _ = model(X)
            else:
                pred = model(X)
            loss = F.mse_loss(pred, y_res)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step()
            t_loss += loss.item() * len(X)
        t_loss /= len(train_loader.dataset)

        # ── validate ──
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for X, y_res, _ in val_loader:
                X, y_res = X.to(DEVICE), y_res.to(DEVICE)
                if is_tft:
                    pred, _, _ = model(X)
                else:
                    pred = model(X)
                v_loss += F.mse_loss(pred, y_res).item() * len(X)
        v_loss /= len(val_loader.dataset)

        train_hist.append(t_loss)
        val_hist.append(v_loss)
        sched.step(v_loss)

        if v_loss < best_loss:
            best_loss  = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1

        if epoch % 10 == 0 or epoch == 1:
            lr_now = opt.param_groups[0]["lr"]
            print(f"  Epoch {epoch:3d}/{EPOCHS}  "
                  f"train={t_loss:.5f}  val={v_loss:.5f}  "
                  f"lr={lr_now:.2e}  patience={patience_ct}/{PATIENCE}")

        if patience_ct >= PATIENCE:
            print(f"  Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    print(f"  Best val loss: {best_loss:.5f}")
    return best_loss, train_hist, val_hist


# ─────────────────────────────────────────────────────────────────────────────
# 7.  EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, loader, res_scs, is_tft: bool):
    """
    RMSE per horizon in % yield space.

    Reconstruction:
        ŷ_final = ŷ_DNS  +  res_scs[h].inverse_transform(pred_scaled)
    """
    model.eval()
    all_preds = [[] for _ in range(N_HOR)]
    all_dns   = [[] for _ in range(N_HOR)]
    all_act   = [[] for _ in range(N_HOR)]

    with torch.no_grad():
        for X, y_res_sc, dns_preds in loader:
            X = X.to(DEVICE)
            if is_tft:
                pred_sc, _, _ = model(X)
            else:
                pred_sc = model(X)
            pred_sc = pred_sc.cpu().numpy()   # (B, 6, 12)
            dns_np  = dns_preds.numpy()       # (B, 6, 12)
            y_np    = y_res_sc.numpy()        # (B, 6, 12) — standardised target

            for j in range(N_HOR):
                # Unscale predictions
                pred_pct = res_scs[j].inverse_transform(pred_sc[:, j, :])
                actual_r = res_scs[j].inverse_transform(y_np[:, j, :])
                all_preds[j].append(pred_pct + dns_np[:, j, :])  # ŷ_final
                all_act[j].append(actual_r   + dns_np[:, j, :])  # actual

    rmse_per_h = []
    for j in range(N_HOR):
        pred = np.concatenate(all_preds[j], axis=0)
        act  = np.concatenate(all_act[j],   axis=0)
        rmse_per_h.append(float(np.sqrt(np.mean((pred - act) ** 2))))
    return rmse_per_h


def rw_rmse_multi(yields_imp, split_start, split_end=None):
    """
    Random Walk baseline RMSE for each horizon over samples [split_start, split_end).
    RW predicts: y[t+h] = y[t]  (last observed yield, no change).
    split_end defaults to N (entire post-train window) if omitted.
    """
    max_h = max(HORIZONS)
    N     = len(yields_imp) - WINDOW - max_h + 1
    end   = split_end if split_end is not None else N

    rmse_per_h = []
    for h in HORIZONS:
        preds, actuals = [], []
        for i in range(split_start, end):
            last   = yields_imp[i + WINDOW - 1]
            actual = yields_imp[i + WINDOW + h - 1]
            preds.append(last)
            actuals.append(actual)
        p = np.array(preds)
        a = np.array(actuals)
        rmse_per_h.append(float(np.sqrt(np.mean((p - a) ** 2))))
    return rmse_per_h


def dns_rmse_multi(yields_imp, ns_factors, A_var, c_var, lam, tau,
                   split_start, split_end=None):
    """
    Dynamic Nelson-Siegel (VAR(1)) baseline RMSE for each horizon
    over samples [split_start, split_end).
    split_end defaults to N if omitted.
    """
    max_h = max(HORIZONS)
    N     = len(yields_imp) - WINDOW - max_h + 1
    A_mat = ns_loadings(tau, lam)
    end   = split_end if split_end is not None else N

    rmse_per_h = []
    for h in HORIZONS:
        Ah, ch = h_step_operator(A_var, c_var, h)
        preds, actuals = [], []
        for i in range(split_start, end):
            f_t    = ns_factors[i + WINDOW - 1]
            y_dns  = A_mat @ (Ah @ f_t + ch)
            actual = yields_imp[i + WINDOW + h - 1]
            preds.append(y_dns)
            actuals.append(actual)
        p = np.array(preds)
        a = np.array(actuals)
        rmse_per_h.append(float(np.sqrt(np.mean((p - a) ** 2))))
    return rmse_per_h


# ─────────────────────────────────────────────────────────────────────────────
# 8.  VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison(results: dict, out_path: str):
    """Bar chart comparing all models across horizons."""
    fig, ax = plt.subplots(figsize=(12, 5))
    x     = np.arange(N_HOR)
    width = 0.15
    colors = {
        "NS-Residual (Var B)": "#1F3283",
        "LSTM-Attn":           "#3949AB",
        "TFT":                 "#02C39A",
        "Random Walk":         "#888888",
        "DNS":                 "#E4185C",
    }
    for k, (model_name, rmses) in enumerate(results.items()):
        ax.bar(x + k * width, rmses, width,
               label=model_name, color=colors.get(model_name, "blue"), alpha=0.85)

    ax.set_xlabel("Forecast Horizon (days)")
    ax.set_ylabel("RMSE (%)")
    ax.set_title("Yield Curve Forecast RMSE — Model Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width * (len(results) - 1) / 2)
    ax.set_xticklabels([f"{h}d" for h in HORIZONS])
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved comparison chart → {out_path}")


def plot_attention(attn_map: np.ndarray, out_path: str):
    """
    Heatmap of the TFT attention map for one sample.
    Rows = query time steps (recent → bottom), Cols = key time steps (past).
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(attn_map, aspect="auto", cmap="Blues", origin="upper")
    ax.set_xlabel("Key (past day, 0=oldest)")
    ax.set_ylabel("Query (current day, 29=most recent)")
    ax.set_title("TFT Temporal Attention Map (last test sample)", fontsize=12)
    plt.colorbar(im, ax=ax, label="Attention weight")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved attention map → {out_path}")


def plot_losses(histories: dict, out_path: str):
    fig, axes = plt.subplots(1, len(histories), figsize=(5 * len(histories), 4))
    if len(histories) == 1:
        axes = [axes]
    for ax, (name, (tr, va)) in zip(axes, histories.items()):
        ax.plot(tr, label="train", color="#1F3283")
        ax.plot(va, label="val",   color="#E4185C")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE loss")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 9.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 60)
    print("  TFT / LSTM-Attention — NS-Residual Yield Curve Forecasting")
    print("  Device:", DEVICE)
    print("═" * 60)

    # ── Load & impute ─────────────────────────────────────────────────────────
    print("\n[1] Loading data ...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    yields_imp = cubic_spline_impute(raw_data)            # (N_days, 12)
    N_days     = len(yields_imp)
    tau        = np.array(maturities, dtype=np.float64)
    print(f"    {N_days} trading days  |  {dates[0].date()} → {dates[-1].date()}")

    # ── Fit NS model ──────────────────────────────────────────────────────────
    print("\n[2] Fitting Nelson-Siegel model ...")
    lam        = optimize_lambda(yields_imp, tau)
    ns_factors = fit_ns_factors(yields_imp, tau, lam)     # (N_days, 3)
    print(f"    λ = {lam:.4f}  |  NS factor matrix: {ns_factors.shape}")

    # ── Fit VAR(1) on training NS factors ────────────────────────────────────
    print("\n[3] Fitting VAR(1) on NS factors ...")
    max_h     = max(HORIZONS)
    N_samples = N_days - WINDOW - max_h + 1
    n_train   = int(N_samples * TRAIN_RATIO)
    n_val     = int(N_samples * 0.1)
    n_test    = N_samples - n_train - n_val

    # Date ranges for each split (sample index i corresponds to the window
    # ending at day  i + WINDOW - 1, and the longest forecast lands at
    # day  i + WINDOW + max_h - 1).
    def sample_date(i, offset=WINDOW - 1):
        return dates[i + offset].date()

    print(f"    Train : samples 0 … {n_train-1}  "
          f"({sample_date(0)} → {sample_date(n_train-1)})")
    print(f"    Test  : samples {n_train} … {n_train+n_test-1}  "
          f"({sample_date(n_train)} → {sample_date(n_train+n_test-1)})  ← crisis recovery")
    print(f"    Val   : samples {n_train+n_test} … {N_samples-1}  "
          f"({sample_date(n_train+n_test)} → {sample_date(N_samples-1)})  ← calm / early-stop")

    # VAR(1) fit on training factor series only
    train_factors = ns_factors[:n_train + WINDOW]
    A_var, c_var  = fit_var1(train_factors)
    print(f"    VAR A matrix:\n{np.round(A_var, 4)}")

    # ── Build multi-horizon dataset ───────────────────────────────────────────
    print("\n[4] Building multi-horizon dataset ...")
    X_raw, res_raw, dns_raw = prepare_multi_horizon(
        yields_imp, ns_factors, A_var, c_var, lam, tau
    )
    print(f"    X shape: {X_raw.shape}  |  residuals: {res_raw.shape}")

    # ── Train / Test / Val split ──────────────────────────────────────────────
    # IMPORTANT: test comes BEFORE val chronologically.
    #
    #   Train  [0 : n_train]                  — model fitting
    #   Test   [n_train : n_train+n_test]     — crisis-recovery period; kept
    #                                           identical to NS-Res Variant B
    #                                           test window for fair comparison
    #   Val    [n_train+n_test : ]            — calm / stable period; used
    #                                           only for early-stopping
    #
    # No training-data leakage: val/test are both strictly after train.
    # Using future calm data for early-stopping biases selection toward
    # generalisation rather than overfitting to the volatile test window.
    X_tr,  res_tr,  dns_tr  = (X_raw[:n_train],
                                res_raw[:n_train],
                                dns_raw[:n_train])
    X_te,  res_te,  dns_te  = (X_raw[n_train : n_train+n_test],
                                res_raw[n_train : n_train+n_test],
                                dns_raw[n_train : n_train+n_test])
    X_va,  res_va,  dns_va  = (X_raw[n_train+n_test :],
                                res_raw[n_train+n_test :],
                                dns_raw[n_train+n_test :])
    print(f"    Train {n_train} | Test {n_test} (crisis recovery) | Val {n_val} (calm)")

    # ── Residual-scale diagnostic ─────────────────────────────────────────────
    # If λ is wrong, residuals ≈ raw yield movements (huge).
    # If λ is correct, residuals should be small corrections (< 1 % on average).
    for split_name, res_chunk in [("Train", res_tr), ("Val", res_va), ("Test", res_te)]:
        abs_mean = np.abs(res_chunk).mean()
        abs_max  = np.abs(res_chunk).max()
        print(f"    [{split_name:5s}] residual  mean|r| = {abs_mean:.4f}%  "
              f"max|r| = {abs_max:.4f}%")

    # Fit scalers on training data only
    y_sc, ns_sc, res_scs = fit_scalers(X_tr, res_tr)

    # Scale all splits
    X_tr_sc, res_tr_sc, _ = scale_dataset(X_tr, res_tr, dns_tr, y_sc, ns_sc, res_scs)
    X_va_sc, res_va_sc, _ = scale_dataset(X_va, res_va, dns_va, y_sc, ns_sc, res_scs)
    X_te_sc, res_te_sc, _ = scale_dataset(X_te, res_te, dns_te, y_sc, ns_sc, res_scs)

    train_ds = MultiHorizonDataset(X_tr_sc, res_tr_sc, dns_tr)
    val_ds   = MultiHorizonDataset(X_va_sc, res_va_sc, dns_va)
    test_ds  = MultiHorizonDataset(X_te_sc, res_te_sc, dns_te)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # ── Train TFT ─────────────────────────────────────────────────────────────
    print("\n[5] Training models ...")
    tft_model = TFTNSResidual().to(DEVICE)
    _, tft_tr_h, tft_va_h = train_model(tft_model, train_loader, val_loader, "TFT-NS-Residual")
    torch.save(tft_model.state_dict(), os.path.join(OUT_DIR, "tft_model.pt"))

    # ── Train LSTM-Attn ───────────────────────────────────────────────────────
    lstm_attn_model = LSTMAttnNSResidual().to(DEVICE)
    _, la_tr_h, la_va_h = train_model(lstm_attn_model, train_loader, val_loader, "LSTM-Attn-NS-Residual")
    torch.save(lstm_attn_model.state_dict(), os.path.join(OUT_DIR, "lstm_attn_model.pt"))

    plot_losses(
        {"TFT": (tft_tr_h, tft_va_h), "LSTM-Attn": (la_tr_h, la_va_h)},
        os.path.join(OUT_DIR, "training_curves.png")
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    # Test window = [n_train : n_train+n_test] — crisis recovery period,
    # aligned with NS-Residual Variant B test window for fair RMSE comparison.
    print("\n[6] Evaluating on test set (crisis recovery period) ...")
    tft_rmse  = evaluate_model(tft_model,       test_loader, res_scs, is_tft=True)
    la_rmse   = evaluate_model(lstm_attn_model, test_loader, res_scs, is_tft=False)
    rw_rmse   = rw_rmse_multi(yields_imp, n_train, n_train + n_test)
    dns_rmse  = dns_rmse_multi(yields_imp, ns_factors, A_var, c_var, lam, tau,
                               n_train, n_train + n_test)

    # NS-Residual (Variant B) results from previous run for reference
    # Update these values if you re-run train_ns_augmented.py
    nsres_rmse = [4.34, 5.02, 4.92, 5.21, 5.40, 5.94]

    # ── Print results table ───────────────────────────────────────────────────
    print("\n" + "═" * 72)
    print(f"  {'Horizon':>8} | {'LSTM-Attn':>10} | {'TFT':>8} | "
          f"{'NS-Res VB':>10} | {'RW':>8} | {'DNS':>8}")
    print("  " + "─" * 68)
    for j, h in enumerate(HORIZONS):
        def flag(rmse, rw):
            return "✓" if rmse < rw else "✗"
        print(f"  {str(h)+'d':>8} | "
              f"{la_rmse[j]:>8.2f}%{flag(la_rmse[j], rw_rmse[j])} | "
              f"{tft_rmse[j]:>6.2f}%{flag(tft_rmse[j], rw_rmse[j])} | "
              f"{nsres_rmse[j]:>8.2f}%  | "
              f"{rw_rmse[j]:>6.2f}%  | "
              f"{dns_rmse[j]:>6.2f}%")
    print("  " + "─" * 68)
    print("  ✓ = beats Random Walk   ✗ = trails Random Walk   RMSE in %")
    print("═" * 72)

    # ── Save results JSON ──────────────────────────────────────────────────────
    results = {
        h: {
            "lstm_attn": la_rmse[j],
            "tft":       tft_rmse[j],
            "ns_res_vb": nsres_rmse[j],
            "rw":        rw_rmse[j],
            "dns":       dns_rmse[j],
        }
        for j, h in enumerate(HORIZONS)
    }
    with open(os.path.join(OUT_DIR, "tft_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {OUT_DIR}/tft_results.json")

    # ── Comparison chart ──────────────────────────────────────────────────────
    plot_comparison(
        {
            "NS-Residual (Var B)": nsres_rmse,
            "LSTM-Attn":           la_rmse,
            "TFT":                 tft_rmse,
            "Random Walk":         rw_rmse,
            "DNS":                 dns_rmse,
        },
        os.path.join(OUT_DIR, "tft_comparison.png")
    )

    # ── Attention map for last test sample ────────────────────────────────────
    print("\n[7] Extracting TFT attention map ...")
    tft_model.eval()
    sample_X = test_ds[0][0].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        _, attn_map, var_weights = tft_model(sample_X)
    attn_np = attn_map[0].cpu().numpy()   # (30, 30)
    plot_attention(attn_np, os.path.join(OUT_DIR, "attention_map.png"))

    # Print variable importance (average weight across time for first test sample)
    var_imp = var_weights[0].mean(dim=0).cpu().numpy()   # (15,)
    var_names = [f"y{m}" for m in ["3M","6M","1Y","2Y","3Y","4Y","5Y",
                                    "6Y","7Y","8Y","9Y","10Y"]] + ["β₀","β₁","β₂"]
    print("\n  TFT Variable Importance (avg softmax weight across 30 time steps):")
    ranked = sorted(zip(var_names, var_imp), key=lambda x: -x[1])
    for name, w in ranked:
        bar = "█" * int(w * 300)
        print(f"    {name:>5}: {w:.4f}  {bar}")

    print("\n  Done. All outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
