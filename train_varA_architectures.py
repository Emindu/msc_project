"""
Variant A — Multi-Architecture Comparison
==========================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Trains 6 encoder architectures for direct yield prediction (Variant A target).
All variants share:
  • Input  : (batch, 60, 12)  — 9 MinMaxScaled yields + 3 StandardScaled NS factors
  • Latent : 3 factors via Tanh bottleneck
  • Decoder: Linear(3→32→Tanh→9)  NeuralDecoder
  • Target : actual yield at t+h  (MinMaxScaled, inverse-scaled for RMSE)
  • λ      : 0.4276  (fixed from Variant B)

Architectures:
  A-LSTM    : 2-layer LSTM → last hidden state → bottleneck
  A-GRU     : 2-layer GRU  → last hidden state → bottleneck
  A-CNN     : 3× Conv1d over time → global avg pool → bottleneck
  A-MLP     : flatten window → 3-layer dense → bottleneck
  A-CNN+GRU : Conv1d feature extractor → GRU temporal model → bottleneck
  A-Attn    : linear projection → multi-head self-attention → mean pool → bottleneck

Output → model_output_varA_arch/
"""

import os, copy, glob, json, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import CubicSpline

warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────────

DATA_DIR    = os.path.abspath(os.path.dirname(__file__))
START_DATE        = "2010-01-01"
LAMBDA_VB         = 0.4276
WINDOW            = 60

OUTPUT_DIR  = os.path.join(DATA_DIR, f"model_output_varA_arch_w{WINDOW}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
TRAIN_RATIO       = 0.80
BATCH_SIZE        = 32
FORECAST_HORIZONS = [1, 5, 10, 15, 20, 30]

HORIZON_CONFIGS = {
    1:  {"n_epochs": 150, "lr": 3e-4, "weight_decay": 1e-3,   "patience": 25, "dropout": 0.40},
    5:  {"n_epochs": 150, "lr": 3e-4, "weight_decay": 5e-4,   "patience": 25, "dropout": 0.35},
    10: {"n_epochs": 150, "lr": 4e-4, "weight_decay": 3e-4,   "patience": 25, "dropout": 0.33},
    15: {"n_epochs": 150, "lr": 4e-4, "weight_decay": 2e-4,   "patience": 25, "dropout": 0.32},
    20: {"n_epochs": 150, "lr": 5e-4, "weight_decay": 1.5e-4, "patience": 25, "dropout": 0.31},
    30: {"n_epochs": 150, "lr": 5e-4, "weight_decay": 1e-4,   "patience": 25, "dropout": 0.30},
}

MATURITY_ORDER = {
    "3-Month": 0.25, "6-Month": 0.50, "1-Year": 1.0,
    "2-Year":  2.0,  "3-Year":  3.0,  "4-Year": 4.0,
    "5-Year":  5.0,  "6-Year":  6.0,  "10-Year": 10.0,
}
N_MATURITIES = len(MATURITY_ORDER)   # 9
N_NS         = 3
N_INPUT      = N_MATURITIES + N_NS   # 12
HIDDEN       = 64
N_LATENT     = 3
DEC_HIDDEN   = 32

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ARCH_NAMES = ["A-LSTM", "A-GRU", "A-CNN", "A-MLP", "A-CNN+GRU", "A-Attn"]


# ── Data ───────────────────────────────────────────────────────────────────────

def load_all_data():
    csvs = [f for f in glob.glob(os.path.join(DATA_DIR, "*.csv"))
            if "Sri Lanka" in os.path.basename(f)]
    series = {}
    for fp in csvs:
        for label, val in MATURITY_ORDER.items():
            if label in os.path.basename(fp):
                df = pd.read_csv(fp, encoding="utf-8-sig")
                df.columns = [c.strip().strip('"') for c in df.columns]
                df["Date"]  = pd.to_datetime(df["Date"], format="%m/%d/%Y")
                df["Price"] = pd.to_numeric(
                    df["Price"].astype(str).str.replace(",", ""), errors="coerce")
                series[val] = df.set_index("Date")["Price"]
                break
    mats   = sorted(series.keys())
    merged = pd.concat([series[m] for m in mats], axis=1, join="outer")
    merged.columns = mats
    merged = merged.sort_index()[merged.index >= pd.Timestamp(START_DATE)]
    return merged.values.astype(np.float32), mats, merged.index


def cubic_spline_impute(data):
    data    = data.copy()
    mat_idx = np.arange(data.shape[1])
    for day in range(len(data)):
        row  = data[day]
        mask = ~np.isnan(row)
        if mask.sum() >= 4:
            cs = CubicSpline(mat_idx[mask], row[mask], extrapolate=True)
            data[day, ~mask] = cs(mat_idx[~mask])
        elif mask.sum() >= 2:
            data[day, ~mask] = np.interp(mat_idx[~mask], mat_idx[mask], row[mask])
        else:
            data[day] = data[day - 1] if day > 0 else np.nanmean(data, axis=0)
    return data


def ns_loadings(maturities, lam):
    tau  = np.array(maturities, dtype=float)
    exp_ = np.exp(-tau / lam)
    sl   = (1 - exp_) / (tau / lam)
    return np.column_stack([np.ones_like(tau), sl, sl - exp_])


def fit_ns_factors(clean, maturities, lam):
    A = ns_loadings(maturities, lam)
    F = np.zeros((len(clean), 3))
    for i, row in enumerate(clean):
        if np.any(np.isnan(row)):
            F[i] = F[i - 1] if i > 0 else np.zeros(3)
        else:
            F[i], _, _, _ = np.linalg.lstsq(A, row, rcond=None)
    return F


# ── Dataset ────────────────────────────────────────────────────────────────────

class VarADataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


def prepare_data(clean, ns_factors, horizon):
    n         = len(clean)
    split_day = int(n * TRAIN_RATIO)

    y_sc  = MinMaxScaler(feature_range=(-1, 1))
    ns_sc = StandardScaler()
    y_sc.fit(clean[:split_day])
    ns_sc.fit(ns_factors[:split_day])

    sy  = y_sc.transform(clean)
    sns_f = ns_sc.transform(ns_factors)
    X_combined = np.concatenate([sy, sns_f], axis=1)  # (n, 12)

    X_list, y_list = [], []
    for i in range(n - WINDOW - horizon + 1):
        X_list.append(X_combined[i : i + WINDOW])          # (30, 12)
        y_list.append(sy[i + WINDOW + horizon - 1])        # (9,) scaled target

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    split_s  = int(len(y) * TRAIN_RATIO)
    train_ds = VarADataset(X[:split_s],  y[:split_s])
    test_ds  = VarADataset(X[split_s:],  y[split_s:])

    return (DataLoader(train_ds, BATCH_SIZE, shuffle=True),
            DataLoader(test_ds,  BATCH_SIZE, shuffle=False),
            y_sc)


# ── Shared decoder ─────────────────────────────────────────────────────────────

class NeuralDecoder(nn.Module):
    def __init__(self, n_latent=N_LATENT, hidden=DEC_HIDDEN,
                 n_out=N_MATURITIES, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_latent, hidden), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def forward(self, z): return self.net(z)


# ── Encoders ───────────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(N_INPUT, HIDDEN, 2, batch_first=True,
                            dropout=dropout)
        self.proj = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN // 2), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN // 2, N_LATENT), nn.Tanh(),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.proj(out[:, -1, :])


class GRUEncoder(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.gru  = nn.GRU(N_INPUT, HIDDEN, 2, batch_first=True, dropout=dropout)
        self.proj = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN // 2), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN // 2, N_LATENT), nn.Tanh(),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.proj(out[:, -1, :])


class CNNEncoder(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        # x: (batch, 30, 12) → permute → (batch, 12, 30)
        self.conv = nn.Sequential(
            nn.Conv1d(N_INPUT, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, HIDDEN, kernel_size=3, padding=1), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(HIDDEN, HIDDEN, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN // 2), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN // 2, N_LATENT), nn.Tanh(),
        )

    def forward(self, x):
        out = self.conv(x.permute(0, 2, 1))   # (batch, HIDDEN, 30)
        return self.proj(out.mean(dim=-1))     # global avg pool → (batch, HIDDEN)


class MLPEncoder(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        flat = WINDOW * N_INPUT   # 360
        self.net = nn.Sequential(
            nn.Linear(flat, 128), nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(128, 64),  nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(64,  32),  nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(32,  N_LATENT), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x.flatten(1))


class CNNGRUEncoder(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(N_INPUT, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru  = nn.GRU(32, HIDDEN, 2, batch_first=True, dropout=dropout)
        self.proj = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN // 2), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN // 2, N_LATENT), nn.Tanh(),
        )

    def forward(self, x):
        c   = self.conv(x.permute(0, 2, 1))       # (batch, 32, 30)
        out, _ = self.gru(c.permute(0, 2, 1))     # (batch, 30, HIDDEN)
        return self.proj(out[:, -1, :])


class AttnEncoder(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.proj_in = nn.Linear(N_INPUT, 32)
        self.attn    = nn.MultiheadAttention(32, num_heads=4,
                                             dropout=dropout, batch_first=True)
        self.norm    = nn.LayerNorm(32)
        self.proj_out = nn.Sequential(
            nn.Linear(32, 16), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(16, N_LATENT), nn.Tanh(),
        )

    def forward(self, x):
        q    = self.proj_in(x)                        # (batch, 30, 32)
        attn_out, _ = self.attn(q, q, q)             # self-attention
        out  = self.norm(attn_out + q)                # residual + norm
        return self.proj_out(out.mean(dim=1))         # mean pool → latent


# ── Full model wrapper ─────────────────────────────────────────────────────────

class VarAModel(nn.Module):
    def __init__(self, encoder, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        self.decoder = NeuralDecoder(dropout=dropout)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


ENCODER_REGISTRY = {
    "A-LSTM":    LSTMEncoder,
    "A-GRU":     GRUEncoder,
    "A-CNN":     CNNEncoder,
    "A-MLP":     MLPEncoder,
    "A-CNN+GRU": CNNGRUEncoder,
    "A-Attn":    AttnEncoder,
}


# ── Training ───────────────────────────────────────────────────────────────────

def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        y_hat, _ = model(X)
        loss = nn.functional.mse_loss(y_hat, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        total += loss.item()
    return total / len(loader)


def eval_epoch(model, loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            y_hat, _ = model(X)
            total += nn.functional.mse_loss(y_hat, y).item()
    return total / len(loader)


def run_training(model, train_loader, test_loader, cfg):
    model.to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                               weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min",
                                                        factor=0.5, patience=5)
    best_loss, best_w, patience_cnt = float("inf"), None, 0
    history = {"train": [], "test": []}

    for epoch in range(1, cfg["n_epochs"] + 1):
        tr = train_epoch(model, train_loader, opt)
        te = eval_epoch(model, test_loader)
        sched.step(te)
        history["train"].append(tr)
        history["test"].append(te)
        if te < best_loss:
            best_loss, best_w, patience_cnt = te, copy.deepcopy(model.state_dict()), 0
        else:
            patience_cnt += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"      ep {epoch:4d}  tr {tr:.5f}  te {te:.5f}  best {best_loss:.5f}")
        if patience_cnt >= cfg["patience"]:
            print(f"      early stop at epoch {epoch}")
            break

    if best_w:
        model.load_state_dict(best_w)
    return history, len(history["train"])


def compute_rmse(model, loader, y_scaler):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in loader:
            y_hat, _ = model(X.to(DEVICE))
            preds.append(y_hat.cpu().numpy())
            trues.append(y.numpy())
    preds = y_scaler.inverse_transform(np.concatenate(preds))
    trues = y_scaler.inverse_transform(np.concatenate(trues))
    return float(np.sqrt(np.mean((preds - trues) ** 2)))


def compute_rw_rmse(loader, y_scaler):
    preds, trues = [], []
    for X, y in loader:
        preds.append(X[:, -1, :N_MATURITIES].numpy())  # last yield in window
        trues.append(y.numpy())
    preds = y_scaler.inverse_transform(np.concatenate(preds))
    trues = y_scaler.inverse_transform(np.concatenate(trues))
    return float(np.sqrt(np.mean((preds - trues) ** 2)))


# ── Plots ──────────────────────────────────────────────────────────────────────

def plot_rmse_comparison(results, rw_by_horizon, path):
    """Line plot: RMSE per horizon for each architecture + RW baseline."""
    horizons = FORECAST_HORIZONS
    colors   = ["darkorchid", "steelblue", "darkorange",
                "seagreen",   "tomato",    "goldenrod"]
    markers  = ["D", "o", "s", "^", "P", "X"]

    fig, ax = plt.subplots(figsize=(12, 5))
    for (arch, color, marker) in zip(ARCH_NAMES, colors, markers):
        rmse_vals = [results[arch][h]["rmse"] for h in horizons]
        ax.plot(horizons, rmse_vals, f"{marker}-", color=color,
                lw=2.2, ms=8, label=arch)

    rw_vals = [rw_by_horizon[h] for h in horizons]
    ax.plot(horizons, rw_vals, "^:", color="gray", lw=1.8, ms=7, label="Random Walk")

    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{h}d" for h in horizons])
    ax.set_xlabel("Forecast Horizon (trading days)", fontsize=11)
    ax.set_ylabel("RMSE (%)", fontsize=11)
    ax.set_title("Variant A — Architecture Comparison\n"
                 "Direct Yield Prediction  |  λ=0.4276  |  9 maturities",
                 fontsize=12)
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_heatmap(results, rw_by_horizon, path):
    """Heatmap: architectures × horizons, value = RMSE; green = beats RW."""
    horizons = FORECAST_HORIZONS
    archs    = ARCH_NAMES
    data     = np.array([[results[a][h]["rmse"] for h in horizons] for a in archs])
    rw_row   = np.array([rw_by_horizon[h] for h in horizons])

    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(data, cmap="RdYlGn_r", aspect="auto")

    # Overlay RW line values + cell values
    for i, arch in enumerate(archs):
        for j, h in enumerate(horizons):
            rmse = data[i, j]
            rw   = rw_row[j]
            txt  = f"{rmse:.3f}"
            color = "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color=color, fontweight="bold" if rmse < rw else "normal")

    ax.set_xticks(range(len(horizons)))
    ax.set_xticklabels([f"h={h}d" for h in horizons])
    ax.set_yticks(range(len(archs)))
    ax.set_yticklabels(archs)
    ax.set_title("RMSE Heatmap — Variant A Architectures  (bold = beats Random Walk)",
                 fontsize=11)
    plt.colorbar(im, ax=ax, label="RMSE (%)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_loss(history, arch, horizon, path):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(history["train"], label="Train")
    ax.plot(history["test"],  label="Test")
    ax.set_title(f"{arch}  h={horizon}d")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (scaled)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 72)
    print("  Variant A — Multi-Architecture Comparison")
    print("  Direct yield prediction  |  6 encoders  |  6 horizons")
    print("=" * 72)

    print("\n[1] Loading data...")
    raw_data, maturities, dates = load_all_data()
    print(f"  {len(dates):,} trading days  ·  {dates[0].date()} → {dates[-1].date()}")
    print(f"  Device: {DEVICE}")

    clean     = cubic_spline_impute(raw_data)
    n         = len(clean)
    split_day = int(n * TRAIN_RATIO)

    print(f"\n[2] NS factors  λ={LAMBDA_VB}")
    ns_factors = fit_ns_factors(clean, maturities, LAMBDA_VB)

    # ── Per-horizon loop ────────────────────────────────────────────────────────
    # results[arch_name][horizon] = {"rmse": float, "epochs": int, "beats_rw": bool}
    results      = {a: {} for a in ARCH_NAMES}
    rw_by_horizon = {}

    for horizon in FORECAST_HORIZONS:
        print(f"\n{'─' * 72}")
        print(f"  HORIZON: {horizon}d")
        print(f"{'─' * 72}")
        cfg = HORIZON_CONFIGS[horizon]

        train_loader, test_loader, y_scaler = prepare_data(
            clean, ns_factors, horizon)

        rw = compute_rw_rmse(test_loader, y_scaler)
        rw_by_horizon[horizon] = rw
        print(f"  Random Walk RMSE: {rw:.4f}")

        for arch_name in ARCH_NAMES:
            print(f"\n  [{arch_name}]")
            enc_cls = ENCODER_REGISTRY[arch_name]
            encoder = enc_cls(dropout=cfg["dropout"])
            model   = VarAModel(encoder, dropout=cfg["dropout"])
            params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"    Parameters: {params:,}")

            history, n_ep = run_training(model, train_loader, test_loader, cfg)
            rmse = compute_rmse(model, test_loader, y_scaler)
            beat = rmse < rw

            print(f"    RMSE: {rmse:.4f}  RW: {rw:.4f}  "
                  f"{'✓ beats RW' if beat else '✗ trails RW'}")

            results[arch_name][horizon] = {
                "rmse": round(rmse, 4),
                "epochs": n_ep,
                "beats_rw": beat,
                "params": params,
            }

            tag = f"{arch_name.lower().replace('+', '_plus_').replace('-', '_')}_h{horizon}"
            torch.save(model.state_dict(),
                       os.path.join(OUTPUT_DIR, f"model_{tag}.pt"))
            plot_loss(history, arch_name, horizon,
                      os.path.join(OUTPUT_DIR, f"loss_{tag}.png"))

    # ── Save JSON ───────────────────────────────────────────────────────────────
    out = {"rw_by_horizon": {str(k): v for k, v in rw_by_horizon.items()},
           "architectures": results}
    with open(os.path.join(OUTPUT_DIR, "varA_arch_results.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ── Plots ───────────────────────────────────────────────────────────────────
    plot_rmse_comparison(results, rw_by_horizon,
                         os.path.join(OUTPUT_DIR, "arch_comparison.png"))
    plot_heatmap(results, rw_by_horizon,
                 os.path.join(OUTPUT_DIR, "arch_heatmap.png"))

    # ── Summary table ───────────────────────────────────────────────────────────
    print("\n" + "=" * 82)
    print("  FINAL SUMMARY  (RMSE %)  — ✓ beats Random Walk")
    print("=" * 82)
    h_str = "".join(f"  {h:>5}d" for h in FORECAST_HORIZONS)
    print(f"  {'Architecture':<12}{h_str}   Wins/6")
    print("  " + "-" * 80)
    for arch in ARCH_NAMES:
        wins = sum(results[arch][h]["beats_rw"] for h in FORECAST_HORIZONS)
        row  = "".join(
            f"  {'✓' if results[arch][h]['beats_rw'] else ' '}"
            f"{results[arch][h]['rmse']:>5.3f}"
            for h in FORECAST_HORIZONS
        )
        print(f"  {arch:<12}{row}   {wins}/6")
    print("  " + "-" * 80)
    rw_row = "".join(f"  {rw_by_horizon[h]:>6.3f}" for h in FORECAST_HORIZONS)
    print(f"  {'Rnd Walk':<12}{rw_row}")
    print("=" * 82)

    # Also load Var-B for reference
    try:
        with open(os.path.join(DATA_DIR, "model_output_ns", "ns_results.json")) as f:
            vb = {h["horizon"]: h["res_rmse"] for h in json.load(f)["horizons"]}
        vb_row = "".join(f"  {vb[h]:>6.3f}" for h in FORECAST_HORIZONS)
        print(f"  {'Var-B':<12}{vb_row}   (reference — residual model)")
    except FileNotFoundError:
        pass

    print(f"\n  Outputs → {OUTPUT_DIR}")
    print("  Done.")