"""
Ablation #1 — λ vs PCA Spreads
================================
Three-way comparison to isolate what drives Variant C's underperformance:

  Config 1 (Var-B baseline)   : λ=0.4276  |  no PCA spreads  → from ns_results.json
  Config 2 (this script)      : λ=0.4276  |  + PCA spreads   → NEW training
  Config 3 (Var-C existing)   : λ~1.67    |  + PCA spreads   → from vc_results.json

If Config 2 beats Config 1:  the PCA spreads genuinely add signal.
If Config 2 ≈ Config 1:      the spreads are collinear with existing inputs.
If Config 2 beats Config 3:  the λ change is what hurt Variant C, not the spreads.

Output: model_output_pca_ablation/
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
from scipy.interpolate import CubicSpline

warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────────

DATA_DIR    = os.path.abspath(os.path.dirname(__file__))
OUTPUT_DIR  = os.path.join(DATA_DIR, "model_output_pca_ablation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_DATE        = "2010-01-01"
LAMBDA_VB         = 0.4276        # fixed from Variant B
WINDOW            = 30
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
N_MATURITIES  = len(MATURITY_ORDER)   # 9
N_FACTORS_NS  = 3
N_PCA_SPREADS = 2
N_INPUT       = N_MATURITIES + N_FACTORS_NS + N_PCA_SPREADS  # 14

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Data loading ───────────────────────────────────────────────────────────────

def load_all_data():
    csvs = [f for f in glob.glob(os.path.join(DATA_DIR, "*.csv"))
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
    return merged.values.astype(np.float32), sorted_mats, merged.index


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


# ── NS helpers ─────────────────────────────────────────────────────────────────

def ns_loadings(maturities, lam):
    tau  = np.array(maturities, dtype=float)
    exp_ = np.exp(-tau / lam)
    sl   = (1 - exp_) / (tau / lam)
    cu   = sl - exp_
    return np.column_stack([np.ones_like(tau), sl, cu])


def fit_ns_factors(clean_data, maturities, lam):
    A       = ns_loadings(maturities, lam)
    factors = np.zeros((len(clean_data), 3))
    for i, row in enumerate(clean_data):
        if np.any(np.isnan(row)):
            factors[i] = factors[i - 1] if i > 0 else np.zeros(3)
        else:
            betas, _, _, _ = np.linalg.lstsq(A, row, rcond=None)
            factors[i]     = betas
    return factors


def fit_var1(factors):
    X = np.column_stack([factors[:-1], np.ones(len(factors) - 1)])
    W, _, _, _ = np.linalg.lstsq(X, factors[1:], rcond=None)
    return W[:3, :].T, W[3, :]


def h_step_operator(A_var, c_var, horizon):
    A_h   = np.linalg.matrix_power(A_var, horizon)
    A_sum = np.zeros((3, 3))
    A_pow = np.eye(3)
    for _ in range(horizon):
        A_sum += A_pow
        A_pow  = A_pow @ A_var
    return A_h, A_sum @ c_var


# ── PCA spread features (from Dayarathne & Thayasivam 2024) ───────────────────

def compute_pca_spreads(clean_data, maturities):
    mat_idx  = {m: i for i, m in enumerate(maturities)}
    i_3m     = mat_idx[0.25]
    i_3y     = mat_idx[3.0]
    i_10y    = mat_idx[10.0]
    # PC2 proxy: 10Y − 3M (slope); PC3 proxy: 2×3Y − 3M − 10Y (curvature)
    slope  = clean_data[:, i_10y] - clean_data[:, i_3m]
    curv   = 2 * clean_data[:, i_3y] - clean_data[:, i_3m] - clean_data[:, i_10y]
    return np.column_stack([slope, curv]).astype(np.float32)


# ── Dataset ────────────────────────────────────────────────────────────────────

class AblationDataset(Dataset):
    def __init__(self, X_yield, X_ns, X_spreads, y_res, dns_pred):
        self.X_y   = torch.tensor(X_yield,   dtype=torch.float32)
        self.X_ns  = torch.tensor(X_ns,      dtype=torch.float32)
        self.X_sp  = torch.tensor(X_spreads, dtype=torch.float32)
        self.y_res = torch.tensor(y_res,     dtype=torch.float32)
        self.dns   = torch.tensor(dns_pred,  dtype=torch.float32)

    def __len__(self):
        return len(self.y_res)

    def __getitem__(self, idx):
        return self.X_y[idx], self.X_ns[idx], self.X_sp[idx], self.y_res[idx], self.dns[idx]


def prepare_data(clean, ns_factors_all, pca_spreads, maturities, lam,
                 A_var, c_var, window, horizon, train_ratio, batch_size):
    n         = len(clean)
    split_day = int(n * train_ratio)
    A_ns      = ns_loadings(maturities, lam)
    A_h, c_h  = h_step_operator(A_var, c_var, horizon)

    y_scaler  = MinMaxScaler(feature_range=(-1, 1))
    ns_scaler = StandardScaler()
    sp_scaler = StandardScaler()
    y_scaler.fit(clean[:split_day])
    ns_scaler.fit(ns_factors_all[:split_day])
    sp_scaler.fit(pca_spreads[:split_day])

    scaled_y  = y_scaler.transform(clean)
    scaled_ns = ns_scaler.transform(ns_factors_all)
    scaled_sp = sp_scaler.transform(pca_spreads)

    X_y_l, X_ns_l, X_sp_l, res_l, dns_l = [], [], [], [], []
    for i in range(n - window - horizon + 1):
        f_start  = ns_factors_all[i + window - 1]
        f_hat    = A_h @ f_start + c_h
        y_dns    = A_ns @ f_hat
        y_actual = clean[i + window + horizon - 1]
        X_y_l.append(scaled_y[i : i + window])
        X_ns_l.append(scaled_ns[i : i + window])
        X_sp_l.append(scaled_sp[i : i + window])
        res_l.append(y_actual - y_dns)
        dns_l.append(y_dns)

    X_y  = np.array(X_y_l,  dtype=np.float32)
    X_ns = np.array(X_ns_l, dtype=np.float32)
    X_sp = np.array(X_sp_l, dtype=np.float32)
    res  = np.array(res_l,  dtype=np.float32)
    dns  = np.array(dns_l,  dtype=np.float32)

    n_train = split_day - window - horizon + 1
    res_scaler = StandardScaler()
    res_scaler.fit(res[:n_train])
    res_scaled = res_scaler.transform(res)

    train_ds = AblationDataset(X_y[:n_train],  X_ns[:n_train],  X_sp[:n_train],
                               res_scaled[:n_train], dns[:n_train])
    test_ds  = AblationDataset(X_y[n_train:],  X_ns[n_train:],  X_sp[n_train:],
                               res_scaled[n_train:], dns[n_train:])
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False),
            y_scaler, res_scaler)


# ── Model ──────────────────────────────────────────────────────────────────────

class SpreadAugEncoder(nn.Module):
    def __init__(self, n_input=14, hidden=64, n_layers=2, n_latent=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_input, hidden, n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.proj = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_latent), nn.Tanh(),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.proj(out[:, -1, :])


class NeuralDecoder(nn.Module):
    def __init__(self, n_latent=3, hidden=32, n_out=9, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_latent, hidden), nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_out),
        )

    def forward(self, z):
        return self.net(z)


class VBSpreadModel(nn.Module):
    """Variant B λ + PCA spreads: input (batch, 30, 14) = 9y + 3ns + 2sp."""
    def __init__(self, n_mats=9, n_ns=3, n_sp=2,
                 hidden=64, n_layers=2, n_latent=3, dec_hidden=32, dropout=0.3):
        super().__init__()
        self.encoder = SpreadAugEncoder(n_mats + n_ns + n_sp, hidden,
                                        n_layers, n_latent, dropout)
        self.decoder = NeuralDecoder(n_latent, dec_hidden, n_mats, dropout)

    def forward(self, x_y, x_ns, x_sp):
        x  = torch.cat([x_y, x_ns, x_sp], dim=-1)
        z  = self.encoder(x)
        return self.decoder(z), z


# ── Training helpers ───────────────────────────────────────────────────────────

def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for X_y, X_ns, X_sp, y, _ in loader:
        X_y, X_ns, X_sp, y = X_y.to(DEVICE), X_ns.to(DEVICE), X_sp.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        y_hat, _ = model(X_y, X_ns, X_sp)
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
        for X_y, X_ns, X_sp, y, _ in loader:
            X_y, X_ns, X_sp, y = X_y.to(DEVICE), X_ns.to(DEVICE), X_sp.to(DEVICE), y.to(DEVICE)
            y_hat, _ = model(X_y, X_ns, X_sp)
            total += nn.functional.mse_loss(y_hat, y).item()
    return total / len(loader)


def run_training(model, train_loader, test_loader, cfg):
    model.to(DEVICE)
    opt  = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                              weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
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
            print(f"    epoch {epoch:4d}  train {tr:.6f}  test {te:.6f}  best {best_loss:.6f}")
        if patience_cnt >= cfg["patience"]:
            print(f"    early stop at epoch {epoch}")
            break

    if best_w:
        model.load_state_dict(best_w)
    return history, len(history["train"])


def compute_rmse(model, loader, res_scaler):
    model.eval()
    all_pred, all_true, all_dns = [], [], []
    with torch.no_grad():
        for X_y, X_ns, X_sp, y_res, dns in loader:
            pred, _ = model(X_y.to(DEVICE), X_ns.to(DEVICE), X_sp.to(DEVICE))
            all_pred.append(pred.cpu().numpy())
            all_true.append(y_res.numpy())
            all_dns.append(dns.numpy())
    pred_s = np.concatenate(all_pred)
    true_s = np.concatenate(all_true)
    dns    = np.concatenate(all_dns)
    pred   = res_scaler.inverse_transform(pred_s) + dns
    true   = res_scaler.inverse_transform(true_s) + dns
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def compute_rw_rmse(loader, y_scaler, res_scaler):
    all_rw, all_dns, all_true = [], [], []
    for X_y, _, _, y_res, dns in loader:
        # last yield in window → inverse-scale → residual-space
        last_yield = y_scaler.inverse_transform(X_y[:, -1, :].numpy())
        all_rw.append(last_yield)
        all_dns.append(dns.numpy())
        all_true.append(res_scaler.inverse_transform(y_res.numpy()) + dns.numpy())
    rw   = np.concatenate(all_rw)
    true = np.concatenate(all_true)
    return float(np.sqrt(np.mean((rw - true) ** 2)))


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 72)
    print("  Ablation #1 — Var-B λ (0.4276) + PCA Spreads")
    print("  Isolates whether λ change or spread features drove Var-C performance")
    print("=" * 72)

    print("\n[1] Loading data...")
    raw_data, maturities, dates = load_all_data()
    print(f"  {len(dates):,} trading days  ·  {dates[0].date()} → {dates[-1].date()}")

    clean = cubic_spline_impute(raw_data)
    n     = len(clean)
    split = int(n * TRAIN_RATIO)

    print(f"\n[2] NS factors  λ = {LAMBDA_VB} (fixed from Variant B)")
    ns_factors = fit_ns_factors(clean, maturities, LAMBDA_VB)
    A_ns       = ns_loadings(maturities, LAMBDA_VB)

    print("\n[3] VAR(1) on training NS factors")
    A_var, c_var = fit_var1(ns_factors[:split])
    print(f"  A_var diagonal: {np.diag(A_var).round(4)}")

    print("\n[4] PCA spread features  (PC2: 10Y-3M slope, PC3: 2×3Y-3M-10Y curvature)")
    pca_spreads = compute_pca_spreads(clean, maturities)
    train_slope_std = pca_spreads[:split, 0].std()
    train_curv_std  = pca_spreads[:split, 1].std()
    print(f"  Slope spread  std (train): {train_slope_std:.4f}")
    print(f"  Curv  spread  std (train): {train_curv_std:.4f}")

    # ── Per-horizon training ────────────────────────────────────────────────────
    ablation_results = []

    for horizon in FORECAST_HORIZONS:
        print(f"\n{'─' * 72}")
        print(f"  HORIZON: {horizon}d  |  input dim: {N_INPUT} (9y + 3ns + 2sp)")
        print(f"{'─' * 72}")
        cfg = HORIZON_CONFIGS[horizon]

        train_loader, test_loader, y_scaler, res_scaler = prepare_data(
            clean, ns_factors, pca_spreads, maturities, LAMBDA_VB,
            A_var, c_var, WINDOW, horizon, TRAIN_RATIO, BATCH_SIZE)

        model = VBSpreadModel(dropout=cfg["dropout"]).to(DEVICE)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Parameters: {params:,}")

        history, n_epochs = run_training(model, train_loader, test_loader, cfg)

        rmse = compute_rmse(model, test_loader, res_scaler)
        rw   = compute_rw_rmse(test_loader, y_scaler, res_scaler)

        print(f"\n  RMSE: {rmse:.4f}  |  RW: {rw:.4f}  |  Δ_RW: {rmse - rw:+.4f}")

        tag = f"h{horizon}"
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, f"model_{tag}.pt"))

        # Loss plot
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(history["train"], label="Train")
        ax.plot(history["test"],  label="Test")
        ax.set_title(f"VB-λ + PCA Spreads  —  h={horizon}d")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (scaled residuals)")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"loss_{tag}.png"), dpi=120)
        plt.close()

        ablation_results.append({
            "horizon":    horizon,
            "vb_sp_rmse": round(rmse, 4),
            "rw_rmse":    round(rw,   4),
            "epochs":     n_epochs,
            "beats_rw":   bool(rmse < rw),
        })

    # ── Save JSON ───────────────────────────────────────────────────────────────
    out_json = os.path.join(OUTPUT_DIR, "ablation_results.json")
    with open(out_json, "w") as f:
        json.dump({"config": "VB_lambda_PCA_spreads", "horizons": ablation_results}, f, indent=2)
    print(f"\nSaved: {out_json}")

    # ── Load Var-B and Var-C for 3-way comparison ───────────────────────────────
    vb_path = os.path.join(DATA_DIR, "model_output_ns", "ns_results.json")
    vc_path = os.path.join(DATA_DIR, "model_output_pca_improved", "vc_results.json")
    with open(vb_path) as f:
        vb_data = {h["horizon"]: h for h in json.load(f)["horizons"]}
    with open(vc_path) as f:
        vc_data = {h["horizon"]: h for h in json.load(f)["horizons"]}

    # ── 3-way comparison plot ───────────────────────────────────────────────────
    horizons   = FORECAST_HORIZONS
    vb_rmse    = [vb_data[h]["res_rmse"]  for h in horizons]
    vbsp_rmse  = [r["vb_sp_rmse"]         for r in ablation_results]
    vc_rmse    = [vc_data[h]["vc_rmse"]   for h in horizons]
    rw_rmse    = [r["rw_rmse"]            for r in ablation_results]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(horizons, vb_rmse,   "D-",  color="darkorchid", lw=2.5, ms=8,
            label="Config 1: Var-B  (λ=0.4276, no spreads)")
    ax.plot(horizons, vbsp_rmse, "o-",  color="steelblue",  lw=2.5, ms=8,
            label="Config 2: VB-λ + PCA spreads  [NEW]")
    ax.plot(horizons, vc_rmse,   "s--", color="tomato",     lw=2,   ms=7,
            label="Config 3: Var-C  (new λ + PCA spreads)")
    ax.plot(horizons, rw_rmse,   "^:",  color="gray",       lw=1.8, ms=7,
            label="Random Walk baseline")

    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{h}d" for h in horizons])
    ax.set_xlabel("Forecast Horizon (trading days)", fontsize=11)
    ax.set_ylabel("RMSE (%)", fontsize=11)
    ax.set_title("Ablation #1 — λ vs PCA Spreads\n"
                 "Does λ change or spread features explain Var-C underperformance?",
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ablation_comparison.png"), dpi=150)
    plt.close()
    print(f"Saved: {os.path.join(OUTPUT_DIR, 'ablation_comparison.png')}")

    # ── Summary table ───────────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("  ABLATION #1 — 3-WAY COMPARISON  (RMSE, basis points)")
    print("  Config 1: Var-B λ=0.4276  |  no spreads    [ns_results.json]")
    print("  Config 2: Var-B λ=0.4276  |  + PCA spreads [THIS RUN]")
    print("  Config 3: New λ~1.67      |  + PCA spreads [vc_results.json]")
    print("=" * 78)
    print(f"  {'H':>4}  {'Config1 (VB)':>14}  {'Config2 (VB+Sp)':>16}  "
          f"{'Config3 (VC)':>14}  {'RW':>8}  Verdict")
    print("  " + "-" * 76)
    for r, h in zip(ablation_results, horizons):
        c1   = vb_data[h]["res_rmse"]
        c2   = r["vb_sp_rmse"]
        c3   = vc_data[h]["vc_rmse"]
        rw   = r["rw_rmse"]
        # Is adding spreads at VB-λ helpful?
        sp_helps   = "✓ spreads help" if c2 < c1 else "✗ spreads hurt/neutral"
        # Is it the λ change that hurt VC?
        lam_hurts  = "λ-change hurt" if c2 < c3 else "λ ok"
        verdict = f"{sp_helps}  |  {lam_hurts}"
        print(f"  {h:>3}d  {c1:>13.4f}  {c2:>15.4f}  {c3:>13.4f}  {rw:>7.4f}  {verdict}")
    print("=" * 78)
    print(f"\nOutputs → {OUTPUT_DIR}")
    print("Done.")