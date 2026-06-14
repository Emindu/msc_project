"""
analyse_varb.py  —  Deep Analysis of NS-Residual LSTM (Variant B)
==================================================================
Author: G E U Perera | 239169C | Dept. of CSE, University of Moratuwa

Three analyses of the best model (Var B, Gen 2):

  1. Per-maturity RMSE breakdown
       For each of the 6 forecast horizons, compute RMSE for each of the
       12 bond maturities (0.25Y → 15Y) separately.
       Visualised as a heatmap (horizon × maturity) showing improvement
       over Random Walk in %.

  2. Error distribution over time
       Daily mean absolute error over the test period (2020–2026).
       Identifies whether Var B fails uniformly or only during the 2022
       Sri Lanka sovereign debt crisis.

  3. Latent factor alignment with Nelson-Siegel
       The NSAugModel bottleneck produces 3 learned factors.
       Do they align with NS Level (β₀), Slope (β₁), Curvature (β₂)?
       Pearson correlation matrix + time-series overlay.

Outputs → model_output_ns/analysis/:
  maturity_heatmap.png         RMSE by maturity × horizon
  maturity_by_horizon.png      RMSE line charts per maturity
  error_over_time.png          daily MAE with crisis shading
  factor_correlation.png       learned factor vs NS factor scatter grid
  factor_timeseries.png        time-series of all 3 factors
  analysis_report.txt          numerical summary

Run:
    venv/bin/python analyse_varb.py
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_hybrid_model import (
    DATA_DIR, WINDOW, TRAIN_RATIO, BATCH_SIZE,
    FORECAST_HORIZONS, HORIZON_CONFIGS,
    load_all_data, cubic_spline_impute,
    ns_loadings, optimize_lambda, fit_ns_factors,
)
from train_ns_augmented import (
    NSAugModel, fit_var1, h_step_operator,
)

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR  = os.path.join(DATA_DIR, "model_output_ns")
OUT_DIR    = os.path.join(MODEL_DIR, "analysis")
os.makedirs(OUT_DIR, exist_ok=True)

N_MATS      = 12
N_FACTORS   = 3
BATCH_INF   = 256    # batch size for inference only


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA PREPARATION  (mirrors train_ns_augmented.py Var B pipeline)
# ─────────────────────────────────────────────────────────────────────────────

def build_residual_arrays(clean, ns_factors_all, horizon,
                           yield_scaler, ns_scaler,
                           A_var, c_var, maturities, lam):
    """
    Return raw numpy arrays for ALL samples (train + test).
    No DataLoader — we need date alignment.

    Returns:
      X_y_all   : (N, WINDOW, 12)  scaled yield inputs
      X_ns_all  : (N, WINDOW,  3)  scaled NS factor inputs
      res_all   : (N, 12)          residuals in % space  (unscaled)
      dns_all   : (N, 12)          DNS h-step forecast in % space
      split_s   : int              index where test begins
    """
    n = len(clean)
    scaled_y  = yield_scaler.transform(clean)
    scaled_ns = ns_scaler.transform(ns_factors_all)

    A_h, c_h = h_step_operator(A_var, c_var, horizon)
    A_ns     = ns_loadings(maturities, lam)    # (12, 3)

    X_y_list, X_ns_list, res_list, dns_list = [], [], [], []
    for i in range(n - WINDOW - horizon + 1):
        f_start  = ns_factors_all[i + WINDOW - 1]
        f_hat    = A_h @ f_start + c_h
        y_dns    = A_ns @ f_hat
        y_actual = clean[i + WINDOW + horizon - 1]
        residual = y_actual - y_dns

        X_y_list.append(scaled_y[i : i + WINDOW])
        X_ns_list.append(scaled_ns[i : i + WINDOW])
        res_list.append(residual)
        dns_list.append(y_dns)

    X_y_all = np.array(X_y_list,  dtype=np.float32)
    X_ns_all = np.array(X_ns_list, dtype=np.float32)
    res_all  = np.array(res_list,  dtype=np.float32)   # % space, unscaled
    dns_all  = np.array(dns_list,  dtype=np.float32)   # % space

    split_s  = int(len(res_all) * TRAIN_RATIO)
    return X_y_all, X_ns_all, res_all, dns_all, split_s


def load_varb_model(horizon, dropout):
    """Load saved Var B weights for a given horizon."""
    path  = os.path.join(MODEL_DIR, f"model_res_h{horizon}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            f"Run train_ns_augmented.py first.")
    model = NSAugModel(
        n_maturities=N_MATS, n_factors_ns=N_FACTORS,
        lstm_hidden=64, lstm_layers=2, n_latent=3,
        decoder_hidden=32, dropout=dropout)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def infer(model, X_y, X_ns):
    """
    Run batched inference on numpy arrays.
    Returns: res_pred_scaled (N, 12), factors (N, 3)
    """
    N = len(X_y)
    all_pred, all_fac = [], []
    with torch.no_grad():
        for start in range(0, N, BATCH_INF):
            end   = min(start + BATCH_INF, N)
            y_t   = torch.FloatTensor(X_y[start:end]).to(DEVICE)
            ns_t  = torch.FloatTensor(X_ns[start:end]).to(DEVICE)
            out, fac = model(y_t, ns_t)
            all_pred.append(out.cpu().numpy())
            all_fac.append(fac.cpu().numpy())
    return np.concatenate(all_pred, axis=0), np.concatenate(all_fac, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  ANALYSIS 1 — PER-MATURITY RMSE
# ─────────────────────────────────────────────────────────────────────────────

def per_maturity_rmse(pred_yields, true_yields, rw_yields):
    """
    pred_yields, true_yields, rw_yields : (N_test, 12)
    Returns: model_rmse (12,), rw_rmse (12,)
    """
    model_rmse = np.sqrt(np.mean((pred_yields - true_yields) ** 2, axis=0))
    rw_rmse    = np.sqrt(np.mean((rw_yields   - true_yields) ** 2, axis=0))
    return model_rmse, rw_rmse


def plot_maturity_heatmap(rmse_matrix, rw_matrix, maturities, path):
    """
    Heatmap: rows = horizons, cols = maturities.
    Cell value = (model_rmse - rw_rmse) / rw_rmse * 100
    Green = beats RW, Red = trails RW.
    """
    improvement = (rw_matrix - rmse_matrix) / rw_matrix * 100  # + = better

    fig, axes = plt.subplots(1, 2, figsize=(18, 4),
                             gridspec_kw={"width_ratios": [2, 1]})

    # ── Left: improvement heatmap ─────────────────────────────────────────
    ax = axes[0]
    vmax = max(abs(improvement.min()), abs(improvement.max()))
    im = ax.imshow(improvement, cmap="RdYlGn", aspect="auto",
                   vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, label="Improvement vs RW (%)")
    ax.set_xticks(range(N_MATS))
    ax.set_xticklabels([f"{m}Y" for m in maturities], rotation=45, ha="right")
    ax.set_yticks(range(len(FORECAST_HORIZONS)))
    ax.set_yticklabels([f"h={h}d" for h in FORECAST_HORIZONS])
    ax.set_title("Var B: Improvement vs Random Walk by Maturity & Horizon\n"
                 "Green = beats RW, Red = trails RW", fontweight="bold")

    # Annotate cells
    for i, h in enumerate(FORECAST_HORIZONS):
        for j in range(N_MATS):
            v = improvement[i, j]
            ax.text(j, i, f"{v:+.1f}%", ha="center", va="center",
                    fontsize=7.5, color="black", fontweight="bold")

    # ── Right: mean improvement per maturity (bar) ───────────────────────
    ax2 = axes[1]
    mean_imp = improvement.mean(axis=0)
    colors = ["seagreen" if v > 0 else "tomato" for v in mean_imp]
    ax2.barh(range(N_MATS), mean_imp, color=colors, alpha=0.85)
    ax2.axvline(0, color="black", linewidth=1.2)
    ax2.set_yticks(range(N_MATS))
    ax2.set_yticklabels([f"{m}Y" for m in maturities])
    ax2.set_xlabel("Mean Improvement vs RW (%) across all horizons")
    ax2.set_title("Average across horizons")
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("NS-Residual LSTM (Var B) — Per-Maturity Forecasting Performance",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_maturity_lines(rmse_matrix, rw_matrix, maturities, path):
    """
    One line per maturity, showing RMSE vs horizon.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=False)

    cmap = plt.cm.get_cmap("tab20", N_MATS)
    xticks = list(range(len(FORECAST_HORIZONS)))
    xlabels = [f"{h}d" for h in FORECAST_HORIZONS]

    for j, mat in enumerate(maturities):
        c = cmap(j)
        axes[0].plot(xticks, rmse_matrix[:, j], marker="o",
                     color=c, linewidth=1.8, label=f"{mat}Y")
        axes[1].plot(xticks, rw_matrix[:, j], marker="s",
                     color=c, linewidth=1.8, linestyle="--")

    for ax, title in zip(axes, ["Var B RMSE (%)", "Random Walk RMSE (%)"]):
        ax.set_xticks(xticks); ax.set_xticklabels(xlabels)
        ax.set_xlabel("Forecast Horizon")
        ax.set_ylabel("RMSE (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.3)

    axes[0].legend(loc="upper left", fontsize=7.5, ncol=2,
                   title="Maturity", title_fontsize=8)
    fig.suptitle("RMSE by Maturity — Var B vs Random Walk",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  ANALYSIS 2 — ERROR OVER TIME
# ─────────────────────────────────────────────────────────────────────────────

def error_over_time(pred_yields, true_yields, rw_yields, target_dates):
    """
    Daily Mean Absolute Error (averaged across 12 maturities).
    Returns: dates, model_mae (N,), rw_mae (N,)
    """
    model_mae = np.mean(np.abs(pred_yields - true_yields), axis=1)
    rw_mae    = np.mean(np.abs(rw_yields   - true_yields), axis=1)
    return target_dates, model_mae, rw_mae


def smooth(arr, window=20):
    """Simple rolling mean."""
    out = np.full_like(arr, np.nan)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = arr[start:i+1].mean()
    return out


def plot_error_over_time(dates_h1, mae_h1, rw_h1,
                         dates_h5, mae_h5, rw_h5, path):
    """
    Two panels: h=1d and h=5d.
    Shows daily MAE + 20-day rolling average for model and RW.
    Shades the 2022 Sri Lanka crisis and COVID-19 shock periods.
    """
    import datetime
    crisis_periods = [
        ("COVID-19 shock",      "2020-03-01", "2020-09-30", "#FFA07A", 0.20),
        ("LK sovereign crisis", "2022-01-01", "2023-06-30", "#FF6B6B", 0.25),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=False)

    for ax, dates, mae, rw, label in [
        (axes[0], dates_h1, mae_h1, rw_h1, "h = 1-day"),
        (axes[1], dates_h5, mae_h5, rw_h5, "h = 5-day"),
    ]:
        # Raw MAE (faint)
        ax.plot(dates, mae, color="steelblue", alpha=0.25, linewidth=0.6)
        ax.plot(dates, rw,  color="darkorange", alpha=0.20, linewidth=0.6)

        # Rolling average
        ax.plot(dates, smooth(mae), color="steelblue",  linewidth=2.0,
                label="Var B LSTM (20-day avg)")
        ax.plot(dates, smooth(rw),  color="darkorange", linewidth=2.0,
                linestyle="--", label="Random Walk (20-day avg)")

        # Crisis shading
        for name, start, end, color, alpha in crisis_periods:
            s = datetime.datetime.strptime(start, "%Y-%m-%d")
            e = datetime.datetime.strptime(end,   "%Y-%m-%d")
            ax.axvspan(s, e, alpha=alpha, color=color, label=name)

        ax.set_ylabel("Mean Absolute Error (%)", fontsize=10)
        ax.set_title(f"Var B — Daily Forecast Error Over Time  [{label}]",
                     fontweight="bold")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha="right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  ANALYSIS 3 — LATENT FACTOR ALIGNMENT
# ─────────────────────────────────────────────────────────────────────────────

def factor_alignment(learned_factors, ns_factors_at_window_end,
                     factor_dates):
    """
    Compare 3 learned factors with NS Level / Slope / Curvature.

    learned_factors          : (N_test, 3)   in (−1, 1) from Tanh bottleneck
    ns_factors_at_window_end : (N_test, 3)   β₀, β₁, β₂ at end of input window
    factor_dates             : (N_test,)     datetime objects

    Returns: corr_matrix (3, 3)  — corr[i,j] = Pearson(learned_i, ns_j)
    """
    corr = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            r, _ = pearsonr(learned_factors[:, i], ns_factors_at_window_end[:, j])
            corr[i, j] = r
    return corr


def plot_factor_correlation(corr_matrix, learned_factors,
                            ns_factors, path):
    """
    3×3 grid of scatter plots (learned factor i vs NS factor j)
    with Pearson r annotated.  NS factors: [β₀ Level, β₁ Slope, β₂ Curvature].
    """
    ns_labels = ["NS Level (β₀)", "NS Slope (β₁)", "NS Curvature (β₂)"]
    lf_labels = ["Learned Factor 0", "Learned Factor 1", "Learned Factor 2"]

    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    cmap = plt.cm.Blues

    for i in range(3):
        for j in range(3):
            ax  = axes[i, j]
            r   = corr_matrix[i, j]
            lf  = learned_factors[:, i]
            nsf = ns_factors[:, j]

            # Scatter (sub-sampled for speed)
            idx = np.random.choice(len(lf), min(800, len(lf)), replace=False)
            ax.scatter(nsf[idx], lf[idx], alpha=0.25, s=8,
                       color="steelblue" if abs(r) > 0.5 else "gray")

            # Regression line
            m, b = np.polyfit(nsf, lf, 1)
            xs = np.linspace(nsf.min(), nsf.max(), 100)
            ax.plot(xs, m * xs + b, color="crimson", linewidth=1.5)

            ax.set_xlabel(ns_labels[j], fontsize=8)
            ax.set_ylabel(lf_labels[i], fontsize=8)
            strength = ("|r| > 0.7 ★" if abs(r) > 0.7
                        else "|r| > 0.5 ✓" if abs(r) > 0.5
                        else "weak")
            ax.set_title(f"r = {r:+.3f}  {strength}", fontsize=9,
                         color="darkred" if abs(r) > 0.5 else "gray")
            ax.grid(alpha=0.2)

    fig.suptitle("Var B Latent Factor Alignment with Nelson-Siegel Factors\n"
                 "h = 1d model, test set  (steelblue = |r|>0.5)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_factor_timeseries(learned_factors, ns_factors, factor_dates, path):
    """
    Side-by-side time series of all 3 learned vs NS factors.
    Uses twin axes so both scales are visible.
    """
    ns_labels = ["NS Level (β₀)", "NS Slope (β₁)", "NS Curvature (β₂)"]
    lf_labels = ["Learned F0", "Learned F1", "Learned F2"]
    lf_colors = ["#02C39A", "#E4185C", "#6366f1"]
    ns_colors = ["steelblue", "darkorange", "seagreen"]

    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)

    for k in range(3):
        ax1 = axes[k]
        ax2 = ax1.twinx()

        ax1.plot(factor_dates, learned_factors[:, k],
                 color=lf_colors[k], linewidth=1.2, alpha=0.85,
                 label=lf_labels[k])
        ax2.plot(factor_dates, ns_factors[:, k],
                 color=ns_colors[k], linewidth=1.4, alpha=0.70,
                 linestyle="--", label=ns_labels[k])

        ax1.set_ylabel(lf_labels[k], color=lf_colors[k], fontsize=9)
        ax2.set_ylabel(ns_labels[k], color=ns_colors[k], fontsize=9)
        ax1.tick_params(axis="y", labelcolor=lf_colors[k])
        ax2.tick_params(axis="y", labelcolor=ns_colors[k])

        lines1, labs1 = ax1.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc="upper left")
        ax1.grid(alpha=0.2)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=35, ha="right")

    fig.suptitle("Var B Latent Factors vs NS Factors Over Test Period\n"
                 "Solid = learned, Dashed = NS (dual y-axes — both in their own scale)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  TEXT REPORT
# ─────────────────────────────────────────────────────────────────────────────

def write_report(path, maturities, rmse_matrix, rw_matrix,
                 crisis_mae, normal_mae, crisis_rw, normal_rw,
                 corr_matrix):
    """Write a plain-text summary of all three analyses."""
    improvement = (rw_matrix - rmse_matrix) / rw_matrix * 100

    with open(path, "w") as f:
        f.write("=" * 72 + "\n")
        f.write("  NS-Residual LSTM (Var B) — Deep Analysis Report\n")
        f.write("  G E U Perera | 239169C | Dept. of CSE, University of Moratuwa\n")
        f.write("=" * 72 + "\n\n")

        # ── Analysis 1 ────────────────────────────────────────────────────
        f.write("ANALYSIS 1 — PER-MATURITY RMSE IMPROVEMENT OVER RANDOM WALK (%)\n")
        f.write("  Positive = Var B beats RW, Negative = Var B trails RW\n\n")

        mat_str = "  " + " ".join(f"{m:>6.2f}Y" for m in maturities) + "\n"
        f.write(mat_str)
        for i, h in enumerate(FORECAST_HORIZONS):
            row = "  " + " ".join(f"{improvement[i,j]:>7.2f}%" for j in range(N_MATS))
            f.write(f"h={h:>2d}d {row}\n")

        f.write("\n  Best maturities (mean improvement):\n")
        mean_imp = improvement.mean(axis=0)
        ranked = sorted(enumerate(maturities), key=lambda x: mean_imp[x[0]], reverse=True)
        for rank, (j, mat) in enumerate(ranked[:5], 1):
            f.write(f"    #{rank}: {mat:.2f}Y — {mean_imp[j]:+.2f}%\n")

        f.write("\n  Worst maturities:\n")
        for rank, (j, mat) in enumerate(ranked[-3:], 1):
            f.write(f"    #{rank}: {mat:.2f}Y — {mean_imp[j]:+.2f}%\n")

        # ── Analysis 2 ────────────────────────────────────────────────────
        f.write("\n" + "─" * 72 + "\n")
        f.write("ANALYSIS 2 — ERROR DISTRIBUTION OVER TIME  [h=1d]\n\n")
        f.write(f"  Crisis period  (2022-01 to 2023-06):\n")
        f.write(f"    Var B MAE  : {crisis_mae:.4f}%\n")
        f.write(f"    RW    MAE  : {crisis_rw:.4f}%\n")
        ratio_c = crisis_mae / crisis_rw
        f.write(f"    Var B / RW : {ratio_c:.2f}  "
                f"({'worse' if ratio_c > 1 else 'better'} than RW during crisis)\n")

        f.write(f"\n  Normal period (rest of test window):\n")
        f.write(f"    Var B MAE  : {normal_mae:.4f}%\n")
        f.write(f"    RW    MAE  : {normal_rw:.4f}%\n")
        ratio_n = normal_mae / normal_rw
        f.write(f"    Var B / RW : {ratio_n:.2f}  "
                f"({'worse' if ratio_n > 1 else 'better'} than RW outside crisis)\n")

        f.write("\n  Interpretation:\n")
        if ratio_c > 1.2 and ratio_n < 1.0:
            f.write("    Model is significantly worse during the crisis but beats\n"
                    "    RW in normal periods — crisis is the primary failure mode.\n")
        elif ratio_c > 1.0 and ratio_n > 1.0:
            f.write("    Model trails RW in both periods — distribution shift\n"
                    "    is pervasive, not limited to the crisis window.\n")
        else:
            f.write("    Model shows mixed performance across regimes.\n")

        # ── Analysis 3 ────────────────────────────────────────────────────
        f.write("\n" + "─" * 72 + "\n")
        f.write("ANALYSIS 3 — LATENT FACTOR ALIGNMENT  [h=1d model]\n\n")
        f.write("  Pearson correlation matrix:  row = learned factor,  col = NS factor\n")
        f.write("                 β₀ (Level)   β₁ (Slope)  β₂ (Curv.)\n")
        for i in range(3):
            row = "  ".join(f"{corr_matrix[i,j]:>+.4f}" for j in range(3))
            f.write(f"  Learned F{i}:  {row}\n")

        f.write("\n  Best match per learned factor:\n")
        ns_names = ["Level (β₀)", "Slope (β₁)", "Curvature (β₂)"]
        for i in range(3):
            best_j = int(np.argmax(np.abs(corr_matrix[i])))
            r      = corr_matrix[i, best_j]
            qual   = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.5 else "weak"
            f.write(f"    F{i} ↔ {ns_names[best_j]}:  r = {r:+.4f}  ({qual} alignment)\n")

        f.write("\n  Interpretation:\n")
        max_corr = np.max(np.abs(corr_matrix))
        if max_corr > 0.7:
            f.write("    At least one learned factor strongly mirrors an NS factor.\n"
                    "    The model has discovered a similar yield-curve decomposition\n"
                    "    to the parametric Nelson-Siegel model.\n")
        elif max_corr > 0.5:
            f.write("    Moderate alignment — the learned factors partially capture\n"
                    "    NS structure but also encode additional information.\n")
        else:
            f.write("    Weak alignment — the learned factors do not directly\n"
                    "    correspond to NS Level/Slope/Curvature.  The model may be\n"
                    "    encoding residual-specific (non-NS) dynamics instead.\n")

        f.write("\n" + "=" * 72 + "\n")
        f.write("  Report complete.  See analysis/ for all plots.\n")
        f.write("=" * 72 + "\n")

    print(f"  Report → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 65)
    print("  Var B Deep Analysis  —  NS-Residual LSTM (Gen 2)")
    print("  Per-maturity RMSE · Error over time · Factor alignment")
    print("═" * 65)

    # ── [1] Load data ──────────────────────────────────────────────────────
    print("\n[1] Loading data ...")
    raw_data, maturities, dates = load_all_data(DATA_DIR)
    maturities = list(maturities)
    clean = cubic_spline_impute(raw_data)
    n_days     = len(clean)
    train_end  = int(n_days * TRAIN_RATIO)
    print(f"    {n_days} days  |  {dates[0].date()} → {dates[-1].date()}")

    # ── [2] Fit Nelson-Siegel ──────────────────────────────────────────────
    print("\n[2] Fitting Nelson-Siegel ...")
    lam = optimize_lambda(clean[:train_end], maturities)
    print(f"    λ = {lam:.4f}")
    ns_factors_all   = fit_ns_factors(clean, maturities, lam)
    ns_factors_train = ns_factors_all[:train_end]

    # ── [3] Fit VAR(1) ─────────────────────────────────────────────────────
    print("\n[3] Fitting VAR(1) ...")
    A_var, c_var = fit_var1(ns_factors_train)
    eigs = np.linalg.eigvals(A_var)
    print(f"    A_var eigenvalues: {np.abs(eigs).round(4)}")

    # ── [4] Fit scalers (same as Var B training) ───────────────────────────
    print("\n[4] Fitting scalers ...")
    yield_scaler = MinMaxScaler(feature_range=(-1, 1))
    yield_scaler.fit(clean[:train_end])
    ns_scaler = StandardScaler()
    ns_scaler.fit(ns_factors_all[:train_end])

    # ── [5] Collect per-horizon results ───────────────────────────────────
    print("\n[5] Running per-horizon inference ...")

    rmse_matrix = np.zeros((len(FORECAST_HORIZONS), N_MATS))  # model RMSE
    rw_matrix   = np.zeros((len(FORECAST_HORIZONS), N_MATS))  # RW RMSE

    # Store h=1 and h=5 test data for error-over-time analysis
    h1_data, h5_data = None, None
    factors_h1, ns_factors_h1_end = None, None

    for hi, horizon in enumerate(FORECAST_HORIZONS):
        print(f"\n    h = {horizon}d ...")
        cfg = HORIZON_CONFIGS[horizon]

        # Build arrays
        (X_y_all, X_ns_all,
         res_all, dns_all, split_s) = build_residual_arrays(
            clean, ns_factors_all, horizon,
            yield_scaler, ns_scaler,
            A_var, c_var, maturities, lam)

        # Test slice
        X_y_test  = X_y_all[split_s:]
        X_ns_test = X_ns_all[split_s:]
        res_test  = res_all[split_s:]
        dns_test  = dns_all[split_s:]

        # Fit residual StandardScaler on train only (same as Var B)
        res_scaler = StandardScaler()
        res_scaler.fit(res_all[:split_s])

        # Scale residuals (for completeness — we only need unscaled dns + res)
        # res_test is already in % space (unscaled)

        # Load model
        model = load_varb_model(horizon, cfg["dropout"])

        # Inference
        res_pred_sc, factors = infer(model, X_y_test, X_ns_test)
        res_pred = res_scaler.inverse_transform(res_pred_sc)   # back to % space

        pred_yields = dns_test + res_pred              # (N_test, 12)
        true_yields = dns_test + res_test              # = actual yields
        rw_yields   = yield_scaler.inverse_transform(
            X_y_test[:, -1, :])                        # last observed yield

        # Per-maturity RMSE
        m_rmse, r_rmse = per_maturity_rmse(pred_yields, true_yields, rw_yields)
        rmse_matrix[hi] = m_rmse
        rw_matrix[hi]   = r_rmse

        print(f"    RMSE (avg across maturities): "
              f"{m_rmse.mean():.4f}%  vs RW {r_rmse.mean():.4f}%")

        # Store for time-series analysis
        # Target date for test sample j at horizon h: dates[split_s + j + WINDOW + h - 1]
        target_dates = np.array([
            dates[split_s + j + WINDOW + horizon - 1]
            for j in range(len(X_y_test))
        ])

        if horizon == 1:
            h1_data = (target_dates, pred_yields, true_yields, rw_yields)
            # For factor analysis: NS factors at end of input window
            ns_window_end = np.array([
                ns_factors_all[split_s + j + WINDOW - 1]
                for j in range(len(X_y_test))
            ])
            factors_h1      = factors            # (N_test, 3)
            ns_factors_h1_end = ns_window_end    # (N_test, 3)
            dates_h1_factors  = target_dates

        if horizon == 5:
            h5_data = (target_dates, pred_yields, true_yields, rw_yields)

    # ── [6] Analysis 1: Heatmap ────────────────────────────────────────────
    print("\n[6] Plotting per-maturity heatmap ...")
    plot_maturity_heatmap(
        rmse_matrix, rw_matrix, maturities,
        os.path.join(OUT_DIR, "maturity_heatmap.png"))
    plot_maturity_lines(
        rmse_matrix, rw_matrix, maturities,
        os.path.join(OUT_DIR, "maturity_by_horizon.png"))

    # ── [7] Analysis 2: Error over time ───────────────────────────────────
    print("\n[7] Plotting error over time ...")
    import datetime

    def crisis_mask(dates_arr, start="2022-01-01", end="2023-06-30"):
        s = datetime.datetime.strptime(start, "%Y-%m-%d")
        e = datetime.datetime.strptime(end,   "%Y-%m-%d")
        return np.array([s <= d <= e for d in dates_arr])

    d1, p1, t1, r1 = h1_data
    d5, p5, t5, r5 = h5_data

    mae1_model = np.mean(np.abs(p1 - t1), axis=1)
    mae1_rw    = np.mean(np.abs(r1 - t1), axis=1)

    mask1 = crisis_mask(d1)
    crisis_mae  = mae1_model[mask1].mean()
    crisis_rw   = mae1_rw[mask1].mean()
    normal_mae  = mae1_model[~mask1].mean()
    normal_rw   = mae1_rw[~mask1].mean()

    print(f"    Crisis MAE  — Var B: {crisis_mae:.4f}%  RW: {crisis_rw:.4f}%")
    print(f"    Normal MAE  — Var B: {normal_mae:.4f}%  RW: {normal_rw:.4f}%")

    mae5_model = np.mean(np.abs(p5 - t5), axis=1)
    mae5_rw    = np.mean(np.abs(r5 - t5), axis=1)

    plot_error_over_time(
        d1, mae1_model, mae1_rw,
        d5, mae5_model, mae5_rw,
        os.path.join(OUT_DIR, "error_over_time.png"))

    # ── [8] Analysis 3: Factor alignment ──────────────────────────────────
    print("\n[8] Factor alignment analysis ...")
    corr_matrix = factor_alignment(factors_h1, ns_factors_h1_end,
                                   dates_h1_factors)
    print("    Correlation matrix (learned vs NS):")
    ns_names = ["Level", "Slope", "Curv."]
    for i in range(3):
        row = "   ".join(f"{corr_matrix[i,j]:+.4f}" for j in range(3))
        print(f"    F{i}: {row}   ({ns_names[np.argmax(np.abs(corr_matrix[i]))]})")

    plot_factor_correlation(
        corr_matrix, factors_h1, ns_factors_h1_end,
        os.path.join(OUT_DIR, "factor_correlation.png"))
    plot_factor_timeseries(
        factors_h1, ns_factors_h1_end,
        list(dates_h1_factors),
        os.path.join(OUT_DIR, "factor_timeseries.png"))

    # ── [9] Write report ───────────────────────────────────────────────────
    print("\n[9] Writing text report ...")
    write_report(
        os.path.join(OUT_DIR, "analysis_report.txt"),
        maturities, rmse_matrix, rw_matrix,
        crisis_mae, normal_mae, crisis_rw, normal_rw,
        corr_matrix)

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "═" * 65)
    improvement = (rw_matrix - rmse_matrix) / rw_matrix * 100
    mean_imp = improvement.mean(axis=0)
    best_mat  = maturities[int(np.argmax(mean_imp))]
    worst_mat = maturities[int(np.argmin(mean_imp))]
    print(f"  Best maturity  : {best_mat}Y  ({mean_imp.max():+.1f}% vs RW)")
    print(f"  Worst maturity : {worst_mat}Y  ({mean_imp.min():+.1f}% vs RW)")
    print(f"  Crisis MAE  {crisis_mae:.2f}% vs RW {crisis_rw:.2f}%  "
          f"({'worse' if crisis_mae > crisis_rw else 'better'} during crisis)")
    print(f"  Normal MAE  {normal_mae:.2f}% vs RW {normal_rw:.2f}%  "
          f"({'worse' if normal_mae > normal_rw else 'better'} in normal periods)")
    best_fac = int(np.argmax(np.abs(corr_matrix)))
    fi, fj = divmod(best_fac, 3)
    print(f"  Strongest factor alignment: F{fi} ↔ {['Level','Slope','Curv.'][fj]}  "
          f"r = {corr_matrix[fi,fj]:+.3f}")
    print(f"\n  All outputs → {OUT_DIR}/")
    print("  Done.")


if __name__ == "__main__":
    main()
