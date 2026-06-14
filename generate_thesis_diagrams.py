"""
Generate the three architecture diagrams needed for the thesis.
Saves to thesis_figures/architecture/
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import os

OUT = "thesis_figures/architecture"
os.makedirs(OUT, exist_ok=True)

# ── Shared style ────────────────────────────────────────────────────────────
FONT_FAMILY = "DejaVu Sans"
plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
})

C_DATA   = "#fff2cc"   # yellow  — data / input
C_NS     = "#d5e8d4"   # green   — NS / parametric
C_LSTM   = "#e1d5e7"   # purple  — neural network
C_INFER  = "#ffe6cc"   # orange  — inference / output
C_TRAIN  = "#dae8fc"   # blue    — training target

BORDER_DATA  = "#d6b656"
BORDER_NS    = "#82b366"
BORDER_LSTM  = "#9673a6"
BORDER_INFER = "#d79b00"
BORDER_TRAIN = "#6c8ebf"


def box(ax, x, y, w, h, label, sublabel="", fc="#ffffff", ec="#888888",
        fontsize=9, subfontsize=7.5, bold=False):
    """Draw a rounded rectangle with a label and optional sublabel."""
    fancy = FancyBboxPatch((x - w/2, y - h/2), w, h,
                           boxstyle="round,pad=0.02",
                           facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3)
    ax.add_patch(fancy)
    weight = "bold" if bold else "normal"
    if sublabel:
        ax.text(x, y + h * 0.13, label, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, zorder=4)
        ax.text(x, y - h * 0.22, sublabel, ha="center", va="center",
                fontsize=subfontsize, color="#555555", style="italic", zorder=4)
    else:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, zorder=4)


def arrow(ax, x0, y0, x1, y1, color="#555555", lw=1.5,
          connectionstyle="arc3,rad=0.0"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, connectionstyle=connectionstyle),
                zorder=2)


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — High-level pipeline overview
# ════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.set_xlim(0, 13)
ax.set_ylim(0, 3.6)
ax.axis("off")

# Five pipeline stages — left to right
stages = [
    (1.2,  1.8, 2.0, 1.2, "Raw Bond\nYield Data",    "9 maturities · 2010–2026",  C_DATA,  BORDER_DATA),
    (3.6,  1.8, 2.0, 1.2, "NS\nDecomposition",       "λ = 0.4276  ·  OLS per day", C_NS,   BORDER_NS),
    (6.05, 1.8, 2.0, 1.2, "DNS Structural\nForecast","VAR(1) h-step factor forecast",C_NS,  BORDER_NS),
    (8.5,  1.8, 2.2, 1.2, "LSTM Residual\nCorrection","2-layer LSTM · 3-factor bottleneck",C_LSTM,BORDER_LSTM),
    (11.2, 1.8, 2.2, 1.2, "Final Yield\nForecast",   "ŷ = ŷ_DNS + r̂_LSTM",        C_INFER,BORDER_INFER),
]

for (x, y, w, h, lbl, sub, fc, ec) in stages:
    box(ax, x, y, w, h, lbl, sub, fc=fc, ec=ec, fontsize=9.5, subfontsize=7.5, bold=True)

# Arrows between stages
arrow_xs = [(2.2, 2.6), (4.6, 5.05), (7.05, 7.4), (9.6, 10.1)]
for x0, x1 in arrow_xs:
    arrow(ax, x0, 1.8, x1, 1.8)

# Residual branch label
ax.text(6.05, 0.65, "Residual  r = y_actual − ŷ_DNS", ha="center",
        fontsize=8, color="#555555", style="italic")
ax.annotate("", xy=(8.5, 1.2), xytext=(6.05, 0.88),
            arrowprops=dict(arrowstyle="-|>", color="#9673a6", lw=1.3,
                            connectionstyle="arc3,rad=0.0"), zorder=2)

ax.set_title("NS-Residual LSTM — Overall Forecasting Pipeline",
             fontsize=12, fontweight="bold", pad=8)

plt.tight_layout()
plt.savefig(f"{OUT}/pipeline_overview.png", dpi=180, bbox_inches="tight",
            facecolor="white")
plt.close()
print("✓ pipeline_overview.png")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — NS-Residual LSTM model architecture (vertical flow)
# ════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 11))
ax.set_xlim(0, 7)
ax.set_ylim(0, 11)
ax.axis("off")

W = 5.0    # box width
cx = 3.5   # centre x

# Layer y-positions (top → bottom)
ys = [10.2, 8.9, 7.6, 6.3, 5.0, 3.6, 2.3, 1.0]
H  = 0.85  # box height

layers = [
    # (y,   label,                            sublabel,                           fc,       ec)
    (ys[0], "Input Window",                   "shape (30, 12)  ·  30-day look-back  ·  12 features/step",
             C_DATA, BORDER_DATA),
    (ys[1], "2-Layer LSTM Encoder",           "input_size=12  ·  hidden_size=64  ·  dropout=0.3",
             C_LSTM, BORDER_LSTM),
    (ys[2], "Last Hidden State  h_T",         "shape (batch, 64)  ·  final time-step output",
             C_LSTM, BORDER_LSTM),
    (ys[3], "3-Factor Tanh Bottleneck",       "Linear(64→32) → Tanh → Linear(32→3) → Tanh  ∈ (−1,+1)",
             C_LSTM, BORDER_LSTM),
    (ys[4], "Neural Decoder",                 "Linear(3→32) → Tanh → Dropout → Linear(32→9)",
             C_LSTM, BORDER_LSTM),
    (ys[5], "Scaled Residual Prediction  r̂",  "shape (batch, 9)  ·  StandardScaler inverse applied",
             C_TRAIN, BORDER_TRAIN),
    (ys[6], "DNS h-Step Structural Forecast", "ŷ_DNS = Λ · (μ + Aʰ(f_t − μ))  ·  shape (9,)",
             C_NS, BORDER_NS),
    (ys[7], "Final Yield Forecast  ŷ",        "ŷ[t+h] = ŷ_DNS[t+h]  +  r̂[t+h]  ·  shape (9,)",
             C_INFER, BORDER_INFER),
]

for (y, lbl, sub, fc, ec) in layers:
    box(ax, cx, y, W, H, lbl, sub, fc=fc, ec=ec, fontsize=10, subfontsize=7.8, bold=True)

# Vertical arrows between consecutive layers
for i in range(len(ys) - 1):
    arrow(ax, cx, ys[i] - H/2 - 0.02, cx, ys[i+1] + H/2 + 0.02)

# Left annotation: input decomposition
ax.text(0.25, (ys[0] + 0.3), "9 scaled\nyields", ha="center", va="center",
        fontsize=7.5, color="#555555",
        bbox=dict(boxstyle="round,pad=0.2", fc=C_DATA, ec=BORDER_DATA, lw=0.8))
ax.text(0.25, (ys[0] - 0.3), "3 NS\nfactors", ha="center", va="center",
        fontsize=7.5, color="#555555",
        bbox=dict(boxstyle="round,pad=0.2", fc=C_NS, ec=BORDER_NS, lw=0.8))
ax.annotate("", xy=(cx - W/2, ys[0]),
            xytext=(0.7, ys[0]),
            arrowprops=dict(arrowstyle="-|>", color=BORDER_DATA, lw=1.0), zorder=2)

# Right annotation: DNS branch merges at bottom
ax.annotate("", xy=(cx + W/2 + 0.05, ys[6]),
            xytext=(cx + W/2 + 0.05, ys[6]),
            arrowprops=dict(arrowstyle="-", color=BORDER_NS, lw=1.2), zorder=2)
ax.text(cx + W/2 + 0.35, ys[6], "(computed\nat inference)", ha="left",
        va="center", fontsize=7, color="#555555", style="italic")

ax.set_title("NS-Residual LSTM (Variant B) — Model Architecture",
             fontsize=12, fontweight="bold", pad=10)

plt.tight_layout()
plt.savefig(f"{OUT}/model_architecture.png", dpi=180, bbox_inches="tight",
            facecolor="white")
plt.close()
print("✓ model_architecture.png")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Variant A vs Variant B side-by-side comparison
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 9))
fig.patch.set_facecolor("white")

titles = ["Variant A — Direct Yield Prediction",
          "Variant B — NS-Residual Prediction  (Proposed)"]
colors_title = ["#555555", "#5b2d8e"]

for col, ax in enumerate(axes):
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 9.5)
    ax.axis("off")
    ax.set_title(titles[col], fontsize=10.5, fontweight="bold",
                 color=colors_title[col], pad=6)
    cx = 3.0
    W  = 4.6
    H  = 0.82

    if col == 0:
        # Variant A
        va_layers = [
            (8.7, "Input Window",              "shape (30, 12)  ·  look-back = 30 days",
                   C_DATA, BORDER_DATA),
            (7.35,"Encoder",                   "LSTM / GRU / CNN / MLP / CNN+GRU / Attn",
                   C_LSTM, BORDER_LSTM),
            (6.0, "3-Factor Tanh Bottleneck",  "Linear→Tanh→Linear→Tanh  ∈ (−1,+1)",
                   C_LSTM, BORDER_LSTM),
            (4.65,"Neural Decoder",            "Linear(3→32)→Tanh→Linear(32→9)",
                   C_LSTM, BORDER_LSTM),
            (3.3, "Yield Prediction  ŷ",       "Predicts raw yield directly  ·  shape (9,)",
                   C_INFER, BORDER_INFER),
            (1.9, "MSE Loss",                  "‖ ŷ − y_actual ‖²  ·  on MinMax-scaled yields",
                   "#f8cecc", "#b85450"),
        ]
        for (y, lbl, sub, fc, ec) in va_layers:
            box(ax, cx, y, W, H, lbl, sub, fc=fc, ec=ec,
                fontsize=9, subfontsize=7.3, bold=True)
        ys_va = [v[0] for v in va_layers]
        for i in range(len(ys_va) - 1):
            arrow(ax, cx, ys_va[i] - H/2 - 0.02,
                  cx, ys_va[i+1] + H/2 + 0.02)

        # Limitation note
        ax.text(cx, 0.85,
                "✗  Must learn the full yield curve structure from data\n"
                "✗  High learning burden on limited data (~3,800 samples)\n"
                "✗  Does not beat Random Walk at short horizons",
                ha="center", va="center", fontsize=7.8, color="#b85450",
                bbox=dict(boxstyle="round,pad=0.35", fc="#fff0f0", ec="#b85450", lw=0.9))

    else:
        # Variant B
        vb_layers = [
            (8.7, "Input Window",               "shape (30, 12)  ·  look-back = 30 days",
                   C_DATA, BORDER_DATA),
            (7.35,"2-Layer LSTM Encoder",        "hidden_size=64  ·  dropout=0.3  ·  55,852 params",
                   C_LSTM, BORDER_LSTM),
            (6.0, "3-Factor Tanh Bottleneck",   "Linear→Tanh→Linear→Tanh  ∈ (−1,+1)",
                   C_LSTM, BORDER_LSTM),
            (4.65,"Neural Decoder",             "Linear(3→32)→Tanh→Linear(32→9)",
                   C_LSTM, BORDER_LSTM),
            (3.3, "DNS Residual Prediction  r̂", "LSTM targets r = y − ŷ_DNS  ·  shape (9,)",
                   C_TRAIN, BORDER_TRAIN),
            (1.9, "MSE Loss",                   "‖ r̂_scaled − r_scaled ‖²  ·  on residuals only",
                   "#f8cecc", "#b85450"),
        ]
        for (y, lbl, sub, fc, ec) in vb_layers:
            box(ax, cx, y, W, H, lbl, sub, fc=fc, ec=ec,
                fontsize=9, subfontsize=7.3, bold=True)
        ys_vb = [v[0] for v in vb_layers]
        for i in range(len(ys_vb) - 1):
            arrow(ax, cx, ys_vb[i] - H/2 - 0.02,
                  cx, ys_vb[i+1] + H/2 + 0.02)

        # DNS box to the right, merging into final forecast
        dns_y = 2.9
        box(ax, 5.4, dns_y, 1.0, 0.7, "DNS\nForecast", "ŷ_DNS",
            fc=C_NS, ec=BORDER_NS, fontsize=8, subfontsize=7)
        # Arrow from DNS + Residual → final
        ax.annotate("", xy=(cx + W/2 - 0.05, 2.55),
                    xytext=(5.4 - 0.5, dns_y - 0.35),
                    arrowprops=dict(arrowstyle="-|>", color=BORDER_NS, lw=1.1), zorder=2)
        ax.text(cx, 2.55, "+", fontsize=13, fontweight="bold",
                ha="center", va="center", color="#333333")

        # Final forecast box
        box(ax, cx, 1.55, W, H, "Final Yield Forecast  ŷ",
            "ŷ[t+h] = ŷ_DNS[t+h]  +  r̂[t+h]",
            fc=C_INFER, ec=BORDER_INFER, fontsize=9, subfontsize=7.5, bold=True)
        arrow(ax, cx, ys_vb[-1] - H/2 - 0.02, cx, 1.55 + H/2 + 0.02)

        # Strength note
        ax.text(cx, 0.65,
                "✓  DNS removes slow-moving level/slope/curvature\n"
                "✓  LSTM only models short-memory residual\n"
                "✓  Beats Random Walk at 4 / 6 horizons",
                ha="center", va="center", fontsize=7.8, color="#2d6a2d",
                bbox=dict(boxstyle="round,pad=0.35", fc="#f0fff0", ec="#82b366", lw=0.9))

# Divider
fig.add_artist(plt.Line2D([0.505, 0.505], [0.04, 0.97],
                           transform=fig.transFigure,
                           color="#cccccc", linewidth=1.5, linestyle="--"))

fig.suptitle("Architecture Comparison: Direct Yield vs NS-Residual Prediction",
             fontsize=12, fontweight="bold", y=0.995)

plt.tight_layout(rect=[0, 0, 1, 0.99])
plt.savefig(f"{OUT}/variant_ab_comparison.png", dpi=180, bbox_inches="tight",
            facecolor="white")
plt.close()
print("✓ variant_ab_comparison.png")

print("\nAll 3 diagrams saved to thesis_figures/architecture/")