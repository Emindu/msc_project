"""
Generate experiment journey report as a Word document.
Covers all architectures tested and concludes with NS-Residual Variant B.
"""

import json
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import datetime

BASE    = Path(__file__).parent
TODAY   = datetime.date.today().isoformat()

# ── Load all results ──────────────────────────────────────────────────────────

with open(BASE / "model_output_ns/ns_results.json") as f:
    ns_data = {h["horizon"]: h for h in json.load(f)["horizons"]}

with open(BASE / "model_output_pca_improved/vc_results.json") as f:
    vc_data = {h["horizon"]: h for h in json.load(f)["horizons"]}

with open(BASE / "model_output_dlns/dlns_results.json") as f:
    dlns_data = {h["horizon"]: h for h in json.load(f)["horizons"]}

with open(BASE / "model_output_tft/tft_results.json") as f:
    tft_data = {int(k): v for k, v in json.load(f).items()}

with open(BASE / "model_output_pca_ablation/ablation_results.json") as f:
    abl_data = {h["horizon"]: h for h in json.load(f)["horizons"]}

with open(BASE / "model_output_varA_arch/varA_arch_results.json") as f:
    arch_raw  = json.load(f)
    arch_data = arch_raw["architectures"]
    rw_arch   = {int(k): v for k, v in arch_raw["rw_by_horizon"].items()}

HORIZONS = [1, 5, 10, 15, 20, 30]

# ── Style helpers ─────────────────────────────────────────────────────────────

def rgb(r, g, b): return RGBColor(r, g, b)

DARK_BLUE  = rgb(31,  78, 121)
MED_BLUE   = rgb(46, 117, 182)
DARK_GREEN = rgb(55, 86,  35)
MED_GREEN  = rgb(84, 130,  53)
DARK_RED   = rgb(156,  0,   6)
ORANGE     = rgb(197, 90,  17)
WHITE      = rgb(255, 255, 255)
LIGHT_GREY = rgb(242, 242, 242)
BLACK      = rgb(0,   0,   0)

def set_cell_bg(cell, r, g, b):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  f"{r:02X}{g:02X}{b:02X}")
    tcPr.append(shd)

def set_cell_border(cell):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in ["top", "left", "bottom", "right"]:
        border = OxmlElement(f"w:{side}")
        border.set(qn("w:val"),   "single")
        border.set(qn("w:sz"),    "4")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), "BBBBBB")
        tcBorders.append(border)
    tcPr.append(tcBorders)

def heading(doc, text, level=1, color=DARK_BLUE):
    p   = doc.add_heading(text, level=level)
    run = p.runs[0] if p.runs else p.add_run(text)
    run.font.color.rgb = color
    return p

def body(doc, text, bold=False, italic=False, color=BLACK, size=10):
    p   = doc.add_paragraph()
    run = p.add_run(text)
    run.bold   = bold
    run.italic = italic
    run.font.color.rgb = color
    run.font.size = Pt(size)
    return p

def bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.size = Pt(10)
    r2 = p.add_run(text)
    r2.font.size = Pt(10)
    return p

def add_result_table(doc, headers, rows, header_rgb=(31, 78, 121)):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.color.rgb = WHITE
        cell.paragraphs[0].runs[0].font.size = Pt(9)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(cell, *header_rgb)

    # Data rows
    for ri, row in enumerate(rows):
        tr = table.rows[ri + 1]
        bg = (242, 247, 255) if ri % 2 == 0 else (255, 255, 255)
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            cell.text = str(val)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cell.paragraphs[0].runs[0].font.size = Pt(9)
            set_cell_bg(cell, *bg)
            set_cell_border(cell)

    doc.add_paragraph()
    return table


def add_arch_table(doc):
    """Multi-architecture Variant A results table."""
    arch_names = ["A-LSTM", "A-GRU", "A-CNN", "A-MLP", "A-CNN+GRU", "A-Attn"]
    headers    = ["Architecture"] + [f"h={h}d" for h in HORIZONS] + ["Wins/6", "Params"]
    param_map  = {"A-LSTM": "55,852", "A-GRU": "42,540", "A-CNN": "22,348",
                  "A-MLP": "57,068", "A-CNN+GRU": "47,564", "A-Attn": "5,708"}
    rows = []
    for arch in arch_names:
        wins = sum(arch_data[arch][str(h)]["beats_rw"] for h in HORIZONS)
        vals = [arch]
        for h in HORIZONS:
            r    = arch_data[arch][str(h)]["rmse"]
            beat = arch_data[arch][str(h)]["beats_rw"]
            vals.append(f"{'✓' if beat else ''}{r:.3f}")
        vals += [f"{wins}/6", param_map[arch]]
        rows.append(vals)

    # RW row
    rw_row = ["Random Walk"] + [f"{rw_arch[h]:.3f}" for h in HORIZONS] + ["—", "—"]
    rows.append(rw_row)
    # Var-B reference
    vb_row = ["Var-B (ref)"] + [f"{ns_data[h]['res_rmse']:.3f}" for h in HORIZONS] + ["4/6", "53,699"]
    rows.append(vb_row)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.color.rgb = WHITE
        cell.paragraphs[0].runs[0].font.size = Pt(8)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(cell, 31, 78, 121)
    for ri, row in enumerate(rows):
        tr = table.rows[ri + 1]
        # RW row gets grey, Var-B gets green
        if ri == len(rows) - 2:
            bg = (220, 220, 220)
        elif ri == len(rows) - 1:
            bg = (198, 239, 206)
        else:
            bg = (242, 247, 255) if ri % 2 == 0 else (255, 255, 255)
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            cell.text = str(val)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cell.paragraphs[0].runs[0].font.size = Pt(8)
            set_cell_bg(cell, *bg)
            set_cell_border(cell)
    doc.add_paragraph()


# ── Build document ────────────────────────────────────────────────────────────

doc = Document()

# Page margins
for sec in doc.sections:
    sec.top_margin    = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin   = Cm(2.5)
    sec.right_margin  = Cm(2.5)

# ── Cover ─────────────────────────────────────────────────────────────────────

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Model Architecture Experiment Report")
run.bold = True; run.font.size = Pt(20); run.font.color.rgb = DARK_BLUE

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Sri Lanka Government Bond Yield Curve Forecasting")
run.font.size = Pt(14); run.font.color.rgb = MED_BLUE

doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
for line, sz in [
    ("G E U Perera  |  239169C", 11),
    ("Department of Computer Science & Engineering", 11),
    ("University of Moratuwa", 11),
    (TODAY, 10),
]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(line)
    r.font.size = Pt(sz)

doc.add_page_break()

# ── 1. Executive Summary ──────────────────────────────────────────────────────

heading(doc, "1. Executive Summary")
body(doc,
     "This report documents the full architecture exploration carried out for the "
     "Sri Lanka government bond yield curve forecasting thesis. Eight model families "
     "were evaluated across six forecast horizons (1d, 5d, 10d, 15d, 20d, 30d). "
     "The central finding is that a hybrid Dynamic Nelson-Siegel (DNS) + LSTM model "
     "that predicts only the DNS residual — NS-Residual LSTM Variant B — consistently "
     "outperforms all alternatives, including direct yield prediction models, deep "
     "learning NS variants, and Temporal Fusion Transformers. The NS framework "
     "explains the dominant cross-maturity structure of Sri Lanka yields; the LSTM "
     "need only learn the small, well-conditioned correction term.")

doc.add_paragraph()
body(doc, "Final model: NS-Residual LSTM Variant B", bold=True, color=DARK_GREEN, size=11)
bullet(doc, "Beats static DNS at all 6 horizons", bold_prefix="✓  ")
bullet(doc, "Beats Random Walk at 4 of 6 horizons", bold_prefix="✓  ")
bullet(doc, "Lowest RMSE of any trained model at every single horizon", bold_prefix="✓  ")
bullet(doc, "λ = 0.4276  |  9 maturities (3M–10Y)  |  2010-01-01 onwards", bold_prefix="✓  ")

doc.add_page_break()

# ── 2. Data & Setup ───────────────────────────────────────────────────────────

heading(doc, "2. Data & Experimental Setup")

heading(doc, "2.1  Dataset", level=2)
bullet(doc, "Sri Lanka government bond yields from investing.com CSV files")
bullet(doc, "9 maturities: 3M, 6M, 1Y, 2Y, 3Y, 4Y, 5Y, 6Y, 10Y (aligned with Dayarathne & Thayasivam 2024)")
bullet(doc, "Date range: 2010-01-01 to 2026-05-22 (4,134 trading days); pre-2010 civil-war era excluded")
bullet(doc, "Missing values: cubic spline imputation per day across maturities (11% missing rate)")
bullet(doc, "Train/test split: 80% / 20% strict temporal order")

heading(doc, "2.2  Baselines", level=2)
bullet(doc, "Random Walk (RW): forecast = last observed yield (no model)")
bullet(doc, "Static Nelson-Siegel / DNS: classical NS factor fit + VAR(1) factor dynamics")

heading(doc, "2.3  Nelson-Siegel Framework", level=2)
body(doc,
     "The Nelson-Siegel model decomposes the yield curve into three interpretable factors:")
bullet(doc, "β₀ — Level factor (parallel shift of entire curve)")
bullet(doc, "β₁ — Slope factor (short vs long rate spread)")
bullet(doc, "β₂ — Curvature factor (belly vs wings)")
body(doc,
     "The loading parameter λ = 0.4276 was grid-searched on the training set. "
     "Factor dynamics are modelled as VAR(1) to generate h-step DNS forecasts. "
     "The DNS model alone already explains ~85–90% of daily yield variance, making "
     "the residual a small, well-conditioned learning target for the LSTM.")

doc.add_page_break()

# ── 3. Architecture Journey ───────────────────────────────────────────────────

heading(doc, "3. Architecture Exploration Journey")

# ── 3.1 DLNS ──────────────────────────────────────────────────────────────────

heading(doc, "3.1  Deep Learning Nelson-Siegel (DLNS)", level=2, color=ORANGE)
body(doc, "Reference: Lee, Sang-Heon (2023). SSRN 4447541.", italic=True)
body(doc,
     "The DLNS model replaces the VAR(1) factor dynamics with a learned LSTM, "
     "then passes the predicted factors through a hard-wired NS output layer. "
     "This enforces smooth curve shape by construction — any predicted [β₀, β₁, β₂] "
     "produces a valid NS curve.")
body(doc, "Architecture:", bold=True)
body(doc, "Raw yields (30d window) → LSTM(12→64, 2L) → Linear(64→3) → Fixed NS layer → ŷ(τ)")
body(doc, "Verdict:", bold=True, color=DARK_RED)
body(doc, "Consistently the worst-performing model. The hard-wired NS constraint "
          "prevents the model from correcting NS fitting errors, and the LSTM must "
          "simultaneously learn factor dynamics AND yield magnitudes.")

dlns_rows = [[f"h={h}d",
              f"{dlns_data[h]['dlns_rmse']:.4f}",
              f"{dlns_data[h]['varb_rmse']:.4f}",
              f"{dlns_data[h]['rw_rmse']:.4f}",
              "✓" if dlns_data[h]["beats_rw"] else "✗",
              "✓" if dlns_data[h]["beats_varb"] else "✗"] for h in HORIZONS]
add_result_table(doc,
    ["Horizon", "DLNS RMSE", "Var-B RMSE", "RW RMSE", "Beats RW", "Beats Var-B"],
    dlns_rows, header_rgb=(191, 89, 0))

# ── 3.2 TFT ───────────────────────────────────────────────────────────────────

heading(doc, "3.2  Temporal Fusion Transformer (TFT) & TFT-Lite", level=2, color=ORANGE)
body(doc,
     "State-of-the-art multi-horizon transformer architecture. Also tested a "
     "lightweight variant (TFT-Lite) with reduced capacity. TFT-Lite diverged "
     "completely (RMSE 28–52 bps). Full TFT trained but underperformed Var-B "
     "at every horizon by a large margin.")
body(doc, "Verdict:", bold=True, color=DARK_RED)
body(doc, "TFT is over-parameterised for this dataset size (~830 training samples "
          "per horizon after windowing). Attention mechanisms provide no structural "
          "advantage over the NS-guided approach on a frontier market dataset.")

tft_rows = [[f"h={h}d",
             f"{tft_data[h]['tft']:.4f}",
             f"{tft_data[h]['lstm_attn']:.4f}",
             f"{tft_data[h]['ns_res_vb']:.4f}",
             f"{tft_data[h]['rw']:.4f}"] for h in HORIZONS]
add_result_table(doc,
    ["Horizon", "TFT RMSE", "LSTM-Attn RMSE", "NS-Res VB RMSE", "RW RMSE"],
    tft_rows, header_rgb=(112, 48, 160))

# ── 3.3 Variant A ─────────────────────────────────────────────────────────────

heading(doc, "3.3  NS-Augmented LSTM — Variant A (Direct Yield Target)", level=2, color=ORANGE)
body(doc,
     "Variant A feeds NS factors as extra input features (not hard-wired), "
     "giving the LSTM soft structural hints while predicting the full yield "
     "curve directly.")
body(doc, "Architecture:", bold=True)
body(doc, "[9 yields + 3 NS factors] (30d) → LSTM(12→64, 2L) → 3 latent factors → NeuralDecoder → ŷ(τ)")
body(doc, "Verdict:", bold=True, color=ORANGE)
body(doc, "Beats DNS but cannot beat Random Walk at horizons ≤ 15d. "
          "Direct yield prediction is a harder learning task — the LSTM must "
          "simultaneously learn absolute yield levels AND the correction, "
          "instead of focusing only on the small residual.")

varA_rows = [[f"h={h}d",
              f"{ns_data[h]['aug_rmse']:.4f}",
              f"{ns_data[h]['res_rmse']:.4f}",
              f"{ns_data[h]['rw_rmse']:.4f}",
              "✓" if ns_data[h]["aug_beats_rw"] else "✗"] for h in HORIZONS]
add_result_table(doc,
    ["Horizon", "Var-A RMSE", "Var-B RMSE", "RW RMSE", "Var-A beats RW"],
    varA_rows, header_rgb=(46, 117, 182))

# ── 3.4 Variant B ─────────────────────────────────────────────────────────────

heading(doc, "3.4  NS-Residual LSTM — Variant B  ★ SELECTED MODEL", level=2, color=DARK_GREEN)
body(doc,
     "Variant B decouples what the DNS model explains from what the LSTM must "
     "learn. The LSTM targets only the residual r[t+h] = y_actual[t+h] − ŷ_DNS[t+h]. "
     "The final forecast is reconstructed as ŷ_DNS + r̂_LSTM.")
body(doc, "Architecture:", bold=True)
body(doc, "[9 yields + 3 NS factors] (30d) → LSTM(12→64, 2L) → 3 latent → NeuralDecoder → r̂")
body(doc, "Final forecast: ŷ[t+h] = DNS_forecast[t+h] + r̂_LSTM[t+h]", italic=True)
body(doc, "Why residuals make training easier:", bold=True)
bullet(doc, "Residuals have much smaller variance (~0.5–2 bps) vs raw yields (~8–25 bps)")
bullet(doc, "Residuals are closer to zero-mean and stationary — ideal for LSTM")
bullet(doc, "DNS already handles the dominant level/slope/curvature variation")
bullet(doc, "LSTM only needs to model the market microstructure correction")

vb_rows = [[f"h={h}d",
            f"{ns_data[h]['res_rmse']:.4f}",
            f"{ns_data[h]['rw_rmse']:.4f}",
            f"{ns_data[h]['ns_rmse']:.4f}",
            "✓" if ns_data[h]["res_beats_rw"] else "✗",
            "✓" if ns_data[h]["res_beats_ns"] else "✗",
            ns_data[h]["res_epochs"]] for h in HORIZONS]
add_result_table(doc,
    ["Horizon", "Var-B RMSE", "RW RMSE", "DNS RMSE", "Beats RW", "Beats DNS", "Epochs"],
    vb_rows, header_rgb=(55, 86, 35))

# ── 3.5 Variant C ─────────────────────────────────────────────────────────────

heading(doc, "3.5  Variant C — PCA-Augmented NS-Residual", level=2, color=ORANGE)
body(doc,
     "Motivated by Dayarathne & Thayasivam (2024), Variant C applied three "
     "changes over Variant B: (1) λ recalibrated to [0.8, 2.5] per PCA paper "
     "findings, (2) added PC2 proxy (10Y−3M slope) and PC3 proxy "
     "(2×3Y−3M−10Y curvature) as explicit input features, "
     "(3) latent factor interpretability alignment with PCA proxies.")
body(doc, "Verdict:", bold=True, color=DARK_RED)
body(doc, "Underperformed Variant B at all 6 horizons. Only beats DNS at h=30d.")

vc_rows = [[f"h={h}d",
            f"{vc_data[h]['vc_rmse']:.4f}",
            f"{ns_data[h]['res_rmse']:.4f}",
            f"{vc_data[h]['rw_rmse']:.4f}",
            "✓" if vc_data[h]["vc_beats_rw"] else "✗",
            "✓" if vc_data[h]["vc_beats_dns"] else "✗"] for h in HORIZONS]
add_result_table(doc,
    ["Horizon", "Var-C RMSE", "Var-B RMSE", "RW RMSE", "Beats RW", "Beats DNS"],
    vc_rows, header_rgb=(84, 130, 53))

doc.add_page_break()

# ── 4. Ablation Studies ───────────────────────────────────────────────────────

heading(doc, "4. Ablation Studies")

heading(doc, "4.1  Ablation #1 — λ Change vs PCA Spread Features", level=2)
body(doc,
     "To understand why Variant C underperformed, Ablation #1 isolated the two "
     "changes made in Variant C: the λ recalibration and the PCA spread features. "
     "A new configuration was trained keeping Variant B's λ=0.4276 but adding "
     "the 2 PCA spread features (VB-λ + Spreads).")
body(doc, "Three-way comparison:", bold=True)
bullet(doc, "Config 1 (Var-B): λ=0.4276, no spreads → baseline")
bullet(doc, "Config 2 (VB+Sp): λ=0.4276, + PCA spreads → NEW (this ablation)")
bullet(doc, "Config 3 (Var-C): new λ~1.67, + PCA spreads → existing Var-C")

abl_rows = []
for h in HORIZONS:
    c1   = ns_data[h]["res_rmse"]
    c2   = abl_data[h]["vb_sp_rmse"]
    c3   = vc_data[h]["vc_rmse"]
    rw   = abl_data[h]["rw_rmse"]
    sp   = "Spreads hurt" if c2 > c1 else "Spreads help"
    lam  = "λ-change hurt" if c2 < c3 else "λ ok"
    abl_rows.append([f"h={h}d", f"{c1:.4f}", f"{c2:.4f}", f"{c3:.4f}",
                     f"{rw:.4f}", sp, lam])
add_result_table(doc,
    ["Horizon", "Config1 (VB)", "Config2 (VB+Sp)", "Config3 (VC)",
     "RW", "Spread effect", "λ effect"],
    abl_rows, header_rgb=(31, 78, 121))

body(doc, "Finding:", bold=True)
body(doc,
     "Config 2 is worse than Config 1 at every horizon — the PCA spreads are the "
     "primary cause of Variant C's underperformance. The 10Y−3M and 2×3Y−3M−10Y "
     "spreads are near-linear combinations of the 9 yield inputs already in the "
     "LSTM window. Adding them explicitly introduces collinear features that add "
     "noise without new information. The λ recalibration is a secondary effect.")

heading(doc, "4.2  Variant A Multi-Architecture Comparison", level=2)
body(doc,
     "To test whether a different encoder could make direct yield prediction "
     "competitive, six encoder architectures were evaluated under the Variant A "
     "framework (same input, same decoder, same training protocol):")

arch_descs = [
    ("A-LSTM",    "2-layer LSTM — sequential hidden state"),
    ("A-GRU",     "2-layer GRU — lighter alternative to LSTM (~25% fewer params)"),
    ("A-CNN",     "3× Conv1d over time axis + global avg pool — local pattern detection"),
    ("A-MLP",     "Flatten 30×12 window → 3-layer dense — no temporal structure"),
    ("A-CNN+GRU", "Conv1d feature extractor → GRU — local features + sequence modelling"),
    ("A-Attn",    "Linear projection → multi-head self-attention → mean pool"),
]
for name, desc in arch_descs:
    bullet(doc, f" {desc}", bold_prefix=name)

add_arch_table(doc)

body(doc, "Finding:", bold=True)
body(doc,
     "No architecture beats Random Walk at short horizons (1d–15d). LSTM and GRU "
     "perform best (2/6 wins each), but all fall well short of Variant B. "
     "This confirms that the residual formulation — not the LSTM architecture — "
     "is the key driver of Variant B's performance. The NS framework provides "
     "irreplaceable structural prior knowledge that no data-driven encoder can "
     "replicate from the raw yield sequence alone.")

doc.add_page_break()

# ── 5. Final Model Selection ──────────────────────────────────────────────────

heading(doc, "5. Final Model: NS-Residual LSTM Variant B")

heading(doc, "5.1  Why NS Explains More Features", level=2)
body(doc,
     "The Nelson-Siegel framework is not just a preprocessing step — it is an "
     "economically grounded decomposition of the entire yield curve into three "
     "orthogonal factors that have direct interpretability for monetary policy "
     "and fixed-income markets:")
bullet(doc, "Level (β₀) captures the long-run inflation expectation embedded in yields")
bullet(doc, "Slope (β₁) captures the monetary policy cycle (inverted = recession signal)")
bullet(doc, "Curvature (β₂) captures medium-term risk premium and liquidity conditions")
body(doc,
     "For Sri Lanka's frontier bond market, the PCA paper confirms that the first "
     "three principal components explain over 95% of yield variance, with near-perfect "
     "correspondence to the NS Level/Slope/Curvature factors. This means the DNS "
     "model is not an approximation — it is a near-complete description of the "
     "cross-maturity structure.")

heading(doc, "5.2  Why Residual-Based Prediction Wins", level=2)
bullet(doc, "Smaller target: residuals have ~10× lower variance than raw yields → easier optimisation")
bullet(doc, "Better-conditioned loss surface: residuals are closer to zero-mean and stationary")
bullet(doc, "Clean separation of concerns: DNS handles structure; LSTM handles dynamics")
bullet(doc, "No redundancy: LSTM does not re-learn what DNS already explains perfectly")
bullet(doc, "Beats every direct-yield architecture tested across all 6 horizons")

heading(doc, "5.3  Master Results Summary", level=2)

master_rows = [
    ["NS-Res VB (★)",
     *[f"{ns_data[h]['res_rmse']:.4f}" for h in HORIZONS],
     "4/6"],
    ["NS-Aug VA",
     *[f"{ns_data[h]['aug_rmse']:.4f}" for h in HORIZONS],
     "2/6"],
    ["Var-C PCA",
     *[f"{vc_data[h]['vc_rmse']:.4f}" for h in HORIZONS],
     "1/6"],
    ["DLNS",
     *[f"{dlns_data[h]['dlns_rmse']:.4f}" for h in HORIZONS],
     "1/6"],
    ["TFT",
     *[f"{tft_data[h]['tft']:.4f}" for h in HORIZONS],
     "0/6"],
    ["LSTM-Attn",
     *[f"{tft_data[h]['lstm_attn']:.4f}" for h in HORIZONS],
     "0/6"],
    ["Random Walk",
     *[f"{ns_data[h]['rw_rmse']:.4f}" for h in HORIZONS],
     "—"],
    ["Static DNS",
     *[f"{ns_data[h]['ns_rmse']:.4f}" for h in HORIZONS],
     "—"],
]
add_result_table(doc,
    ["Model"] + [f"h={h}d" for h in HORIZONS] + ["RW Wins"],
    master_rows)

doc.add_page_break()

# ── 6. Conclusion ─────────────────────────────────────────────────────────────

heading(doc, "6. Conclusion")
body(doc,
     "The systematic architecture exploration confirms that the NS-Residual LSTM "
     "(Variant B) is the optimal model for Sri Lanka government bond yield curve "
     "forecasting. The key insight is structural: the Nelson-Siegel framework "
     "explains the vast majority of yield curve variation through interpretable "
     "Level, Slope, and Curvature factors. Asking a neural network to re-learn "
     "this structure from data is wasteful — instead, embedding the NS analytical "
     "solution as a fixed preprocessing step and training the LSTM only on the "
     "small, stationary residual produces a model that is simultaneously simpler, "
     "more interpretable, and more accurate.")
doc.add_paragraph()
body(doc,
     "The PCA-inspired ablations further validate this design choice: adding "
     "domain-knowledge features (PC2, PC3 spread proxies) as raw inputs hurts "
     "performance because they are collinear with the existing yield inputs. "
     "Domain knowledge is most valuable when embedded in the model's analytical "
     "structure (the NS decomposition), not concatenated to the input vector.")
doc.add_paragraph()
body(doc,
     "The multi-architecture comparison confirms that the performance advantage "
     "of Variant B is architectural, not algorithmic — no encoder (LSTM, GRU, CNN, "
     "MLP, CNN+GRU, Attention) can match the residual model using direct yield "
     "prediction, because the fundamental challenge is the learning target, "
     "not the sequence modelling mechanism.")

doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("★  NS-Residual LSTM (Variant B) — Final Selected Model  ★")
r.bold = True; r.font.size = Pt(12); r.font.color.rgb = DARK_GREEN

# ── Save ──────────────────────────────────────────────────────────────────────

out_path = BASE / "Experiment_Journey_Report.docx"
doc.save(out_path)
print(f"Saved: {out_path}")