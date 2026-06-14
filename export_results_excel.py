"""Export all model architecture results to a formatted Excel workbook."""

import json
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path

BASE = Path(__file__).parent

# ── Load all results ──────────────────────────────────────────────────────────

with open(BASE / "model_output_ns/ns_results.json") as f:
    ns = {h["horizon"]: h for h in json.load(f)["horizons"]}

with open(BASE / "model_output_pca_improved/vc_results.json") as f:
    vc = {h["horizon"]: h for h in json.load(f)["horizons"]}

with open(BASE / "model_output_dlns/dlns_results.json") as f:
    dlns = {h["horizon"]: h for h in json.load(f)["horizons"]}

with open(BASE / "model_output_tft/tft_results.json") as f:
    tft_raw = json.load(f)
    tft = {int(k): v for k, v in tft_raw.items()}

with open(BASE / "model_output_tft_lite/tft_lite_results.json") as f:
    tft_lite_raw = json.load(f)
    tft_lite = {int(k): v for k, v in tft_lite_raw.items()}

with open(BASE / "model_output_varA_arch/varA_arch_results.json") as f:
    vara_w30_raw = json.load(f)
    vara_w30 = vara_w30_raw["architectures"]
    vara_w30_rw = {int(k): v for k, v in vara_w30_raw["rw_by_horizon"].items()}

with open(BASE / "model_output_varA_arch_w60/varA_arch_results.json") as f:
    vara_w60_raw = json.load(f)
    vara_w60 = vara_w60_raw["architectures"]
    vara_w60_rw = {int(k): v for k, v in vara_w60_raw["rw_by_horizon"].items()}

with open(BASE / "model_output_ns/dm_test_results.json") as f:
    dm_raw = json.load(f)
    dm = {int(k): v for k, v in dm_raw.items()}

_ns_w60_path = BASE / "model_output_ns_w60/ns_results.json"
ns_w60 = None
if _ns_w60_path.exists():
    with open(_ns_w60_path) as f:
        ns_w60 = {h["horizon"]: h for h in json.load(f)["horizons"]}

HORIZONS = [1, 5, 10, 15, 20, 30]
ARCH_NAMES = ["A-LSTM", "A-GRU", "A-CNN", "A-MLP", "A-CNN+GRU", "A-Attn"]

# ── Style helpers ─────────────────────────────────────────────────────────────

def hex_fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)

def thin_border():
    s = Side(style="thin", color="BBBBBB")
    return Border(left=s, right=s, top=s, bottom=s)

HEADER_FILL   = hex_fill("1F4E79")   # dark blue
SUBHDR_FILL   = hex_fill("2E75B6")   # medium blue
BEST_FILL     = hex_fill("C6EFCE")   # green highlight
BEAT_FILL     = hex_fill("DDEBF7")   # light blue
FAIL_FILL     = hex_fill("FCE4D6")   # light red
ALT_ROW_FILL  = hex_fill("F2F7FF")   # very light blue for alternating rows
WHITE_FILL    = hex_fill("FFFFFF")

HEADER_FONT   = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
SUBHDR_FONT   = Font(name="Calibri", bold=True, color="FFFFFF", size=10)
BODY_FONT     = Font(name="Calibri", size=10)
BOLD_FONT     = Font(name="Calibri", bold=True, size=10)
CENTER        = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT          = Alignment(horizontal="left", vertical="center")

def hcell(ws, row, col, value, fill=None, font=None, align=None):
    c = ws.cell(row=row, column=col, value=value)
    if fill:  c.fill   = fill
    if font:  c.font   = font
    if align: c.alignment = align
    c.border = thin_border()
    return c

def fmt(v, decimals=4):
    return round(float(v), decimals) if v is not None else "N/A"

# ── Workbook ──────────────────────────────────────────────────────────────────

wb = openpyxl.Workbook()

# ─────────────────────────────────────────────────────────────────────────────
# Sheet 1 — Master Comparison
# ─────────────────────────────────────────────────────────────────────────────

ws1 = wb.active
ws1.title = "Master Comparison"
ws1.freeze_panes = "C3"

# Title
ws1.merge_cells("A1:N1")
title_cell = ws1["A1"]
title_cell.value = "Yield Curve Forecasting — All Architecture Results (RMSE, basis points)"
title_cell.font  = Font(name="Calibri", bold=True, size=13, color="FFFFFF")
title_cell.fill  = hex_fill("1F4E79")
title_cell.alignment = CENTER

# Column headers (row 2)
headers = [
    "Horizon\n(days)", "Label",
    "NS-Res VB\n(Res-LSTM)", "NS-Aug VB\n(Aug-LSTM)",
    "Var-C\n(PCA-Aug)", "DLNS",
    "TFT", "LSTM-Attn",
    "TFT-Lite",
    "Random Walk", "Static NS/DNS",
    "Res-VB\nvs RW", "Res-VB\nvs NS", "Best Model"
]
for col, h in enumerate(headers, 1):
    hcell(ws1, 2, col, h, fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)

horizon_labels = {1: "1d", 5: "5d", 10: "10d", 15: "15d", 20: "20d", 30: "30d"}

for i, h in enumerate(HORIZONS):
    row = i + 3
    fill = ALT_ROW_FILL if i % 2 else WHITE_FILL

    # Gather values
    res_vb   = fmt(ns[h]["res_rmse"])
    aug_vb   = fmt(ns[h]["aug_rmse"])
    var_c    = fmt(vc[h]["vc_rmse"])
    dlns_v   = fmt(dlns[h]["dlns_rmse"])
    tft_v    = fmt(tft[h]["tft"])
    lstm_a   = fmt(tft[h]["lstm_attn"])
    tft_lite_v = fmt(tft_lite[h]["tft_lite"])
    rw       = fmt(ns[h]["rw_rmse"])
    ns_stat  = fmt(ns[h]["ns_rmse"])

    beats_rw = res_vb < rw
    beats_ns = res_vb < ns_stat

    # Determine best model (lowest RMSE)
    candidates = {
        "NS-Res VB": res_vb,
        "NS-Aug VB": aug_vb,
        "Var-C": var_c,
        "DLNS": dlns_v,
        "TFT": tft_v,
        "LSTM-Attn": lstm_a,
        "TFT-Lite": tft_lite_v,
        "Rnd Walk": rw,
        "Static NS": ns_stat,
    }
    # exclude TFT-Lite h>1 (diverged)
    if h > 1:
        candidates.pop("TFT-Lite")
    best_name = min(candidates, key=candidates.get)
    best_val  = min(candidates.values())

    row_data = [h, horizon_labels[h], res_vb, aug_vb, var_c, dlns_v,
                tft_v, lstm_a, tft_lite_v, rw, ns_stat,
                "✓" if beats_rw else "✗", "✓" if beats_ns else "✗",
                f"{best_name} ({best_val})"]

    for col, val in enumerate(row_data, 1):
        c = ws1.cell(row=row, column=col, value=val)
        c.border    = thin_border()
        c.font      = BODY_FONT
        c.alignment = CENTER

        # Highlight best RMSE cells
        if col in (3, 4, 5, 6, 7, 8, 9, 10, 11):
            model_val = val
            if isinstance(model_val, float) and model_val == best_val:
                c.fill = BEST_FILL
            else:
                c.fill = fill
        elif col == 12:
            c.fill = BEAT_FILL if beats_rw else FAIL_FILL
            c.font = Font(name="Calibri", bold=True, size=10,
                          color="375623" if beats_rw else "9C0006")
        elif col == 13:
            c.fill = BEAT_FILL if beats_ns else FAIL_FILL
            c.font = Font(name="Calibri", bold=True, size=10,
                          color="375623" if beats_ns else "9C0006")
        elif col == 14:
            c.fill = BEST_FILL
            c.font = BOLD_FONT
        else:
            c.fill = fill

# Column widths
col_widths = [10, 8, 14, 14, 12, 10, 10, 12, 10, 12, 14, 10, 10, 22]
for i, w in enumerate(col_widths, 1):
    ws1.column_dimensions[get_column_letter(i)].width = w
ws1.row_dimensions[1].height = 25
ws1.row_dimensions[2].height = 35


# ─────────────────────────────────────────────────────────────────────────────
# Sheet 2 — NS-Residual Variant B (detailed)
# ─────────────────────────────────────────────────────────────────────────────

ws2 = wb.create_sheet("NS-Residual VB")
ws2.freeze_panes = "A3"

ws2.merge_cells("A1:H1")
c = ws2["A1"]
c.value = "NS-Residual LSTM — Variant B  |  λ=0.4276, lookback=30, 9 maturities, 2010–present"
c.font  = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
c.fill  = hex_fill("1F4E79")
c.alignment = CENTER

hdrs2 = ["Horizon", "Res-LSTM RMSE", "Aug-LSTM RMSE", "Random Walk", "Static NS",
         "Res beats RW", "Res beats NS", "Res Epochs"]
for col, h in enumerate(hdrs2, 1):
    hcell(ws2, 2, col, h, fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)

for i, h in enumerate(HORIZONS):
    row  = i + 3
    fill = ALT_ROW_FILL if i % 2 else WHITE_FILL
    d    = ns[h]
    row_data = [
        f"h={h}d", fmt(d["res_rmse"]), fmt(d["aug_rmse"]),
        fmt(d["rw_rmse"]), fmt(d["ns_rmse"]),
        "✓" if d["res_beats_rw"] else "✗",
        "✓" if d["res_beats_ns"] else "✗",
        d["res_epochs"]
    ]
    for col, val in enumerate(row_data, 1):
        c = ws2.cell(row=row, column=col, value=val)
        c.border    = thin_border()
        c.font      = BODY_FONT
        c.alignment = CENTER
        if col in (6, 7):
            beat = val == "✓"
            c.fill = BEAT_FILL if beat else FAIL_FILL
            c.font = Font(name="Calibri", bold=True, size=10,
                          color="375623" if beat else "9C0006")
        else:
            c.fill = fill

for i, w in enumerate([10, 16, 16, 14, 12, 13, 13, 12], 1):
    ws2.column_dimensions[get_column_letter(i)].width = w
ws2.row_dimensions[2].height = 30


# ─────────────────────────────────────────────────────────────────────────────
# Sheet 3 — Variant C (PCA-Augmented)
# ─────────────────────────────────────────────────────────────────────────────

ws3 = wb.create_sheet("Variant C — PCA-Aug")
ws3.freeze_panes = "A3"

ws3.merge_cells("A1:G1")
c = ws3["A1"]
c.value = "Variant C — PCA-Augmented NS-Residual  |  PCA spread features + latent alignment"
c.font  = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
c.fill  = hex_fill("375623")
c.alignment = CENTER

hdrs3 = ["Horizon", "Var-C RMSE", "Static DNS", "Random Walk",
         "Var-C beats RW", "Var-C beats DNS", "Epochs"]
for col, h in enumerate(hdrs3, 1):
    hcell(ws3, 2, col, h, fill=hex_fill("538135"), font=SUBHDR_FONT, align=CENTER)

for i, h in enumerate(HORIZONS):
    row  = i + 3
    fill = ALT_ROW_FILL if i % 2 else WHITE_FILL
    d    = vc[h]
    row_data = [
        f"h={h}d", fmt(d["vc_rmse"]), fmt(d["dns_rmse"]), fmt(d["rw_rmse"]),
        "✓" if d["vc_beats_rw"] else "✗",
        "✓" if d["vc_beats_dns"] else "✗",
        d["epochs"]
    ]
    for col, val in enumerate(row_data, 1):
        c = ws3.cell(row=row, column=col, value=val)
        c.border    = thin_border()
        c.font      = BODY_FONT
        c.alignment = CENTER
        if col in (5, 6):
            beat = val == "✓"
            c.fill = BEAT_FILL if beat else FAIL_FILL
            c.font = Font(name="Calibri", bold=True, size=10,
                          color="375623" if beat else "9C0006")
        else:
            c.fill = fill

for i, w in enumerate([10, 14, 13, 14, 16, 16, 8], 1):
    ws3.column_dimensions[get_column_letter(i)].width = w
ws3.row_dimensions[2].height = 30


# ─────────────────────────────────────────────────────────────────────────────
# Sheet 4 — DLNS
# ─────────────────────────────────────────────────────────────────────────────

ws4 = wb.create_sheet("DLNS")
ws4.freeze_panes = "A3"

ws4.merge_cells("A1:H1")
c = ws4["A1"]
c.value = "Deep Learning Nelson-Siegel (DLNS)  |  Lee (2023, SSRN 4447541)"
c.font  = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
c.fill  = hex_fill("7F3F00")
c.alignment = CENTER

hdrs4 = ["Horizon", "DLNS RMSE", "NS-Res VB", "Random Walk", "Static DNS",
         "Beats RW", "Beats VB", "Beats Gen1"]
for col, h in enumerate(hdrs4, 1):
    hcell(ws4, 2, col, h, fill=hex_fill("BF5900"), font=SUBHDR_FONT, align=CENTER)

for i, h in enumerate(HORIZONS):
    row  = i + 3
    fill = ALT_ROW_FILL if i % 2 else WHITE_FILL
    d    = dlns[h]
    row_data = [
        f"h={h}d", fmt(d["dlns_rmse"]), fmt(d["varb_rmse"]),
        fmt(d["rw_rmse"]), fmt(d["dns_rmse"]),
        "✓" if d["beats_rw"] else "✗",
        "✓" if d["beats_varb"] else "✗",
        "✓" if d["beats_gen1"] else "✗",
    ]
    for col, val in enumerate(row_data, 1):
        c = ws4.cell(row=row, column=col, value=val)
        c.border    = thin_border()
        c.font      = BODY_FONT
        c.alignment = CENTER
        if col in (6, 7, 8):
            beat = val == "✓"
            c.fill = BEAT_FILL if beat else FAIL_FILL
            c.font = Font(name="Calibri", bold=True, size=10,
                          color="375623" if beat else "9C0006")
        else:
            c.fill = fill

for i, w in enumerate([10, 13, 12, 14, 13, 10, 10, 12], 1):
    ws4.column_dimensions[get_column_letter(i)].width = w
ws4.row_dimensions[2].height = 30


# ─────────────────────────────────────────────────────────────────────────────
# Sheet 5 — TFT variants
# ─────────────────────────────────────────────────────────────────────────────

ws5 = wb.create_sheet("TFT Variants")
ws5.freeze_panes = "A3"

ws5.merge_cells("A1:H1")
c = ws5["A1"]
c.value = "Temporal Fusion Transformer (TFT) & TFT-Lite  |  Compared against NS-Res VB"
c.font  = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
c.fill  = hex_fill("4B2D83")
c.alignment = CENTER

hdrs5 = ["Horizon", "TFT RMSE", "LSTM-Attn RMSE", "TFT-Lite RMSE",
         "NS-Res VB", "Random Walk", "Static DNS", "Note"]
for col, h in enumerate(hdrs5, 1):
    hcell(ws5, 2, col, h, fill=hex_fill("7030A0"), font=SUBHDR_FONT, align=CENTER)

tft_notes = {1: "", 5: "TFT-Lite diverged", 10: "TFT-Lite diverged",
             15: "TFT-Lite diverged", 20: "TFT-Lite diverged", 30: "TFT-Lite diverged"}

for i, h in enumerate(HORIZONS):
    row  = i + 3
    fill = ALT_ROW_FILL if i % 2 else WHITE_FILL
    tft_lite_val = fmt(tft_lite[h]["tft_lite"])
    row_data = [
        f"h={h}d",
        fmt(tft[h]["tft"]),
        fmt(tft[h]["lstm_attn"]),
        tft_lite_val,
        fmt(tft[h]["ns_res_vb"]),
        fmt(tft[h]["rw"]),
        fmt(tft[h]["dns"]),
        tft_notes[h]
    ]
    for col, val in enumerate(row_data, 1):
        c = ws5.cell(row=row, column=col, value=val)
        c.border    = thin_border()
        c.font      = BODY_FONT
        c.alignment = CENTER
        # Flag TFT-Lite as diverged (col 4, h>1)
        if col == 4 and h > 1:
            c.fill = FAIL_FILL
            c.font = Font(name="Calibri", italic=True, size=10, color="9C0006")
        else:
            c.fill = fill

for i, w in enumerate([10, 13, 16, 15, 12, 13, 12, 18], 1):
    ws5.column_dimensions[get_column_letter(i)].width = w
ws5.row_dimensions[2].height = 30


# ─────────────────────────────────────────────────────────────────────────────
# Sheet 6 — Head-to-Head Summary
# ─────────────────────────────────────────────────────────────────────────────

ws6 = wb.create_sheet("Head-to-Head Summary")

ws6.merge_cells("A1:F1")
c = ws6["A1"]
c.value = "Head-to-Head Win/Loss Summary  (✓ = beats baseline, ✗ = does not beat baseline)"
c.font  = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
c.fill  = hex_fill("1F4E79")
c.alignment = CENTER

models_beats = [
    ("NS-Res VB",   [ns[h]["res_beats_rw"] for h in HORIZONS],   [ns[h]["res_beats_ns"] for h in HORIZONS]),
    ("NS-Aug VB",   [ns[h]["aug_beats_rw"] for h in HORIZONS],   [ns[h]["aug_beats_ns"] for h in HORIZONS]),
    ("Var-C",       [vc[h]["vc_beats_rw"]  for h in HORIZONS],   [vc[h]["vc_beats_dns"] for h in HORIZONS]),
    ("DLNS",        [dlns[h]["beats_rw"]   for h in HORIZONS],   [dlns[h]["beats_varb"] for h in HORIZONS]),
]

# Header
hcell(ws6, 2, 1, "Model",        fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
hcell(ws6, 2, 2, "Baseline",     fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
for col, h in enumerate(HORIZONS, 3):
    hcell(ws6, 2, col, f"h={h}d", fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
hcell(ws6, 2, 9, "Wins / 6",     fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)

row = 3
for model_name, rw_results, ns_results in models_beats:
    for label, results in [("vs RW", rw_results), ("vs NS/DNS", ns_results)]:
        wins = sum(results)
        c = ws6.cell(row=row, column=1, value=model_name)
        c.fill = ALT_ROW_FILL if row % 2 else WHITE_FILL
        c.font = BOLD_FONT; c.border = thin_border(); c.alignment = CENTER

        c = ws6.cell(row=row, column=2, value=label)
        c.fill = ALT_ROW_FILL if row % 2 else WHITE_FILL
        c.font = BODY_FONT; c.border = thin_border(); c.alignment = CENTER

        for col, beat in enumerate(results, 3):
            c = ws6.cell(row=row, column=col, value="✓" if beat else "✗")
            c.fill = BEAT_FILL if beat else FAIL_FILL
            c.font = Font(name="Calibri", bold=True, size=10,
                          color="375623" if beat else "9C0006")
            c.border = thin_border(); c.alignment = CENTER

        c = ws6.cell(row=row, column=9, value=f"{wins}/6")
        c.fill = BEST_FILL if wins >= 4 else (BEAT_FILL if wins >= 2 else FAIL_FILL)
        c.font = BOLD_FONT; c.border = thin_border(); c.alignment = CENTER
        row += 1

for i, w in enumerate([14, 12, 8, 8, 8, 8, 8, 8, 10], 1):
    ws6.column_dimensions[get_column_letter(i)].width = w
ws6.row_dimensions[2].height = 28

# ─────────────────────────────────────────────────────────────────────────────
# Sheet 7 — Diebold-Mariano Test Results
# ─────────────────────────────────────────────────────────────────────────────

ws7 = wb.create_sheet("DM Test")
ws7.freeze_panes = "A3"

ws7.merge_cells("A1:I1")
c = ws7["A1"]
c.value = ("Diebold-Mariano Test — NS-Residual LSTM vs Baselines  |  "
           "Harvey-Leybourne-Newbold (1997) small-sample correction  |  One-sided H1: model is better")
c.font  = Font(name="Calibri", bold=True, size=11, color="FFFFFF")
c.fill  = hex_fill("1F4E79")
c.alignment = CENTER

hdrs_dm = ["Horizon", "Baseline", "DM Statistic", "p-value",
           "Significant?", "Δ MSE\n(+= model wins)", "T_test",
           "Interpretation"]
for col, h in enumerate(hdrs_dm, 1):
    hcell(ws7, 2, col, h, fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)

def dm_sig(p):
    if p is None or p != p: return "—"
    if p < 0.01: return "*** (p<0.01)"
    if p < 0.05: return "** (p<0.05)"
    if p < 0.10: return "* (p<0.10)"
    return "n.s."

def dm_interp(dm_stat, p, baseline):
    if p is None or p != p: return "—"
    direction = "better" if (dm_stat is not None and dm_stat > 0) else "worse"
    sig = p < 0.05
    if sig and direction == "better":
        return f"Significantly beats {baseline}"
    if sig and direction == "worse":
        return f"Significantly trails {baseline}"
    if direction == "better":
        return f"Numerically beats {baseline} (not sig.)"
    return f"Numerically trails {baseline} (not sig.)"

row = 3
for i, h in enumerate(HORIZONS):
    fill = ALT_ROW_FILL if i % 2 else WHITE_FILL
    d = dm[h]
    T_test = d["T_test"]

    for baseline_key, baseline_label in [("vs_rw", "Random Walk"), ("vs_ns", "Static NS/DNS")]:
        b = d[baseline_key]
        dm_stat = b["dm_stat"]
        p_val   = b["p_value"]
        delta   = b["mean_delta_mse"]
        sig_str = dm_sig(p_val)
        interp  = dm_interp(dm_stat, p_val, baseline_label)

        sig_cell_fill = (BEAT_FILL if (p_val is not None and p_val < 0.05 and dm_stat > 0)
                         else (FAIL_FILL if (p_val is not None and p_val < 0.05 and dm_stat < 0)
                               else fill))

        row_data = [f"h={h}d", baseline_label,
                    round(dm_stat, 3) if dm_stat == dm_stat else "—",
                    round(p_val, 4)   if p_val   == p_val   else "—",
                    sig_str,
                    round(delta, 4)   if delta    == delta   else "—",
                    T_test, interp]
        for col, val in enumerate(row_data, 1):
            c = ws7.cell(row=row, column=col, value=val)
            c.border    = thin_border()
            c.font      = BODY_FONT
            c.alignment = CENTER
            c.fill      = sig_cell_fill if col == 5 else fill
            if col == 5:
                beat = "beats" in sig_str.lower() or (p_val is not None and p_val < 0.05 and dm_stat > 0)
                fail = p_val is not None and p_val < 0.05 and dm_stat < 0
                c.fill = BEAT_FILL if beat else (FAIL_FILL if fail else fill)
                if beat or fail:
                    c.font = Font(name="Calibri", bold=True, size=10,
                                  color="375623" if beat else "9C0006")
        row += 1

# Note row
ws7.merge_cells(f"A{row}:I{row}")
note = ws7.cell(row=row, column=1,
    value=("Note: DM stat > 0 = model is more accurate. "
           "p-value is one-sided (H1: model is better). "
           "HLN correction applied; Newey-West HAC with h−1 lags. "
           "*** p<0.01  ** p<0.05  * p<0.10"))
note.font      = Font(name="Calibri", italic=True, size=9)
note.alignment = LEFT
note.fill      = hex_fill("F2F7FF")

col_widths_dm = [8, 14, 13, 10, 16, 16, 8, 34]
for i, w in enumerate(col_widths_dm, 1):
    ws7.column_dimensions[get_column_letter(i)].width = w
ws7.row_dimensions[2].height = 35


# ─────────────────────────────────────────────────────────────────────────────
# Sheet 8 — Variant A Window Ablation (w30 vs w60)
# ─────────────────────────────────────────────────────────────────────────────

ws8 = wb.create_sheet("Var A — Window Ablation")
ws8.freeze_panes = "C3"

ws8.merge_cells("A1:N1")
c = ws8["A1"]
c.value = "Variant A — Window Ablation: 30-day vs 60-day Lookback  |  RMSE (basis points)"
c.font  = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
c.fill  = hex_fill("1F4E79")
c.alignment = CENTER

hcell(ws8, 2, 1, "Architecture", fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
hcell(ws8, 2, 2, "Window",       fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
for col, h in enumerate(HORIZONS, 3):
    hcell(ws8, 2, col, f"h={h}d", fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
hcell(ws8, 2, 9,  "RW (w30)", fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
hcell(ws8, 2, 10, "RW (w60)", fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)

row = 3
for arch in ARCH_NAMES:
    for win_label, data, rw_data in [("w30", vara_w30, vara_w30_rw),
                                      ("w60", vara_w60, vara_w60_rw)]:
        fill = ALT_ROW_FILL if row % 2 else WHITE_FILL
        hcell(ws8, row, 1, arch,      fill=fill, font=BOLD_FONT,  align=CENTER)
        hcell(ws8, row, 2, win_label, fill=fill, font=BODY_FONT,  align=CENTER)
        for col, h in enumerate(HORIZONS, 3):
            h_str = str(h)
            rmse  = data[arch][h_str]["rmse"]
            beats = data[arch][h_str]["beats_rw"]
            c = ws8.cell(row=row, column=col, value=rmse)
            c.font      = Font(name="Calibri", bold=beats, size=10)
            c.fill      = BEAT_FILL if beats else fill
            c.border    = thin_border()
            c.alignment = CENTER
        row += 1
    ws8.row_dimensions[row - 1].height = 15

hcell(ws8, row, 1, "Random Walk", fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
hcell(ws8, row, 2, "w30",         fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
for col, h in enumerate(HORIZONS, 3):
    hcell(ws8, row, col, fmt(vara_w30_rw[h], 4), fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
row += 1
hcell(ws8, row, 1, "Random Walk", fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
hcell(ws8, row, 2, "w60",         fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)
for col, h in enumerate(HORIZONS, 3):
    hcell(ws8, row, col, fmt(vara_w60_rw[h], 4), fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)

col_widths8 = [14, 8, 9, 9, 9, 9, 9, 9, 12, 12]
for i, w in enumerate(col_widths8, 1):
    ws8.column_dimensions[get_column_letter(i)].width = w
ws8.row_dimensions[2].height = 28


# ─────────────────────────────────────────────────────────────────────────────
# Sheet 9 — NS-Residual VB w60 (only if training results exist)
# ─────────────────────────────────────────────────────────────────────────────

if ns_w60 is not None:
    ws9 = wb.create_sheet("NS-Res VB w60")
    ws9.freeze_panes = "A3"

    ws9.merge_cells("A1:I1")
    c = ws9["A1"]
    c.value = "NS-Residual LSTM — Variant B w60  |  λ=0.4276, lookback=60, 9 maturities, 2010–present"
    c.font  = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
    c.fill  = hex_fill("1F4E79")
    c.alignment = CENTER

    hdrs9 = ["Horizon", "Res-LSTM\nw60", "Res-LSTM\nw30", "Δ RMSE\n(w60−w30)",
             "Random Walk", "Static NS", "Res beats RW", "Res beats NS", "Epochs"]
    for col, h in enumerate(hdrs9, 1):
        hcell(ws9, 2, col, h, fill=SUBHDR_FILL, font=SUBHDR_FONT, align=CENTER)

    for i, h in enumerate(HORIZONS):
        row  = i + 3
        fill = ALT_ROW_FILL if i % 2 else WHITE_FILL
        d60  = ns_w60[h]
        d30  = ns[h]
        rmse60 = fmt(d60["res_rmse"])
        rmse30 = fmt(d30["res_rmse"])
        delta  = round(rmse60 - rmse30, 4)
        row_data = [
            f"h={h}d", rmse60, rmse30, delta,
            fmt(d60["rw_rmse"]), fmt(d60["ns_rmse"]),
            "✓" if d60["res_beats_rw"] else "✗",
            "✓" if d60["res_beats_ns"] else "✗",
            d60["res_epochs"],
        ]
        for col, val in enumerate(row_data, 1):
            c = ws9.cell(row=row, column=col, value=val)
            c.border    = thin_border()
            c.font      = BODY_FONT
            c.alignment = CENTER
            if col == 4:
                better = isinstance(val, float) and val < 0
                c.fill = BEAT_FILL if better else (FAIL_FILL if isinstance(val, float) and val > 0 else fill)
                c.font = Font(name="Calibri", bold=True, size=10,
                              color="375623" if better else ("9C0006" if isinstance(val, float) and val > 0 else "000000"))
            elif col in (7, 8):
                beat = val == "✓"
                c.fill = BEAT_FILL if beat else FAIL_FILL
                c.font = Font(name="Calibri", bold=True, size=10,
                              color="375623" if beat else "9C0006")
            else:
                c.fill = fill

    for i, w in enumerate([10, 14, 14, 14, 14, 12, 13, 13, 8], 1):
        ws9.column_dimensions[get_column_letter(i)].width = w
    ws9.row_dimensions[2].height = 35
else:
    print("  Note: NS-Res VB w60 results not yet available — Sheet 8 skipped.")


# ── Save ──────────────────────────────────────────────────────────────────────

out_path = BASE / "model_results_comparison.xlsx"
wb.save(out_path)
print(f"Saved: {out_path}")