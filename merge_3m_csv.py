"""
Merges old + new CSV downloads for 3-Month and 6-Month Sri Lanka bond yields.

Usage:
    venv/bin/python merge_3m_csv.py

Place all source files in the same directory before running.
"""

import os
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

PAIRS = [
    {
        "label": "3-Month",
        "old":   "Sri Lanka 3-Month Bond Yield Historical Data-bac4a5f2.csv",
        "new":   "Sri Lanka 3-Month Bond Yield Historical Data (1).csv",
        "out":   "Sri Lanka 3-Month Bond Yield Historical Data.csv",
    },
    {
        "label": "6-Month",
        "old":   "Sri Lanka 6-Month Bond Yield Historical Data-61551f7d.csv",
        "new":   "Sri Lanka 6-Month Bond Yield Historical Data (1).csv",
        "out":   "Sri Lanka 6-Month Bond Yield Historical Data.csv",
    },
]

def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip().strip('"') for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    return df

for p in PAIRS:
    old_path = os.path.join(DATA_DIR, p["old"])
    new_path = os.path.join(DATA_DIR, p["new"])
    out_path = os.path.join(DATA_DIR, p["out"])

    df_old = load(old_path)
    df_new = load(new_path)

    print(f"\n── {p['label']} ──")
    print(f"  Old file : {len(df_old)} rows  {df_old['Date'].min().date()} → {df_old['Date'].max().date()}")
    print(f"  New file : {len(df_new)} rows  {df_new['Date'].min().date()} → {df_new['Date'].max().date()}")

    # Merge, deduplicate (new file wins on overlap), sort newest-first
    merged = (
        pd.concat([df_new, df_old], ignore_index=True)  # new first → its values win
          .drop_duplicates(subset="Date", keep="first")
          .sort_values("Date", ascending=False)
          .reset_index(drop=True)
    )

    merged["Date"] = merged["Date"].dt.strftime("%m/%d/%Y")
    merged.to_csv(out_path, index=False, quoting=1)  # QUOTE_ALL matches original format

    print(f"  Merged   : {len(merged)} rows  {merged['Date'].iloc[-1]} → {merged['Date'].iloc[0]}")
    print(f"  Saved →  : {out_path}")

print("\nDone. Both files updated.")
