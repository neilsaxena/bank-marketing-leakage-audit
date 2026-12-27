"""
01_etl_and_regime_audit.py
Extracts UCI Bank Marketing archives (bank-additional-full.csv as primary,
bank-full.csv as companion account-balance dataset), audits duplicates and
"unknown" categories, and reconstructs the exact 26-month chronological
timeline (May 2008 to Nov 2010) exposing the macro/targeting regime shift.
"""

import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ZIP_ADD = BASE_DIR / "data" / "bank+marketing" / "bank-additional.zip"
ZIP_FULL = BASE_DIR / "data" / "bank+marketing" / "bank.zip"
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

MONTH_NUM = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load primary bank-additional-full.csv (preserving exact chronological row order)
    with zipfile.ZipFile(ZIP_ADD) as zf:
        with zf.open("bank-additional/bank-additional-full.csv") as f:
            raw = pd.read_csv(f, sep=";")

    raw_rows = len(raw)
    raw["orig_row"] = np.arange(raw_rows)
    # Reconstruct 26 sequential month blocks BEFORE deduplication
    raw["block_id"] = (raw["month"] != raw["month"].shift(1)).cumsum()
    blk_months = raw.groupby("block_id")["month"].first().tolist()

    # Assign calendar year based on month-number wrap-around (starts May 2008 -> Nov 2010)
    years = []
    cur_year = 2008
    prev_mnum = -1
    for m in blk_months:
        mn = MONTH_NUM[m]
        if mn < prev_mnum:
            cur_year += 1
        years.append(cur_year)
        prev_mnum = mn
    block_year_map = {i + 1: years[i] for i in range(len(years))}
    assert len(blk_months) == 26, f"Expected 26 month blocks, got {len(blk_months)}"
    assert min(years) == 2008 and max(years) == 2010, f"Unexpected year span: {set(years)}"

    raw["year"] = raw["block_id"].map(block_year_map)
    raw["month_num"] = raw["month"].map(MONTH_NUM)
    raw["year_month"] = raw["year"].astype(str) + "-" + raw["month_num"].astype(str).str.zfill(2)
    raw["macro_regime"] = raw["year"].map({
        2008: "2008: High-rate mass cold",
        2009: "2009: Rate-cut transition",
        2010: "2010: Low-rate warm targeted",
    })

    # Audit exact duplicates on original 21 columns
    orig_cols = [c for c in raw.columns if c not in {"orig_row", "block_id", "year", "month_num", "year_month", "macro_regime"}]
    dup_mask = raw.duplicated(subset=orig_cols, keep="first")
    n_dups = int(dup_mask.sum())
    df = raw[~dup_mask].copy().reset_index(drop=True)

    # Derived binary and bucket features (keeping "unknown" explicitly!)
    df["y_bin"] = (df["y"] == "yes").astype(int)
    df["was_prev_contacted"] = (df["pdays"] != 999).astype(int)
    df["pdays_bucket"] = np.where(
        df["pdays"] == 999, "Never contacted",
        np.where(df["pdays"] <= 7, "0-7 days",
                 np.where(df["pdays"] <= 14, "8-14 days", "15+ days"))
    )
    df["age_group"] = pd.cut(
        df["age"], bins=[16, 29, 39, 49, 59, 100],
        labels=["17-29", "30-39", "40-49", "50-59", "60+"]
    ).astype(str)
    df["campaign_bucket"] = pd.cut(
        df["campaign"], bins=[0, 1, 2, 3, 5, 9, 999],
        labels=["1 call", "2 calls", "3 calls", "4-5 calls", "6-9 calls", "10+ calls"]
    ).astype(str)

    # Save unknown missingness audit
    unk_rows = []
    for c in ["job", "marital", "education", "default", "housing", "loan", "contact", "poutcome"]:
        u_n = int((df[c].astype(str) == "unknown").sum())
        unk_rows.append({
            "column": c,
            "unknown_count": u_n,
            "unknown_pct": round(u_n / len(df) * 100, 2),
            "conv_if_unknown_pct": round(float(df.loc[df[c] == "unknown", "y_bin"].mean() * 100), 2) if u_n > 0 else np.nan,
            "conv_if_known_pct": round(float(df.loc[df[c] != "unknown", "y_bin"].mean() * 100), 2),
        })
    unk_df = pd.DataFrame(unk_rows)
    unk_df.to_csv(TABLES_DIR / "01_unknown_audit.csv", index=False)

    # 26-block timeline summary
    timeline = (
        df.groupby(["block_id", "year_month", "year", "month", "macro_regime"], as_index=False)
        .agg(
            n_calls=("y_bin", "count"),
            n_yes=("y_bin", "sum"),
            conv_pct=("y_bin", lambda s: round(float(s.mean() * 100), 2)),
            euribor3m_mean=("euribor3m", lambda s: round(float(s.mean()), 3)),
            nr_employed_mean=("nr.employed", lambda s: round(float(s.mean()), 1)),
            emp_var_rate_mean=("emp.var.rate", lambda s: round(float(s.mean()), 2)),
            cons_conf_mean=("cons.conf.idx", lambda s: round(float(s.mean()), 2)),
            cellular_pct=("contact", lambda s: round(float((s == "cellular").mean() * 100), 1)),
            prev_contacted_pct=("was_prev_contacted", lambda s: round(float(s.mean() * 100), 1)),
            poutcome_succ_pct=("poutcome", lambda s: round(float((s == "success").mean() * 100), 1)),
            median_campaign=("campaign", "median"),
            median_duration_s=("duration", "median"),
        )
        .sort_values("block_id")
    )
    timeline.to_csv(TABLES_DIR / "01_timeline_26_blocks.csv", index=False)

    # Yearly regime summary
    yr_sum = (
        df.groupby(["year", "macro_regime"], as_index=False)
        .agg(
            n_calls=("y_bin", "count"),
            n_yes=("y_bin", "sum"),
            conv_pct=("y_bin", lambda s: round(float(s.mean() * 100), 2)),
            share_calls_pct=("y_bin", lambda s: round(len(s) / len(df) * 100, 1)),
            share_yes_pct=("y_bin", lambda s: round(s.sum() / df["y_bin"].sum() * 100, 1)),
            euribor_min=("euribor3m", lambda s: round(float(s.min()), 2)),
            euribor_max=("euribor3m", lambda s: round(float(s.max()), 2)),
            cellular_pct=("contact", lambda s: round(float((s == "cellular").mean() * 100), 1)),
            prev_contacted_pct=("was_prev_contacted", lambda s: round(float(s.mean() * 100), 1)),
            poutcome_succ_pct=("poutcome", lambda s: round(float((s == "success").mean() * 100), 1)),
            avg_campaign=("campaign", lambda s: round(float(s.mean()), 2)),
            median_duration_s=("duration", "median"),
        )
    )
    yr_sum.to_csv(TABLES_DIR / "01_yearly_regime_summary.csv", index=False)

    # 2. Extract companion bank-full.csv (45,211 rows, has account balance!)
    with zipfile.ZipFile(ZIP_FULL) as zf:
        with zf.open("bank-full.csv") as f:
            bf = pd.read_csv(f, sep=";")
    bf_dups = int(bf.duplicated().sum())
    bf["y_bin"] = (bf["y"] == "yes").astype(int)
    bf["balance_bucket"] = pd.cut(
        bf["balance"],
        bins=[-1e9, -0.01, 499, 1999, 9999, 1e9],
        labels=["Negative (<0 EUR)", "0-499 EUR", "500-1,999 EUR", "2,000-9,999 EUR", "10,000+ EUR"],
    ).astype(str)
    bf["age_group"] = pd.cut(
        bf["age"], bins=[17, 29, 39, 49, 59, 100],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"]
    ).astype(str)

    # Save cleaned CSVs
    df.to_csv(DATA_DIR / "bank_additional_clean.csv", index=False)
    bf.to_csv(DATA_DIR / "bank_full_companion.csv", index=False)

    audit = {
        "primary_file": "bank-additional-full.csv",
        "primary_raw_rows": int(raw_rows),
        "primary_exact_dups_removed": n_dups,
        "primary_clean_rows": int(len(df)),
        "primary_yes_count": int(df["y_bin"].sum()),
        "primary_no_count": int((1 - df["y_bin"]).sum()),
        "primary_conv_pct": round(float(df["y_bin"].mean() * 100), 2),
        "n_month_blocks": int(len(timeline)),
        "date_span": "2008-05 to 2010-11",
        "zero_duration_rows": int((df["duration"] == 0).sum()),
        "never_prev_contacted_pct": round(float((df["pdays"] == 999).mean() * 100), 2),
        "default_unknown_count": int((df["default"] == "unknown").sum()),
        "default_unknown_pct": round(float((df["default"] == "unknown").mean() * 100), 2),
        "companion_file": "bank-full.csv",
        "companion_rows": int(len(bf)),
        "companion_dups": bf_dups,
        "companion_yes_count": int(bf["y_bin"].sum()),
        "companion_conv_pct": round(float(bf["y_bin"].mean() * 100), 2),
        "companion_unknown_contact_count": int((bf["contact"] == "unknown").sum()),
    }
    (TABLES_DIR / "00_etl_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=== ETL AUDIT ===")
    for k, v in audit.items():
        print(f"  {k}: {v}")
    print("\n=== YEARLY REGIMES ===")
    print(yr_sum.to_string(index=False))
    print("\n=== UNKNOWN AUDIT ===")
    print(unk_df.to_string(index=False))


if __name__ == "__main__":
    main()
