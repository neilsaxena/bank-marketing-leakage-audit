"""
03b_balance_companion_and_ab.py
Step 4:
  1. Companion account-balance robustness check using bank-full.csv (45,211 rows)
     since bank-additional-full.csv lacks average yearly bank balance.
  2. Call-budget & illustrative expected-value profit curve using out-of-fold
     calibrated pre-call probabilities (S1 & S2).
  3. Powered A/B outreach experiment design (Warm SMS/prime test & Call-cap test).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def wilson_ci(k: int, n: int):
    z = norm.ppf(0.975)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / den
    return max(0.0, c - h) * 100, min(1.0, c + h) * 100


def mde_two_prop(p0: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.80) -> float:
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return float(z * np.sqrt(2 * p0 * (1 - p0) / n_per_arm) * 100)


def n_per_arm_for_lift(p0: float, lift_pp: float, alpha: float = 0.05, power: float = 0.80) -> int:
    p1 = min(0.99, p0 + lift_pp / 100.0)
    z_a = norm.ppf(1 - alpha / 2)
    z_b = norm.ppf(power)
    p_bar = 0.5 * (p0 + p1)
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(num / ((p1 - p0) ** 2)))


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # 1. Companion Balance Audit (bank-full.csv, 45,211 rows)
    # ------------------------------------------------------------
    bf = pd.read_csv(DATA_DIR / "bank_full_companion.csv")
    b_order = ["Negative (<0 EUR)", "0-499 EUR", "500-1,999 EUR", "2,000-9,999 EUR", "10,000+ EUR"]
    b_rows = []
    for bkt in b_order:
        sub = bf[bf["balance_bucket"] == bkt]
        lo, hi = wilson_ci(int(sub["y_bin"].sum()), len(sub))
        b_rows.append({
            "balance_bucket": bkt,
            "n_customers": int(len(sub)),
            "share_pct": round(len(sub) / len(bf) * 100, 2),
            "n_yes": int(sub["y_bin"].sum()),
            "conv_pct": round(float(sub["y_bin"].mean() * 100), 2),
            "ci95_low": round(lo, 2),
            "ci95_high": round(hi, 2),
            "median_balance_eur": round(float(sub["balance"].median()), 0),
        })
    bal_df = pd.DataFrame(b_rows)
    bal_df.to_csv(TABLES_DIR / "03b_balance_tiers.csv", index=False)

    # Multivariate logit on bank-full.csv (NO duration!) controlling for housing, loan, default, contact, poutcome, month
    bf["bal_cat"] = pd.Categorical(bf["balance_bucket"], categories=b_order, ordered=True)
    # Set 0-499 EUR as clean reference
    formula_bf = (
        "y_bin ~ C(bal_cat, Treatment('0-499 EUR')) + C(housing, Treatment('no')) "
        "+ C(loan, Treatment('no')) + C(default, Treatment('no')) + C(age_group) "
        "+ C(contact) + C(poutcome, Treatment('unknown')) + C(month)"
    )
    res_bf = smf.logit(formula_bf, data=bf).fit(disp=False, maxiter=100)
    mfx_bf = res_bf.get_margeff(at="overall", method="dydx").summary_frame()
    bf_rows = []
    for term in [t for t in res_bf.params.index if "bal_cat" in t or "housing" in t or "loan" in t or "default" in t]:
        ame_pp = float(mfx_bf.loc[term, "dy/dx"]) * 100
        ame_se = float(mfx_bf.loc[term, "Std. Err."]) * 100
        bf_rows.append({
            "term": term,
            "odds_ratio": round(float(np.exp(res_bf.params[term])), 3),
            "ame_pp": round(ame_pp, 2),
            "ci95_low_pp": round(ame_pp - 1.96 * ame_se, 2),
            "ci95_high_pp": round(ame_pp + 1.96 * ame_se, 2),
            "p_value": round(float(res_bf.pvalues[term]), 6),
        })
    bal_logit_df = pd.DataFrame(bf_rows)
    bal_logit_df.to_csv(TABLES_DIR / "03b_balance_logit.csv", index=False)

    # ------------------------------------------------------------
    # 2. Call-Budget & Illustrative Expected-Value Profit Curve
    # ------------------------------------------------------------
    oof = pd.read_csv(DATA_DIR / "oof_predictions.csv")
    y = oof["y_bin"].values
    n_tot = len(oof)
    tot_yes = int(y.sum())

    profit_rows = []
    for label, col in [("S1 (Pre-call + Macro, HistGBM)", "p_s1_histgbm"), ("S2 (No-Macro Customer Only, HistGBM)", "p_s2_histgbm")]:
        order = np.argsort(-oof[col].values)
        y_ord = y[order]
        for pct in range(5, 105, 5):
            k = max(1, int(round(n_tot * pct / 100.0)))
            yes_cap = int(y_ord[:k].sum())
            cap_pct = yes_cap / tot_yes * 100
            prec_pct = yes_cap / k * 100
            # Illustrative cost/value scenarios (cost_per_call, value_per_deposit)
            for cpc, vpd in [(2.0, 60.0), (4.0, 60.0), (5.0, 60.0), (3.0, 80.0)]:
                rev = yes_cap * vpd
                cost = k * cpc
                profit_rows.append({
                    "model_set": label,
                    "call_pct": pct,
                    "n_called": k,
                    "deposits_captured": yes_cap,
                    "capture_pct": round(cap_pct, 2),
                    "precision_pct": round(prec_pct, 2),
                    "cost_per_call_eur": cpc,
                    "value_per_deposit_eur": vpd,
                    "total_cost_eur": round(cost, 0),
                    "total_value_eur": round(rev, 0),
                    "net_profit_eur": round(rev - cost, 0),
                })
    prof_df = pd.DataFrame(profit_rows)
    prof_df.to_csv(TABLES_DIR / "03b_profit_curve.csv", index=False)

    # Optimal cutoffs for baseline EUR 4/call, EUR 60/deposit (6.7% break-even) and EUR 5/call (8.3% break-even)
    opt_summary = {}
    for label in prof_df["model_set"].unique():
        for cpc, vpd in [(2.0, 60.0), (4.0, 60.0), (5.0, 60.0)]:
            sub = prof_df[(prof_df["model_set"] == label) & (prof_df["cost_per_call_eur"] == cpc) & (prof_df["value_per_deposit_eur"] == vpd)]
            best = sub.loc[sub["net_profit_eur"].idxmax()]
            call_all = sub.loc[sub["call_pct"] == 100].iloc[0]
            opt_summary[f"{label} | EUR {int(cpc)}/{int(vpd)}"] = {
                "opt_call_pct": int(best["call_pct"]),
                "opt_n_called": int(best["n_called"]),
                "opt_capture_pct": float(best["capture_pct"]),
                "opt_profit_eur": float(best["net_profit_eur"]),
                "call_all_profit_eur": float(call_all["net_profit_eur"]),
                "profit_gain_eur": float(best["net_profit_eur"] - call_all["net_profit_eur"]),
                "calls_saved_pct": int(100 - best["call_pct"]),
            }

    # ------------------------------------------------------------
    # 3. Powered A/B Outreach Experiment Design
    # ------------------------------------------------------------
    power_rows = []
    for p0_pct in [5, 11, 15, 25]:
        for n_arm in [500, 1000, 2000, 3000, 5000, 10000]:
            power_rows.append({
                "baseline_conv_pct": p0_pct,
                "n_per_arm": n_arm,
                "total_n": n_arm * 2,
                "mde_80pct_pp": round(mde_two_prop(p0_pct / 100.0, n_arm), 2),
            })
    pd.DataFrame(power_rows).to_csv(TABLES_DIR / "03b_ab_power_grid.csv", index=False)

    # Specific realistic experiment cards
    scenarios = {
        "optimal_budget_eur2_eur60": opt_summary,
        "experiments": [
            {
                "name": "Warm SMS prime before cold call",
                "baseline_pct": 5.0,
                "target_lift_pp": 1.5,
                "n_per_arm_needed": n_per_arm_for_lift(0.05, 1.5),
                "total_n_needed": n_per_arm_for_lift(0.05, 1.5) * 2,
                "note": "Cold-call baseline (~5%, like 2008 wave); detects +1.5 pp relative 30% lift at 80% power.",
            },
            {
                "name": "Targeted pre-call lead pool (overall base)",
                "baseline_pct": 11.3,
                "target_lift_pp": 2.0,
                "n_per_arm_needed": n_per_arm_for_lift(0.113, 2.0),
                "total_n_needed": n_per_arm_for_lift(0.113, 2.0) * 2,
                "note": "Overall conversion base (11.3%); detects +2.0 pp lift at 80% power (alpha = 0.05).",
            },
            {
                "name": "Prior-failure callback test",
                "baseline_pct": 14.2,
                "target_lift_pp": 3.0,
                "n_per_arm_needed": n_per_arm_for_lift(0.142, 3.0),
                "total_n_needed": n_per_arm_for_lift(0.142, 3.0) * 2,
                "note": "Leads who previously declined/did not convert (14.2%); tests revised script or rate offer.",
            },
        ],
    }
    (TABLES_DIR / "03b_ab_scenarios.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")

    print("=== COMPANION BALANCE TIERS (bank-full.csv, n=45,211) ===")
    print(bal_df.to_string(index=False))
    print("\n=== BALANCE & LOAN ADJUSTED AME (NO DURATION) ===")
    print(bal_logit_df.to_string(index=False))
    print("\n=== OPTIMAL CALL BUDGET (EUR 2/call, EUR 60/deposit) ===")
    for k, v in opt_summary.items():
        print(f"  {k}: {v}")
    print("\n=== A/B EXPERIMENT SIZING ===")
    for e in scenarios["experiments"]:
        print(f"  {e['name']}: n/arm={e['n_per_arm_needed']:,} (total={e['total_n_needed']:,})")


if __name__ == "__main__":
    main()
