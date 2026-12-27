"""
04_visualizations.py
Generates 8 crisp, publication-grade 300-DPI PNG figures for UCI Bank Marketing
(May 2008 to Nov 2010 + bank-full.csv companion check).
Uses an editorial light-theme palette and ASCII labels.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIG_DIR = BASE_DIR / "outputs" / "figures"

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#C2410C"
SLATE = "#64748B"
LIGHT = "#CBD5E1"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": LIGHT,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
})


def fig1_regime_shift_timeline() -> None:
    tl = pd.read_csv(TABLES_DIR / "01_timeline_26_blocks.csv")
    x = np.arange(len(tl))
    yr_col = {2008: NAVY, 2009: TEAL, 2010: AMBER}
    cols = [yr_col[int(y)] for y in tl["year"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2))

    # Panel A: Call volume bars + Conversion % line
    ax1.bar(x, tl["n_calls"] / 1000.0, color=cols, alpha=0.84, width=0.72, label="Monthly Calls (k)")
    ax1.set_ylabel("Calls Made (Thousands)", fontsize=9.2, color=NAVY)
    ax1.set_ylim(0, 9.2)
    ticks = [0, 3, 6, 9, 12, 16, 19, 22, 25]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([tl["year_month"].iloc[i] for i in ticks], rotation=28, ha="right", fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.28)
    ax1.axvline(6.5, color=SLATE, linestyle=":", linewidth=1.1)
    ax1.axvline(16.5, color=SLATE, linestyle=":", linewidth=1.1)
    ax1.text(2.8, 8.55, "2008\n(Cold mass)", ha="center", fontsize=7.7, fontweight="bold", color=NAVY)
    ax1.text(11.5, 8.55, "2009\n(Transition)", ha="center", fontsize=7.7, fontweight="bold", color=TEAL)
    ax1.text(21.5, 8.55, "2010\n(Warm list)", ha="center", fontsize=7.7, fontweight="bold", color=AMBER)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_color(LIGHT)
    ax1b.plot(x, tl["conv_pct"], color=CORAL, marker="o", markersize=3.8, linewidth=2.2, label="Conversion % (right)")
    ax1b.set_ylabel("Subscription Rate (%)", fontsize=9.2, color=CORAL)
    ax1b.tick_params(axis="y", labelcolor=CORAL)
    ax1b.set_ylim(0, 74)
    ax1b.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("A. Call Volume Collapsed as Conversion Jumped 10x", fontsize=10.8, fontweight="bold", loc="left", pad=8)

    # Panel B: Euribor 3m rate vs Warm Callback (poutcome=success) %
    ax2.plot(x, tl["euribor3m_mean"], color=NAVY, marker="o", markersize=3.5, linewidth=2.4, label="Euribor 3-Month Rate % (left)")
    ax2.set_ylabel("Euribor 3-Month Rate (%)", fontsize=9.2, color=NAVY)
    ax2.set_ylim(0, 5.8)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([tl["year_month"].iloc[i] for i in ticks], rotation=28, ha="right", fontsize=7.8)
    ax2.axvline(6.5, color=SLATE, linestyle=":", linewidth=1.1)
    ax2.axvline(16.5, color=SLATE, linestyle=":", linewidth=1.1)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_color(LIGHT)
    ax2b.plot(x, tl["poutcome_succ_pct"], color=TEAL, marker="s", markersize=3.4, linewidth=2.1, linestyle="--", label="Prior Success Share % (right)")
    ax2b.set_ylabel("Calls with Prior Success (%)", fontsize=9.2, color=TEAL)
    ax2b.tick_params(axis="y", labelcolor=TEAL)
    ax2b.set_ylim(0, 52)
    ax2b.yaxis.set_major_formatter(mtick.PercentFormatter())
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.7)
    ax2.set_title("B. Interest-Rate Drop & Warm-Lead Shift Explain the Jump", fontsize=10.8, fontweight="bold", loc="left", pad=8)

    fig.suptitle("Reconstructed 26-Month Bank Marketing Timeline (May 2008 to Nov 2010, n = 41,176)", fontsize=12.6, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_regime_shift_timeline.png", bbox_inches="tight")
    plt.close(fig)


def fig2_demographics_and_cramersv() -> None:
    sub = pd.read_csv(TABLES_DIR / "02_subgroup_conversions.csv")
    cv = pd.read_csv(TABLES_DIR / "02_cramers_v_ranking.csv").head(9).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Curated compact subgroup comparison (Age + Key Jobs + Default Unknown)
    pick = [
        ("Age group", "60+", "Age 60+"),
        ("Job", "student", "Job: Student"),
        ("Job", "retired", "Job: Retired"),
        ("Age group", "17-29", "Age 17-29"),
        ("Job", "admin.", "Job: Admin"),
        ("Credit default", "no", "Default: No"),
        ("Age group", "40-49", "Age 40-49"),
        ("Job", "blue-collar", "Job: Blue-collar"),
        ("Credit default", "unknown", "Default: Unknown"),
    ][::-1]
    rows = []
    for dim, cat, lbl in pick:
        r = sub[(sub["dimension"] == dim) & (sub["category"] == cat)].iloc[0]
        rows.append((lbl, r["conv_pct"], r["ci95_low"], r["ci95_high"]))

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    lo = [r[1] - r[2] for r in rows]
    hi = [r[3] - r[1] for r in rows]
    bcols = [TEAL if v >= 15 else (NAVY if v >= 10 else CORAL) for v in vals]
    ax1.barh(y, vals, color=bcols, height=0.62, alpha=0.88)
    ax1.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor="#0f172a", elinewidth=1.2, capsize=2.8)
    for i, (lbl, v, l, h) in enumerate(rows):
        ax1.text(h + 0.8, i, f"{v:.1f}%", va="center", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax1.axvline(11.27, color=SLATE, linestyle="--", linewidth=1.1, label="Overall avg (11.3%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.2)
    ax1.set_xlabel("Subscription Rate (%, 95% Wilson CI)", fontsize=9.2)
    ax1.set_xlim(0, 50)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("A. Raw Conversion Rates by Key Customer Traits", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.9)
    ax1.grid(axis="x", linestyle="--", alpha=0.28)

    # Panel B: Cramers V All Years vs 2008 Only
    yc = np.arange(len(cv))
    h = 0.36
    ax2.barh(yc + h / 2, cv["cramers_v_all"], height=h, color=CORAL, alpha=0.88, label="All Years Pooled (2008 to 2010)")
    ax2.barh(yc - h / 2, cv["cramers_v_2008_only"], height=h, color=NAVY, alpha=0.90, label="2008 Cold Regime Only")
    for i, r in enumerate(cv.itertuples()):
        ax2.text(r.cramers_v_all + 0.006, yc[i] + h / 2, f"{r.cramers_v_all:.3f}", va="center", fontsize=7.4, color=CORAL, fontweight="bold")
        ax2.text(r.cramers_v_2008_only + 0.006, yc[i] - h / 2, f"{r.cramers_v_2008_only:.3f}", va="center", fontsize=7.4, color=NAVY)
    ax2.set_yticks(yc)
    ax2.set_yticklabels(cv["label"], fontsize=8.2)
    ax2.set_xlabel("Cramer's V Association Strength with Subscription", fontsize=9.2)
    ax2.set_xlim(0, 0.39)
    ax2.set_title("B. Macro Shift Inflates Pooled Associations 3x to 8x", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.9)
    ax2.grid(axis="x", linestyle="--", alpha=0.28)

    fig.suptitle("Customer Demographic Conversion Gaps vs. Within-Regime Association Check", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_demographics_and_cramersv.png", bbox_inches="tight")
    plt.close(fig)


def fig3_channel_confounding_and_fatigue() -> None:
    ch = pd.read_csv(TABLES_DIR / "02_channel_confounding_tests.csv")
    fat = pd.read_csv(TABLES_DIR / "02_campaign_fatigue.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Forest plot of Cellular vs Telephone AME (pp)
    short_s = [
        "1. Naive bivariate\n(all years)",
        "2. Year FE\nadjusted",
        "3. 26 Month-Block FE\n(clustered SE)",
        "4. Full controls +\nMonth-Block FE",
        "5a. 2008 only\n(cold mass)",
        "5b. 2009 only\n(transition)",
        "5c. 2010 only\n(warm targeted)",
    ]
    yy = np.arange(len(ch))[::-1]
    ccols = [CORAL, AMBER, TEAL, NAVY, SLATE, TEAL, CORAL]
    for yi, r, c in zip(yy, ch.itertuples(), ccols):
        ax1.errorbar(r.ame_pp, yi, xerr=[[r.ame_pp - r.ame_ci95_low_pp], [r.ame_ci95_high_pp - r.ame_pp]], fmt="o", color=c, ecolor=c, elinewidth=2.2, capsize=4, markersize=6.8, zorder=3)
        ax1.text(r.ame_ci95_high_pp + 0.8, yi, f"+{r.ame_pp:.1f} pp (OR={r.odds_ratio:.2f})", va="center", fontsize=7.6, fontweight="bold", color="#1e293b", bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88))
    ax1.axvline(0, color=LIGHT, linewidth=1.2)
    ax1.set_yticks(yy)
    ax1.set_yticklabels(short_s, fontsize=8.0)
    ax1.set_xlabel("Cellular Minus Telephone Effect (pp, 95% CI)", fontsize=9.2)
    ax1.set_xlim(-2, 47)
    ax1.set_title("A. Naive Mobile Advantage Drops Over 50% After Controls", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.28)

    # Panel B: Call fatigue raw vs 2008-only + adjusted AME annotations
    x = np.arange(len(fat))
    w = 0.36
    b1 = ax2.bar(x - w / 2, fat["conv_all_pct"], width=w, color=NAVY, alpha=0.88, label="All Years Raw Conv. %")
    b2 = ax2.bar(x + w / 2, fat["conv_2008_pct"], width=w, color=TEAL, alpha=0.88, label="2008 Cold-Only Conv. %")
    for bar, r in zip(b1, fat.itertuples()):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{r.conv_all_pct:.1f}%", ha="center", fontsize=7.3, fontweight="bold", color=NAVY)
    for bar, r in zip(b2, fat.itertuples()):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35, f"{r.conv_2008_pct:.1f}%", ha="center", fontsize=7.2, color=TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(fat["campaign_bucket"], rotation=20, ha="right", fontsize=8.0)
    ax2.set_ylabel("Subscription Rate (%)", fontsize=9.2)
    ax2.set_ylim(0, 16.5)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_title("B. Repeat-Call Diminishing Returns (6+ Calls = 8.2% of Vol.)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.9)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)
    # Inset note for adjusted AME
    ax2.text(
        0.53, 0.59,
        "Adjusted AME vs 1 call:\n  2 calls: -0.3 pp\n  3 calls: +0.4 pp\n  4-5 calls: -0.8 pp\n  6-9 calls: -2.2 pp\n  10+ calls: -4.4 pp",
        transform=ax2.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fff7ed", edgecolor="#fdba74", lw=0.8),
        color="#1e293b",
    )

    fig.suptitle("Confounding Audit: Mobile vs. Landline Effect & Call-Frequency Fatigue", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_channel_confounding_and_fatigue.png", bbox_inches="tight")
    plt.close(fig)


def fig4_leakage_and_temporal_audit() -> None:
    curves = json.loads((TABLES_DIR / "03_curves.json").read_text(encoding="utf-8"))
    bake = pd.read_csv(TABLES_DIR / "03_model_bakeoff_cv.csv")
    temp = pd.read_csv(TABLES_DIR / "03_temporal_validation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))

    # Panel A: Leakage ROC overlay (HistGBM on S0, S1, S2)
    ax1.plot([0, 1], [0, 1], color=LIGHT, linestyle="--", linewidth=1.1, label="Random Chance (0.500)")
    specs = [
        ("S0_leaked_duration", "S0: WITH duration (LEAKED)", CORAL, "-", 2.4),
        ("S1_precall_with_macro", "S1: Pre-call + Macro (5-fold)", NAVY, "-", 2.3),
        ("S2_precall_no_macro", "S2: Pre-call, NO macro (5-fold)", TEAL, "--", 2.2),
    ]
    for key, lbl, col, ls, lw in specs:
        pts = curves["roc_leak"][key]
        auc = float(bake[(bake["feature_set"] == key) & (bake["model"] == "Gradient Boosting (HistGBM)")]["roc_auc"].iloc[0])
        ax1.plot([p["x"] for p in pts], [p["y"] for p in pts], color=col, linestyle=ls, linewidth=lw, label=f"{lbl}: {auc:.3f}")
    ax1.annotate("Fake +0.146 AUC\nfrom post-call\nduration leakage", xy=(0.14, 0.90), xytext=(0.30, 0.56), arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1), fontsize=8.0, fontweight="bold", color=CORAL, bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#fdba74", lw=0.8))
    ax1.set_xlabel("False Positive Rate", fontsize=9.2)
    ax1.set_ylabel("True Positive Rate", fontsize=9.2)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_title("A. Post-Call Duration Leakage Audit (HistGBM ROC)", fontsize=10.7, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.8)
    ax1.grid(linestyle="--", alpha=0.25)

    # Panel B: Random 5-Fold CV vs Out-of-Time 2008-09 -> 2010 Test
    models = ["Logistic Regression", "Random Forest", "Gradient Boosting (HistGBM)"]
    short_m = ["Logistic\nRegression", "Random\nForest", "Gradient\nBoosting"]
    x = np.arange(len(models))
    w = 0.20
    cv_s1 = [float(bake[(bake["feature_set"] == "S1_precall_with_macro") & (bake["model"] == m)]["roc_auc"].iloc[0]) for m in models]
    cv_s2 = [float(bake[(bake["feature_set"] == "S2_precall_no_macro") & (bake["model"] == m)]["roc_auc"].iloc[0]) for m in models]
    t10_s1 = [float(temp[(temp["split"] == "Train 2008-09 -> Test 2010") & (temp["feature_set"] == "S1_precall_with_macro") & (temp["model"] == m)]["roc_auc"].iloc[0]) for m in models]
    t10_s2 = [float(temp[(temp["split"] == "Train 2008-09 -> Test 2010") & (temp["feature_set"] == "S2_precall_no_macro") & (temp["model"] == m)]["roc_auc"].iloc[0]) for m in models]

    bars_spec = [
        (x - 1.5 * w, cv_s1, NAVY, "Random CV: S1 (+macro)"),
        (x - 0.5 * w, cv_s2, "#64748b", "Random CV: S2 (no macro)"),
        (x + 0.5 * w, t10_s1, CORAL, "2010 Test: S1 (+macro)"),
        (x + 1.5 * w, t10_s2, TEAL, "2010 Test: S2 (no macro)"),
    ]
    for pos, vals, col, lbl in bars_spec:
        bs = ax2.bar(pos, vals, width=w - 0.01, color=col, alpha=0.92, label=lbl)
        for b, v in zip(bs, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=6.0, fontweight="bold", color="#1e293b", rotation=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_m, fontsize=8.8)
    ax2.set_ylabel("ROC-AUC", fontsize=9.2)
    ax2.set_ylim(0.50, 0.90)
    ax2.set_title("B. Out-of-Time 2010: S2 Beats S1 on Logit & GBM", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.1)
    ax2.grid(axis="y", linestyle="--", alpha=0.25)

    fig.suptitle("Two Leakage Traps: Post-Call Duration & Forward-in-Time Macro Shift (2008-09 to 2010)", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_leakage_and_temporal_audit.png", bbox_inches="tight")
    plt.close(fig)


def fig5_model_bakeoff_roc_pr() -> None:
    curves = json.loads((TABLES_DIR / "03_curves.json").read_text(encoding="utf-8"))
    bake = pd.read_csv(TABLES_DIR / "03_model_bakeoff_cv.csv")
    b1 = bake[(bake["feature_set"] == "S1_precall_with_macro") & (~bake["model"].str.contains("Platt"))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1))
    style = {
        "Gradient Boosting (HistGBM)": (NAVY, "-", 2.3),
        "Random Forest": (TEAL, "--", 2.1),
        "Logistic Regression": (AMBER, "-.", 2.0),
        "Decision Tree (d=5)": (CORAL, ":", 2.1),
    }

    ax1.plot([0, 1], [0, 1], color=LIGHT, linestyle="--", linewidth=1.1, label="Random (0.500)")
    for r in b1.itertuples():
        pts = curves["roc_s1"][r.model]
        c, ls, lw = style[r.model]
        ax1.plot([p["x"] for p in pts], [p["y"] for p in pts], color=c, linestyle=ls, linewidth=lw, label=f"{r.model.replace(' (HistGBM)','')} ({r.roc_auc:.3f})")
    ax1.set_xlabel("False Positive Rate", fontsize=9.2)
    ax1.set_ylabel("True Positive Rate", fontsize=9.2)
    ax1.set_title("A. Pre-Call + Macro (S1) ROC Curves", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.8)
    ax1.grid(linestyle="--", alpha=0.25)

    ax2.axhline(0.1127, color=LIGHT, linestyle="--", linewidth=1.2, label="No-skill base (11.3%)")
    for r in b1.itertuples():
        pts = curves["pr_s1"][r.model]
        c, ls, lw = style[r.model]
        ax2.plot([p["x"] for p in pts], [p["y"] for p in pts], color=c, linestyle=ls, linewidth=lw, label=f"{r.model.replace(' (HistGBM)','')} (PR-AUC {r.pr_auc:.3f})")
    ax2.set_xlabel("Recall (Share of Term Deposits Found)", fontsize=9.2)
    ax2.set_ylabel("Precision (Hit Rate Among Called Leads)", fontsize=9.2)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.02)
    ax2.set_title("B. Precision-Recall Curves (11.3% Imbalanced Outcome)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.8)
    ax2.grid(linestyle="--", alpha=0.25)

    fig.suptitle("Four-Model Pre-Call Bake-Off (5-Fold Stratified CV, No Duration Leakage)", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_model_bakeoff_roc_pr.png", bbox_inches="tight")
    plt.close(fig)


def fig6_calibration_and_perm_imp() -> None:
    curves = json.loads((TABLES_DIR / "03_curves.json").read_text(encoding="utf-8"))
    imp = pd.read_csv(TABLES_DIR / "03_permutation_importance.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # Panel A: Calibration curves
    ax1.plot([0, 0.72], [0, 0.72], color=LIGHT, linestyle="--", linewidth=1.2, label="Perfect Calibration")
    cal_styles = [
        ("Gradient Boosting (HistGBM)", NAVY, "o-", "HistGBM (raw)"),
        ("HistGBM + Platt Calib.", TEAL, "s--", "HistGBM + Platt"),
        ("Logistic Regression", AMBER, "^:", "Logistic Regression"),
    ]
    for key, col, fmt, lbl in cal_styles:
        pts = curves["calib_s1"][key]
        ax1.plot([p["pred"] for p in pts], [p["actual"] for p in pts], fmt, color=col, linewidth=2.0, markersize=4.8, label=lbl)
    ax1.set_xlabel("Mean Predicted Probability", fontsize=9.2)
    ax1.set_ylabel("Actual Conversion Rate", fontsize=9.2)
    ax1.set_xlim(0, 0.62)
    ax1.set_ylim(0, 0.62)
    ax1.set_title("A. 10-Bin Probability Calibration (S1)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.9)
    ax1.grid(linestyle="--", alpha=0.25)

    # Panel B: Side-by-side S1 vs S2 Top 6 Permutation Importances
    s1 = imp[imp["feature_set"] == "S1_precall_with_macro"].head(6).iloc[::-1]
    s2 = imp[imp["feature_set"] == "S2_precall_no_macro"].head(6).iloc[::-1]
    # Clean combined plot using two stacked sub-bars separated by gap
    y_all = np.concatenate([np.arange(6), np.arange(7.5, 13.5)])
    vals = np.concatenate([s2["importance_mean"].values, s1["importance_mean"].values])
    errs = np.concatenate([s2["importance_std"].values, s1["importance_std"].values])
    lbls = [f"S2: {f}" for f in s2["feature"]] + [f"S1: {f}" for f in s1["feature"]]
    bcols = [TEAL] * 6 + [NAVY] * 6
    bars = ax2.barh(y_all, vals, xerr=errs, color=bcols, height=0.68, alpha=0.90, ecolor=SLATE, capsize=2.3)
    for bar, v, sd in zip(bars, vals, errs):
        ax2.text(bar.get_width() + sd + 0.0018, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.4, fontweight="bold", color="#1e293b")
    ax2.axhline(6.25, color=LIGHT, linestyle="--", linewidth=1.1)
    ax2.text(0.068, 8.9, "S1 (+macro):\nTop 4 features are\nALL macro series", ha="right", va="center", fontsize=7.6, fontweight="bold", color=NAVY, bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff4fb", edgecolor="#cbd5e1", lw=0.8))
    ax2.text(0.068, 1.8, "S2 (no macro):\nChannel, prior contact,\nage & default lead", ha="right", va="center", fontsize=7.6, fontweight="bold", color=TEAL, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor="#99f6e4", lw=0.8))
    ax2.set_yticks(y_all)
    ax2.set_yticklabels(lbls, fontsize=7.8)
    ax2.set_xlabel("Permutation Importance (AUC Drop, 5 Repeats)", fontsize=9.2)
    ax2.set_xlim(0, 0.072)
    ax2.set_title("B. What Each Model Relies On (HistGBM)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.25)

    fig.suptitle("Probability Calibration & Feature Reliance: Why Macro-Heavy S1 Overfits the Regime", fontsize=12.3, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_calibration_and_perm_imp.png", bbox_inches="tight")
    plt.close(fig)


def fig7_lift_and_profit_budget() -> None:
    lift = pd.read_csv(TABLES_DIR / "03_decile_lift_s1.csv")
    prof = pd.read_csv(TABLES_DIR / "03b_profit_curve.csv")
    p_s1 = prof[prof["model_set"] == "S1 (Pre-call + Macro, HistGBM)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))

    # Panel A: Decile lift + cumulative capture
    x = lift["decile"].values
    bars = ax1.bar(x, lift["actual_conv_pct"], color=NAVY, alpha=0.88, width=0.66, label="Actual Conv. Rate % (left)")
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=6.9, color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"D{d}" for d in x], fontsize=8.3)
    ax1.set_xlabel("Ranked Lead Decile (D1 = Top 10% Scores, S1 HistGBM)", fontsize=9.0)
    ax1.set_ylabel("Actual Conversion Rate (%)", fontsize=9.2, color=NAVY)
    ax1.set_ylim(0, 72)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.grid(axis="y", linestyle="--", alpha=0.25)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_color(LIGHT)
    ax1b.plot(x, lift["cum_yes_capture_pct"], color=CORAL, marker="o", linewidth=2.3, markersize=4.8, label="Cum. Deposit Capture % (right)")
    ax1b.set_ylabel("Cumulative Deposits Captured (%)", fontsize=9.2, color=CORAL)
    ax1b.tick_params(axis="y", labelcolor=CORAL)
    ax1b.set_ylim(0, 128)
    ax1b.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1b.annotate("Top 20% = 64.6%\nof all deposits", xy=(2, 64.63), xytext=(4.2, 46), arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0), fontsize=7.9, fontweight="bold", color=CORAL, bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#fdba74", lw=0.8))
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.5)
    ax1.set_title("A. Decile Lift & Deposit Capture (D1 = 4.5x Avg)", fontsize=10.7, fontweight="bold", loc="left", pad=8)

    # Panel B: Illustrative profit curve by % of leads called (EUR 60/deposit)
    scens = [
        (2.0, NAVY, "EUR 2/call (3.3% BE)"),
        (4.0, TEAL, "EUR 4/call (6.7% BE)"),
        (5.0, CORAL, "EUR 5/call (8.3% BE)"),
    ]
    for cpc, col, lbl in scens:
        sub = p_s1[(p_s1["cost_per_call_eur"] == cpc) & (p_s1["value_per_deposit_eur"] == 60.0)].sort_values("call_pct")
        ax2.plot(sub["call_pct"], sub["net_profit_eur"] / 1000.0, color=col, linewidth=2.3, marker="o", markersize=3.2, label=lbl)
        best = sub.loc[sub["net_profit_eur"].idxmax()]
        ax2.scatter([best["call_pct"]], [best["net_profit_eur"] / 1000.0], color=col, s=68, zorder=5, edgecolor="white", linewidth=1.2)
        if cpc == 5.0:
            ax2.text(best["call_pct"] + 2.5, best["net_profit_eur"] / 1000.0 - 20, f"Opt: {int(best['call_pct'])}%\n(EUR {best['net_profit_eur']/1000:.0f}k)", ha="center", fontsize=6.9, fontweight="bold", color=col, bbox=dict(facecolor="#fff7ed", edgecolor="#fdba74", boxstyle="round,pad=0.25", lw=0.7))
        else:
            ax2.text(best["call_pct"], best["net_profit_eur"] / 1000.0 + 7.5, f"Opt: {int(best['call_pct'])}%\n(EUR {best['net_profit_eur']/1000:.0f}k)", ha="center", fontsize=6.9, fontweight="bold", color=col)
    ax2.set_xlabel("Share of Leads Called (% Ranked Top-Down)", fontsize=9.2)
    ax2.set_ylabel("Illustrative Net Profit (EUR Thousands)", fontsize=9.2)
    ax2.set_xlim(0, 105)
    ax2.set_ylim(50, 226)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_title("B. Illustrative Call-Budget Profit Curve (EUR 60/deposit)", fontsize=10.7, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.64, 0.03), frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.5)
    ax2.grid(linestyle="--", alpha=0.25)

    fig.suptitle("Turning Scores Into Call-Center Capacity Decisions (Illustrative Deposit Value Scenarios)", fontsize=12.3, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_lift_and_profit_budget.png", bbox_inches="tight")
    plt.close(fig)


def fig8_balance_companion_and_ab_power() -> None:
    bal = pd.read_csv(TABLES_DIR / "03b_balance_tiers.csv")
    pwr = pd.read_csv(TABLES_DIR / "03b_ab_power_grid.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))

    # Panel A: Companion bank-full.csv account balance tiers
    x = np.arange(len(bal))
    bcols = [CORAL, SLATE, TEAL, NAVY, NAVY]
    bars = ax1.bar(x, bal["conv_pct"], color=bcols, width=0.62, alpha=0.90)
    lo = bal["conv_pct"] - bal["ci95_low"]
    hi = bal["ci95_high"] - bal["conv_pct"]
    ax1.errorbar(x, bal["conv_pct"], yerr=[lo, hi], fmt="none", ecolor="#0f172a", elinewidth=1.2, capsize=3)
    for bar, r in zip(bars, bal.itertuples()):
        ax1.text(bar.get_x() + bar.get_width() / 2, r.ci95_high + 0.6, f"{r.conv_pct:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax1.axhline(11.70, color=SLATE, linestyle="--", linewidth=1.1, label="bank-full avg (11.7%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Negative\n(<0 EUR)", "0-499\nEUR", "500-1,999\nEUR", "2,000-9,999\nEUR", "10,000+\nEUR"], fontsize=8.0)
    ax1.set_ylabel("Subscription Rate (%, 95% Wilson CI)", fontsize=9.2)
    ax1.set_ylim(0, 23.5)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("A. Companion Check: Account Balance (bank-full, n=45,211)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.25)
    ax1.text(
        0.03, 0.72,
        "Adjusted loan drag\n(no duration):\n  Housing loan: -4.7 pp\n  Personal loan: -3.2 pp",
        transform=ax1.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor=LIGHT, lw=0.8),
        color="#1e293b",
    )

    # Panel B: A/B Test Power Curves (80% power MDE vs n per arm)
    pcols = {5: TEAL, 11: NAVY, 15: AMBER, 25: CORAL}
    for p0, col in pcols.items():
        sub = pwr[pwr["baseline_conv_pct"] == p0].sort_values("n_per_arm")
        ax2.plot(sub["n_per_arm"] / 1000.0, sub["mde_80pct_pp"], color=col, marker="o", linewidth=2.2, markersize=4.5, label=f"Baseline {p0}%")
    ax2.axhline(2.0, color=SLATE, linestyle="--", linewidth=1.1, label="Target lift: +2.0 pp")
    ax2.set_xlabel("Sample Size per Arm (Thousands, 50/50 Split)", fontsize=9.2)
    ax2.set_ylabel("Minimum Detectable Effect (pp, 80% Power)", fontsize=9.2)
    ax2.set_xlim(0.2, 10.5)
    ax2.set_ylim(0, 8.5)
    ax2.set_title("B. A/B Outreach Experiment Power Sizing (alpha = 0.05)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.9)
    ax2.grid(linestyle="--", alpha=0.25)

    fig.suptitle("Liquidity Signals (Companion File) & Statistical Power for Outreach Experiments", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig8_balance_companion_and_ab_power.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_regime_shift_timeline()
    fig2_demographics_and_cramersv()
    fig3_channel_confounding_and_fatigue()
    fig4_leakage_and_temporal_audit()
    fig5_model_bakeoff_roc_pr()
    fig6_calibration_and_perm_imp()
    fig7_lift_and_profit_budget()
    fig8_balance_companion_and_ab_power()
    print(f"Saved 8 300-DPI figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
