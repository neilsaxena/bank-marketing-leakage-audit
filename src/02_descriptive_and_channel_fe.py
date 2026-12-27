"""
02_descriptive_and_channel_fe.py
Statistical profiling with Wilson 95% CIs, Cramers V ranking (full vs 2008-only),
naive vs month-block fixed-effects channel test (cellular vs telephone),
call-fatigue diminishing returns curve (raw vs adjusted), and poutcome x year
decomposition.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency, norm

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return 0.0, 0.0
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - half) * 100, min(1.0, center + half) * 100


def cramers_v(col: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    ct = pd.crosstab(col, y)
    chi2, p, _, _ = chi2_contingency(ct)
    n = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0.0
    return float(chi2), float(p), float(v)


def extract_ame_and_or(res, term: str, label: str, n_obs: int) -> dict:
    b = float(res.params[term])
    se = float(res.bse[term])
    pval = float(res.pvalues[term])
    or_val = float(np.exp(b))
    or_lo = float(np.exp(b - 1.96 * se))
    or_hi = float(np.exp(b + 1.96 * se))
    mfx = res.get_margeff(at="overall", method="dydx")
    m_df = mfx.summary_frame()
    ame_pp = float(m_df.loc[term, "dy/dx"]) * 100
    ame_se = float(m_df.loc[term, "Std. Err."]) * 100
    return {
        "specification": label,
        "n_obs": int(n_obs),
        "coef_log_odds": round(b, 4),
        "se_log_odds": round(se, 4),
        "odds_ratio": round(or_val, 3),
        "or_ci95_low": round(or_lo, 3),
        "or_ci95_high": round(or_hi, 3),
        "ame_pp": round(ame_pp, 2),
        "ame_ci95_low_pp": round(ame_pp - 1.96 * ame_se, 2),
        "ame_ci95_high_pp": round(ame_pp + 1.96 * ame_se, 2),
        "p_value": round(pval, 6),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "bank_additional_clean.csv")
    df["is_cellular"] = (df["contact"] == "cellular").astype(int)
    df["log_campaign"] = np.log(df["campaign"].clip(1))
    # Avoid exact collinearity: housing=="unknown" and loan=="unknown" are the exact same 990 rows,
    # and default=="yes" has only 3 rows (quasi-complete separation).
    df["housing_yes"] = (df["housing"] == "yes").astype(int)
    df["loan_yes"] = (df["loan"] == "yes").astype(int)
    df["loan_unknown"] = (df["housing"] == "unknown").astype(int)
    df["default_unknown"] = (df["default"] == "unknown").astype(int)

    # 1. Subgroup conversion rates with Wilson 95% CIs
    dims = [
        ("year", "Year"),
        ("age_group", "Age group"),
        ("job", "Job"),
        ("education", "Education"),
        ("marital", "Marital status"),
        ("default", "Credit default"),
        ("housing", "Housing loan"),
        ("loan", "Personal loan"),
        ("contact", "Contact channel"),
        ("poutcome", "Previous outcome"),
        ("pdays_bucket", "Days since prev. contact"),
        ("campaign_bucket", "Calls this campaign"),
        ("day_of_week", "Day of week"),
        ("month", "Month"),
    ]
    sub_rows = []
    for col, pretty in dims:
        grp = df.groupby(col)["y_bin"].agg(["count", "sum"]).reset_index()
        for r in grp.itertuples(index=False):
            lo, hi = wilson_ci(int(r.sum), int(r.count))
            sub_rows.append({
                "dimension": pretty,
                "category": str(getattr(r, col)),
                "n_calls": int(r.count),
                "share_calls_pct": round(r.count / len(df) * 100, 2),
                "n_yes": int(r.sum),
                "conv_pct": round(r.sum / r.count * 100, 2),
                "ci95_low": round(lo, 2),
                "ci95_high": round(hi, 2),
            })
    pd.DataFrame(sub_rows).to_csv(TABLES_DIR / "02_subgroup_conversions.csv", index=False)

    # 2. Cramers V ranking (Full sample vs 2008-only cold mass regime)
    df08 = df[df["year"] == 2008].copy()
    cv_rows = []
    for col, pretty in dims:
        if col == "year":
            continue
        chi_all, p_all, v_all = cramers_v(df[col], df["y_bin"])
        chi_08, p_08, v_08 = cramers_v(df08[col], df08["y_bin"]) if df08[col].nunique() > 1 else (0.0, 1.0, 0.0)
        cv_rows.append({
            "feature": col,
            "label": pretty,
            "cramers_v_all": round(v_all, 4),
            "p_value_all": round(p_all, 6),
            "cramers_v_2008_only": round(v_08, 4),
            "p_value_2008": round(p_08, 6),
            "shift_ratio": round(v_all / v_08, 2) if v_08 > 0.005 else np.nan,
        })
    cv_df = pd.DataFrame(cv_rows).sort_values("cramers_v_all", ascending=False).reset_index(drop=True)
    cv_df.to_csv(TABLES_DIR / "02_cramers_v_ranking.csv", index=False)

    # 3. Naive vs Adjusted Channel Test (cellular vs telephone)
    # Note: In 2008, some blocks are 100% telephone or nearly 100% cellular; keep mixed blocks check too!
    ch_rows = []
    m1 = smf.logit("y_bin ~ is_cellular", data=df).fit(disp=False)
    ch_rows.append(extract_ame_and_or(m1, "is_cellular", "1. Naive bivariate (all years)", len(df)))

    m2 = smf.logit("y_bin ~ is_cellular + C(year)", data=df).fit(disp=False)
    ch_rows.append(extract_ame_and_or(m2, "is_cellular", "2. Adjusted: Year FE", len(df)))

    m3 = smf.logit("y_bin ~ is_cellular + C(block_id)", data=df).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": df["block_id"]}
    )
    ch_rows.append(extract_ame_and_or(m3, "is_cellular", "3. Adjusted: 26 Month-Block FE (clustered)", len(df)))

    # Full controls + 26 Month-Block FE
    m4 = smf.logit(
        "y_bin ~ is_cellular + log_campaign + C(poutcome) + C(age_group) + C(job) + C(education) + default_unknown + housing_yes + loan_yes + loan_unknown + C(block_id)",
        data=df,
    ).fit(disp=False, maxiter=100, cov_type="cluster", cov_kwds={"groups": df["block_id"]})
    ch_rows.append(extract_ame_and_or(m4, "is_cellular", "4. Full controls + Month-Block FE (clustered)", len(df)))

    # Within-year subsamples (separating cold mass 2008 from 2009 and 2010!)
    for yr in [2008, 2009, 2010]:
        sub = df[df["year"] == yr].copy()
        if sub["is_cellular"].nunique() == 2:
            my = smf.logit("y_bin ~ is_cellular", data=sub).fit(disp=False)
            ch_rows.append(extract_ame_and_or(my, "is_cellular", f"5. Subsample: {yr} only (raw)", len(sub)))

    ch_df = pd.DataFrame(ch_rows)
    ch_df.to_csv(TABLES_DIR / "02_channel_confounding_tests.csv", index=False)

    # 4. Call-fatigue diminishing returns curve (campaign buckets)
    c_order = ["1 call", "2 calls", "3 calls", "4-5 calls", "6-9 calls", "10+ calls"]
    # Adjusted logit vs 1 call (reference category)
    df["camp_cat"] = pd.Categorical(df["campaign_bucket"], categories=c_order, ordered=True)
    mf = smf.logit(
        "y_bin ~ C(camp_cat) + is_cellular + C(poutcome) + C(age_group) + default_unknown + C(block_id)",
        data=df,
    ).fit(disp=False, maxiter=100, cov_type="cluster", cov_kwds={"groups": df["block_id"]})
    mfx_f = mf.get_margeff(at="overall", method="dydx").summary_frame()

    fat_rows = []
    for i, cat in enumerate(c_order):
        sub_all = df[df["campaign_bucket"] == cat]
        sub_08 = df08[df08["campaign_bucket"] == cat]
        lo_a, hi_a = wilson_ci(int(sub_all["y_bin"].sum()), len(sub_all))
        lo_08, hi_08 = wilson_ci(int(sub_08["y_bin"].sum()), len(sub_08))
        if i == 0:
            ame_pp, ame_lo, ame_hi, pval = 0.0, 0.0, 0.0, np.nan
        else:
            term = f"C(camp_cat)[T.{cat}]"
            ame_pp = float(mfx_f.loc[term, "dy/dx"]) * 100
            ame_se = float(mfx_f.loc[term, "Std. Err."]) * 100
            ame_lo, ame_hi = ame_pp - 1.96 * ame_se, ame_pp + 1.96 * ame_se
            pval = float(mf.pvalues[term])
        fat_rows.append({
            "campaign_bucket": cat,
            "n_calls": int(len(sub_all)),
            "share_calls_pct": round(len(sub_all) / len(df) * 100, 2),
            "conv_all_pct": round(float(sub_all["y_bin"].mean() * 100), 2),
            "ci95_low_all": round(lo_a, 2),
            "ci95_high_all": round(hi_a, 2),
            "conv_2008_pct": round(float(sub_08["y_bin"].mean() * 100), 2) if len(sub_08) else np.nan,
            "adj_ame_vs_1call_pp": round(ame_pp, 2),
            "adj_ame_ci_low": round(ame_lo, 2),
            "adj_ame_ci_high": round(ame_hi, 2),
            "p_value": round(pval, 6) if np.isfinite(pval) else np.nan,
        })
    fat_df = pd.DataFrame(fat_rows)
    fat_df.to_csv(TABLES_DIR / "02_campaign_fatigue.csv", index=False)

    # 5. Previous outcome x year breakdown
    py_df = (
        df.groupby(["year", "poutcome"], as_index=False)
        .agg(
            n_calls=("y_bin", "count"),
            n_yes=("y_bin", "sum"),
            conv_pct=("y_bin", lambda s: round(float(s.mean() * 100), 2)),
        )
    )
    py_df["share_of_year_calls_pct"] = (
        py_df["n_calls"] / py_df.groupby("year")["n_calls"].transform("sum") * 100
    ).round(1)
    py_df.to_csv(TABLES_DIR / "02_poutcome_by_year.csv", index=False)

    # Cellular share by year check
    cy_df = (
        df.groupby(["year", "contact"], as_index=False)
        .agg(
            n_calls=("y_bin", "count"),
            conv_pct=("y_bin", lambda s: round(float(s.mean() * 100), 2)),
        )
    )
    cy_df.to_csv(TABLES_DIR / "02_contact_by_year.csv", index=False)

    print("=== TOP 10 CRAMERS V (ALL VS 2008 ONLY) ===")
    print(cv_df.head(10).to_string(index=False))
    print("\n=== CHANNEL CONFOUNDING TESTS (CELLULAR VS TELEPHONE) ===")
    print(ch_df[["specification", "n_obs", "odds_ratio", "ame_pp", "ame_ci95_low_pp", "ame_ci95_high_pp", "p_value"]].to_string(index=False))
    print("\n=== CALL FATIGUE ===")
    print(fat_df[["campaign_bucket", "n_calls", "share_calls_pct", "conv_all_pct", "conv_2008_pct", "adj_ame_vs_1call_pp"]].to_string(index=False))
    print("\n=== CONTACT BY YEAR ===")
    print(cy_df.to_string(index=False))
    print("\n=== POUTCOME BY YEAR ===")
    print(py_df.to_string(index=False))


if __name__ == "__main__":
    main()
