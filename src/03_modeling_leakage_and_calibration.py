"""
03_modeling_leakage_and_calibration.py
Four-model tabular bake-off (Logistic Regression, Decision Tree, Random Forest,
HistGradientBoosting) with NO deep learning, NO LLMs, and NO SVM.
Runs three critical validation experiments:
  1. Post-call leakage audit (with duration [INVALID] vs pre-call only)
  2. Out-of-time temporal audit (2008->2009 and 2008-09->2010) comparing
     macro-included vs macro-free deployable pre-call models
  3. Imbalance metrics (PR-AUC, tuned F1, Precision/Recall), Platt calibration,
     decile lift, Logistic Regression AMEs, tree rules, and permutation importance.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
import statsmodels.formula.api as smf

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def make_preprocessor(num_cols, cat_cols, scale_num=True, dense=True):
    num_t = StandardScaler() if scale_num else "passthrough"
    cat_t = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    return ColumnTransformer([("num", num_t, num_cols), ("cat", cat_t, cat_cols)])


def make_models(num_cols, cat_cols):
    return {
        "Logistic Regression": Pipeline([
            ("pre", make_preprocessor(num_cols, cat_cols, scale_num=True, dense=True)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "Decision Tree (d=5)": Pipeline([
            ("pre", make_preprocessor(num_cols, cat_cols, scale_num=False, dense=True)),
            ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=80, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("pre", make_preprocessor(num_cols, cat_cols, scale_num=False, dense=True)),
            ("clf", RandomForestClassifier(n_estimators=250, max_depth=12, min_samples_leaf=25, random_state=42, n_jobs=-1)),
        ]),
        "Gradient Boosting (HistGBM)": Pipeline([
            ("pre", make_preprocessor(num_cols, cat_cols, scale_num=False, dense=True)),
            ("clf", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=220, min_samples_leaf=40, random_state=42)),
        ]),
    }


def eval_probs(y_true: np.ndarray, probs: np.ndarray) -> dict:
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    auc = float(roc_auc_score(y_true, p))
    ap = float(average_precision_score(y_true, p))
    brier = float(brier_score_loss(y_true, p))
    ll = float(log_loss(y_true, p))

    # Best F1 threshold scan (safe divide avoiding warnings)
    prec_c, rec_c, th_c = precision_recall_curve(y_true, p)
    denom = prec_c[:-1] + rec_c[:-1]
    f1s = np.divide(2 * prec_c[:-1] * rec_c[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
    best_idx = int(np.argmax(f1s))
    best_th = float(th_c[best_idx])
    yhat_best = (p >= best_th).astype(int)

    # Top 10% and 20% capture/lift
    order = np.argsort(-p)
    base = float(y_true.mean())
    k10 = max(1, int(round(0.10 * len(y_true))))
    k20 = max(1, int(round(0.20 * len(y_true))))
    return {
        "roc_auc": round(auc, 4),
        "pr_auc": round(ap, 4),
        "brier": round(brier, 4),
        "log_loss": round(ll, 4),
        "f1_at_05": round(float(f1_score(y_true, (p >= 0.5).astype(int), zero_division=0)), 4),
        "best_th": round(best_th, 3),
        "best_f1": round(float(f1s[best_idx]), 4),
        "prec_at_best_th": round(float(precision_score(y_true, yhat_best, zero_division=0)), 4),
        "rec_at_best_th": round(float(recall_score(y_true, yhat_best, zero_division=0)), 4),
        "top10_capture_pct": round(float(y_true[order[:k10]].sum() / y_true.sum() * 100), 2),
        "top20_capture_pct": round(float(y_true[order[:k20]].sum() / y_true.sum() * 100), 2),
        "top10_lift": round(float(y_true[order[:k10]].mean() / base), 2),
        "top20_lift": round(float(y_true[order[:k20]].mean() / base), 2),
    }


def downsample_curve(xs, ys, n=75):
    idx = np.linspace(0, len(xs) - 1, min(n, len(xs))).astype(int)
    return [{"x": round(float(xs[i]), 4), "y": round(float(ys[i]), 4)} for i in idx]


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "bank_additional_clean.csv")
    y = df["y_bin"].values

    # Feature sets
    cat_base = ["job", "marital", "education", "default", "housing", "loan", "contact", "day_of_week", "poutcome", "pdays_bucket"]
    num_base = ["age", "campaign", "previous", "was_prev_contacted"]
    cat_macro = cat_base + ["month"]
    num_macro = num_base + ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

    feature_sets = {
        "S0_leaked_duration": (num_macro + ["duration"], cat_macro),
        "S1_precall_with_macro": (num_macro, cat_macro),
        "S2_precall_no_macro": (num_base, cat_base),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    bake_rows = []
    oof_store = {}
    curves = {"roc_s1": {}, "pr_s1": {}, "roc_leak": {}, "calib_s1": {}}

    # 1. 5-Fold Stratified CV across all 3 feature sets x 4 models
    for fs_name, (n_cols, c_cols) in feature_sets.items():
        X = df[n_cols + c_cols].copy()
        print(f"\nRunning 5-Fold CV on {fs_name} ({len(n_cols)} num, {len(c_cols)} cat)...")
        models = make_models(n_cols, c_cols)
        for m_name, model in models.items():
            oof = np.zeros(len(y), dtype=float)
            for tr, va in skf.split(X, y):
                model.fit(X.iloc[tr], y[tr])
                oof[va] = model.predict_proba(X.iloc[va])[:, 1]
            metrics = eval_probs(y, oof)
            metrics.update({"feature_set": fs_name, "model": m_name})
            bake_rows.append(metrics)
            oof_store[(fs_name, m_name)] = oof
            print(f"  {m_name:28s} | AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} | F1*={metrics['best_f1']:.4f} | Top20%={metrics['top20_capture_pct']:.1f}%")

            if fs_name == "S1_precall_with_macro":
                fpr, tpr, _ = roc_curve(y, oof)
                prec, rec, _ = precision_recall_curve(y, oof)
                curves["roc_s1"][m_name] = downsample_curve(fpr, tpr)
                curves["pr_s1"][m_name] = downsample_curve(rec[::-1], prec[::-1])
                # 10-bin calibration (quantile bins)
                qb = pd.qcut(oof, q=10, labels=False, duplicates="drop")
                cb = pd.DataFrame({"y": y, "p": oof, "b": qb}).groupby("b").agg(mp=("p", "mean"), ar=("y", "mean"), n=("y", "count"))
                curves["calib_s1"][m_name] = [{"pred": round(float(r.mp), 4), "actual": round(float(r.ar), 4), "n": int(r.n)} for r in cb.itertuples()]

        # Save HistGBM ROC for leakage overlay chart
        oof_h = oof_store[(fs_name, "Gradient Boosting (HistGBM)")]
        fpr_h, tpr_h, _ = roc_curve(y, oof_h)
        curves["roc_leak"][fs_name] = downsample_curve(fpr_h, tpr_h)

    # Also test Platt calibration on HistGBM (S1) using SHUFFLED StratifiedKFold (rows are chronologically sorted!)
    n1, c1 = feature_sets["S1_precall_with_macro"]
    X1 = df[n1 + c1].copy()
    oof_platt = np.zeros(len(y), dtype=float)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for tr, va in skf.split(X1, y):
        base_pipe = make_models(n1, c1)["Gradient Boosting (HistGBM)"]
        cal_clf = CalibratedClassifierCV(base_pipe, method="sigmoid", cv=inner_cv)
        cal_clf.fit(X1.iloc[tr], y[tr])
        oof_platt[va] = cal_clf.predict_proba(X1.iloc[va])[:, 1]
    platt_m = eval_probs(y, oof_platt)
    platt_m.update({"feature_set": "S1_precall_with_macro", "model": "HistGBM + Platt Calib."})
    bake_rows.append(platt_m)
    qb_p = pd.qcut(oof_platt, q=10, labels=False, duplicates="drop")
    cbp = pd.DataFrame({"y": y, "p": oof_platt, "b": qb_p}).groupby("b").agg(mp=("p", "mean"), ar=("y", "mean"), n=("y", "count"))
    curves["calib_s1"]["HistGBM + Platt Calib."] = [{"pred": round(float(r.mp), 4), "actual": round(float(r.ar), 4), "n": int(r.n)} for r in cbp.itertuples()]

    bake_df = pd.DataFrame(bake_rows)
    bake_df.to_csv(TABLES_DIR / "03_model_bakeoff_cv.csv", index=False)

    # Save best S1 & S2 OOF probabilities for profit curve script
    pd.DataFrame({
        "y_bin": y,
        "year": df["year"],
        "block_id": df["block_id"],
        "campaign": df["campaign"],
        "p_s1_histgbm": oof_store[("S1_precall_with_macro", "Gradient Boosting (HistGBM)")],
        "p_s1_platt": oof_platt,
        "p_s1_logit": oof_store[("S1_precall_with_macro", "Logistic Regression")],
        "p_s2_histgbm": oof_store[("S2_precall_no_macro", "Gradient Boosting (HistGBM)")],
        "p_s2_logit": oof_store[("S2_precall_no_macro", "Logistic Regression")],
    }).to_csv(DATA_DIR / "oof_predictions.csv", index=False)

    # 2. True Out-of-Time Temporal Audit (2008->2009 and 2008-09->2010)
    print("\nRunning Out-of-Time Temporal Validation...")
    temp_rows = []
    splits = [
        ("Train 2008 -> Test 2009", df["year"] == 2008, df["year"] == 2009),
        ("Train 2008-09 -> Test 2010", df["year"].isin([2008, 2009]), df["year"] == 2010),
    ]
    for sp_lbl, tr_m, te_m in splits:
        y_tr, y_te = y[tr_m], y[te_m]
        for fs_name in ["S1_precall_with_macro", "S2_precall_no_macro"]:
            nc, cc = feature_sets[fs_name]
            X_tr, X_te = df.loc[tr_m, nc + cc], df.loc[te_m, nc + cc]
            for m_name in ["Logistic Regression", "Random Forest", "Gradient Boosting (HistGBM)"]:
                mdl = make_models(nc, cc)[m_name]
                mdl.fit(X_tr, y_tr)
                p_te = mdl.predict_proba(X_te)[:, 1]
                mt = eval_probs(y_te, p_te)
                temp_rows.append({
                    "split": sp_lbl,
                    "feature_set": fs_name,
                    "model": m_name,
                    "n_train": int(tr_m.sum()),
                    "n_test": int(te_m.sum()),
                    "train_conv_pct": round(float(y_tr.mean() * 100), 2),
                    "test_conv_pct": round(float(y_te.mean() * 100), 2),
                    "mean_pred_pct": round(float(p_te.mean() * 100), 2),
                    "roc_auc": mt["roc_auc"],
                    "pr_auc": mt["pr_auc"],
                    "brier": mt["brier"],
                    "top20_capture_pct": mt["top20_capture_pct"],
                    "top20_lift": mt["top20_lift"],
                })
    temp_df = pd.DataFrame(temp_rows)
    temp_df.to_csv(TABLES_DIR / "03_temporal_validation.csv", index=False)
    print(temp_df[["split", "feature_set", "model", "test_conv_pct", "mean_pred_pct", "roc_auc", "brier"]].to_string(index=False))

    # 3. Decile Lift Tables (S1 HistGBM and S2 HistGBM)
    for tag, oof_arr in [
        ("s1", oof_store[("S1_precall_with_macro", "Gradient Boosting (HistGBM)")]),
        ("s2", oof_store[("S2_precall_no_macro", "Gradient Boosting (HistGBM)")]),
    ]:
        tmp = pd.DataFrame({"p": oof_arr, "y": y}).sort_values("p", ascending=False).reset_index(drop=True)
        tmp["decile"] = pd.qcut(tmp.index, q=10, labels=list(range(1, 11)))
        base = float(y.mean())
        lt = tmp.groupby("decile", observed=False).agg(
            n_leads=("y", "count"),
            avg_pred_pct=("p", lambda s: round(float(s.mean() * 100), 2)),
            actual_conv_pct=("y", lambda s: round(float(s.mean() * 100), 2)),
            n_yes=("y", "sum"),
        ).reset_index()
        lt["decile"] = lt["decile"].astype(int)
        lt["lift_vs_avg"] = (lt["actual_conv_pct"] / (base * 100)).round(2)
        lt["cum_yes_capture_pct"] = (lt["n_yes"].cumsum() / lt["n_yes"].sum() * 100).round(2)
        lt.to_csv(TABLES_DIR / f"03_decile_lift_{tag}.csv", index=False)

    # 4. Permutation Importance on S1 & S2 (HistGBM, held-out 1-fold slice for speed & honesty)
    tr_idx, va_idx = next(skf.split(X1, y))
    imp_all = []
    for fs_name in ["S1_precall_with_macro", "S2_precall_no_macro"]:
        nc, cc = feature_sets[fs_name]
        X_fs = df[nc + cc]
        pipe = make_models(nc, cc)["Gradient Boosting (HistGBM)"]
        pipe.fit(X_fs.iloc[tr_idx], y[tr_idx])
        pi = permutation_importance(pipe, X_fs.iloc[va_idx], y[va_idx], scoring="roc_auc", n_repeats=5, random_state=42)
        for f, m, sd in zip(nc + cc, pi.importances_mean, pi.importances_std):
            imp_all.append({
                "feature_set": fs_name, "feature": f,
                "importance_mean": round(float(m), 4), "importance_std": round(float(sd), 4),
            })
    imp_df = pd.DataFrame(imp_all).sort_values(["feature_set", "importance_mean"], ascending=[True, False])
    imp_df.to_csv(TABLES_DIR / "03_permutation_importance.csv", index=False)

    # 5. Interpretable Logistic Regression AMEs & Dashboard Lead Estimator Coefficients
    # Use clean formula model on S2 (customer + outreach) for stable cross-regime Lead Estimator!
    df_m = df.copy()
    df_m["is_cellular"] = (df_m["contact"] == "cellular").astype(int)
    df_m["log_campaign"] = np.log(df_m["campaign"].clip(1))
    df_m["housing_yes"] = (df_m["housing"] == "yes").astype(int)
    df_m["loan_yes"] = (df_m["loan"] == "yes").astype(int)
    df_m["loan_unknown"] = (df_m["housing"] == "unknown").astype(int)
    df_m["default_unknown"] = (df_m["default"] == "unknown").astype(int)
    formula_s2 = (
        "y_bin ~ is_cellular + log_campaign + C(poutcome, Treatment('nonexistent')) "
        "+ C(age_group, Treatment('30-39')) + C(education, Treatment('university.degree')) "
        "+ default_unknown + housing_yes + loan_yes + loan_unknown "
        "+ C(marital, Treatment('married')) + C(year, Treatment(2008))"
    )
    sm_res = smf.logit(formula_s2, data=df_m).fit(disp=False, maxiter=100)
    mfx_s2 = sm_res.get_margeff(at="overall", method="dydx").summary_frame()
    ame_rows = []
    for term in sm_res.params.index:
        if term == "Intercept":
            continue
        b = float(sm_res.params[term])
        se = float(sm_res.bse[term])
        ame_pp = float(mfx_s2.loc[term, "dy/dx"]) * 100
        ame_se = float(mfx_s2.loc[term, "Std. Err."]) * 100
        ame_rows.append({
            "term": term,
            "coef": round(b, 4),
            "odds_ratio": round(float(np.exp(b)), 3),
            "ame_pp": round(ame_pp, 2),
            "ci95_low_pp": round(ame_pp - 1.96 * ame_se, 2),
            "ci95_high_pp": round(ame_pp + 1.96 * ame_se, 2),
            "p_value": round(float(sm_res.pvalues[term]), 6),
        })
    ame_df = pd.DataFrame(ame_rows).sort_values("ame_pp", key=abs, ascending=False)
    ame_df.to_csv(TABLES_DIR / "03_logit_ame.csv", index=False)

    # Export Lead Estimator coefficients JSON (exact intercept + log-odds terms)
    lead_coefs = {
        "intercept": round(float(sm_res.params["Intercept"]), 5),
        "terms": {k: round(float(v), 5) for k, v in sm_res.params.items() if k != "Intercept"},
    }
    (TABLES_DIR / "03_lead_estimator_coefs.json").write_text(json.dumps(lead_coefs, indent=2), encoding="utf-8")

    # 6. Readable shallow Decision Tree rules (depth=3 on S1 for manager checklist)
    dt_pre = make_preprocessor(n1, c1, scale_num=False, dense=True)
    Xt = dt_pre.fit_transform(X1)
    dt_small = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=42)
    dt_small.fit(Xt, y)
    rules_txt = export_text(dt_small, feature_names=list(dt_pre.get_feature_names_out()))
    (TABLES_DIR / "03_tree_rules.txt").write_text(rules_txt, encoding="utf-8")

    (TABLES_DIR / "03_curves.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")

    print("\n=== DONE MODELING SUITE ===")
    print("Saved 03_model_bakeoff_cv.csv, 03_temporal_validation.csv, 03_decile_lift_*.csv, 03_logit_ame.csv, 03_curves.json")


if __name__ == "__main__":
    main()
