"""
05_build_html_dashboard.py
Builds a 100% self-contained, offline-ready, light-theme HTML/CSS/JS dashboard
for UCI Bank Marketing (May 2008 to Nov 2010 + bank-full.csv check).
Zero external CDNs, zero server required, explicit All/checkmark filter UX.
"""

import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = BASE_DIR / "outputs" / "tables"
OUT_HTML = BASE_DIR / "dashboard" / "index.html"


def build_payload() -> dict:
    etl = json.loads((TABLES_DIR / "00_etl_audit.json").read_text(encoding="utf-8"))
    tl = pd.read_csv(TABLES_DIR / "01_timeline_26_blocks.csv").to_dict(orient="records")
    yr = pd.read_csv(TABLES_DIR / "01_yearly_regime_summary.csv").to_dict(orient="records")
    unk = pd.read_csv(TABLES_DIR / "01_unknown_audit.csv").astype(object).fillna("").to_dict(orient="records")

    sub = pd.read_csv(TABLES_DIR / "02_subgroup_conversions.csv").to_dict(orient="records")
    cv = pd.read_csv(TABLES_DIR / "02_cramers_v_ranking.csv").astype(object).fillna("").to_dict(orient="records")
    ch = pd.read_csv(TABLES_DIR / "02_channel_confounding_tests.csv").to_dict(orient="records")
    fat = pd.read_csv(TABLES_DIR / "02_campaign_fatigue.csv").astype(object).fillna("").to_dict(orient="records")
    py = pd.read_csv(TABLES_DIR / "02_poutcome_by_year.csv").to_dict(orient="records")

    bake = pd.read_csv(TABLES_DIR / "03_model_bakeoff_cv.csv").to_dict(orient="records")
    temp = pd.read_csv(TABLES_DIR / "03_temporal_validation.csv").to_dict(orient="records")
    lift_s1 = pd.read_csv(TABLES_DIR / "03_decile_lift_s1.csv").to_dict(orient="records")
    lift_s2 = pd.read_csv(TABLES_DIR / "03_decile_lift_s2.csv").to_dict(orient="records")
    imp = pd.read_csv(TABLES_DIR / "03_permutation_importance.csv").to_dict(orient="records")
    ame = pd.read_csv(TABLES_DIR / "03_logit_ame.csv").to_dict(orient="records")
    lead_coefs = json.loads((TABLES_DIR / "03_lead_estimator_coefs.json").read_text(encoding="utf-8"))
    curves = json.loads((TABLES_DIR / "03_curves.json").read_text(encoding="utf-8"))

    bal = pd.read_csv(TABLES_DIR / "03b_balance_tiers.csv").to_dict(orient="records")
    bal_logit = pd.read_csv(TABLES_DIR / "03b_balance_logit.csv").to_dict(orient="records")
    prof_raw = pd.read_csv(TABLES_DIR / "03b_profit_curve.csv")
    # Compact 20-step curve for live JS recalculation of ANY cost/value slider!
    p_steps = {}
    for ms in ["S1 (Pre-call + Macro, HistGBM)", "S2 (No-Macro Customer Only, HistGBM)"]:
        g = prof_raw[(prof_raw["model_set"] == ms) & (prof_raw["cost_per_call_eur"] == 2.0) & (prof_raw["value_per_deposit_eur"] == 60.0)].sort_values("call_pct")
        key = "S1" if ms.startswith("S1") else "S2"
        p_steps[key] = [
            {"pct": int(r.call_pct), "n": int(r.n_called), "yes": int(r.deposits_captured), "cap": float(r.capture_pct), "prec": float(r.precision_pct)}
            for r in g.itertuples()
        ]
    ab_scen = json.loads((TABLES_DIR / "03b_ab_scenarios.json").read_text(encoding="utf-8"))

    return {
        "etl": etl, "tl": tl, "yr": yr, "unk": unk,
        "sub": sub, "cv": cv, "ch": ch, "fat": fat, "py": py,
        "bake": bake, "temp": temp, "lift_s1": lift_s1, "lift_s2": lift_s2,
        "imp": imp, "ame": ame, "lead_coefs": lead_coefs, "curves": curves,
        "bal": bal, "bal_logit": bal_logit, "p_steps": p_steps, "ab_scen": ab_scen,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Bank Marketing Analytics · Leakage Audit, Regime Shift &amp; Outreach Optimizer</title>
<style>
  :root {
    --bg: #f5f7fb; --surface: #fff; --subtle: #f8fafc;
    --border: #e2e8f0; --border-s: #cbd5e1;
    --text: #0f172a; --text2: #334155; --muted: #64748b;
    --navy: #1b365d; --navy-l: #eff4fb;
    --teal: #0f766e; --teal-l: #f0fdfa;
    --coral: #c2410c; --coral-l: #fff7ed;
    --amber: #d97706; --slate: #94a3b8;
    --shadow: 0 1px 3px rgba(15,23,42,0.04);
    --radius: 14px; --rsm: 10px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Arial, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }

  .topbar { background: rgba(255,255,255,0.95); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 40; }
  .topbar-inner { max-width: 1380px; margin: 0 auto; padding: 15px 24px 0; }
  .header-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; flex-wrap: wrap; padding-bottom: 12px; }
  .header-row h1 { font-size: 1.28rem; font-weight: 750; color: var(--navy); letter-spacing: -0.02em; }
  .header-row p { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; }
  .badge { padding: 4px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; background: var(--navy-l); color: var(--navy); border: 1px solid #d4e0f0; }
  .badge.teal { background: var(--teal-l); color: var(--teal); border-color: #99f6e4; }
  .badge.amber { background: #fffbeb; color: #92400e; border-color: #fde68a; }

  .tab-bar { display: flex; gap: 4px; overflow-x: auto; scrollbar-width: none; }
  .tab-btn { border: none; background: transparent; padding: 10px 15px 12px; font-size: 0.85rem; font-weight: 600; color: var(--muted); cursor: pointer; border-bottom: 2.5px solid transparent; white-space: nowrap; }
  .tab-btn:hover { color: var(--navy); }
  .tab-btn.active { color: var(--navy); border-bottom-color: var(--navy); }

  .wrap { max-width: 1380px; margin: 0 auto; padding: 18px 24px 52px; }
  .tab-panel { display: none; animation: fadeIn 0.16s ease; }
  .tab-panel.active { display: block; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(2px); } to { opacity: 1; transform: translateY(0); } }

  .filter-bar { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 16px; margin-bottom: 14px; box-shadow: var(--shadow); display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .filter-group { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .filter-lbl { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-right: 4px; }
  .chip { display: inline-flex; align-items: center; gap: 5px; padding: 5px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: #ffffff; color: var(--text2); border: 1px solid var(--border-s); cursor: pointer; transition: all 0.12s ease; }
  .chip:hover { border-color: var(--navy); color: var(--navy); }
  .chip.active { background: var(--navy); color: #ffffff; border-color: var(--navy); }
  .chip.active::before { content: "\2713"; font-size: 0.75rem; font-weight: 800; }
  .chip-reset { padding: 5px 10px; border-radius: 8px; font-size: 0.75rem; font-weight: 600; border: 1px solid var(--border); background: var(--subtle); color: var(--slate); cursor: default; }
  .chip-reset.enabled { background: var(--coral-l); color: var(--coral); border-color: #fdba74; cursor: pointer; }
  .active-summary { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 0.79rem; color: var(--text2); background: var(--subtle); border: 1px solid var(--border); border-radius: var(--rsm); padding: 8px 13px; margin-bottom: 14px; }
  .summary-tag { display: inline-flex; align-items: center; gap: 5px; background: var(--navy-l); color: var(--navy); border: 1px solid #cbd5e1; border-radius: 999px; padding: 2px 9px; font-size: 0.74rem; font-weight: 600; }
  .summary-tag button { border: none; background: transparent; color: var(--navy); font-weight: 800; cursor: pointer; font-size: 0.85rem; line-height: 1; }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 13px; margin-bottom: 15px; }
  .kpi { background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--navy); border-radius: var(--radius); padding: 14px 16px; box-shadow: var(--shadow); }
  .kpi.teal { border-left-color: var(--teal); }
  .kpi.coral { border-left-color: var(--coral); }
  .kpi.amber { border-left-color: var(--amber); }
  .kpi .k { font-size: 0.71rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi .v { font-size: 1.56rem; font-weight: 800; color: var(--text); margin: 3px 0 2px; letter-spacing: -0.02em; }
  .kpi .s { font-size: 0.76rem; color: var(--muted); }

  .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin-bottom: 15px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 17px 19px; box-shadow: var(--shadow); margin-bottom: 15px; }
  .grid-2 .card { margin-bottom: 0; }
  .card h2 { font-size: 0.98rem; font-weight: 750; color: var(--navy); margin-bottom: 3px; }
  .card .sub { font-size: 0.79rem; color: var(--muted); margin-bottom: 12px; }
  .note-box { background: var(--subtle); border: 1px solid var(--border); border-left: 3.5px solid var(--amber); border-radius: 9px; padding: 9px 12px; font-size: 0.78rem; color: var(--text2); margin-top: 10px; }
  .note-box.teal { border-left-color: var(--teal); background: var(--teal-l); border-color: #99f6e4; }

  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.79rem; }
  th { text-align: left; font-weight: 700; color: var(--navy); background: var(--subtle); padding: 8px 9px; border-bottom: 1.5px solid var(--border-s); white-space: nowrap; }
  td { padding: 7px 9px; border-bottom: 1px solid var(--border); color: var(--text2); }
  tr:last-child td { border-bottom: none; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr.hl td { background: #eff6ff; font-weight: 600; color: var(--navy); }

  .svg-box { width: 100%; overflow-x: auto; }
  .svg-box svg { display: block; width: 100%; height: auto; }
  .legend-row { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.74rem; color: var(--text2); margin-top: 7px; }
  .ldot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }

  .sim-grid { display: grid; grid-template-columns: 1fr 1.2fr; gap: 18px; align-items: start; }
  .slider-row { margin-bottom: 12px; }
  .slider-row label { display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 650; color: var(--text2); margin-bottom: 4px; }
  .slider-row input[type="range"] { width: 100%; accent-color: var(--navy); }
  .form-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 12px; }
  .form-field label { display: block; font-size: 0.72rem; font-weight: 700; color: var(--muted); text-transform: uppercase; margin-bottom: 3px; }
  .form-field select { width: 100%; padding: 6px 9px; border-radius: 8px; border: 1px solid var(--border-s); font-size: 0.8rem; background: #fff; color: var(--text); }

  .sim-out { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
  .sim-stat { background: var(--subtle); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }
  .sim-stat .sk { font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 700; }
  .sim-stat .sv { font-size: 1.32rem; font-weight: 800; color: var(--navy); margin-top: 2px; }
  .sim-stat.pos .sv { color: var(--teal); }
  .sim-stat.neg .sv { color: var(--coral); }
  .big-prob { background: var(--navy-l); border: 1.5px solid #bfdbfe; border-radius: 12px; padding: 16px; text-align: center; }
  .big-prob .pv { font-size: 2.3rem; font-weight: 850; color: var(--navy); line-height: 1.1; }
  .big-prob .pl { font-size: 0.78rem; color: var(--text2); margin-top: 4px; }

  #tooltip { position: fixed; pointer-events: none; background: #0f172a; color: #f8fafc; font-size: 0.74rem; padding: 7px 10px; border-radius: 8px; box-shadow: 0 8px 24px rgba(15,23,42,0.22); z-index: 99; display: none; max-width: 270px; line-height: 1.35; }
  .footer-note { font-size: 0.74rem; color: var(--muted); text-align: center; padding-top: 12px; border-top: 1px solid var(--border); margin-top: 18px; }
  @media (max-width: 960px) {
    .kpi-grid, .form-grid { grid-template-columns: repeat(2, 1fr); }
    .grid-2, .sim-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div id="tooltip"></div>
<header class="topbar">
  <div class="topbar-inner">
    <div class="header-row">
      <div>
        <h1>Bank Marketing Analytics: Leakage Audit, Regime Shift &amp; Outreach Optimizer</h1>
        <p>UCI Bank Marketing (Portugal, May 2008 to Nov 2010, n = 41,176 + 45,211 companion balance file)</p>
      </div>
      <div class="badges">
        <span class="badge">26-Month Reconstructed Timeline</span>
        <span class="badge teal">Duration Leakage Exposed</span>
        <span class="badge amber">Portugal Term Deposits (Not India UPI)</span>
      </div>
    </div>
    <nav class="tab-bar" role="tablist">
      <button class="tab-btn active" data-tab="tab1">1. Timeline &amp; Regime Shift</button>
      <button class="tab-btn" data-tab="tab2">2. Demographics, Channel &amp; Balance</button>
      <button class="tab-btn" data-tab="tab3">3. Models, Leakage &amp; Estimator</button>
      <button class="tab-btn" data-tab="tab4">4. Call Budget &amp; A/B Power Lab</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <!-- TAB 1 -->
  <section id="tab1" class="tab-panel active">
    <div class="filter-bar">
      <div class="filter-group">
        <span class="filter-lbl">Year regime</span>
        <button class="chip active" data-yr="All">All years (2008-2010)</button>
        <button class="chip" data-yr="2008">2008 Cold Mass</button>
        <button class="chip" data-yr="2009">2009 Rate-Cut Transition</button>
        <button class="chip" data-yr="2010">2010 Warm Targeted</button>
      </div>
      <button class="chip-reset" id="t1Reset">Reset</button>
    </div>
    <div class="active-summary" id="t1Summary"></div>

    <div class="kpi-grid" id="t1Kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Monthly Call Volume &amp; Subscription Rate (%)</h2>
        <div class="sub">Hover any month bar to see Euribor rate, calls, conversion %, and warm-lead share.</div>
        <div class="svg-box" id="svgTimeline"></div>
        <div class="legend-row">
          <span><span class="ldot" style="background:#1b365d"></span>2008</span>
          <span><span class="ldot" style="background:#0f766e"></span>2009</span>
          <span><span class="ldot" style="background:#d97706"></span>2010</span>
          <span><span class="ldot" style="background:#c2410c"></span>Conversion % line</span>
        </div>
      </div>
      <div class="card">
        <h2>Macro Interest Rate (Euribor 3m) vs Warm Callbacks</h2>
        <div class="sub">Conversion soared as Euribor plunged from ~4.9% (2008) to ~0.7% (2010) and callbacks rose.</div>
        <div class="svg-box" id="svgMacro"></div>
        <div class="legend-row">
          <span><span class="ldot" style="background:#1b365d"></span>Euribor 3m %</span>
          <span><span class="ldot" style="background:#0f766e"></span>Prior Success Share %</span>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Yearly Campaign Regime Summary</h2>
        <div class="sub">12 exact duplicates removed from 41,188 raw rows (41,176 clean).</div>
        <div class="tbl-wrap"><table id="tblYears"></table></div>
      </div>
      <div class="card">
        <h2>Audit of "Unknown" Categories (Kept Explicitly)</h2>
        <div class="sub">Default = unknown (20.9%) converts at 5.2% vs 12.9% for known. Dropping it would bias results.</div>
        <div class="tbl-wrap"><table id="tblUnknown"></table></div>
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="tab2" class="tab-panel">
    <div class="filter-bar">
      <div class="filter-group" id="dimChips">
        <span class="filter-lbl">Customer dimension</span>
        <button class="chip active" data-dim="Job">Job</button>
        <button class="chip" data-dim="Age group">Age group</button>
        <button class="chip" data-dim="Education">Education</button>
        <button class="chip" data-dim="Previous outcome">Previous outcome</button>
        <button class="chip" data-dim="Credit default">Credit default</button>
        <button class="chip" data-dim="Housing loan">Housing loan</button>
        <button class="chip" data-dim="Personal loan">Personal loan</button>
      </div>
      <button class="chip-reset" id="t2Reset">Reset</button>
    </div>
    <div class="active-summary" id="t2Summary"></div>

    <div class="grid-2">
      <div class="card">
        <h2 id="subTitle">Subscription Rate by Job (95% Wilson CI)</h2>
        <div class="sub">Dashed vertical line marks overall 11.27% conversion rate. Hover bars for sample size.</div>
        <div class="svg-box" id="svgSubgroup"></div>
      </div>
      <div class="card">
        <h2>Channel Confounding: Cellular vs Telephone (AME in pp)</h2>
        <div class="sub">Naive gap (+11.2 pp) shrinks by more than half (+5.2 pp) once 26 month-blocks are controlled.</div>
        <div class="svg-box" id="svgChannel"></div>
        <div class="note-box teal"><strong>In 2008 cold calling (50/50 split):</strong> Cellular converted at 5.73% vs telephone 3.93% (+1.82 pp gap).</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Call Fatigue: Conversion by Number of Contacts</h2>
        <div class="sub">Adjusted effect stays flat across 1 to 3 calls, then drops -2.2 pp (6-9) and -4.4 pp (10+).</div>
        <div class="svg-box" id="svgFatigue"></div>
        <div class="note-box">Note on endogeneity: hesitant or unreachable leads receive more retries, so fatigue reflects both annoyance and selection.</div>
      </div>
      <div class="card">
        <h2>Companion Check: Account Balance (bank-full.csv, n = 45,211)</h2>
        <div class="sub">Separate file with yearly average balance. Housing loan drag: -4.7 pp; personal loan drag: -3.2 pp.</div>
        <div class="svg-box" id="svgBalance"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="tab3" class="tab-panel">
    <div class="filter-bar">
      <div class="filter-group">
        <span class="filter-lbl">Feature set (5-fold CV)</span>
        <button class="chip active" data-fs="S1_precall_with_macro">S1: Pre-call + Macro (Honest)</button>
        <button class="chip" data-fs="S2_precall_no_macro">S2: Pre-call, NO Macro</button>
        <button class="chip" data-fs="S0_leaked_duration">S0: WITH duration (LEAKED)</button>
      </div>
      <button class="chip-reset" id="t3Reset">Reset</button>
    </div>
    <div class="active-summary" id="t3Summary"></div>

    <div class="kpi-grid" id="t3Kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>5-Fold CV Model Comparison</h2>
        <div class="sub">Four tabular models (no deep learning, no LLMs, no SVM). Best F1 uses tuned probability threshold.</div>
        <div class="tbl-wrap"><table id="tblBake"></table></div>
        <div class="note-box" id="leakNote"></div>
      </div>
      <div class="card">
        <h2>Out-of-Time Temporal Shift (2008-09 to 2010)</h2>
        <div class="sub">Macro-free S2 beats macro-heavy S1 in 2010 because S1 memorized crisis interest rates.</div>
        <div class="tbl-wrap"><table id="tblTemp"></table></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>S1 ROC &amp; Precision-Recall Curves</h2>
        <div class="sub">PR-AUC matters most on an imbalanced 11.3% outcome. Random baseline is dashed.</div>
        <div class="svg-box" id="svgPrCurve"></div>
      </div>
      <div class="card">
        <h2>Interactive Lead Conversion Estimator (Cross-Regime Logit)</h2>
        <div class="sub">Adjust customer and outreach settings to see the predicted probability of saying "yes."</div>
        <div class="form-grid">
          <div class="form-field"><label>Campaign Year Regime</label>
            <select id="inYear"><option value="2008">2008 (High-rate cold)</option><option value="2009" selected>2009 (Transition)</option><option value="2010">2010 (Low-rate warm)</option></select>
          </div>
          <div class="form-field"><label>Contact Channel</label>
            <select id="inContact"><option value="1" selected>Cellular (mobile)</option><option value="0">Telephone (landline)</option></select>
          </div>
          <div class="form-field"><label>Previous Outcome</label>
            <select id="inPout"><option value="nonexistent" selected>Nonexistent (first time)</option><option value="failure">Failure (declined before)</option><option value="success">Success (past subscriber)</option></select>
          </div>
          <div class="form-field"><label>Age Group</label>
            <select id="inAge"><option value="17-29">17-29</option><option value="30-39" selected>30-39</option><option value="40-49">40-49</option><option value="50-59">50-59</option><option value="60+">60+</option></select>
          </div>
          <div class="form-field"><label>Education</label>
            <select id="inEdu"><option value="basic.4y">Basic 4y</option><option value="basic.9y">Basic 9y</option><option value="high.school">High school</option><option value="professional.course">Professional course</option><option value="university.degree" selected>University degree</option><option value="unknown">Unknown</option></select>
          </div>
          <div class="form-field"><label>Credit Default Field</label>
            <select id="inDef"><option value="0" selected>No</option><option value="1">Unknown</option></select>
          </div>
          <div class="form-field"><label>Housing Loan</label>
            <select id="inHouse"><option value="0" selected>No</option><option value="1">Yes</option></select>
          </div>
          <div class="form-field"><label>Calls This Campaign</label>
            <select id="inCamp"><option value="1" selected>1 call</option><option value="2">2 calls</option><option value="3">3 calls</option><option value="5">5 calls</option><option value="10">10 calls</option></select>
          </div>
        </div>
        <div class="big-prob">
          <div class="pv" id="estProb">--%</div>
          <div class="pl" id="estLabel">Predicted subscription probability (illustrative pre-call logit)</div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section id="tab4" class="tab-panel">
    <div class="filter-bar">
      <div class="filter-group">
        <span class="filter-lbl">Scoring model</span>
        <button class="chip active" data-pm="S1">S1: Pre-call + Macro</button>
        <button class="chip" data-pm="S2">S2: No-Macro Customer Only</button>
      </div>
      <button class="chip-reset" id="t4Reset">Reset</button>
    </div>
    <div class="active-summary" id="t4Summary"></div>

    <div class="card">
      <h2>Interactive Call-Budget &amp; Profit Optimizer</h2>
      <div class="sub">Adjust cost per call, net value per deposit, and dialing share. Revenue figures are illustrative because bank margin/COGS is not in the dataset.</div>
      <div class="sim-grid">
        <div>
          <div class="slider-row">
            <label><span>Cost per outbound call (EUR)</span><strong id="lblCpc">EUR 4.00</strong></label>
            <input type="range" id="slCpc" min="1" max="10" step="0.5" value="4">
          </div>
          <div class="slider-row">
            <label><span>Net value per term deposit (EUR)</span><strong id="lblVpd">EUR 60</strong></label>
            <input type="range" id="slVpd" min="30" max="150" step="5" value="60">
          </div>
          <div class="slider-row">
            <label><span>% of lead list called (top-down ranked)</span><strong id="lblPct">30%</strong></label>
            <input type="range" id="slPct" min="5" max="100" step="5" value="30">
          </div>
          <div class="sim-out" id="profitOut"></div>
        </div>
        <div>
          <div class="svg-box" id="svgProfitLive"></div>
          <div class="note-box teal" id="profitTip"></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Outreach A/B Experiment Power Calculator (80% Power, alpha = 0.05)</h2>
      <div class="sub">Plan sample size before testing a warm SMS prime, revised script, or call-cap rule.</div>
      <div class="sim-grid">
        <div>
          <div class="slider-row">
            <label><span>Baseline conversion rate (%)</span><strong id="lblP0">11.3%</strong></label>
            <input type="range" id="slP0" min="3" max="40" step="0.5" value="11.3">
          </div>
          <div class="slider-row">
            <label><span>Minimum lift to detect (pp)</span><strong id="lblMde">+2.0 pp</strong></label>
            <input type="range" id="slMde" min="0.5" max="8" step="0.5" value="2">
          </div>
          <div class="sim-out" id="abOut"></div>
        </div>
        <div>
          <div class="tbl-wrap"><table id="tblAbScen"></table></div>
        </div>
      </div>
    </div>
  </section>

  <div class="footer-note">
    Data source: Moro, Cortez &amp; Rita (2014), UCI Bank Marketing (CC BY 4.0). Portuguese bank telemarketing (2008-2010), not Indian digital-payment data. All currency profit examples are illustrative.
  </div>
</main>

<script>
const DATA = __PAYLOAD__;
const fmtNum = n => Number(n).toLocaleString("en-GB");
const fmtEur = n => "EUR " + Math.round(n).toLocaleString("en-GB");
const tt = document.getElementById("tooltip");
function showTip(evt, html) {
  tt.innerHTML = html; tt.style.display = "block";
  tt.style.left = Math.min(window.innerWidth - 280, evt.clientX + 12) + "px";
  tt.style.top = Math.max(10, evt.clientY - 12) + "px";
}
function hideTip() { tt.style.display = "none"; }

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// ================= TAB 1 =================
let activeYr = "All";
function renderTab1() {
  document.querySelectorAll("[data-yr]").forEach(b => b.classList.toggle("active", b.dataset.yr === activeYr));
  document.getElementById("t1Reset").classList.toggle("enabled", activeYr !== "All");
  document.getElementById("t1Summary").innerHTML = activeYr === "All"
    ? "Viewing: <strong>All 26 months (May 2008 to Nov 2010)</strong> · 41,176 clean calls · No filter applied"
    : `Viewing: <strong>${activeYr} regime only</strong> <span class="summary-tag">${activeYr} <button onclick="activeYr='All';renderTab1()">&times;</button></span>`;

  const rows = activeYr === "All" ? DATA.tl : DATA.tl.filter(r => String(r.year) === activeYr);
  const nCalls = rows.reduce((a,b)=>a+b.n_calls, 0);
  const nYes = rows.reduce((a,b)=>a+b.n_yes, 0);
  const conv = nCalls ? (nYes/nCalls*100) : 0;
  const avgEur = rows.reduce((a,b)=>a+b.euribor3m_mean*b.n_calls, 0) / nCalls;
  const avgSucc = rows.reduce((a,b)=>a+b.poutcome_succ_pct*b.n_calls, 0) / nCalls;

  document.getElementById("t1Kpis").innerHTML = `
    <div class="kpi"><div class="k">Total Calls</div><div class="v">${fmtNum(nCalls)}</div><div class="s">${rows.length} month blocks</div></div>
    <div class="kpi teal"><div class="k">Conversion Rate</div><div class="v">${conv.toFixed(2)}%</div><div class="s">${fmtNum(nYes)} term deposits</div></div>
    <div class="kpi amber"><div class="k">Weighted Euribor 3m</div><div class="v">${avgEur.toFixed(2)}%</div><div class="s">Range shifts 5.04% to 0.63%</div></div>
    <div class="kpi coral"><div class="k">Prior-Success Lead Share</div><div class="v">${avgSucc.toFixed(1)}%</div><div class="s">Jumped from 0.1% to 31.5%</div></div>`;

  // Timeline SVG
  const W=560, H=255, m={t:18, r:40, b:46, l:42}, iw=W-m.l-m.r, ih=H-m.t-m.b;
  const maxC = Math.max(...rows.map(r=>r.n_calls))*1.15;
  const maxP = 70, st = iw/rows.length, bw = st*0.72;
  const yCol = {2008:"#1b365d", 2009:"#0f766e", 2010:"#d97706"};
  let s = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i=0;i<=4;i++){
    const v = maxC*i/4, y = m.t+ih-(v/maxC)*ih;
    s += `<line x1="${m.l}" y1="${y}" x2="${W-m.r}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    s += `<text x="${m.l-6}" y="${y+3}" text-anchor="end" font-size="9" fill="#64748b">${(v/1000).toFixed(1)}k</text>`;
  }
  rows.forEach((r,i)=>{
    const x = m.l+i*st+(st-bw)/2, h=(r.n_calls/maxC)*ih;
    s += `<rect x="${x}" y="${m.t+ih-h}" width="${bw}" height="${h}" fill="${yCol[r.year]}" opacity="0.84" rx="1.5" onmousemove="showTip(evt,'<b>${r.year_month}</b><br>Calls: ${fmtNum(r.n_calls)}<br>Conv: ${r.conv_pct}%<br>Euribor: ${r.euribor3m_mean}%<br>Prior success: ${r.poutcome_succ_pct}%')" onmouseleave="hideTip()"/>`;
    if (rows.length <= 12 || i % 4 === 0 || i === rows.length - 1) {
      s += `<text x="${x+bw/2}" y="${H-m.b+13}" text-anchor="end" transform="rotate(-28 ${x+bw/2} ${H-m.b+13})" font-size="8.2" fill="#475569">${r.year_month}</text>`;
    }
  });
  const pts = rows.map((r,i)=>`${m.l+i*st+st/2},${m.t+ih-(r.conv_pct/maxP)*ih}`).join(" ");
  s += `<polyline points="${pts}" fill="none" stroke="#c2410c" stroke-width="2.2"/>`;
  rows.forEach((r,i)=>{
    s += `<circle cx="${m.l+i*st+st/2}" cy="${m.t+ih-(r.conv_pct/maxP)*ih}" r="2.8" fill="#c2410c"/>`;
  });
  [0,35,70].forEach(p=>{ s += `<text x="${W-m.r+5}" y="${m.t+ih-(p/maxP)*ih+3}" font-size="8.5" fill="#c2410c">${p}%</text>`; });
  s += `</svg>`;
  document.getElementById("svgTimeline").innerHTML = s;

  // Macro SVG
  let ms = `<svg viewBox="0 0 ${W} ${H}">`;
  const eMax=5.5, sMax=50;
  [0,2.5,5].forEach(v=>{
    const y=m.t+ih-(v/eMax)*ih;
    ms += `<line x1="${m.l}" y1="${y}" x2="${W-m.r}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    ms += `<text x="${m.l-6}" y="${y+3}" text-anchor="end" font-size="9" fill="#1b365d">${v.toFixed(1)}%</text>`;
  });
  const ePts = rows.map((r,i)=>`${m.l+i*st+st/2},${m.t+ih-(r.euribor3m_mean/eMax)*ih}`).join(" ");
  const pPts = rows.map((r,i)=>`${m.l+i*st+st/2},${m.t+ih-(r.poutcome_succ_pct/sMax)*ih}`).join(" ");
  ms += `<polyline points="${ePts}" fill="none" stroke="#1b365d" stroke-width="2.4"/>`;
  ms += `<polyline points="${pPts}" fill="none" stroke="#0f766e" stroke-width="2.2" stroke-dasharray="5,3"/>`;
  rows.forEach((r,i)=>{
    ms += `<circle cx="${m.l+i*st+st/2}" cy="${m.t+ih-(r.euribor3m_mean/eMax)*ih}" r="3.2" fill="#1b365d" onmousemove="showTip(evt,'<b>${r.year_month}</b><br>Euribor 3m: ${r.euribor3m_mean}%<br>Prior success: ${r.poutcome_succ_pct}%')" onmouseleave="hideTip()"/>`;
    if (rows.length <= 12 || i % 4 === 0 || i === rows.length - 1) {
      ms += `<text x="${m.l+i*st+st/2}" y="${H-m.b+13}" text-anchor="end" transform="rotate(-28 ${m.l+i*st+st/2} ${H-m.b+13})" font-size="8.2" fill="#475569">${r.year_month}</text>`;
    }
  });
  [0,25,50].forEach(p=>{ ms += `<text x="${W-m.r+5}" y="${m.t+ih-(p/sMax)*ih+3}" font-size="8.5" fill="#0f766e">${p}%</text>`; });
  ms += `</svg>`;
  document.getElementById("svgMacro").innerHTML = ms;

  // Tables
  let yt = `<thead><tr><th>Regime</th><th class="num">Calls</th><th class="num">Conv %</th><th class="num">Euribor</th><th class="num">Prior Succ %</th></tr></thead><tbody>`;
  DATA.yr.forEach(r => {
    yt += `<tr class="${String(r.year)===activeYr?'hl':''}"><td><strong>${r.macro_regime}</strong></td><td class="num">${fmtNum(r.n_calls)}</td><td class="num">${r.conv_pct.toFixed(2)}%</td><td class="num">${r.euribor_min}-${r.euribor_max}%</td><td class="num">${r.poutcome_succ_pct.toFixed(1)}%</td></tr>`;
  });
  document.getElementById("tblYears").innerHTML = yt + `</tbody>`;

  let ut = `<thead><tr><th>Column</th><th class="num">Unknown</th><th class="num">Share</th><th class="num">Conv (Unk)</th><th class="num">Conv (Known)</th></tr></thead><tbody>`;
  DATA.unk.filter(r=>r.unknown_count>0).forEach(r => {
    ut += `<tr><td><code>${r.column}</code></td><td class="num">${fmtNum(r.unknown_count)}</td><td class="num">${r.unknown_pct}%</td><td class="num">${r.conv_if_unknown_pct}%</td><td class="num">${r.conv_if_known_pct}%</td></tr>`;
  });
  document.getElementById("tblUnknown").innerHTML = ut + `</tbody>`;
}
document.querySelectorAll("[data-yr]").forEach(b=>b.addEventListener("click",()=>{activeYr=b.dataset.yr;renderTab1();}));
document.getElementById("t1Reset").addEventListener("click",()=>{activeYr="All";renderTab1();});

// ================= TAB 2 =================
let activeDim = "Job";
function renderTab2() {
  document.querySelectorAll("[data-dim]").forEach(b=>b.classList.toggle("active", b.dataset.dim===activeDim));
  document.getElementById("t2Reset").classList.toggle("enabled", activeDim!=="Job");
  document.getElementById("t2Summary").innerHTML = `Viewing: <strong>${activeDim}</strong> · Note: Pooled rates reflect both customer traits and the 2008 to 2010 macro regime shift`;
  document.getElementById("subTitle").textContent = `Subscription Rate by ${activeDim} (95% Wilson CI)`;

  const rows = DATA.sub.filter(r=>r.dimension===activeDim).sort((a,b)=>a.conv_pct-b.conv_pct);
  const W=540, H=Math.max(210, rows.length*26+40), m={t:14, r:58, b:28, l:132};
  const iw=W-m.l-m.r, ih=H-m.t-m.b;
  const maxV = Math.max(25, ...rows.map(r=>r.ci95_high))*1.12;
  const px = v => m.l + (v/maxV)*iw;
  let s = `<svg viewBox="0 0 ${W} ${H}">`;
  const bh = Math.min(20, ih/rows.length*0.66), step = ih/rows.length;
  rows.forEach((r,i)=>{
    const y = m.t + i*step + (step-bh)/2;
    const col = r.conv_pct >= 15 ? "#0f766e" : (r.conv_pct >= 10 ? "#1b365d" : "#c2410c");
    s += `<text x="${m.l-7}" y="${y+bh/2+3}" text-anchor="end" font-size="9.2" fill="#334155">${r.category}</text>`;
    s += `<rect x="${m.l}" y="${y}" width="${Math.max(2,px(r.conv_pct)-m.l)}" height="${bh}" fill="${col}" rx="2.5" onmousemove="showTip(evt,'<b>${r.category}</b><br>Conv: ${r.conv_pct}% [${r.ci95_low}, ${r.ci95_high}]<br>Calls: ${fmtNum(r.n_calls)}')" onmouseleave="hideTip()"/>`;
    s += `<line x1="${px(r.ci95_low)}" y1="${y+bh/2}" x2="${px(r.ci95_high)}" y2="${y+bh/2}" stroke="#0f172a" stroke-width="1.3"/>`;
    s += `<text x="${px(r.ci95_high)+5}" y="${y+bh/2+3}" font-size="8.7" font-weight="700" fill="#1e293b">${r.conv_pct.toFixed(1)}%</text>`;
  });
  s += `<line x1="${px(11.27)}" y1="${m.t}" x2="${px(11.27)}" y2="${H-m.b}" stroke="#64748b" stroke-dasharray="4,3"/>`;
  s += `<text x="${px(11.27)}" y="${H-m.b+15}" text-anchor="middle" font-size="8.5" fill="#64748b">Avg 11.3%</text>`;
  document.getElementById("svgSubgroup").innerHTML = s + `</svg>`;

  // Channel confounding forest SVG
  const ch = DATA.ch, cW=540, cH=240, cm={t:16, r:75, b:30, l:165};
  const ciw=cW-cm.l-cm.r, cih=cH-cm.t-cm.b, cx = v => cm.l + ((v+2)/42)*ciw;
  let cs = `<svg viewBox="0 0 ${cW} ${cH}">`;
  [0,10,20,30].forEach(v=>{
    cs += `<line x1="${cx(v)}" y1="${cm.t}" x2="${cx(v)}" y2="${cH-cm.b}" stroke="${v===0?'#cbd5e1':'#e2e8f0'}" stroke-dasharray="3,3"/>`;
    cs += `<text x="${cx(v)}" y="${cH-cm.b+14}" text-anchor="middle" font-size="8.8" fill="#64748b">${v>0?'+':''}${v} pp</text>`;
  });
  const cCols = ["#c2410c","#d97706","#0f766e","#1b365d","#64748b","#0f766e","#c2410c"];
  const cLbl = ["1. Naive bivariate","2. Year FE","3. Month-Block FE","4. Full + Block FE","5a. 2008 cold only","5b. 2009 only","5c. 2010 only"];
  ch.forEach((r,i)=>{
    const y = cm.t + (i+0.5)*(cih/ch.length);
    cs += `<text x="${cm.l-8}" y="${y+3}" text-anchor="end" font-size="8.8" fill="#334155">${cLbl[i]}</text>`;
    cs += `<line x1="${cx(r.ame_ci95_low_pp)}" y1="${y}" x2="${cx(r.ame_ci95_high_pp)}" y2="${y}" stroke="${cCols[i]}" stroke-width="2.3"/>`;
    cs += `<circle cx="${cx(r.ame_pp)}" cy="${y}" r="4.2" fill="${cCols[i]}" onmousemove="showTip(evt,'<b>${r.specification}</b><br>AME: +${r.ame_pp} pp<br>OR: ${r.odds_ratio}')" onmouseleave="hideTip()"/>`;
    cs += `<text x="${cx(r.ame_ci95_high_pp)+5}" y="${y+3}" font-size="8.5" font-weight="700" fill="#1e293b">+${r.ame_pp.toFixed(1)} pp</text>`;
  });
  document.getElementById("svgChannel").innerHTML = cs + `</svg>`;

  // Fatigue SVG
  const fat = DATA.fat, fm={t:18, r:14, b:40, l:38}, fiw=W-fm.l-fm.r, fih=220-fm.t-fm.b;
  const fmax=16, fst=fiw/fat.length, fbw=fst*0.36;
  let fs = `<svg viewBox="0 0 ${W} 220">`;
  fat.forEach((r,i)=>{
    const cx0 = fm.l+i*fst+fst/2;
    const h1 = (r.conv_all_pct/fmax)*fih, h2=(r.conv_2008_pct/fmax)*fih;
    fs += `<rect x="${cx0-fbw-1}" y="${fm.t+fih-h1}" width="${fbw}" height="${h1}" fill="#1b365d" rx="1.5" onmousemove="showTip(evt,'<b>${r.campaign_bucket}</b><br>All years: ${r.conv_all_pct}%<br>Adj AME vs 1 call: ${r.adj_ame_vs_1call_pp} pp')" onmouseleave="hideTip()"/>`;
    fs += `<rect x="${cx0+1}" y="${fm.t+fih-h2}" width="${fbw}" height="${h2}" fill="#0f766e" rx="1.5"/>`;
    fs += `<text x="${cx0-fbw/2-1}" y="${fm.t+fih-h1-3}" text-anchor="middle" font-size="7.6" font-weight="700" fill="#1b365d">${r.conv_all_pct.toFixed(1)}%</text>`;
    fs += `<text x="${cx0}" y="${220-fm.b+14}" text-anchor="middle" font-size="8.2" fill="#475569">${r.campaign_bucket.replace(" calls","").replace(" call","")}</text>`;
  });
  document.getElementById("svgFatigue").innerHTML = fs + `</svg>`;

  // Balance SVG
  const bal = DATA.bal, bst=fiw/bal.length, bbw=bst*0.62, bmax=21;
  let bs = `<svg viewBox="0 0 ${W} 220">`;
  const bCols = ["#c2410c","#64748b","#0f766e","#1b365d","#1b365d"];
  bal.forEach((r,i)=>{
    const x = fm.l+i*bst+(bst-bbw)/2, h=(r.conv_pct/bmax)*fih;
    bs += `<rect x="${x}" y="${fm.t+fih-h}" width="${bbw}" height="${h}" fill="${bCols[i]}" rx="2" onmousemove="showTip(evt,'<b>${r.balance_bucket}</b><br>Conv: ${r.conv_pct}% [${r.ci95_low}, ${r.ci95_high}]<br>n = ${fmtNum(r.n_customers)}')" onmouseleave="hideTip()"/>`;
    bs += `<text x="${x+bbw/2}" y="${fm.t+fih-h-4}" text-anchor="middle" font-size="8.3" font-weight="700" fill="#1e293b">${r.conv_pct.toFixed(1)}%</text>`;
    bs += `<text x="${x+bbw/2}" y="${220-fm.b+13}" text-anchor="middle" font-size="7.4" fill="#475569">${r.balance_bucket.replace(" EUR","").replace(" (<0)","<0")}</text>`;
  });
  document.getElementById("svgBalance").innerHTML = bs + `</svg>`;
}
document.querySelectorAll("[data-dim]").forEach(b=>b.addEventListener("click",()=>{activeDim=b.dataset.dim;renderTab2();}));
document.getElementById("t2Reset").addEventListener("click",()=>{activeDim="Job";renderTab2();});

// ================= TAB 3 =================
let activeFs = "S1_precall_with_macro";
function renderTab3() {
  document.querySelectorAll("[data-fs]").forEach(b=>b.classList.toggle("active", b.dataset.fs===activeFs));
  document.getElementById("t3Reset").classList.toggle("enabled", activeFs!=="S1_precall_with_macro");
  const fsLbl = {S1_precall_with_macro:"S1 Pre-call + Macro (Honest)", S2_precall_no_macro:"S2 Customer-only, NO Macro", S0_leaked_duration:"S0 WITH duration (LEAKED / INVALID)"};
  document.getElementById("t3Summary").innerHTML = `Viewing feature set: <strong>${fsLbl[activeFs]}</strong>`;

  const rows = DATA.bake.filter(r=>r.feature_set===activeFs).sort((a,b)=>b.roc_auc-a.roc_auc);
  const best = rows[0];
  document.getElementById("t3Kpis").innerHTML = `
    <div class="kpi ${activeFs==='S0_leaked_duration'?'coral':'teal'}"><div class="k">Best ROC-AUC</div><div class="v">${best.roc_auc.toFixed(4)}</div><div class="s">${best.model}</div></div>
    <div class="kpi"><div class="k">Best PR-AUC</div><div class="v">${best.pr_auc.toFixed(4)}</div><div class="s">Base rate = 11.27%</div></div>
    <div class="kpi amber"><div class="k">Best F1 (Tuned Th.)</div><div class="v">${best.best_f1.toFixed(3)}</div><div class="s">Threshold = ${best.best_th.toFixed(2)}</div></div>
    <div class="kpi"><div class="k">Top 20% Capture</div><div class="v">${best.top20_capture_pct.toFixed(1)}%</div><div class="s">${best.top20_lift.toFixed(2)}x lift vs random</div></div>`;

  let bt = `<thead><tr><th>Model</th><th class="num">AUC</th><th class="num">PR-AUC</th><th class="num">Brier</th><th class="num">F1*</th><th class="num">Top 20%</th></tr></thead><tbody>`;
  rows.forEach(r => {
    bt += `<tr><td><strong>${r.model}</strong></td><td class="num">${r.roc_auc.toFixed(4)}</td><td class="num">${r.pr_auc.toFixed(4)}</td><td class="num">${r.brier.toFixed(4)}</td><td class="num">${r.best_f1.toFixed(3)}</td><td class="num">${r.top20_capture_pct.toFixed(1)}%</td></tr>`;
  });
  document.getElementById("tblBake").innerHTML = bt + `</tbody>`;
  document.getElementById("leakNote").innerHTML = activeFs === "S0_leaked_duration"
    ? "<strong>INVALID MODEL:</strong> Duration (call length in seconds) is unknown before dialing. That +0.146 AUC boost is pure post-call leakage."
    : activeFs === "S1_precall_with_macro"
      ? "<strong>Honest pre-call + macro:</strong> Strongest in random 5-fold CV (AUC 0.803), but macro features memorize the 2008-09 crisis slope."
      : "<strong>Macro-free customer model:</strong> Lower random CV (AUC 0.738), yet beats S1 out-of-time in 2010 (0.700 vs 0.669 HistGBM; 0.696 vs 0.593 Logit)!";

  let tt2 = `<thead><tr><th>Split</th><th>Set</th><th>Model</th><th class="num">AUC</th><th class="num">Mean Pred</th><th class="num">Actual</th></tr></thead><tbody>`;
  DATA.temp.filter(r=>r.split.includes("2010")).forEach(r => {
    const sh = r.feature_set==="S1_precall_with_macro"?"S1 (+macro)":"S2 (no macro)";
    tt2 += `<tr class="${r.feature_set==='S2_precall_no_macro'?'hl':''}"><td>2008-09&rarr;2010</td><td>${sh}</td><td>${r.model.replace(" (HistGBM)","")}</td><td class="num">${r.roc_auc.toFixed(3)}</td><td class="num">${r.mean_pred_pct.toFixed(1)}%</td><td class="num">${r.test_conv_pct.toFixed(1)}%</td></tr>`;
  });
  document.getElementById("tblTemp").innerHTML = tt2 + `</tbody>`;

  // PR curve SVG (S1)
  const W=520, H=240, m={t:14, r:16, b:36, l:42}, iw=W-m.l-m.r, ih=H-m.t-m.b;
  const px = v=>m.l+v*iw, py=v=>m.t+ih-v*ih;
  const sCols = {"Gradient Boosting (HistGBM)":"#1b365d","Random Forest":"#0f766e","Logistic Regression":"#d97706","Decision Tree (d=5)":"#c2410c"};
  let ps = `<svg viewBox="0 0 ${W} ${H}">`;
  ps += `<line x1="${px(0)}" y1="${py(0.1127)}" x2="${px(1)}" y2="${py(0.1127)}" stroke="#cbd5e1" stroke-dasharray="4,3"/>`;
  [0,0.5,1].forEach(v=>{
    ps += `<text x="${m.l-6}" y="${py(v)+3}" text-anchor="end" font-size="9" fill="#64748b">${v.toFixed(1)}</text>`;
    ps += `<text x="${px(v)}" y="${H-m.b+13}" text-anchor="middle" font-size="9" fill="#64748b">${v.toFixed(1)}</text>`;
  });
  Object.keys(DATA.curves.pr_s1).forEach(k=>{
    const pts = DATA.curves.pr_s1[k].map(p=>`${px(p.x)},${py(p.y)}`).join(" ");
    ps += `<polyline points="${pts}" fill="none" stroke="${sCols[k]||'#64748b'}" stroke-width="2.1"/>`;
  });
  ps += `<text x="${m.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="9.5" fill="#475569">Recall (share of deposits found)</text>`;
  document.getElementById("svgPrCurve").innerHTML = ps + `</svg>`;
}
document.querySelectorAll("[data-fs]").forEach(b=>b.addEventListener("click",()=>{activeFs=b.dataset.fs;renderTab3();}));
document.getElementById("t3Reset").addEventListener("click",()=>{activeFs="S1_precall_with_macro";renderTab3();});

function updateEstimator() {
  const c = DATA.lead_coefs;
  let eta = c.intercept;
  const yr = document.getElementById("inYear").value;
  if (yr !== "2008") eta += c.terms[`C(year, Treatment(2008))[T.${yr}]`] || 0;
  eta += Number(document.getElementById("inContact").value) * (c.terms["is_cellular"] || 0);
  const po = document.getElementById("inPout").value;
  if (po !== "nonexistent") eta += c.terms[`C(poutcome, Treatment('nonexistent'))[T.${po}]`] || 0;
  const ag = document.getElementById("inAge").value;
  if (ag !== "30-39") eta += c.terms[`C(age_group, Treatment('30-39'))[T.${ag}]`] || 0;
  const ed = document.getElementById("inEdu").value;
  if (ed !== "university.degree") eta += c.terms[`C(education, Treatment('university.degree'))[T.${ed}]`] || 0;
  eta += Number(document.getElementById("inDef").value) * (c.terms["default_unknown"] || 0);
  eta += Number(document.getElementById("inHouse").value) * (c.terms["housing_yes"] || 0);
  eta += Math.log(Number(document.getElementById("inCamp").value)) * (c.terms["log_campaign"] || 0);
  const prob = 1 / (1 + Math.exp(-eta)) * 100;
  document.getElementById("estProb").textContent = prob.toFixed(1) + "%";
  document.getElementById("estLabel").textContent = prob >= 25 ? "High-priority warm lead" : (prob >= 10 ? "Mid-priority lead" : "Low-priority cold lead");
}
["inYear","inContact","inPout","inAge","inEdu","inDef","inHouse","inCamp"].forEach(id=>document.getElementById(id).addEventListener("change",updateEstimator));

// ================= TAB 4 =================
let activePm = "S1";
function renderProfit() {
  document.querySelectorAll("[data-pm]").forEach(b=>b.classList.toggle("active", b.dataset.pm===activePm));
  document.getElementById("t4Reset").classList.toggle("enabled", activePm!=="S1");
  document.getElementById("t4Summary").innerHTML = `Scoring model: <strong>${activePm==="S1"?"S1 Pre-call + Macro (HistGBM)":"S2 No-Macro Customer Only (HistGBM)"}</strong>`;

  const cpc = Number(document.getElementById("slCpc").value);
  const vpd = Number(document.getElementById("slVpd").value);
  const pct = Number(document.getElementById("slPct").value);
  document.getElementById("lblCpc").textContent = "EUR " + cpc.toFixed(2);
  document.getElementById("lblVpd").textContent = "EUR " + vpd;
  document.getElementById("lblPct").textContent = pct + "%";

  const steps = DATA.p_steps[activePm].map(s => ({...s, profit: s.yes*vpd - s.n*cpc, cost: s.n*cpc}));
  const cur = steps.find(s=>s.pct===pct);
  const opt = steps.reduce((a,b)=>b.profit>a.profit?b:a, steps[0]);
  const all = steps[steps.length-1];

  document.getElementById("profitOut").innerHTML = `
    <div class="sim-stat ${cur.profit>=0?'pos':'neg'}"><div class="sk">Profit at ${pct}% Called</div><div class="sv">${fmtEur(cur.profit)}</div><div class="s" style="font-size:0.72rem;color:var(--muted)">${fmtNum(cur.n)} calls · cost ${fmtEur(cur.cost)}</div></div>
    <div class="sim-stat"><div class="sk">Deposits Captured</div><div class="sv">${fmtNum(cur.yes)} (${cur.cap.toFixed(1)}%)</div><div class="s" style="font-size:0.72rem;color:var(--muted)">Hit rate: ${cur.prec.toFixed(1)}%</div></div>
    <div class="sim-stat pos"><div class="sk">Optimal Cutoff</div><div class="sv">Top ${opt.pct}%</div><div class="s" style="font-size:0.72rem;color:var(--muted)">Max profit: ${fmtEur(opt.profit)}</div></div>
    <div class="sim-stat"><div class="sk">Gain vs Call Everyone</div><div class="sv">${opt.profit-all.profit>=0?'+':''}${fmtEur(opt.profit-all.profit)}</div><div class="s" style="font-size:0.72rem;color:var(--muted)">Saves ${100-opt.pct}% of calls</div></div>`;

  // Profit SVG
  const W=540, H=255, m={t:18, r:18, b:38, l:56}, iw=W-m.l-m.r, ih=H-m.t-m.b;
  const minY = Math.min(0, ...steps.map(s=>s.profit))*1.1;
  const maxY = Math.max(1000, ...steps.map(s=>s.profit))*1.15;
  const px = p => m.l + (p/100)*iw, py = v => m.t + ih - ((v-minY)/(maxY-minY))*ih;
  let s = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i=0;i<=4;i++){
    const v = minY + (maxY-minY)*i/4;
    s += `<line x1="${m.l}" y1="${py(v)}" x2="${W-m.r}" y2="${py(v)}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    s += `<text x="${m.l-6}" y="${py(v)+3}" text-anchor="end" font-size="8.5" fill="#64748b">${Math.round(v/1000)}k</text>`;
  }
  s += `<line x1="${m.l}" y1="${py(0)}" x2="${W-m.r}" y2="${py(0)}" stroke="#94a3b8" stroke-width="1"/>`;
  s += `<polyline points="${steps.map(d=>`${px(d.pct)},${py(d.profit)}`).join(" ")}" fill="none" stroke="#1b365d" stroke-width="2.5"/>`;
  s += `<circle cx="${px(opt.pct)}" cy="${py(opt.profit)}" r="6" fill="#0f766e" stroke="#fff" stroke-width="1.5"/>`;
  s += `<circle cx="${px(cur.pct)}" cy="${py(cur.profit)}" r="5" fill="#c2410c" stroke="#fff" stroke-width="1.5"/>`;
  s += `<text x="${px(opt.pct)}" y="${Math.max(m.t+10,py(opt.profit)-10)}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f766e">Opt ${opt.pct}%</text>`;
  s += `<text x="${m.l+iw/2}" y="${H-8}" text-anchor="middle" font-size="9.5" fill="#475569">% of Lead List Called (top-down ranked)</text>`;
  document.getElementById("svgProfitLive").innerHTML = s + `</svg>`;
  document.getElementById("profitTip").innerHTML = `Break-even hit rate is <strong>${(cpc/vpd*100).toFixed(2)}%</strong> (EUR ${cpc.toFixed(2)} / EUR ${vpd}). Calling anyone scored below that threshold loses money on average.`;
}
document.querySelectorAll("[data-pm]").forEach(b=>b.addEventListener("click",()=>{activePm=b.dataset.pm;renderProfit();}));
["slCpc","slVpd","slPct"].forEach(id=>document.getElementById(id).addEventListener("input",renderProfit));
document.getElementById("t4Reset").addEventListener("click",()=>{activePm="S1";document.getElementById("slCpc").value=4;document.getElementById("slVpd").value=60;document.getElementById("slPct").value=30;renderProfit();});

function updateAb() {
  const p0 = Number(document.getElementById("slP0").value) / 100;
  const lift = Number(document.getElementById("slMde").value) / 100;
  document.getElementById("lblP0").textContent = (p0*100).toFixed(1) + "%";
  document.getElementById("lblMde").textContent = "+" + (lift*100).toFixed(1) + " pp";
  const p1 = Math.min(0.99, p0 + lift);
  const pbar = 0.5*(p0+p1);
  const za = 1.959964, zb = 0.841621;
  const nArm = Math.ceil(Math.pow(za*Math.sqrt(2*pbar*(1-pbar)) + zb*Math.sqrt(p0*(1-p0)+p1*(1-p1)), 2) / Math.pow(p1-p0, 2));
  document.getElementById("abOut").innerHTML = `
    <div class="sim-stat"><div class="sk">Required per Arm</div><div class="sv">${fmtNum(nArm)}</div><div class="s" style="font-size:0.72rem;color:var(--muted)">50/50 split</div></div>
    <div class="sim-stat pos"><div class="sk">Total Experiment Size</div><div class="sv">${fmtNum(nArm*2)}</div><div class="s" style="font-size:0.72rem;color:var(--muted)">80% power, alpha = 0.05</div></div>`;
  let at = `<thead><tr><th>Example experiment</th><th class="num">Base</th><th class="num">Lift</th><th class="num">n / arm</th><th class="num">Total</th></tr></thead><tbody>`;
  DATA.ab_scen.experiments.forEach(e=>{
    at += `<tr><td><strong>${e.name}</strong></td><td class="num">${e.baseline_pct}%</td><td class="num">+${e.target_lift_pp} pp</td><td class="num">${fmtNum(e.n_per_arm_needed)}</td><td class="num">${fmtNum(e.total_n_needed)}</td></tr>`;
  });
  document.getElementById("tblAbScen").innerHTML = at + `</tbody>`;
}
["slP0","slMde"].forEach(id=>document.getElementById(id).addEventListener("input",updateAb));

renderTab1();
renderTab2();
renderTab3();
updateEstimator();
renderProfit();
updateAb();
</script>
</body>
</html>
"""


def main() -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(build_payload(), separators=(",", ":"))
    out = HTML_TEMPLATE.replace("__PAYLOAD__", payload)
    OUT_HTML.write_text(out, encoding="utf-8")
    print(f"Built self-contained dashboard: {OUT_HTML} ({len(out)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
