# Financial product outreach, leakage audit, and regime-shift modeling

**Datasets:** UCI Bank Marketing — `bank-additional-full.csv` (41,188 raw rows, 41,176 clean after removing 12 exact duplicates; 2008 to 2010) as primary + `bank-full.csv` (45,211 rows) as a companion account-balance check.  
**Scope note:** This is Portuguese bank term-deposit telemarketing data, not Indian digital-payment adoption. It is framed strictly as a financial-product outreach, bias-audit, and experiment-sizing study.

**Deliverables:** [Research Brief (PDF)](report/Bank_Marketing_Brief.pdf) · [Markdown Brief](report/Bank_Marketing_Brief.md) · [Interactive Dashboard (Live)](https://neilsaxena.github.io/bank-marketing-leakage-audit/dashboard/index.html)

---

## Key findings

- **26-month regime shift:** Reconstructing the timeline from May 2008 to November 2010 shows calls fell from 27,682 in 2008 (4.84% conversion, Euribor 3.05% to 5.04%) to 2,058 in 2010 (52.14% conversion, Euribor 0.63% to 1.05%, 31.5% prior-success callbacks).
- **Confounding checks:** The raw mobile vs. landline gap (+11.17 pp, OR 3.13) falls by more than half to +5.15 pp (OR 1.94) after controlling for 26 month-block fixed effects and customer traits (+1.82 pp during 2008 cold calling). Adjusted call fatigue stays flat across 1 to 3 contacts, then drops -2.19 pp (6 to 9 calls) and -4.38 pp (10+ calls).
- **Two leakage traps:** Including post-call `duration` inflates HistGBM ROC-AUC from **0.8034 to 0.9491** (+0.146 fake lift). On a forward-in-time `2008-09 -> 2010` test, macro-free `S2` beats macro-heavy `S1` (**0.700 vs 0.669** for HistGBM; **0.696 vs 0.593** for Logistic Regression) because `S1` memorized crisis interest rates.
- **Companion balance check (`bank-full.csv`, n = 45,211):** Higher balances convert better up to EUR 2,000 to 9,999 (16.6% vs 5.6% for negative balances), while housing loans (-4.7 pp) and personal loans (-3.2 pp) sharply reduce subscription odds.
- **Outreach targeting:** Top 20% pre-call scores (`S1` HistGBM) capture **64.6%** of all term deposits (3.23x lift).

![Reconstructed 26-month call volume, conversion rate, Euribor 3-month rate, and prior-success share](outputs/figures/fig1_regime_shift_timeline.png)

![Post-call duration leakage ROC overlay and out-of-time 2010 AUC comparison](outputs/figures/fig4_leakage_and_temporal_audit.png)

---

## Key outputs

- `report/Bank_Marketing_Brief.pdf` — humanized analytical brief with all 8 figures embedded.
- `report/Bank_Marketing_Brief.md` — markdown source of the brief.
- `dashboard/index.html` — interactive light-theme HTML/CSS/JS dashboard (zero CDNs, zero server required).
- `outputs/figures/` — 8 visually verified 300-DPI PNG charts.
- `outputs/tables/` — CSV/JSON audit, fixed-effects, model bake-off, temporal split, balance, profit-curve, and A/B power tables.

---

## Pipeline (run in order)

```bash
pip install -r requirements.txt
python src/01_etl_and_regime_audit.py              # Dedup, unknown audit, 26-month timeline reconstruction
python src/02_descriptive_and_channel_fe.py        # Wilson CIs, Cramers V shift, channel FE, call fatigue
python src/03_modeling_leakage_and_calibration.py  # Leakage audit, temporal split, 4 models + Platt calib
python src/03b_balance_companion_and_ab.py         # bank-full balance check, call-budget profit, A/B power
python src/04_visualizations.py                    # Generate 8 300-DPI PNG figures
python src/05_build_html_dashboard.py              # Build interactive dashboard/index.html
python src/06_export_pdf.py                        # Export report/Bank_Marketing_Brief.pdf via headless Chrome
```

---

## Data source

- **Dataset:** Moro, S., Cortez, P., & Rita, P. (2014). *Bank Marketing*. UCI Machine Learning Repository (`CC BY 4.0`)
- **Download:** https://archive.ics.uci.edu/dataset/222/bank+marketing
