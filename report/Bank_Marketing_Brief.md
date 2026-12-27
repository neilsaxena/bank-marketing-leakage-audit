# Predicting term-deposit uptake without data leakage across a macro regime shift

Analytical brief using UCI Bank Marketing (May 2008 to November 2010, plus companion account-balance file)

## Summary

Many analyses of the UCI Bank Marketing dataset report ROC-AUC scores above 0.94 and claim that spring and autumn months convert best or that mobile phones beat landlines three to one. Most of those headline numbers collapse once three basic flaws are fixed: post-call leakage from call length (`duration`), a hidden 2008-to-2010 shift in interest rates and targeting, and random cross-validation across sorted time periods.

This brief audits both files in the UCI archive. The primary file (`bank-additional-full.csv`, 41,188 raw rows, 41,176 clean after removing 12 exact duplicates) contains 20 features including five macroeconomic series. Reconstructing its 26 sequential month blocks from May 2008 through November 2010 reveals a sharp strategy shift. In 2008, the bank placed 27,682 mostly cold calls while Euribor 3-month rates sat between 3.05% and 5.04%, converting 4.84%. In 2010, it placed only 2,058 calls while Euribor fell to 0.63% to 1.05% and 31.5% of calls went to prior subscribers, converting 52.14%.

Four findings matter for financial-product targeting and research design. First, the raw mobile-over-landline gap (+11.17 pp, OR 3.13) shrinks by more than half to +5.15 pp (OR 1.94) after controlling for 26 month-block fixed effects and customer traits, and was just +1.82 pp during 2008 cold calling. Second, including post-call `duration` inflates HistGBM ROC-AUC from 0.8034 to 0.9491, a fake +0.146 gain that cannot be used before dialing. Third, when evaluated forward in time (trained on 2008-2009, tested on 2010), the macro-free customer model (`S2`) beats the macro-heavy model (`S1`) on both Logistic Regression (0.696 vs 0.593) and HistGBM (0.700 vs 0.669) because `S1` memorized crisis interest rates. Fourth, using the top 20% of pre-call scores captures 64.6% of all term deposits (3.23x lift), saving 80% of call volume under an illustrative EUR 5 per call cost assumption.

This dataset comes from a Portuguese bank running outbound phone campaigns between 2008 and 2010, not Indian digital-payment adoption. It serves strictly as a financial-service marketing, leakage-audit, and experiment-sizing study.

---

## 1. Reconstructing the 26-month campaign timeline

The primary dataset rows are ordered chronologically, even though the file omits a year column. Tracking month transitions alongside the 3-month Euribor rate and quarterly employment level cleanly recovers 26 consecutive month blocks running from May 2008 to November 2010. Twelve exact duplicate rows are removed before modeling (41,176 clean calls, 4,639 subscriptions, 11.27% overall conversion).

| Year regime | Calls | Share of calls | Subscriptions | Conversion | Euribor 3m range | Cellular share | Prior-success share |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 2008: High-rate mass cold | 27,682 | 67.2% | 1,339 | 4.84% | 3.05% to 5.04% | 50.5% | 0.1% |
| 2009: Rate-cut transition | 11,436 | 27.8% | 2,227 | 19.47% | 0.70% to 1.81% | 91.8% | 6.0% |
| 2010: Low-rate warm targeted | 2,058 | 5.0% | 1,073 | 52.14% | 0.63% to 1.05% | 81.1% | 31.5% |

One outlier month stands out inside 2008: October 2008 contains only 67 calls with a 62.7% conversion rate, likely a small curated callback wave rather than mass cold dialing. Every other 2008 month converts between 3.1% and 10.0%.

![Reconstructed 26-month call volume, conversion rate, Euribor 3-month rate, and prior-success share](../outputs/figures/fig1_regime_shift_timeline.png)

Data cleaning also avoids dropping "unknown" values silently. In the primary file, credit default status is recorded as "unknown" for 8,596 rows (20.88% of the file), and those leads convert at 5.15% compared with 12.88% for known "no" accounts. Moreover, unknown housing loan and unknown personal loan status mark the exact same 990 rows (2.40%), so regression models collapse them into a single missing-loan indicator to avoid exact collinearity. Only 3 rows carry prior default = "yes", none of which subscribed.

---

## 2. Demographic gaps vs. regime confounding

Pooled across all three years, younger adults, retirees, students, and university-educated leads appear to convert far more often. Adults aged 60+ subscribe at 39.6%, students at 31.4%, and retired clients at 25.3%, versus 7.9% for ages 40-49 and 6.9% for blue-collar workers.

Comparing Cramér's V across the full pooled file against the 2008-only cold-calling wave reveals how heavily the 2008-to-2010 shift exaggerates those gaps. The association with age group drops from 0.174 overall to 0.021 inside 2008 (8.5x inflation), job falls from 0.153 to 0.022 (6.9x inflation), credit default status falls from 0.099 to 0.016 (6.4x), and contact channel drops from 0.145 to 0.042 (3.5x). Part of the apparent appeal of retirees and students comes from calling more of them in 2009 and 2010 when interest rates were low and lists were pre-screened.

![Raw conversion rates with 95% Wilson CIs and Cramér's V pooled vs 2008-only check](../outputs/figures/fig2_demographics_and_cramersv.png)

Previous campaign outcome tells a similar story. In 2008, 97.3% of calls went to cold leads with no prior campaign contact, converting at 4.87%. By 2010, 31.5% went to past subscribers, converting at 77.01%, while even first-time 2010 leads (41.0% of volume) converted at 44.84%. The 2010 surge therefore combines warm callbacks with much tighter list selection and a low-rate environment.

---

## 3. Channel effect (mobile vs. landline) and call fatigue

Because the bank switched heavily from landlines to mobile phones after 2008 (cellular share jumped from 50.5% in 2008 to 91.8% in 2009), a naive comparison mixes channel quality with campaign timing. Fitting sequential logistic regressions isolates how much of the mobile advantage survives month-by-month controls.

| Specification (cellular minus telephone) | Observations | Odds ratio | Avg marginal effect | 95% CI (pp) | p-value |
| --- | ---: | ---: | ---: | --- | ---: |
| 1. Naive bivariate (all years) | 41,176 | 3.131 | +11.17 pp | [+10.38, +11.97] | <0.001 |
| 2. Adjusted: Year FE | 41,176 | 1.675 | +4.47 pp | [+3.69, +5.25] | <0.001 |
| 3. Adjusted: 26 Month-Block FE (clustered SE) | 41,176 | 2.065 | +5.86 pp | [+3.29, +8.44] | <0.001 |
| 4. Full controls + Month-Block FE (clustered SE) | 41,176 | 1.939 | +5.15 pp | [+2.84, +7.47] | <0.001 |
| 5a. Subsample: 2008 only (cold mass) | 27,682 | 1.485 | +1.82 pp | [+1.30, +2.34] | <0.001 |
| 5b. Subsample: 2009 only (transition) | 11,436 | 1.446 | +5.78 pp | [+2.85, +8.70] | <0.001 |
| 5c. Subsample: 2010 only (warm targeted) | 2,058 | 3.442 | +29.22 pp | [+24.08, +34.37] | <0.001 |

Mobile still outperforms landline after full controls, so the channel gap is real rather than pure timing noise. Even so, the naive +11.17 pp gap overstates the adjusted effect (+5.15 pp) by more than 2x, and inside 2008 pure cold dialing the gap is only +1.82 pp.

Repeat calling shows clear diminishing returns once a lead is dialed repeatedly in the same wave. Across all years, raw conversion falls from 13.04% on the 1st call to 8.68% on calls 4-5, 6.42% on calls 6-9, and 3.56% on 10+ calls. After controlling for month block, channel, prior outcome, age, and default status, calls 1 to 3 look virtually flat (2 calls: -0.31 pp; 3 calls: +0.35 pp), while heavier chasing drops sharply (6-9 calls: -2.19 pp; 10+ calls: -4.38 pp). Those 6+ call attempts consume 8.2% of total call volume (3,385 calls). Readers should still treat this as observational rather than causal, because hesitant or unreachable leads automatically receive more follow-up calls.

![Channel confounding forest plot and call-fatigue conversion curve](../outputs/figures/fig3_channel_confounding_and_fatigue.png)

---

## 4. Two leakage traps: call duration and macro shift

To evaluate predictive targeting without leakage, four tabular models are compared: Logistic Regression, Decision Tree (depth 5), Random Forest, and HistGradientBoosting. Deep learning and large language models are excluded because the data is a 41,000-row structured table without text, where tree ensembles and regularized regression match or outperform neural networks while remaining interpretable. SVM is also excluded because kernel SVM scales poorly on 41,000 rows without calibrated probabilities, and linear SVM mirrors Logistic Regression without odds ratios.

Three feature sets isolate two common traps:
- **S0 (with call duration):** includes call length in seconds, which is only known after hanging up.
- **S1 (pre-call with macro):** removes call duration and retains all pre-call customer, campaign, and macroeconomic variables.
- **S2 (pre-call, customer only):** removes call duration, month, and all five macroeconomic series, relying purely on customer and outreach traits.

In 5-fold stratified random cross-validation, adding call duration produces a dramatic artificial boost for HistGBM: ROC-AUC jumps from **0.8034** (S1) to **0.9491** (S0), PR-AUC jumps from 0.4721 to 0.6691, and top-20% capture rises from 64.6% to 88.2%. That +0.146 AUC gain is pure post-call leakage because a dialing team cannot observe call length before placing the call.

![Post-call duration leakage ROC overlay and out-of-time 2010 AUC comparison](../outputs/figures/fig4_leakage_and_temporal_audit.png)

A second trap appears when switching from random cross-validation to forward-in-time testing (training on 2008-2009 and scoring 2010).

| Test split | Feature set | Model | Test conv % | Mean pred % | ROC-AUC | Brier score |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2008 to 2009 | S1 (+macro) | Logistic Regression | 19.47% | 0.05% | 0.6690 | 0.1945 |
| 2008 to 2009 | S1 (+macro) | HistGBM | 19.47% | 7.12% | 0.6516 | 0.1718 |
| 2008-09 to 2010 | S1 (+macro) | Logistic Regression | 52.14% | 71.84% | 0.5929 | 0.3034 |
| 2008-09 to 2010 | S1 (+macro) | Random Forest | 52.14% | 33.70% | 0.7045 | 0.2561 |
| 2008-09 to 2010 | S1 (+macro) | HistGBM | 52.14% | 26.24% | 0.6689 | 0.2972 |
| 2008-09 to 2010 | S2 (no macro) | Logistic Regression | 52.14% | 29.06% | 0.6955 | 0.2787 |
| 2008-09 to 2010 | S2 (no macro) | Random Forest | 52.14% | 27.94% | 0.6970 | 0.2779 |
| 2008-09 to 2010 | S2 (no macro) | HistGBM | 52.14% | 29.44% | 0.6995 | 0.2753 |

Random cross-validation flatters S1 (AUC 0.803 vs 0.736 for S2) because training and validation folds share the same months and interest rates. When forced to predict an unseen future year (2010), Logistic Regression with macro variables extrapolates badly on 2008 to 2009 (predicting 0.05% vs 19.47% actual) and collapses in 2008-09 to 2010 (0.593 AUC vs 0.696 without macro). HistGBM shows the same pattern on 2010: dropping macro raises AUC from 0.669 to 0.700 and cuts Brier loss from 0.297 to 0.275. Permutation importance explains why: the top four features inside S1 are all macroeconomic indicators (employment level 0.050, consumer price index 0.028, employment variation rate 0.021, 3-month Euribor 0.013), whereas S2 leans on durable customer and channel signals (contact channel 0.053, prior contact 0.026, age 0.025, credit default status 0.020).

---

## 5. Pre-call model bake-off and probability calibration

Because only 11.27% of leads subscribe, accuracy is misleading. The table below evaluates all four models on `S1` (5-fold stratified CV) using ROC-AUC, Precision-Recall AUC, Brier score, log-loss, and F1 at each model's best threshold (plus Platt calibration).

| Model (S1 pre-call + macro, 5-fold CV) | ROC-AUC | PR-AUC | Brier | Log-loss | Best F1 (th.) | Top 20% capture | Top 20% lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting (HistGBM) | 0.8034 | 0.4721 | 0.0766 | 0.2707 | 0.507 (0.22) | 64.6% | 3.23x |
| HistGBM + Platt calibration | 0.8035 | 0.4725 | 0.0765 | 0.2704 | 0.506 (0.22) | 64.5% | 3.23x |
| Random Forest | 0.8004 | 0.4697 | 0.0769 | 0.2718 | 0.504 (0.22) | 64.2% | 3.21x |
| Logistic Regression | 0.7911 | 0.4512 | 0.0785 | 0.2772 | 0.489 (0.22) | 62.7% | 3.13x |
| Decision Tree (depth 5) | 0.7843 | 0.4384 | 0.0783 | 0.2774 | 0.493 (0.28) | 61.5% | 3.08x |

Two practical details stand out. First, tuning the decision threshold from 0.50 down to 0.22 lifts HistGBM F1 from 0.364 to 0.507 because 11.3% base conversion keeps most true positives below 0.50. Second, raw HistGBM is already sharply calibrated across all 10 probability deciles (D1: 50.79% predicted vs 50.87% actual; D10: 2.66% predicted vs 2.99% actual). Notably, fitting Platt scaling on unshuffled 3-fold splits initially broke calibration on these chronologically sorted rows (dropping AUC to 0.632); switching to a shuffled stratified inner split immediately restored Brier 0.0765 and AUC 0.8035.

![S1 four-model ROC curves and Precision-Recall curves](../outputs/figures/fig5_model_bakeoff_roc_pr.png)

![10-bin reliability calibration curve and side-by-side S1 vs S2 permutation importance](../outputs/figures/fig6_calibration_and_perm_imp.png)

---

## 6. Call-budget decisions, balance check, and A/B test sizing

Ranking scores matter only when translated into calling capacity. Under `S1` HistGBM, Decile 1 (top 10%, 4,118 leads) converts at 50.9% (4.52x lift) and delivers 45.2% of all deposits. Deciles 1 and 2 together (20% of leads) capture 64.6% of all subscriptions. In contrast, the bottom 50% (D6 to D10) convert at only 3.0% to 5.1%.

Bank revenue and agent wages are not in the UCI archive, so Figure 7B illustrates three cost-per-call assumptions against a hypothetical EUR 60 net value per term deposit:
- At EUR 2/call (3.3% break-even), calling 85% maximizes profit at EUR 197,720 (+EUR 1,732 vs calling everyone).
- At EUR 4/call (6.7% break-even), calling only the **top 30%** (12,353 calls, saving 70% of calls) captures 71.9% of deposits and boosts profit from EUR 113,636 to EUR 150,628 (+32.6%).
- At EUR 5/call (8.3% break-even), calling only the **top 20%** (8,235 calls, saving 80% of calls) captures 64.6% of deposits and nearly doubles profit from EUR 72,460 to EUR 138,705 (+91.4%).

![Decile conversion lift with cumulative deposit capture and illustrative profit curves](../outputs/figures/fig7_lift_and_profit_budget.png)

Because the primary file omits account balances, a companion check is performed on the separate `bank-full.csv` release (45,211 rows, excluding call duration) controlling for demographics, channel, prior outcome, and month. Liquidity clearly matters up to a plateau: relative to EUR 0-499 accounts (9.9% raw conversion), negative balances convert at 5.6% (-1.31 pp adjusted, p = 0.053), EUR 500-1,999 at 13.0% (+1.55 pp, p < 0.001), EUR 2,000-9,999 at 16.6% (+3.41 pp, p < 0.001), and EUR 10,000+ at 16.3% (+2.24 pp, p = 0.017). Existing debt pulls in the opposite direction: holding a housing loan cuts adjusted subscription odds by -4.69 pp (OR 0.58) and a personal loan cuts them by -3.21 pp (OR 0.69).

Finally, historical logs cannot prove whether a warmer script or SMS reminder causes extra deposits. Power calculations (two-sided z-test, alpha = 0.05, 80% power) size three practical 50/50 randomized pilots:

| Proposed 50/50 experiment | Baseline rate | Target lift | Sample per arm | Total leads |
| --- | ---: | ---: | ---: | ---: |
| Warm SMS prime before cold call | 5.0% | +1.5 pp | 3,780 | 7,560 |
| Pre-call script test (overall pool) | 11.3% | +2.0 pp | 4,233 | 8,466 |
| Prior-failure callback offer test | 14.2% | +3.0 pp | 2,308 | 4,616 |

![Companion bank-full account balance tiers and A/B test power curves](../outputs/figures/fig8_balance_companion_and_ab_power.png)

---

## 7. Limitations and next steps

- Setting transferability: The data records a Portuguese bank's outbound phone calls from 2008 to 2010, not Indian retail or digital-payment adoption. Findings apply to targeting methodology and leakage control, not Indian conversion benchmarks.
- Missing customer IDs and costs: Repeat contacts cannot be linked to unique people across waves, so standard errors cluster by month block rather than customer. Deposit margin, agent wage, and SMS costs are absent, making profit curves illustrative.
- Endogenous contact counts: repeat-call counts reflect both outreach persistence and customer non-response, so call-fatigue effects are associations rather than clean causal estimates.
- Unobserved macro regime: Future interest-rate swings outside the 2008-2010 training window can still shift baseline conversion levels, so live scoring systems should recalibrate monthly on recent outcomes rather than relying on frozen macro slopes.

If a financial-service team ran this pipeline today, the sensible sequence is to exclude call duration from dialing scores, monitor calibration monthly with customer-level features rather than frozen macro slopes, cap cold-call retries at 3 to 5 attempts, prioritize mobile outreach for leads with positive balances and fewer existing loans, and validate any warm-prime script through a powered 50/50 field test before scaling.

---

## Data source

Moro, S., Cortez, P., & Rita, P. (2014). *Bank Marketing*. UCI Machine Learning Repository (CC BY 4.0): https://archive.ics.uci.edu/dataset/222/bank+marketing
