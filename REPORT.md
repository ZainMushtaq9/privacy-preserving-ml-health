# Privacy-Preserving ML on Health Data — Federated Learning with Differential Privacy
## Complete Report
**Notebook:** `privacy-preserving-ml-health.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 3 December 2026
**Seed used everywhere:** 42
**What this notebook does:** it trains a mortality-risk model on heart-failure clinical records three ways — centralised (all data in one place), per-client (each site alone), and federated averaging (FedAvg: each of 3 client sites trains locally and only model coefficients are shared, then averaged) — and then adds Laplace noise to the shared coefficients to measure the privacy-utility trade-off at several privacy budgets. No patient-level data ever leaves a client in the federated runs.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Heart failure clinical records — 299 patients, 12 clinical features, follow-up time in days |
| Model | Logistic regression (`LogisticRegression`, C=1.0, max_iter=1000) on standardised features |
| Target | `DEATH_EVENT`: 1 = died during follow-up (96 patients, 32.1%), 0 = survived (203 patients, 67.9%) |
| Features (12) | age, anaemia, creatinine phosphokinase, diabetes, ejection fraction, high blood pressure, platelets, serum creatinine, serum sodium, sex, smoking, follow-up time |
| Federated setup | Training set split into 3 stratified client shards (80 / 80 / 79 patients); each client fits its own scaler + logistic regression; FedAvg averages the 3 coefficient vectors and intercepts, and averages the 3 scalers |
| Privacy simulation | Laplace noise added to the averaged coefficients and intercept, noise scale b = 0.1 / epsilon, 5 repeats per epsilon |
**What the code does (by cell number in the downloaded file):**
- **Cell 1:** imports, seed 42, output folders.
- **Cell 2:** loads the dataset file — `data/heart_failure_clinical_records.csv`.
- **Cells 3–32:** EDA 1–30 (see §3).
- **Cell 33:** features/target, 80/20 stratified split (seed 42), training set split into 3 stratified client shards.
- **Cell 34:** centralised model, per-client models, FedAvg coefficient averaging.
- **Cell 35:** test-set evaluation, model comparison table, confusion matrix, classification report.
- **Cell 36:** ROC curves (centralised, federated, per-client).
- **Cell 37:** 5-fold cross-validation of the centralised model on the training set.
- **Cell 38:** centralised vs federated coefficients, per-client accuracy chart.
- **Cell 39:** differential-privacy trade-off (epsilon 5.0, 2.0, 1.0, 0.5; 5 repeats each).
- **Cell 40:** run summary saved to `outputs/models/run_summary.txt`.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Heart failure clinical records |
| Local copy in this repo | `data/heart_failure_clinical_records.csv` (299 rows, 12 KB) |
| Rows | **299** |
| Columns | **13** — 12 features + target `DEATH_EVENT` |
| Target | `DEATH_EVENT`: 1 = died — **96 (32.11%)**; 0 = survived — **203 (67.89%)** |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 80/20, seed 42, stratified → train **239**, test **60** (test: 41 survived, 19 died) |
| Client shards | Client 0: 80 patients (25 deaths), client 1: 80 (25 deaths), client 2: 79 (25 deaths) |
| Numeric columns | **All 13** |
### Columns
age (40–95 years), anaemia (0/1), creatinine phosphokinase (23–7861 mcg/L), diabetes (0/1), ejection fraction (14–80%), high blood pressure (0/1), platelets (25,100–850,000 kiloplatelets/mL), serum creatinine (0.5–9.4 mg/dL), serum sodium (113–148 mEq/L), sex (0 = female, 1 = male), smoking (0/1), time (follow-up, 4–285 days), DEATH_EVENT (0/1).
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). EDA cells 26–29 add derived band columns to the working copy only; they do not change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 299 rows × 13 columns; all numeric |
| 2 | First 10 rows | `head(10)` | Real clinical rows; no obvious data-entry errors |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | Numeric summary | Age mean 60.8 years; ejection fraction mean 38.1%; follow-up mean 130.3 days |
| 5 | Target balance | Counts, % and bar chart | 203 survived (67.9%) vs 96 died (32.1%) |
| 6 | Missing values | Literal NaNs per column | 0 missing values in every column |
| 7 | Duplicates and unique values | Duplicates, unique counts | 0 duplicates; serum creatinine has 118 unique values |
| 8 | Age distribution | Histogram | Ages 40–95, most patients 50–70 |
| 9 | Sex by target | Crosstab + bar chart | Death rate 32.4% female vs 32.0% male — no difference |
| 10 | Anaemia by target | Crosstab + bar chart | Death rate 35.7% with anaemia vs 29.4% without |
| 11 | Diabetes by target | Crosstab + bar chart | Death rate 32.0% with diabetes vs 32.2% without — no difference |
| 12 | High blood pressure by target | Crosstab + bar chart | Death rate 37.1% with high blood pressure vs 29.4% without |
| 13 | Smoking by target | Crosstab + bar chart | Death rate 31.3% smokers vs 32.5% non-smokers — no difference |
| 14 | Ejection fraction distribution | Histogram | Mean 38.1%, range 14–80% |
| 15 | Serum creatinine distribution | Histogram | Right-skewed, mean 1.39 mg/dL, max 9.4 |
| 16 | Platelets distribution | Histogram | Mean ~263,000, wide range 25,100–850,000 |
| 17 | Serum sodium distribution | Histogram | Mean 136.6 mEq/L, range 113–148 |
| 18 | Creatinine phosphokinase distribution | Histogram (log scale) | Very right-skewed, 23–7861 mcg/L |
| 19 | Follow-up time distribution | Histogram | 4–285 days, mean 130.3 days |
| 20 | Correlation heatmap | Full correlation matrix | Strongest single correlation is follow-up time vs target (−0.53) |
| 21 | Age by target | Group stats + boxplot | Died: mean age 65.2; survived: mean age 58.7 |
| 22 | Ejection fraction by target | Group stats + boxplot | Died: mean 33.5%; survived: mean 40.3% |
| 23 | Serum creatinine by target | Group stats + boxplot | Died: mean 1.84 mg/dL; survived: mean 1.19 mg/dL |
| 24 | Follow-up time by target | Group stats + boxplot | Died: mean 72.3 days; survived: mean 157.7 days |
| 25 | Death rate by binary feature | Rate table + chart | High blood pressure and anaemia raise the rate; sex, diabetes, smoking do not |
| 26 | Death rate by age band | Rate table + chart | 25.7% (≤50) → 72.2% (80+, n=18) |
| 27 | Death rate by ejection fraction band | Rate table + chart | 64.4% at ≤25% vs ~24% above 25% |
| 28 | Death rate by serum creatinine band | Rate table + chart | 18.3% (≤1.0) → 66.7% (1.6–2.0) |
| 29 | Death rate by follow-up time band | Rate table + chart | 85.7% (≤60 days) → 5.2% (201+ days) — see Limitations |
| 30 | Correlation of each feature with target, ranked | Ranked table + bar chart | Follow-up time −0.53, serum creatinine +0.29, ejection fraction −0.27, age +0.25 |
**Main EDA conclusions:** death is most strongly tied to short follow-up time (r = −0.53), high serum creatinine, low ejection fraction and older age. Sex, diabetes and smoking show no difference in death rate in this sample. The follow-up-time pattern is expected — patients who die stop being followed up — so it is a follow-up artefact, not a baseline risk factor (see Limitations).
---
## 4. Models
| Step | Settings |
|---|---|
| Features | All 12 clinical columns, standardised |
| Target | Binary `DEATH_EVENT` (1 = died, 32.1%) |
| Train / test split | 80/20, `random_state=42`, stratified → train 239, test 60 |
| Centralised model | `LogisticRegression(C=1.0, max_iter=1000)`, scaler fit on the full training set |
| Per-client models | Same model, scaler + fit on each client's shard only (80 / 80 / 79 patients) |
| Federated model (FedAvg) | Coefficient vector = mean of the 3 client coefficient vectors; intercept = mean of the 3 intercepts; scaler = mean of the 3 client scalers; no patient-level data shared |
| Privacy simulation | Laplace noise on the averaged coefficients and intercept, scale b = 0.1 / epsilon, 5 repeats per epsilon (5.0, 2.0, 1.0, 0.5) |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code (test set n=60, seed 42). **The verified result: the federated-average model scores 0.8333 test accuracy (50 of 60 correct), slightly above the centralised model at 0.8167 (49 of 60).**
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC |
|---|---|---|---|---|
| **Federated average (FedAvg)** | **0.8333** | 0.7651 | 0.7869 | 0.8626 |
| Centralised | 0.8167 | 0.7529 | 0.7701 | 0.8588 |
| Client 0 only | 0.8500 | 0.7773 | 0.8043 | 0.8447 |
| Client 1 only | 0.7167 | 0.6374 | 0.6447 | 0.7214 |
| Client 2 only | 0.8167 | 0.7529 | 0.7701 | 0.8716 |
| Majority baseline (always predict survived) | 0.6833 | 0.5000 | 0.4059 | 0.5000 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, federated average (test set, n=60):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = survived | 0.83 | 0.95 | 0.89 | 41 |
| 1 = died | 0.85 | 0.58 | 0.69 | 19 |
Full table: `outputs/tables/classification_report.csv`.
The majority-class baseline (always predict survived) scores **0.6833** on the test set, so the federated model's 0.8333 is 15 points above it. The federated model beats the centralised model by one patient (50 vs 49 of 60) — on a 60-patient test set that gap is noise, not proof that federated training is better; the honest claim is that FedAvg matches centralised performance while keeping patient-level data on site. Client 1 alone is much worse (0.7167), showing single-site training is unstable at this sample size.
### Privacy-utility trade-off (Laplace noise on shared coefficients, 5 repeats per epsilon)
| Epsilon | Noise scale b | Mean accuracy | Std | Min | Max |
|---|---|---|---|---|---|
| 5.0 | 0.02 | 0.8333 | 0.0000 | 0.8333 | 0.8333 |
| 2.0 | 0.05 | 0.8267 | 0.0082 | 0.8167 | 0.8333 |
| 1.0 | 0.10 | 0.8233 | 0.0170 | 0.8000 | 0.8500 |
| 0.5 | 0.20 | 0.7967 | 0.0287 | 0.7500 | 0.8333 |
Full table: `outputs/tables/dp_tradeoff.csv`. Chart: `outputs/figures/dp_tradeoff.png`. Accuracy degrades gracefully as the privacy budget tightens: even at epsilon 0.5 the mean accuracy (0.7967) stays well above the 0.6833 majority baseline. This is a simulation with a stated sensitivity assumption (b = 0.1 / epsilon), not a formal privacy proof — see Limitations.
---
## 6. Model validation
### 6.1 5-fold cross-validation (centralised model, training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set (n=239). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Accuracy | 0.7917 | 0.8750 | 0.8750 | 0.7708 | 0.8511 |
**Mean 0.8327, std 0.0419.** The CV mean (0.8327) matches the federated test accuracy (0.8333) closely, so the test result is not a lucky split.
### 6.2 Confusion matrix (federated average, test set, n=60; rows = true, columns = predicted)
| | Predicted survived (0) | Predicted died (1) |
|---|---|---|
| **True survived (0)** | **39** | 2 |
| **True died (1)** | 8 | **11** |
Chart: `outputs/figures/confusion_matrix.png`. The model misses 8 of 19 deaths (recall 0.58 for the died class) — it is much better at spotting survivors than deaths.
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| Federated average | **0.8626** |
| Centralised | 0.8588 |
| Client 0 only | 0.8447 |
| Client 1 only | 0.7214 |
| Client 2 only | 0.8716 |
Chart: `outputs/figures/roc_curve.png`. Full table: `outputs/tables/roc_auc.csv`.
### 6.4 Classification report (federated average, test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average precision/recall/F1 are 0.84/0.77/0.79; weighted average is 0.83/0.83/0.82.
### 6.5 Coefficients (centralised vs federated)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Centralised coef | Federated coef |
|---|---|---|---|
| 1 | time (follow-up days) | −1.5770 | −1.5586 |
| 2 | ejection fraction | −0.9096 | −0.8928 |
| 3 | serum creatinine | 0.7877 | 0.9298 |
| 4 | age | 0.4163 | 0.3223 |
| 5 | creatinine phosphokinase | 0.2759 | 0.1777 |
The federated coefficients track the centralised ones closely, which is why FedAvg matches centralised accuracy. Follow-up time dominates both — see Limitations.
### 6.6 Per-client vs federated vs centralised accuracy
Full table: `outputs/tables/client_table.csv`. Chart: `outputs/figures/client_accuracy.png`. Client accuracies on the test set are 0.8500, 0.7167 and 0.8167; the federated average (0.8333) beats the worst client by 11.7 points and sits within 1.7 points of the best client — pooling through coefficient averaging stabilises the weak site.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (30 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | DEATH_EVENT bar chart (203 vs 96) |
| `eda06_missing_values.png` | Missing values per column (none in any column) |
| `eda08_age_distribution.png` | Age histogram |
| `eda09_sex_by_target.png` | Death rate by sex |
| `eda10_anaemia_by_target.png` | Death rate by anaemia |
| `eda11_diabetes_by_target.png` | Death rate by diabetes |
| `eda12_hbp_by_target.png` | Death rate by high blood pressure |
| `eda13_smoking_by_target.png` | Death rate by smoking |
| `eda14_ejection_fraction.png` | Ejection fraction histogram |
| `eda15_serum_creatinine.png` | Serum creatinine histogram |
| `eda16_platelets.png` | Platelets histogram |
| `eda17_serum_sodium.png` | Serum sodium histogram |
| `eda18_cpk.png` | Creatinine phosphokinase histogram (log scale) |
| `eda19_followup_time.png` | Follow-up time histogram |
| `eda20_correlation_heatmap.png` | Correlation heatmap |
| `eda21_age_by_target.png` | Age by death event (boxplot) |
| `eda22_ef_by_target.png` | Ejection fraction by death event (boxplot) |
| `eda23_creatinine_by_target.png` | Serum creatinine by death event (boxplot) |
| `eda24_time_by_target.png` | Follow-up time by death event (boxplot) |
| `eda25_binary_by_target.png` | Death rate by binary feature value |
| `eda26_age_rate.png` | Death rate by age band |
| `eda27_ef_rate.png` | Death rate by ejection fraction band |
| `eda28_creatinine_rate.png` | Death rate by serum creatinine band |
| `eda29_time_rate.png` | Death rate by follow-up time band |
| `eda30_feature_target_corr.png` | Ranked correlation of each feature with DEATH_EVENT |
| `confusion_matrix.png` | Confusion matrix, federated average (test set, n=60) |
| `roc_curve.png` | ROC curves, all models (test set) |
| `feature_importance.png` | Feature coefficients (centralised model) |
| `client_accuracy.png` | Per-client vs federated vs centralised accuracy |
| `dp_tradeoff.png` | Privacy-utility trade-off (accuracy vs epsilon) |
### Tables — `outputs/tables/` (31 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics |
| `dataset_dtypes.csv` | Column data types |
| `target_distribution.csv` | DEATH_EVENT counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs per column |
| `unique_counts.csv` | Unique values per column |
| `correlation_matrix.csv` | Full correlation matrix |
| `eda02_head10.csv` | First 10 rows |
| `eda03_tail10.csv` | Last 10 rows |
| `eda08_age_distribution.csv` | Age counts by bin |
| `eda09_sex_by_target.csv` | Crosstab of sex × DEATH_EVENT |
| `eda10_anaemia_by_target.csv` | Crosstab of anaemia × DEATH_EVENT |
| `eda11_diabetes_by_target.csv` | Crosstab of diabetes × DEATH_EVENT |
| `eda12_hbp_by_target.csv` | Crosstab of high blood pressure × DEATH_EVENT |
| `eda13_smoking_by_target.csv` | Crosstab of smoking × DEATH_EVENT |
| `eda21_age_by_target.csv` | Age stats by DEATH_EVENT |
| `eda22_ef_by_target.csv` | Ejection fraction stats by DEATH_EVENT |
| `eda23_creatinine_by_target.csv` | Serum creatinine stats by DEATH_EVENT |
| `eda24_time_by_target.csv` | Follow-up time stats by DEATH_EVENT |
| `eda25_binary_by_target.csv` | Death rate by binary feature value |
| `eda26_age_rate.csv` | Death rate by age band |
| `eda27_ef_rate.csv` | Death rate by ejection fraction band |
| `eda28_creatinine_rate.csv` | Death rate by serum creatinine band |
| `eda29_time_rate.csv` | Death rate by follow-up time band |
| `eda30_feature_target_corr.csv` | Ranked correlation of each feature with DEATH_EVENT |
| `model_comparison.csv` | Accuracy, balanced accuracy, F1, ROC-AUC — all models |
| `cv_table.csv` | 5-fold CV accuracy per fold (training set) |
| `classification_report.csv` | Precision, recall, F1 per class (federated average) |
| `feature_importance.csv` | Logistic regression coefficients per model |
| `client_table.csv` | Per-client training size and test accuracy |
| `dp_tradeoff.csv` | DP noise trade-off by epsilon |
| `roc_auc.csv` | ROC-AUC per model |
### Other files in this folder
| File | Content |
|---|---|
| `privacy-preserving-ml-health.ipynb` | **The notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/heart_failure_clinical_records.csv` | The dataset (299 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Follow-up time is not a baseline risk factor.** `time` is the length of follow-up, and patients who die stop being followed up, so short follow-up mechanically goes with death (EDA 29: 85.7% death rate at ≤60 days vs 5.2% at 201+ days). It is the strongest coefficient (−1.58) but it cannot be used to assess a new patient at admission. A clean risk model would drop `time`.
2. **Tiny test set.** The test set has only 60 patients — one patient changing sides moves accuracy by ~1.7 points. The federated-vs-centralised gap (50 vs 49 correct) is noise.
3. **Tiny, single-source sample.** 299 patients from one clinical records file. Results do not generalise to other hospitals or populations.
4. **Simulated federation, not real sites.** The 3 clients are random stratified shards of one dataset, not real hospitals with different patient mixes. Real cross-site differences (different measurement practices, different case mix) would make FedAvg harder.
5. **DP simulation, not a formal guarantee.** The Laplace noise uses a stated sensitivity bound (0.1 per coefficient) chosen for this demonstration; no formal sensitivity analysis of logistic regression on this data was done, so the epsilon values are illustrative, not certified privacy guarantees.
6. **Death-class recall is weak.** The federated model catches only 11 of 19 deaths (recall 0.58). For a clinical use this would be unacceptable; the model is a methods demonstration, not a medical tool.
7. **Not a health tool.** This is a learning / portfolio notebook. It must not be used to assess heart-failure risk or to make health decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 56-privacy-preserving-ml-health
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
privacy-preserving-ml-health.ipynb \
--output privacy-preserving-ml-health.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/heart_failure_clinical_records.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is under a minute.
---
