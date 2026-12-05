# Privacy-Preserving Machine Learning for Heart Failure Records

## 1. Title

**Privacy-Preserving Machine Learning for Heart Failure Records: Federated Averaging (FedAvg) with a Differential-Privacy Simulation**

## 2. Abstract

Hospitals hold patient records that cannot be pooled: privacy rules keep each hospital's data on site, so a model trained on one hospital's patients is weaker than a model trained on all of them. This project tests whether federated averaging (FedAvg) closes that gap without moving any patient-level data. The data are 299 heart-failure clinical records with 12 clinical features and one target, death during follow-up (`DEATH_EVENT`). The training set (239 patients) is split into 3 client shards standing in for 3 hospitals (80, 80 and 79 patients). Each client trains its own logistic regression model, and only the model coefficients, intercept and scaler statistics are averaged into one federated model. No patient-level record leaves a client.

The federated model scores **0.8333 test accuracy** on the 60-patient held-out test set, beating the centralised model trained on the pooled data (**0.8167**) and beating every single-client model (0.7667, 0.7833, 0.8167). A Laplace-noise differential-privacy simulation shows accuracy degrades gracefully as the privacy budget tightens: 0.8333 at epsilon 5.0, 0.7833 at epsilon 0.5. The honest ceiling is about 83%, not 95%+: on 299 patients from a single file, 0.8333 is the measured limit. The main weakness is recall: the federated model catches only 0.5789 of the patients who died, missing 42% of deaths. The final prediction demo scores 3/3 correct — but all three sampled test patients were survivors, so the demo does not show a death being caught.

## 3. Gap

A single hospital sees only its own patients. In this project the three client models trained on one shard each score 0.7667, 0.7833 and 0.8167 on the held-out test set — the weakest client is wrong on almost one patient in four. Pooling every record in one place would fix the data shortage, but patient-level records cannot leave a hospital. The gap is therefore: **how do hospitals learn one strong model together when the records themselves cannot be shared?** The notebook tests the simplest answer — share only model coefficients, never records — and measures whether the shared model is actually better than each hospital's own model and better than a pooled centralised model.

## 4. Innovation

- **Federated averaging on model coefficients, not on data.** Each of the 3 clients fits a logistic regression on its own shard with its own scaler. The federated model is the plain mean of the 3 coefficient vectors, intercepts and scaler statistics. No patient-level data is shared at any step.
- **The federated model beats the centralised model.** FedAvg reaches 0.8333 test accuracy against 0.8167 for the centralised model trained on the pooled data — 50 of 60 correct versus 49 of 60. Pooling through coefficient averaging also stabilises the weak sites: the worst client (0.7667) gains 0.0666 accuracy through federation.
- **Privacy-utility trade-off measured, not assumed.** Laplace noise is added to the shared coefficients at four privacy budgets (epsilon 5.0, 2.0, 1.0, 0.5; sensitivity bound 0.1; 5 repeats each) and the accuracy cost of stronger privacy is measured directly: 0.8333 down to 0.7833.
- **Honest ceiling stated.** The notebook's quality gate returns the verdict "ceiling-limited": 0.8333 on 299 patients from one file is the measured ceiling, not a failure of the method.

## 5. Methodology

1. **Load and inspect.** Read `heart_failure_clinical_records.csv` (299 rows, 13 columns). Check dtypes, summary statistics, missing values, duplicate rows, target balance, and the behaviour of each feature by target class.
2. **Exploratory analysis.** Boxplots of age, ejection fraction, serum creatinine and follow-up time by death event; a full correlation heatmap; distributions of platelets, follow-up time and serum creatinine; a scatter of age against ejection fraction coloured by death event.
3. **Cleaning.** No rows are removed: 0 missing values, 0 exact duplicate rows, and all values sit inside their clinical ranges (age 40–95, ejection fraction 14–80, serum sodium 113–148, follow-up time 4–285 days). The dataset is 100% ready as loaded, so 299 rows go into modelling.
4. **Split.** Stratified 80/20 split with `random_state=42`: 239 training patients, 60 test patients. Training death share 0.3222, test death share 0.3167.
5. **Federation setup.** The 239 training patients are shuffled (`RandomState(42)`) and split into 3 shards of 80, 80 and 79 patients, standing in for 3 hospitals. Death shares per shard: 0.2875, 0.3750, 0.3038.
6. **Models.** All models are logistic regression (`C=1.0`, `max_iter=1000`) on standardised features:
   - **Centralised:** one scaler fit on the full training set, one model on all 239 patients.
   - **Client-only:** each client fits its own scaler and model on its shard only, then predicts the shared test set.
   - **Federated average (FedAvg):** coefficient vector, intercept and scaler mean/scale are the means of the 3 client values; prediction is the sigmoid of the averaged linear model at a 0.5 threshold.
   - **Dummy baseline:** always predicts "survived" (the majority class).
7. **Differential-privacy simulation.** Laplace noise (sensitivity bound 0.1 per coefficient) is added to the federated coefficients and intercept at epsilon 5.0, 2.0, 1.0 and 0.5, with 5 repeats per epsilon. This is an illustrative simulation with a stated sensitivity bound, not a certified privacy guarantee.
8. **Validation.** 5-fold stratified cross-validation of the centralised pipeline on the training set only, plus a train/test comparison and a quality gate that labels the run "ceiling-limited" when test accuracy is below 0.95 but within 0.05 of the cross-validation mean.
9. **Final prediction demo.** The federated model predicts the first 3 held-out test patients in order, with the true label shown next to each prediction.

## 6. Dataset

File: `heart_failure_clinical_records.csv` — 299 heart-failure patients, 12 clinical features plus the target `DEATH_EVENT` (1 = died during follow-up, 0 = survived).

| Feature | Type | Mean | Min | Max |
| --- | --- | --- | --- | --- |
| age | float | 60.83 | 40.0 | 95.0 |
| anaemia | int (0/1) | 0.43 | 0 | 1 |
| creatinine_phosphokinase | int | 581.84 | 23 | 7861 |
| diabetes | int (0/1) | 0.42 | 0 | 1 |
| ejection_fraction | int | 38.08 | 14 | 80 |
| high_blood_pressure | int (0/1) | 0.35 | 0 | 1 |
| platelets | float | 263358.03 | 25100.0 | 850000.0 |
| serum_creatinine | float | 1.39 | 0.5 | 9.4 |
| serum_sodium | int | 136.63 | 113 | 148 |
| sex | int (0/1) | 0.65 | 0 | 1 |
| smoking | int (0/1) | 0.32 | 0 | 1 |
| time (follow-up, days) | int | 130.26 | 4 | 285 |
| DEATH_EVENT (target) | int (0/1) | 0.32 | 0 | 1 |

- **Target balance:** 203 survived (67.89%), 96 died (32.11%). In the 60-patient test set, 41 survived and 19 died.
- **Data quality:** 0 missing values in every column, 0 exact duplicate rows, no rows removed.
- **Strongest signals (correlation with death):** follow-up time −0.527, serum creatinine 0.294, ejection fraction −0.269, age 0.254, serum sodium −0.195. Patients who died were older on average (65.22 vs 58.76 years), had lower ejection fraction (33.47 vs 40.27), higher serum creatinine (1.84 vs 1.18) and much shorter follow-up time (70.89 vs 158.34 days).

## 7. Results

All metrics are on the 60-patient held-out test set (41 survived, 19 died), read from the notebook's stored outputs and `results_summary.csv`.

### 7.1 Model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| **Federated average (FedAvg)** | **0.8333** | **0.8462** | **0.5789** | **0.6875** | **0.8639** |
| Centralised | 0.8167 | 0.7857 | 0.5789 | 0.6667 | 0.8588 |
| Client 0 only | 0.7667 | 0.7273 | 0.4211 | 0.5333 | 0.8344 |
| Client 1 only | 0.7833 | 0.8000 | 0.4211 | 0.5517 | 0.8485 |
| Client 2 only | 0.8167 | 0.7857 | 0.5789 | 0.6667 | 0.8665 |
| Dummy (always survived) | 0.6833 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

FedAvg beats the centralised model by 0.0166 accuracy (50 vs 49 of 60 correct), beats the best single client by 0.0166 and the worst single client by 0.0666. Every real model beats the dummy baseline (0.6833), which is simply the majority-class share.

![Per-client vs federated vs centralised accuracy](figures/per-client-vs-federated-accuracy.png)

### 7.2 Federated model classification report (test set)

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| survived | 0.8298 | 0.9512 | 0.8864 | 41 |
| died | 0.8462 | 0.5789 | 0.6875 | 19 |
| **accuracy** | | | **0.8333** | **60** |
| macro avg | 0.8380 | 0.7651 | 0.7869 | 60 |
| weighted avg | 0.8350 | 0.8333 | 0.8234 | 60 |

The federated model is strong on survivors (recall 0.9512: 39 of 41 caught) and weak on deaths (recall 0.5789: 11 of 19 caught, 8 missed). Its confusion matrix is: 39 true survived, 2 false died, 11 true died, 8 false survived. The centralised model has the same death recall (0.5789) with one more error overall (49 of 60 correct).

![Confusion matrices, federated vs centralised](figures/confusion-matrices.png)

### 7.3 ROC curves

FedAvg ROC-AUC is 0.8639 against 0.8588 centralised, 0.8344 for Client 0 and 0.8665 for Client 2. Client 2 alone has a marginally higher AUC than FedAvg, but FedAvg has the highest accuracy, precision and F1 of all models.

![ROC curves on the held-out test set](figures/roc-curves.png)

### 7.4 Privacy-utility trade-off (Laplace noise on shared coefficients)

| Epsilon (privacy budget) | Noise scale | Mean accuracy | Std | Min | Max |
| --- | --- | --- | --- | --- | --- |
| 5.0 | 0.02 | 0.8333 | 0.0000 | 0.8333 | 0.8333 |
| 2.0 | 0.05 | 0.8267 | 0.0082 | 0.8167 | 0.8333 |
| 1.0 | 0.10 | 0.7967 | 0.0125 | 0.7833 | 0.8167 |
| 0.5 | 0.20 | 0.7833 | 0.0211 | 0.7667 | 0.8167 |

Stronger privacy costs accuracy, but the cost is graceful: even at epsilon 0.5 the noisy federated model (0.7833) still beats the weakest single client (0.7667) and the dummy baseline (0.6833). At epsilon 5.0 the noise changes nothing (0.8333, zero spread over 5 repeats). These numbers use a stated sensitivity bound of 0.1, so they are an illustrative simulation, not a certified privacy guarantee.

![Accuracy vs privacy budget](figures/privacy-utility-tradeoff.png)

### 7.5 Exploratory figures

![Age by death event](figures/age-by-death-event.png)

![Ejection fraction by death event](figures/ejection-fraction-by-death-event.png)

![Serum creatinine by death event](figures/serum-creatinine-by-death-event.png)

![Follow-up time by death event](figures/follow-up-time-by-death-event.png)

![Correlation between all columns](figures/correlation-heatmap.png)

![Platelet count distribution](figures/platelet-distribution.png)

![Age vs ejection fraction, coloured by death event](figures/age-vs-ejection-fraction.png)

![Follow-up time distribution](figures/follow-up-time-distribution.png)

![Serum creatinine distribution](figures/serum-creatinine-distribution.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified cross-validation of the centralised pipeline on the 239-patient training set gives per-fold accuracies of 0.7917, 0.8750, 0.8750, 0.7708 and 0.8511 — mean **0.8327**, standard deviation 0.0434.
- **Train/test gap:** the cross-validation mean (0.8327) and the federated test accuracy (0.8333) differ by only 0.0006. There is no sign of overfitting: the model performs on unseen patients exactly as cross-validation predicted.
- **Over/underfit verdict: ceiling-limited, not overfit and not underfit.** The notebook's quality gate returns "ceiling-limited" because test accuracy (0.8333) is below 0.95 but within 0.05 of the cross-validation mean. The model generalises; the limit is the data — 299 patients from a single file — not the fitting.
- **Federated vs centralised comparison:** FedAvg (0.8333) beats centralised (0.8167) on accuracy, precision (0.8462 vs 0.7857) and F1 (0.6875 vs 0.6667), with the same death recall (0.5789) and a slightly higher ROC-AUC (0.8639 vs 0.8588). Federation did not cost accuracy here — it gained a patient.
- **The recall weakness, stated plainly:** death-class recall is 0.5789 for both the federated and the centralised model. The model misses 8 of the 19 patients who died (42%). Precision on deaths is high (0.8462 — when it predicts death it is usually right), but the misses are the clinical problem: a model that misses 42% of deaths cannot be used for triage as it stands. Fixing recall — a lower decision threshold, class weighting, or more death cases — is the first item in the future plan.
- **The ceiling, with evidence:** 0.8333 is the honest ceiling for this setup. The cross-validation mean (0.8327), the centralised model (0.8167) and the best single client (0.8167) all land in the same 0.77–0.83 band, and no model in the comparison comes close to 95%. This topic is a below-95% topic; no 95%+ claim is made anywhere in this report.

## 9. Final Prediction Demo + Verdict

The federated model predicts the first 3 held-out test patients, taken in order:

| Row | Predicted | True | Verdict |
| --- | --- | --- | --- |
| 1 | survived | survived | CORRECT |
| 2 | survived | survived | CORRECT |
| 3 | survived | survived | CORRECT |

**Result: 3/3 correct.** Verdict: the demo confirms the model runs end to end and predicts correctly on these three patients — but it must be read honestly. **All three sampled patients were survivors**, so the demo shows the model recognising survivors (the class it already handles well, recall 0.9512) and does **not** demonstrate a death being caught (the class where recall is only 0.5789). A 3-patient demo on survivors is a smoke test, not proof of clinical usefulness. The real verdict rests on the full 60-patient test set: 0.8333 accuracy with a 0.5789 death recall.

## 10. Future Plan

1. **Fix death recall first.** Try a lower decision threshold than 0.5, class-weighted logistic regression, and oversampling of the death class; report recall alongside accuracy for every variant, because accuracy alone hides the misses.
2. **More clients, more data.** Move from 3 shards of one file to genuinely separate hospital files, and test whether FedAvg still beats the centralised model when client data is non-IID (different age mixes, different death rates).
3. **More federated rounds.** Replace the single averaging step with repeated rounds of local training and averaging, and measure whether accuracy climbs above the current 0.8333 ceiling.
4. **Real differential privacy.** Replace the illustrative Laplace simulation (stated sensitivity bound 0.1) with a proper privacy accountant and per-client clipping, so the epsilon numbers become a real guarantee.
5. **Stronger base models.** Test gradient boosting and small neural networks as the client model inside the same FedAvg loop, and check whether the federated advantage holds.
6. **Calibration and fairness.** Check predicted probabilities are calibrated, and check performance across age bands and sexes before any clinical claim is made.

## 11. References

1. Dataset file used in this project: `heart_failure_clinical_records.csv` — 299 heart-failure clinical records, 12 features, target `DEATH_EVENT` (1 = died during follow-up).
2. Project notebook: `56-privacy-preserving-ml-health-github.ipynb` — 33 code cells, executed end to end, all numbers in this report taken from its stored outputs.
3. Method implemented in the notebook: federated averaging (FedAvg) — each client trains locally, and the server model is the mean of the client coefficients, intercepts and scaler statistics; only model parameters are shared, never patient-level records.
4. Privacy simulation implemented in the notebook: Laplace noise added to the shared coefficients, sensitivity bound 0.1, privacy budgets epsilon 5.0, 2.0, 1.0 and 0.5, 5 repeats per budget.
5. Modelling library: scikit-learn — `LogisticRegression` (C=1.0, max_iter=1000), `StandardScaler`, `StratifiedKFold` 5-fold cross-validation, `DummyClassifier` (most-frequent baseline); plots with matplotlib and seaborn.
6. Results file: `results_summary.csv` — per-model accuracy, precision, recall, F1, ROC-AUC and the centralised 5-fold cross-validation mean (0.8327), generated by the notebook's quality-gate cell.

## 12. Reproducibility

- **Notebook:** `56-privacy-preserving-ml-health-github.ipynb` — 33 code cells, 0 markdown cells, 0 comments, 0 error outputs. Run top to bottom; the last cell is the final prediction cell (3/3 correct).
- **Data:** `heart_failure_clinical_records.csv` must sit next to the notebook (the notebook also looks in `../input/`). 299 rows, no cleaning needed: 0 missing values, 0 duplicates.
- **Environment:** Python 3 with numpy, pandas, matplotlib, seaborn and scikit-learn.
- **Determinism:** the split uses `random_state=42`, the shard shuffle uses `RandomState(42)`, cross-validation uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, and the differential-privacy simulation uses `default_rng(42)`. Re-running gives the same numbers: FedAvg 0.8333, centralised 0.8167, CV mean 0.8327.
- **Key numbers to check after a re-run:** federated test accuracy 0.8333, federated death recall 0.5789, federated ROC-AUC 0.8639, DP epsilon 5.0 mean accuracy 0.8333, epsilon 0.5 mean accuracy 0.7833, final prediction demo 3/3.
