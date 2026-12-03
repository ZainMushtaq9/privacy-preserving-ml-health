# Privacy-Preserving ML on Health Data — Federated Learning with Differential Privacy
An ML notebook, with a full 30-cell EDA,
federated learning (FedAvg across 3 client sites) and a differential-privacy
trade-off, on heart-failure clinical records.
Patient-level data never leaves a client in the federated runs — only model
coefficients are shared and averaged.
- **Dataset:** Heart failure clinical records — 299 patients, 12 clinical features, death during follow-up as the target (96 deaths, 32.1%)
- **Notebook:** `privacy-preserving-ml-health.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=60, seed 42)
The federated-average model matches the centralised model while keeping patient-level data on site.
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC |
|---|---|---|---|---|
| **Federated average (FedAvg)** | **0.8333** | 0.7651 | 0.7869 | 0.8626 |
| Centralised | 0.8167 | 0.7529 | 0.7701 | 0.8588 |
| Client 0 only | 0.8500 | 0.7773 | 0.8043 | 0.8447 |
| Client 1 only | 0.7167 | 0.6374 | 0.6447 | 0.7214 |
| Client 2 only | 0.8167 | 0.7529 | 0.7701 | 0.8716 |
| Majority baseline | 0.6833 | 0.5000 | 0.4059 | 0.5000 |
Per class (federated average): survived (0): precision/recall/F1 0.83/0.95/0.89; died (1): 0.85/0.58/0.69. Confusion matrix (test, n=60): [[39, 2], [8, 11]].
5-fold CV (centralised, training set): mean **0.8327**, std 0.0419; fold scores 0.7917, 0.8750, 0.8750, 0.7708, 0.8511. Majority-class baseline: 0.6833.
**Privacy-utility trade-off** (Laplace noise on shared coefficients, 5 repeats): epsilon 5.0 → 0.8333; 2.0 → 0.8267; 1.0 → 0.8233; 0.5 → 0.7967. Accuracy degrades gracefully as the privacy budget tightens.
**Caveat:** follow-up time is the strongest feature but it is a follow-up artefact, not a baseline risk factor — see `REPORT.md` §5 and §8. The federated-vs-centralised gap (50 vs 49 of 60 correct) is noise on a 60-patient test set.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Correlation heatmap](outputs/figures/eda20_correlation_heatmap.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![ROC curve](outputs/figures/roc_curve.png)
![Feature coefficients](outputs/figures/feature_importance.png)
![Privacy-utility trade-off](outputs/figures/dp_tradeoff.png)
## What's inside
- `privacy-preserving-ml-health.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
federated averaging across 3 client shards, centralised and per-client comparison, 5-fold CV, confusion matrix, ROC, coefficients, differential-privacy trade-off
- `data/heart_failure_clinical_records.csv` — dataset (299 rows)
- `outputs/figures/` — 30 PNG charts
- `outputs/tables/` — 31 CSV tables (model comparison, CV, classification report, client table, DP trade-off, …)
## How to run
```bash
cd 56-privacy-preserving-ml-health
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
privacy-preserving-ml-health.ipynb \
--output privacy-preserving-ml-health.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in under a minute and regenerates `outputs/figures/` and `outputs/tables/`.
