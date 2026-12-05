# Privacy-Preserving Machine Learning for Heart Failure Records

Federated averaging (FedAvg) on 299 heart-failure clinical records: 3 client shards stand in for 3 hospitals, each training locally, with only model coefficients shared — no patient-level record ever leaves a client.

## Headline result

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| **Federated average (FedAvg)** | **0.8333** | **0.8462** | **0.5789** | **0.6875** | **0.8639** |
| Centralised | 0.8167 | 0.7857 | 0.5789 | 0.6667 | 0.8588 |
| Client 0 only | 0.7667 | 0.7273 | 0.4211 | 0.5333 | 0.8344 |
| Client 1 only | 0.7833 | 0.8000 | 0.4211 | 0.5517 | 0.8485 |
| Client 2 only | 0.8167 | 0.7857 | 0.5789 | 0.6667 | 0.8665 |
| Dummy (always survived) | 0.6833 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

**The federated model beats the centralised model** (0.8333 vs 0.8167 — 50 vs 49 of 60 test patients correct) **and beats every single-client model.** Pooling through coefficient averaging stabilises the weak sites: the worst client gains 0.0666 accuracy through federation.

## The honest limits

- **Ceiling is about 83%, not 95%+.** 5-fold cross-validation of the centralised pipeline gives 0.8327 (folds 0.7917, 0.8750, 0.8750, 0.7708, 0.8511). The quality-gate verdict is "ceiling-limited": on 299 patients from one file, 0.8333 is the measured limit.
- **Death recall is only 0.5789.** The model misses 8 of the 19 patients who died (42%). It is strong on survivors (recall 0.9512) and weak where it matters most.
- **Final prediction demo: 3/3 correct — but all three sampled patients were survivors**, so the demo does not show a death being caught.

## Privacy-utility trade-off

Laplace noise on the shared coefficients (sensitivity bound 0.1, 5 repeats per budget):

| Epsilon | Mean accuracy |
| --- | --- |
| 5.0 | 0.8333 |
| 2.0 | 0.8267 |
| 1.0 | 0.7967 |
| 0.5 | 0.7833 |

Accuracy degrades gracefully as the privacy budget tightens; even at epsilon 0.5 the noisy federated model (0.7833) still beats the weakest single client (0.7667). This is an illustrative simulation with a stated sensitivity bound, not a certified privacy guarantee.

## Dataset

`heart_failure_clinical_records.csv` — 299 patients, 12 clinical features, target `DEATH_EVENT` (203 survived, 96 died). 0 missing values, 0 duplicate rows, no cleaning needed. 80/20 stratified split: 239 train, 60 test.

## Results

![Per-client vs federated vs centralised accuracy](figures/per-client-vs-federated-accuracy.png)

![Confusion matrices, federated vs centralised](figures/confusion-matrices.png)

![ROC curves on the held-out test set](figures/roc-curves.png)

![Accuracy vs privacy budget](figures/privacy-utility-tradeoff.png)

![Correlation between all columns](figures/correlation-heatmap.png)

![Age vs ejection fraction, coloured by death event](figures/age-vs-ejection-fraction.png)

![Age by death event](figures/age-by-death-event.png)

![Ejection fraction by death event](figures/ejection-fraction-by-death-event.png)

![Serum creatinine by death event](figures/serum-creatinine-by-death-event.png)

![Follow-up time by death event](figures/follow-up-time-by-death-event.png)

![Platelet count distribution](figures/platelet-distribution.png)

![Follow-up time distribution](figures/follow-up-time-distribution.png)

![Serum creatinine distribution](figures/serum-creatinine-distribution.png)

## How to run

Open `56-privacy-preserving-ml-health-github.ipynb` (33 code cells, executed end to end) with `heart_failure_clinical_records.csv` in the same folder. Python 3, numpy, pandas, matplotlib, seaborn, scikit-learn. Fixed seeds (`random_state=42` throughout) reproduce the same numbers: FedAvg 0.8333, centralised 0.8167, CV mean 0.8327, final prediction demo 3/3.

Full write-up: see [REPORT.md](REPORT.md).
