# 💳 Credit Card Fraud Detection: Model Evaluation on Imbalanced Data

![CI](https://github.com/ThatoMaja-DataScience/credit-card-fraud-model-evaluation/actions/workflows/ci.yml/badge.svg)

How should you evaluate a fraud model when only about 1 in 100 transactions is fraud? Not with accuracy, because a model
that never flags anything scores 99%. This project compares models the way a bank would: **precision-recall AUC**
for ranking quality, then a **decision threshold chosen by business cost** (missed fraud vs false alarms), validated
without touching the test set.

## Key results (50,000 transactions, 1.1% fraud, held-out test set of 10,000)

| Model | PR-AUC (CV) | ROC-AUC (CV) | Cost-optimal threshold |
|---|---|---|---|
| **Random Forest** | **0.632** | 0.959 | 0.06 |
| Gradient Boosting | 0.560 | 0.950 | 0.37 |
| Logistic Regression | 0.122 | 0.845 | 0.65 |

**The threshold matters as much as the model.** At scikit-learn's default 0.5, the random forest is precise (84%)
but catches only **25%** of fraud. At the cost-optimal threshold it catches **76%**, and expected cost on the test
set falls from **R166,250 to R72,400 (−56%)**, even though it raises more false alarms.

![Confusion matrices](reports/figures/03_confusion_matrices.png)

| | |
|---|---|
| ![PR curves](reports/figures/01_precision_recall.png) | ![Cost vs threshold](reports/figures/02_cost_vs_threshold.png) |

### Same evaluation on the real dataset (284,807 transactions, 0.17% fraud)

Run in CI on every push (`python -m fraud_eval --data kaggle`):

| Model | PR-AUC (CV) | ROC-AUC (CV) | Test cost @ 0.5 | Test cost @ cost-optimal |
|---|---|---|---|---|
| **Random Forest** | **0.839** | 0.964 | R42,500 (recall 79%) | **R25,800** (recall 88%, t = 0.13) |
| Gradient Boosting | 0.746 | 0.966 | R31,400 | R28,950 |
| Logistic Regression | 0.741 | **0.982** | R88,350 | R28,650 |

The same lessons hold on real data. Logistic regression has the **highest ROC-AUC but the lowest PR-AUC**. At 0.5 it
raises 1,447 false alarms to catch 90 frauds. Tuning the random forest's threshold catches 9 more frauds and cuts
expected cost by **39%**.

Other takeaways:
- Logistic regression's ROC-AUC of 0.84 looks respectable, but its PR-AUC of 0.12 reveals that most of its alerts would be
  false alarms. **ROC-AUC flatters models on rare-event problems.**
- Gradient Boosting at the default 0.5 happens to land close to its own cost optimum (test cost R68,900), because its
  class weighting already pushes probabilities up. Defaults can be lucky, but you only know by measuring.

## Method

1. **Stratified 80/20 split.** The test set is used once, at the end.
2. **5-fold stratified cross-validation** on the training set gives out-of-fold probabilities for each model.
3. **Model ranking by PR-AUC** (average precision), with ROC-AUC reported alongside.
4. **Threshold selection** minimises expected cost on the out-of-fold predictions:
   `cost = missed_fraud × R2,000 + false_alarm × R50` (illustrative assumptions, configurable).
5. **Test-set report** at the default 0.5 and at the chosen threshold: precision, recall, F1, confusion matrix and rand cost.

Imbalance is handled with **class weights**, not resampling, so the predicted probabilities stay meaningful.

## Data

- **Default: synthetic.** 50,000 deterministic transactions with 10 anonymised features (like PCA components in real
  card data), `amount` in rand and `hour` of day. Fraud skews to larger amounts and night-time and overlaps with
  legitimate behaviour, so the problem is realistically hard. No download is needed.
- **Real data: `--data kaggle`.** The 284,807-transaction European card-holder dataset (ULB Machine Learning Group,
  0.17% fraud), downloaded from OpenML (id 1597). CI runs this evaluation on every push and uploads the results as an
  artifact.

## Run it

```bash
git clone https://github.com/ThatoMaja-DataScience/credit-card-fraud-model-evaluation.git
cd credit-card-fraud-model-evaluation
pip install -r requirements.txt

jupyter notebook credit_card_fraud_model_evaluation.ipynb      # narrated walkthrough
PYTHONPATH=src python -m fraud_eval                             # synthetic data
PYTHONPATH=src python -m fraud_eval --data kaggle               # real data
PYTHONPATH=src python -m fraud_eval --false-alarm 200           # what if false alarms cost more?
python -m pytest -q
```

## Project structure

```
├── credit_card_fraud_model_evaluation.ipynb   # narrated, executed notebook
├── src/fraud_eval/
│   ├── data.py        # synthetic generator + real-data loader
│   ├── models.py      # class-weighted candidates
│   ├── evaluate.py    # CV, PR-AUC, cost-optimal threshold, test report
│   ├── plots.py       # PR curves, cost curve, confusion matrices
│   └── __main__.py    # CLI
├── reports/figures/
├── tests/             # pytest
└── .github/workflows/ci.yml
```

---

*Author: Thato Maja*
