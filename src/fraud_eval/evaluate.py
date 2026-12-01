"""Evaluation: threshold-free metrics, cost-based threshold choice, and a held-out test report.

Workflow (no test-set leakage):
1. Stratified 80/20 split.
2. On the training set, 5-fold out-of-fold probabilities -> PR-AUC / ROC-AUC per model, and the
   cost-minimising decision threshold for each model.
3. Refit on the full training set; report the test set at the default 0.5 threshold and at the
   threshold chosen in step 2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .data import TARGET
from .models import SEED, candidates


@dataclass(frozen=True)
class Costs:
    """Business assumptions (rand). Missed fraud costs the average fraud loss; a false alarm costs a review call."""
    missed_fraud: float = 2_000.0
    false_alarm: float = 50.0


def expected_cost(y_true, scores, threshold: float, costs: Costs) -> float:
    pred = scores >= threshold
    fn = np.sum((y_true == 1) & ~pred)
    fp = np.sum((y_true == 0) & pred)
    return fn * costs.missed_fraud + fp * costs.false_alarm


def best_threshold(y_true, scores, costs: Costs, grid=None) -> tuple[float, float]:
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    cost = np.array([expected_cost(y_true, scores, t, costs) for t in grid])
    i = int(np.argmin(cost))
    return float(grid[i]), float(cost[i])


def _at(y, scores, t):
    pred = (scores >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def run(df: pd.DataFrame, costs: Costs = Costs(), folds: int = 5) -> dict:
    X, y = df.drop(columns=TARGET), df[TARGET].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)

    cv_rows, test_rows, oof, test_scores = [], [], {}, {}
    for name, model in candidates().items():
        s_oof = cross_val_predict(clone(model), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr, _ = best_threshold(y_tr, s_oof, costs)
        oof[name] = s_oof
        cv_rows.append({"model": name, "pr_auc": average_precision_score(y_tr, s_oof),
                        "roc_auc": roc_auc_score(y_tr, s_oof), "cost_threshold": thr})

        fitted = clone(model).fit(X_tr, y_tr)
        s_te = fitted.predict_proba(X_te)[:, 1]
        test_scores[name] = s_te
        for label, t in (("default 0.50", 0.5), ("cost-optimal", thr)):
            m = _at(y_te, s_te, t)
            test_rows.append({"model": name, "threshold": label, "t": t, **m,
                              "cost_rand": expected_cost(y_te, s_te, t, costs)})

    cv_df = pd.DataFrame(cv_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    test_df = pd.DataFrame(test_rows)
    best = cv_df["model"].iloc[0]
    return {
        "cv": cv_df, "test": test_df, "best": best, "costs": costs,
        "y_train": y_tr, "oof": oof, "y_test": y_te, "test_scores": test_scores,
        "fraud_rate": float(y.mean()), "n": len(y),
        "test_pr_auc": {k: average_precision_score(y_te, v) for k, v in test_scores.items()},
    }
