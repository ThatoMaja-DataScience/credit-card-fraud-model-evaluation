"""Candidate models. Each handles imbalance natively (class weights) rather than by resampling."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def candidates() -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=300, class_weight="balanced", random_state=SEED
        ),
    }
