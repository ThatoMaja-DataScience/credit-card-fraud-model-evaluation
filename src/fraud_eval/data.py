"""Datasets.

* ``synthetic`` (default): 50,000 transactions, ~1% fraud, with overlapping classes so the problem is
  realistically hard. Generated deterministically, so results are reproducible with no download.
* ``kaggle``: the real European card-holder dataset (284,807 transactions, 0.17% fraud; ULB Machine Learning
  Group), downloaded from OpenML (data_id 1597). Needs internet the first time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

TARGET = "Class"


def synthetic(n: int = 50_000, fraud_rate: float = 0.01, seed: int = 42) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n, n_features=10, n_informative=5, n_redundant=2, n_clusters_per_class=2,
        weights=[1 - fraud_rate], class_sep=0.9, flip_y=0.002, random_state=seed,
    )
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 11)])
    # Transaction amount (rand): fraud skews larger; hour of day: fraud skews to the night.
    df["amount"] = np.where(y == 1, rng.lognormal(6.6, 1.1, n), rng.lognormal(5.6, 1.0, n)).round(2)
    night = rng.random(n) < np.where(y == 1, 0.45, 0.12)
    df["hour"] = np.where(night, rng.integers(0, 6, n), rng.integers(6, 24, n))
    df[TARGET] = y
    return df


def kaggle() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
    df[TARGET] = df[TARGET].astype(int)
    return df.rename(columns={"Amount": "amount"})


def load(name: str = "synthetic") -> pd.DataFrame:
    return {"synthetic": synthetic, "kaggle": kaggle}[name]()
