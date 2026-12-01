import numpy as np
import pytest

from fraud_eval import data, evaluate, plots


def test_synthetic_is_deterministic_and_imbalanced():
    a, b = data.synthetic(n=5000), data.synthetic(n=5000)
    assert a.equals(b)
    assert 0.005 < a["Class"].mean() < 0.02
    assert a.loc[a.Class == 1, "amount"].median() > a.loc[a.Class == 0, "amount"].median()


def test_expected_cost_counts_errors():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    c = evaluate.Costs(missed_fraud=100, false_alarm=10)
    # threshold 0.5: one missed fraud (0.2) + one false alarm (0.8)
    assert evaluate.expected_cost(y, s, 0.5, c) == 110


def test_best_threshold_moves_down_when_misses_are_expensive():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    s = np.clip(0.3 * y + rng.normal(0.3, 0.15, 4000), 0, 1)
    cheap_miss, _ = evaluate.best_threshold(y, s, evaluate.Costs(missed_fraud=20, false_alarm=50))
    dear_miss, _ = evaluate.best_threshold(y, s, evaluate.Costs(missed_fraud=2000, false_alarm=50))
    assert dear_miss < cheap_miss


@pytest.fixture(scope="module")
def small_run():
    return evaluate.run(data.synthetic(n=8000), folds=3)


def test_run_produces_both_thresholds_and_beats_no_skill(small_run):
    res = small_run
    assert set(res["test"]["threshold"]) == {"default 0.50", "cost-optimal"}
    assert res["cv"]["pr_auc"].max() > 3 * res["fraud_rate"]
    # the cost-optimal threshold never costs more than default on the training folds it was chosen on
    for name in res["oof"]:
        t = res["cv"].set_index("model").loc[name, "cost_threshold"]
        y, s = res["y_train"], res["oof"][name]
        assert evaluate.expected_cost(y, s, t, res["costs"]) <= evaluate.expected_cost(y, s, 0.5, res["costs"])


def test_figures_are_written(small_run):
    paths = plots.all_figures(small_run)
    assert len(paths) == 3
