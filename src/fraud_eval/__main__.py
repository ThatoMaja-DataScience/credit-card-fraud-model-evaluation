"""python -m fraud_eval [--data synthetic|kaggle] [--missed-fraud 2000] [--false-alarm 50]"""
import argparse

import matplotlib

matplotlib.use("Agg")

from . import data, evaluate, plots  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic", choices=["synthetic", "kaggle"])
    ap.add_argument("--missed-fraud", type=float, default=2000.0, help="cost of a missed fraud (R)")
    ap.add_argument("--false-alarm", type=float, default=50.0, help="cost of reviewing a false alarm (R)")
    a = ap.parse_args(argv)
    df = data.load(a.data)
    res = evaluate.run(df, evaluate.Costs(a.missed_fraud, a.false_alarm))
    print(f"{len(df):,} transactions, {res['fraud_rate']:.2%} fraud\n")
    print("Cross-validated on the training set:")
    print(res["cv"].round(4).to_string(index=False))
    print("\nHeld-out test set:")
    cols = ["model", "threshold", "t", "precision", "recall", "f1", "tp", "fp", "fn", "cost_rand"]
    print(res["test"][cols].round(3).to_string(index=False))
    for p in plots.all_figures(res):
        print("saved", p)
    return res


if __name__ == "__main__":
    main()
