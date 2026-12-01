"""Figures: precision-recall curves, cost vs threshold, confusion matrices (default vs cost-optimal)."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve

from .evaluate import expected_cost

OUTPUT = os.environ.get("FRAUD_OUTPUT", "reports/figures")
COLORS = {"Logistic Regression": "#f47230", "Random Forest": "#00b894", "Gradient Boosting": "#257de0"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)


def _save(fig, name):
    os.makedirs(OUTPUT, exist_ok=True)
    p = os.path.join(OUTPUT, name)
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def pr_curves(res) -> str:
    fig, ax = plt.subplots(figsize=(7, 5.2))
    y = res["y_test"]
    for name, s in res["test_scores"].items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, lw=2, color=COLORS[name], label=f"{name} (PR-AUC {res['test_pr_auc'][name]:.3f})")
    ax.axhline(res["fraud_rate"], color=INK_2, lw=1, ls="--", label=f"No-skill ({res['fraud_rate']:.1%} fraud)")
    ax.set_xlabel("Recall (share of fraud caught)", color=INK_2)
    ax.set_ylabel("Precision (share of alerts that are fraud)", color=INK_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _style(ax, "Precision-recall on the held-out test set")
    return _save(fig, "01_precision_recall.png")


def cost_curve(res) -> str:
    name, costs = res["best"], res["costs"]
    y, s = res["y_train"], res["oof"][name]
    grid = np.linspace(0.01, 0.99, 99)
    cost = np.array([expected_cost(y, s, t, costs) for t in grid]) / 1000
    t_best = grid[int(np.argmin(cost))]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(grid, cost, color=COLORS[name], lw=2)
    ax.axvline(0.5, color=INK_2, lw=1, ls="--")
    ax.axvline(t_best, color=INK, lw=1)
    ax.annotate(f"cost-optimal t = {t_best:.2f}", (t_best, cost.min()), xytext=(10, 25),
                textcoords="offset points", fontsize=9, color=INK)
    ax.annotate("default 0.50", (0.5, np.interp(0.5, grid, cost)), xytext=(10, -22),
                textcoords="offset points", fontsize=9, color=INK_2)
    ax.set_xlabel("Decision threshold", color=INK_2)
    ax.set_ylabel("Expected cost (R thousand)", color=INK_2)
    _style(ax, f"{name}: pick the threshold that minimises cost")
    ax.text(0.99, 0.04, f"missed fraud = R{costs.missed_fraud:,.0f}\nfalse alarm = R{costs.false_alarm:,.0f}\n(out-of-fold, training set)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK_2)
    return _save(fig, "02_cost_vs_threshold.png")


def confusion(res) -> str:
    name, y = res["best"], res["y_test"]
    s = res["test_scores"][name]
    rows = res["test"][res["test"]["model"] == name].set_index("threshold")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, label in zip(axes, ["default 0.50", "cost-optimal"]):
        t = rows.loc[label, "t"]
        cm = confusion_matrix(y, (s >= t).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", norm=plt.matplotlib.colors.LogNorm(vmin=1, vmax=cm.max()))
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if v > cm.max() / 10 else INK)
        ax.set_xticks([0, 1], ["Legit", "Fraud"])
        ax.set_yticks([0, 1], ["Legit", "Fraud"])
        ax.set_xlabel("Predicted", color=INK_2)
        ax.set_ylabel("Actual", color=INK_2)
        ax.set_title(f"{label} (t = {t:.2f})\nrecall {rows.loc[label, 'recall']:.0%} · precision "
                     f"{rows.loc[label, 'precision']:.0%} · cost R{rows.loc[label, 'cost_rand']:,.0f}",
                     fontsize=10.5, color=INK)
    fig.suptitle(f"{name} on the test set", x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, "03_confusion_matrices.png")


def all_figures(res) -> list[str]:
    return [pr_curves(res), cost_curve(res), confusion(res)]
