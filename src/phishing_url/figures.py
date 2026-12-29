"""Draw the README figures from the CSV files in results/.

python -m phishing_url.figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve

from .data import RESULTS

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
FIGURES = RESULTS / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "figure.facecolor": "white",
        "savefig.dpi": 160,
    }
)


def _bars(ax, labels, values, title, colors):
    positions = range(len(labels))
    ax.barh(positions, values, height=0.56, color=colors)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0)
    for i, value in enumerate(values):
        ax.text(value + 0.015, i, f"{value:.1%}", va="center", color=INK, fontweight="semibold")
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="semibold", pad=12)


def leakage() -> None:
    ablation = pd.read_csv(RESULTS / "audit_ablation.csv")
    stress = pd.read_csv(RESULTS / "audit_stress_test.csv")
    ablation = ablation[ablation["model"] == "Gradient boosting"].set_index("features")["accuracy"]
    stress = stress[stress["model"] == "Gradient boosting"].set_index("rewrite")["flagged"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 3.5), width_ratios=[1.15, 1])
    names = {
        "All dataset columns": "All dataset columns",
        "Coursework 'leak-free' set": "Coursework “leak-free” set",
        "Same ideas, recomputed from the URL": "Recomputed from the URL",
        "Hostname only, unseen domains": "Hostname only,\nunseen domains",
    }
    _bars(
        left,
        list(names.values()),
        [ablation[k] for k in names],
        "Accuracy falls as the leaks are closed",
        [BLUE] * 4,
    )
    rewrites = {
        "unchanged": "Unchanged",
        "without www.": "“www.” removed",
        "with trailing /": "“/” added",
        "with /about": "“/about” added",
    }
    _bars(
        right,
        list(rewrites.values()),
        [stress[k] for k in rewrites],
        "Legitimate URLs flagged after a harmless rewrite",
        [ORANGE] * 4,
    )
    fig.text(
        0.01,
        -0.02,
        "Gradient boosting. Right: the model trained on features recomputed from the full URL.",
        color=MUTED,
        fontsize=9.5,
    )
    fig.tight_layout(w_pad=4)
    fig.savefig(FIGURES / "leakage.png", bbox_inches="tight")
    plt.close(fig)


def roc() -> None:
    test = pd.read_csv(RESULTS / "test_scores.csv.gz")
    result = json.loads((RESULTS / "test_result.json").read_text())
    fpr, tpr, _ = roc_curve(test["y"], test["score"])
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.plot(fpr, tpr, color=BLUE, linewidth=2)
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    alert = result["alert_threshold"]
    ax.plot(alert["fpr"], alert["recall"], "o", color=ORANGE, markersize=9, markeredgecolor="white")
    ax.annotate(
        f"Alert threshold: catches {alert['recall']:.0%} of phishing\n"
        f"and flags {alert['fpr']:.1%} of legitimate hosts",
        (alert["fpr"], alert["recall"]),
        xytext=(0.12, alert["recall"] - 0.17),
        arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    ax.set(xlim=(-0.01, 1), ylim=(0, 1.01))
    ax.set_xlabel("Legitimate hosts flagged")
    ax.set_ylabel("Phishing hosts caught")
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    auc = result["default_threshold"]["roc_auc"]
    ax.set_title(
        f"Held-out domains, ROC AUC {auc:.3f}", loc="left", fontsize=12.5, fontweight="semibold"
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "roc.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    leakage()
    roc()
    print(f"Saved figures to {FIGURES}")
