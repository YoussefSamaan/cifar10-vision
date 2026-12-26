"""Compare class recall under an identical training budget."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from vision import run

INK, BLUE, TEAL, RUST = "#142743", "#2456c4", "#08796d", "#b4472a"


def panel(title, subtitle):
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    fig.subplots_adjust(left=0.09, right=0.965, top=0.72, bottom=0.14, wspace=0.34)
    fig.text(0.045, 0.88, title, fontsize=19, weight="bold")
    fig.text(0.045, 0.805, subtitle, color="#485c79", fontsize=12)
    for ax in axes:
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", color="#e4ebf5")
        ax.set_axisbelow(True)
    return fig, axes


def plot(train, test, predictions):
    names = "Plane Car Bird Cat Deer Dog Frog Horse Ship Truck".split()
    counts = np.bincount(train)
    recalls = {}
    for name, predicted in predictions.items():
        # Each row holds one true class. Columns record predicted classes.
        matrix = np.bincount(10 * test + predicted, minlength=100).reshape(10, 10)
        np.savetxt(
            f"results/{name}.csv",
            matrix,
            fmt="%d",
            delimiter=",",
            header=",".join(names),
            comments="",
        )
        recalls[name] = 100 * matrix.diagonal() / matrix.sum(axis=1)
    fig, (a, b) = panel(
        "Where does convolution help?",
        "CIFAR-10    /    10,000 training images    /    Three epochs    /    1,000 test images per class",
    )
    y = np.arange(10)
    a.barh(y, counts, color="#aac5f7", height=0.6)
    for i, n in enumerate(counts):
        a.text(n + 18, i, f"{n:,}", va="center", fontsize=10)
    a.set(xlim=(0, 1250), xlabel="Images in the first training batch")
    for ax in (a, b):
        ax.set_yticks(y, names)
        ax.set_ylim(9.7, -0.7)
    b.hlines(y, recalls["mlp"], recalls["cnn"], color="#abc0d7", lw=3)
    for name, color in [("mlp", BLUE), ("cnn", TEAL)]:
        b.scatter(recalls[name], y, color=color, s=65, label=name.upper(), zorder=3)
    b.set(xlim=(20, 82), xlabel="Test recall (%)")
    b.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.15))
    fig.savefig("results/classes.png", dpi=160)


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    torch.set_num_threads(2)
    plot(*run(sys.argv[1], epochs=3, seed=42))
