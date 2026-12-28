"""Draw the README figures from the tables in results/."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT

BLUE, ORANGE, GREY, INK = "#257de0", "#e0601c", "#8a857a", "#1b1b1b"
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c4b8", "text.color": INK,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": GREY,
    "xtick.color": GREY, "ytick.color": INK, "figure.dpi": 160,
})


def confusion(ax):
    table = pd.read_csv(ROOT / "results" / "confusion_2024.csv", index_col="true")
    share = table.div(table.sum(axis=1), axis=0).to_numpy()
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(share.shape):
        if share[i, j] >= .005:
            ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", color="white" if share[i, j] > .5 else INK, fontsize=10)
    ax.set_xticks(range(len(table)), table.columns)
    ax.set_yticks(range(len(table)), [f"{p}  ({n:,})" for p, n in table.sum(axis=1).items()])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("predicted priority")
    ax.set_ylabel("true priority (calls in 2024)")
    ax.set_title("Where 2024 calls end up (% of each row)")


def ablation(ax):
    table = pd.read_csv(ROOT / "results" / "ablation.csv").iloc[1:].sort_values("change", ascending=False)
    names = {"followup": "follow-up calls", "activity": "activity counts", "entry": "record timing", "sites": "schools, hospitals, police",
             "calendar": "calendar and daylight", "followup + activity": "follow-up calls + activity counts"}
    ax.barh(table.removed.map(names), 100 * table.change, height=.55, color=BLUE)
    for k, v in enumerate(100 * table.change):
        ax.text(min(v, 0) - .04, k, f"{v:+.1f}", va="center", ha="right", fontsize=10)
    ax.axvline(0, color=GREY, lw=.8)
    ax.set_xlim(100 * table.change.min() - .5, max(.3, 100 * table.change.max() + .1))
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Points of balanced accuracy lost without...")


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"wspace": .75, "width_ratios": [1.25, 1]})
confusion(axes[0])
ablation(axes[1])
fig.savefig(ROOT / "figures" / "results.png", bbox_inches="tight", facecolor="white")
