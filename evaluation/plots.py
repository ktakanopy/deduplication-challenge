"""The figures of evaluation/training.qmd. Each function draws on an axis it is given."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

COLORS = {"A": "#9e9e9e", "B": "#e69f00", "Splink": "#009e73"}


def precision_recall(ax: plt.Axes, frame: pd.DataFrame, columns: dict[str, str], title: str):
    for label, column in columns.items():
        precision, recall, _ = precision_recall_curve(frame["y"], frame[column])
        ax.step(recall, precision, where="post", label=label, color=COLORS.get(label))
    ax.axhline(0.99, color="black", lw=0.8, ls=":", label="precision 0.99")
    ax.set(xlabel="recall", ylabel="precision", title=title, ylim=(0.5, 1.01), xlim=(0, 1.01))
    ax.legend(loc="lower left", fontsize=8)


def reliability(ax: plt.Axes, frame: pd.DataFrame, columns: dict[str, str], title: str, bins=10):
    """Observed match rate against mean predicted probability, quantile bins."""
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls=":")
    for label, column in columns.items():
        observed, predicted = calibration_curve(
            frame["y"], frame[column], n_bins=bins, strategy="quantile"
        )
        ax.plot(predicted, observed, marker="o", label=label, color=COLORS.get(label))
    ax.set(xlabel="mean predicted probability", ylabel="observed match rate", title=title)
    ax.legend(loc="upper left", fontsize=8)


def score_histogram(
    ax: plt.Axes, frame: pd.DataFrame, column: str, thresholds: dict[str, float], title: str
):
    """Score distribution of matches and non-matches on a log count axis, thresholds marked."""
    bins = np.linspace(0, 1, 41)
    for y, label, color in ((0, "different", "#d55e00"), (1, "match", "#0072b2")):
        ax.hist(frame.loc[frame["y"] == y, column], bins=bins, alpha=0.6, label=label, color=color)
    for name, value in thresholds.items():
        ax.axvline(value, color="black", ls="--" if name == "link" else ":", lw=1)
        ax.text(value, ax.get_ylim()[1] * 0.9, f" {name}\n {value:.3f}", fontsize=8)
    ax.set(yscale="log", xlabel="score", ylabel="pairs", title=title)
    ax.legend(loc="upper center", fontsize=8)


def importance(ax: plt.Axes, weights: pd.DataFrame):
    """Splink's match weight for each comparison level."""
    short = (
        weights["level"]
        .str.replace(r"Jaro-Winkler distance of \w+", "Jaro-Winkler", regex=True)
        .str.replace(r"Exact match on \w+", "exact", regex=True)
        .str.replace("All other comparisons", "else")
    )
    labels = weights["comparison"] + ": " + short
    ax.barh(labels, weights["match_weight"], color="#009e73")
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title="Splink: match weight log2(m/u) per level", xlabel="bits")


def share_grid(ax: plt.Axes, shares: pd.DataFrame, title: str):
    """A table of shares (0 to 1) with one column per system: the lighter, the worse."""
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=2, aspect="auto")
    for (row, column), value in np.ndenumerate(shares.to_numpy()):
        ax.text(column, row, f"{value:.0%}", ha="center", va="center", color="black")
    ax.set_xticks(range(len(shares.columns)), [c.replace(" / ", "\n") for c in shares.columns])
    ax.set_yticks(range(len(shares)), shares.index)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
