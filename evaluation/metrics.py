"""Pair metrics, the threshold rules and grouped bootstrap intervals."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

BOOTSTRAP_REPS = 1000


def confusion(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    proposed = scores >= threshold
    tp = int((proposed & (y == 1)).sum())
    fp = int((proposed & (y == 0)).sum())
    fn = int((~proposed & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


@dataclass(frozen=True)
class LinkThreshold:
    threshold: float | None
    links: int
    precision: float


def select_link_threshold(
    y: np.ndarray, scores: np.ndarray, min_precision: float = 0.99, min_links: int = 20
) -> LinkThreshold:
    """Lowest score t such that linking every pair scoring >= t keeps precision >= min_precision,
    and so does every stricter threshold that still proposes at least min_links pairs.

    Requiring it of every stricter threshold makes the rule stable: a lucky run of positives just
    below t cannot rescue a threshold whose precision dips above it.
    """
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    # Evaluate only at the last index of each tied score: a threshold takes all ties or none.
    last_of_tie = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    tp = np.cumsum(sorted_y)
    links = np.arange(1, len(y) + 1)
    best = LinkThreshold(None, 0, float("nan"))
    for i in np.flatnonzero(last_of_tie):
        precision = tp[i] / links[i]
        if links[i] < min_links:
            continue
        if precision < min_precision:
            break
        best = LinkThreshold(float(sorted_scores[i]), int(links[i]), float(precision))
    return best


def select_new_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """The highest score below which no match falls: the lowest score of any match."""
    return float(scores[y == 1].min())


def recall_at_precision(y: np.ndarray, scores: np.ndarray, min_precision: float = 0.99) -> float:
    threshold = select_link_threshold(y, scores, min_precision, min_links=1).threshold
    return confusion(y, scores, threshold)["recall"] if threshold is not None else 0.0


def bootstrap(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    group: str = "entry_key",
    reps: int = BOOTSTRAP_REPS,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval, resampling whole groups (entries).

    Pairs of the same entry share its text, so resampling pairs would understate the spread.
    """
    rng = np.random.default_rng(seed)
    groups = frame.groupby(group, sort=True).indices
    keys = list(groups)
    values = []
    for _ in range(reps):
        picked = rng.choice(len(keys), size=len(keys), replace=True)
        rows = np.concatenate([groups[keys[i]] for i in picked])
        value = statistic(frame.iloc[rows])
        if not np.isnan(value):
            values.append(value)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(statistic(frame)), float(low), float(high)


def average_precision(column: str) -> Callable[[pd.DataFrame], float]:
    def statistic(frame: pd.DataFrame) -> float:
        if frame["y"].nunique() < 2:
            return float("nan")
        return float(average_precision_score(frame["y"], frame[column]))

    return statistic


def at_threshold(column: str, threshold: float, metric: str) -> Callable[[pd.DataFrame], float]:
    def statistic(frame: pd.DataFrame) -> float:
        return confusion(frame["y"].to_numpy(), frame[column].to_numpy(), threshold)[metric]

    return statistic


def difference(
    first: Callable[[pd.DataFrame], float], second: Callable[[pd.DataFrame], float]
) -> Callable[[pd.DataFrame], float]:
    """Paired statistic: both scorers evaluated on the same resample."""
    return lambda frame: first(frame) - second(frame)


def interval(point_low_high: tuple[float, float, float], digits: int = 3) -> str:
    point, low, high = point_low_high
    return f"{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def clopper_pearson(successes: int, trials: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval. Unlike the bootstrap it does not collapse to [1, 1] at 100%."""
    from scipy.stats import beta

    alpha = 1 - level
    low = beta.ppf(alpha / 2, successes, trials - successes + 1) if successes else 0.0
    high = beta.ppf(1 - alpha / 2, successes + 1, trials - successes) if successes < trials else 1.0
    return float(low), float(high)


def comparison_table(
    frame: pd.DataFrame, thresholds: dict[str, float], seed: int = 0
) -> pd.DataFrame:
    """One row per scorer: average precision, recall at 99% precision, and P/R/F1 at its own
    link threshold, with grouped-bootstrap intervals."""
    rows = []
    for column, threshold in thresholds.items():
        rows.append(
            {
                "model": column,
                "average_precision": interval(
                    bootstrap(frame, average_precision(column), seed=seed)
                ),
                "recall@P>=0.99": round(
                    recall_at_precision(frame["y"].to_numpy(), frame[column].to_numpy()), 3
                ),
                "link_threshold": round(threshold, 4),
                **{
                    metric: interval(
                        bootstrap(frame, at_threshold(column, threshold, metric), seed=seed)
                    )
                    for metric in ("precision", "recall", "f1")
                },
            }
        )
    return pd.DataFrame(rows).set_index("model")


def recall_by_slice(frame: pd.DataFrame, column: str, threshold: float) -> pd.DataFrame:
    """Pair recall at the link threshold for each kind of seller variation.

    Rule rewrites can combine operations, so a rewrite counts once under each operation it used.
    """
    positives = frame[frame["y"] == 1]
    pieces = []
    for _, row in positives.iterrows():
        labels = [f"rule: {op}" for op in row["ops"]] if row["slice"] == "rules" else [row["slice"]]
        pieces.extend({"slice": label, "hit": row[column] >= threshold} for label in labels)
    table = pd.DataFrame(pieces).groupby("slice")["hit"].agg(positives="size", linked="sum")
    table["recall"] = (table["linked"] / table["positives"]).round(3)
    return table.sort_values("recall")
