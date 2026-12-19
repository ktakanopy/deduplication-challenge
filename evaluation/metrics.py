"""Average precision, and 95% intervals by bootstrap over whole entries."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

BOOTSTRAP_REPS = 1000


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


def interval(point_low_high: tuple[float, float, float], digits: int = 3) -> str:
    point, low, high = point_low_high
    return f"{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"
