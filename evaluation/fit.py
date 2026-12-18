"""The three pair scorers: two baselines and Splink (Fellegi-Sunter).

Every scorer returns a score per pair row. `ladder` applies the runtime rule on top: an exact
normalized-name match with compatible brands is 1.0 before any model is consulted.
"""

from importlib.metadata import version

import numpy as np
import pandas as pd

from catalog.matcher import (
    JW_THRESHOLDS,
    LEVELS,
    NUMBER,
    normalize_brand,
    normalize_name,
    sorted_words,
)

# Written into the model block of artifacts/matcher.json; the importer reads fellegi_sunter only.
FEATURE_VERSION = 1


def ladder(frame: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    return np.where(frame["exact"].to_numpy(), 1.0, scores)


def score_exact(frame: pd.DataFrame) -> np.ndarray:
    """Baseline A: exact names only. 1.0 for an exact normalized match, else 0.0."""
    return frame["exact"].to_numpy(dtype=float)


def score_jaro_winkler(frame: pd.DataFrame) -> np.ndarray:
    """Baseline B: name Jaro-Winkler alone, thresholded later like every other score."""
    return ladder(frame, frame["name_jaro_winkler"].to_numpy())


# --- Splink --------------------------------------------------------------------------------


def _normalized_or_none(value: object) -> str | None:
    return normalize_brand(value if isinstance(value, str) else None) or None


def _records(frame: pd.DataFrame, side: str) -> pd.DataFrame:
    """Splink input for one side of each pair, the same normalization as the features."""
    names = frame[f"{side}_name"].map(normalize_name)
    words = names.map(sorted_words)
    return pd.DataFrame(
        {
            "unique_id": np.arange(len(frame)),
            "pair_key": np.arange(len(frame)),
            "name": words,
            "brand": frame[f"{side}_brand"].map(_normalized_or_none),
            "category": frame[f"{side}_category"].map(_normalized_or_none),
            "numbers": names.map(lambda name: " ".join(sorted(set(NUMBER.findall(name))))),
        }
    ).astype({"name": "string", "brand": "string", "category": "string", "numbers": "string"})


def _settings(prior: float, blocking: str | None = None):
    import splink.comparison_level_library as cll
    import splink.comparison_library as cl
    from splink import SettingsCreator, block_on

    numbers = cl.CustomComparison(
        output_column_name="numbers",
        comparison_levels=[
            # Neither name has a number: nothing to compare, so no evidence either way.
            cll.CustomLevel("numbers_l = '' AND numbers_r = ''", "no numbers").configure(
                is_null_level=True
            ),
            cll.ExactMatchLevel("numbers"),
            cll.ElseLevel(),
        ],
    )
    return SettingsCreator(
        link_type="link_only",
        comparisons=[
            cl.JaroWinklerAtThresholds("name", list(JW_THRESHOLDS)),
            numbers,
            cl.ExactMatch("brand"),
            cl.ExactMatch("category"),
        ],
        blocking_rules_to_generate_predictions=[block_on(blocking)] if blocking else [],
        probability_two_random_records_match=prior,
        retain_intermediate_calculation_columns=True,
    )


def _smooth(settings: dict, floor: float = 1e-4) -> None:
    """Give every unobserved level a small m or u, so no level has an infinite weight."""
    for comparison in settings["comparisons"]:
        levels = [lvl for lvl in comparison["comparison_levels"] if not lvl.get("is_null_level")]
        for parameter in ("m_probability", "u_probability"):
            values = [
                max(float(lvl.get(parameter) or 0.0), floor)
                if isinstance(lvl.get(parameter), int | float)
                else floor
                for lvl in levels
            ]
            total = sum(values)
            for lvl, value in zip(levels, values, strict=True):
                lvl[parameter] = value / total


SMOOTHING_FLOOR = 1e-4


def fit_splink(
    train: pd.DataFrame, seed: int, u_source: str = "candidates", max_pairs: int = 5_000_000
) -> dict:
    """Fellegi-Sunter with Splink. m from the labelled matches; u from one of two sources.

    - "random": Splink's estimate_u_using_random_sampling over entry x candidate records. This
      is the textbook choice when the model scores all record pairs.
    - "candidates" (default): the level frequencies among the labelled non-matches, which are
      retrieved neighbours. The importer only ever scores retrieved top-5 candidates, so this is
      the population u has to describe. Levels are assigned by Splink itself (its gamma
      columns); random-sampling u is still estimated and kept for comparison.

    The prior is the match rate among labelled fit pairs, for the same reason: with m, u and the
    prior all taken from labelled candidate pairs, the model is naive Bayes on those pairs.
    """
    import duckdb
    from splink import DuckDBAPI, Linker

    if u_source not in {"candidates", "random"}:
        raise ValueError(f"u_source must be 'candidates' or 'random', got {u_source!r}")
    entries = _records(train, "entry")
    candidates = _records(train, "candidate")
    prior = float(train["y"].mean())
    with duckdb.connect(":memory:") as connection:
        linker = Linker(
            [entries, candidates],
            _settings(prior),
            DuckDBAPI(connection=connection),
            input_table_aliases=["entries", "candidates"],
            set_up_basic_logging=False,
        )
        linker.training.estimate_u_using_random_sampling(max_pairs=max_pairs, seed=seed)
        matches = np.flatnonzero(train["y"].to_numpy())
        labels = pd.DataFrame(
            {
                "source_dataset_l": "entries",
                "unique_id_l": matches,
                "source_dataset_r": "candidates",
                "unique_id_r": matches,
                "clerical_match_score": 1.0,
            }
        )
        table = linker.table_management.register_labels_table(labels, overwrite=True)
        linker.training.estimate_m_from_pairwise_labels(table)
        settings = linker.misc.save_model_to_json()
    random_u = {
        c["output_column_name"]: [
            lvl.get("u_probability")
            for lvl in c["comparison_levels"]
            if not lvl.get("is_null_level")
        ]
        for c in settings["comparisons"]
    }
    non_matches = int((train["y"] == 0).sum())
    if u_source == "candidates":
        gammas = predict_splink(settings, train)
        negative = gammas[train["y"].to_numpy() == 0]
        for comparison in settings["comparisons"]:
            gamma = negative[f"gamma_{comparison['output_column_name']}"]
            observed = gamma[gamma != -1]
            levels = [
                lvl for lvl in comparison["comparison_levels"] if not lvl.get("is_null_level")
            ]
            # Splink numbers non-null levels from len - 1 (first, most specific) down to 0.
            for i, level in enumerate(levels):
                level["u_probability"] = float((observed == len(levels) - 1 - i).mean())
    _smooth(settings, SMOOTHING_FLOOR)
    settings["_training"] = {
        "entry_records": len(entries),
        "candidate_records": len(candidates),
        "m_method": "estimate_m_from_pairwise_labels on the labelled fit matches",
        "m_labelled_matches": int(len(matches)),
        "u_source": u_source,
        "u_method": (
            "level frequencies among the labelled fit non-matches (retrieved neighbours), "
            "levels assigned by Splink"
            if u_source == "candidates"
            else "estimate_u_using_random_sampling over entry x candidate records"
        ),
        "u_labelled_non_matches": non_matches if u_source == "candidates" else None,
        "u_random_max_pairs": max_pairs,
        "possible_entry_candidate_pairs": len(entries) * len(candidates),
        "random_sampling_u": random_u,
        "prior": prior,
        "prior_basis": "match rate among the labelled fit pairs",
        "seed": seed,
        "smoothing_floor": SMOOTHING_FLOOR,
        "splink_version": version("splink"),
    }
    return settings


def predict_splink(settings: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Splink's match probability and weights for exactly the given pairs (blocked on the pair)."""
    import duckdb
    from splink import DuckDBAPI, Linker

    document = {key: value for key, value in settings.items() if not key.startswith("_")}
    document["blocking_rules_to_generate_predictions"] = [
        {"blocking_rule": "l.pair_key = r.pair_key", "sql_dialect": "duckdb"}
    ]
    with duckdb.connect(":memory:") as connection:
        linker = Linker(
            [_records(frame, "entry"), _records(frame, "candidate")],
            document,
            DuckDBAPI(connection=connection),
            input_table_aliases=["entries", "candidates"],
            set_up_basic_logging=False,
        )
        predictions = linker.inference.predict().as_pandas_dataframe()
    predictions = predictions.sort_values("unique_id_l").reset_index(drop=True)
    if len(predictions) != len(frame):
        raise RuntimeError(f"Splink scored {len(predictions)} of {len(frame)} pairs")
    return predictions


def score_splink(settings: dict, frame: pd.DataFrame) -> np.ndarray:
    return ladder(frame, predict_splink(settings, frame)["match_probability"].to_numpy())


def splink_weights(settings: dict) -> pd.DataFrame:
    """Match weight log2(m/u) of every comparison level, for the feature-importance table."""
    rows = []
    for comparison in settings["comparisons"]:
        for level in comparison["comparison_levels"]:
            if level.get("is_null_level"):
                continue
            m, u = level["m_probability"], level["u_probability"]
            rows.append(
                {
                    "comparison": comparison["output_column_name"],
                    "level": level.get("label_for_charts", level["sql_condition"]),
                    "m": m,
                    "u": u,
                    "match_weight": float(np.log2(m / u)),
                }
            )
    return pd.DataFrame(rows)


def fellegi_sunter_document(settings: dict) -> dict:
    """The model block of artifacts/matcher.json for the Splink model.

    Splink's levels are read in order (null levels skipped) and keyed by the level names
    catalog.matcher computes in plain Python. The full Splink settings ride along, so the model can
    be reloaded into Splink and its documentation needs nothing else.
    """
    comparisons = {}
    for comparison in settings["comparisons"]:
        field = comparison["output_column_name"]
        levels = [lvl for lvl in comparison["comparison_levels"] if not lvl.get("is_null_level")]
        names = [name for name in LEVELS[field] if name != "null"]
        if len(levels) != len(names):
            raise ValueError(f"{field}: Splink has {len(levels)} levels, expected {names}")
        comparisons[field] = {
            name: {
                "splink_label": level.get("label_for_charts", level["sql_condition"]),
                "sql_condition": level["sql_condition"],
                "m": level["m_probability"],
                "u": level["u_probability"],
                "match_weight": float(np.log2(level["m_probability"] / level["u_probability"])),
            }
            for name, level in zip(names, levels, strict=True)
        }
    return {
        "type": "fellegi_sunter",
        "feature_version": FEATURE_VERSION,
        "prior": settings["probability_two_random_records_match"],
        "comparisons": comparisons,
        "training": settings["_training"],
        "splink_settings": {k: v for k, v in settings.items() if not k.startswith("_")},
    }
