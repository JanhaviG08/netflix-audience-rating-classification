"""Shared fixtures: a small synthetic dataset (fast) and the real dataset (read-only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
import predict
import preprocessing
import train

PROFILES = {
    # rating: (type, genres, countries, directors, n_rows)
    "TV-Y": ("TV Show", ["Kids' TV"], ["United States"], [None], 60),
    "TV-MA": ("Movie", ["Dramas", "Thrillers"], ["United States", "United Kingdom"], ["Dir A", "Dir B", "Dir C"], 120),
    "TV-14": ("Movie", ["Comedies", "International Movies"], ["India"], ["Dir D", "Dir E"], 100),
    "R": ("Movie", ["Horror Movies", "Thrillers"], ["United States"], ["Dir F", "Dir G"], 60),
    "PG": ("Movie", ["Children & Family Movies", "Comedies"], ["United States", "Canada"], ["Dir H"], 57),
    "NC-17": ("Movie", ["Dramas"], ["France"], ["Dir I"], 3),   # deliberately rare
}


def make_synthetic(seed: int = 0) -> pd.DataFrame:
    """Build a dataset in the *cleaned* format (NaN for missing) with a learnable signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for rating, (ctype, genres, countries, directors, n) in PROFILES.items():
        for _ in range(n):
            year = int(rng.integers(1995, 2021))
            rows.append({
                "show_id": f"s{len(rows) + 1}",
                "type": ctype,
                "title": f"Title {len(rows) + 1}",
                "director": directors[int(rng.integers(len(directors)))],
                "country": ", ".join(rng.choice(countries, size=int(rng.integers(1, len(countries) + 1)), replace=False)),
                "date_added": f"{int(rng.integers(1, 13))}/{int(rng.integers(1, 28))}/{int(rng.integers(max(year, 2010), 2022))}",
                "release_year": float(year),
                "rating": rating,
                "duration": (f"{int(rng.integers(1, 5))} Seasons" if ctype == "TV Show" else f"{int(rng.integers(70, 150))} min"),
                "listed_in": ", ".join(genres),
            })
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.fixture()
def synthetic_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture(scope="session")
def synthetic_split() -> train.SplitData:
    df = make_synthetic()
    X, y = train.prepare_data(df)
    return train.split_data(X, y, test_size=0.25, meta=df)


@pytest.fixture(scope="session")
def small_experiment(synthetic_split) -> train.ExperimentResult:
    """Train three quick models once for the whole test session."""
    return train.run_experiment(
        synthetic_split, ["Dummy Baseline", "Decision Tree", "Logistic Regression"],
        cv_folds=3, tune=False, n_jobs=1,
    )


@pytest.fixture(scope="session")
def loaded_model(small_experiment) -> predict.LoadedModel:
    pipe = small_experiment.fitted[small_experiment.best_model]
    return predict.LoadedModel(pipe, {"model_name": small_experiment.best_model})


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    if not config.RAW_DATA_PATH.exists():
        pytest.skip("data/Dataset.csv is not present")
    return preprocessing.load_raw_dataset()


@pytest.fixture(scope="session")
def cleaned_real(raw_df) -> pd.DataFrame:
    cleaned, _ = preprocessing.clean_dataset(raw_df)
    return cleaned
