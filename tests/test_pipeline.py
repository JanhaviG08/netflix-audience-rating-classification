"""Preprocessing pipeline: encoding, unseen categories, fit-on-train-only."""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

import preprocessing


def _fit(split):
    return preprocessing.build_pipeline(DecisionTreeClassifier(random_state=0, max_depth=5)).fit(split.X_train, split.y_train)


def test_transformed_matrix_is_numeric_and_finite(synthetic_split):
    pipe = _fit(synthetic_split)
    matrix = pipe[:-1].transform(synthetic_split.X_test)
    assert matrix.shape[0] == len(synthetic_split.X_test)
    assert np.isfinite(matrix).all()


def test_feature_names_match_matrix_width(synthetic_split):
    pipe = _fit(synthetic_split)
    names = preprocessing.get_feature_names(pipe)
    assert len(names) == pipe[:-1].transform(synthetic_split.X_test).shape[1]
    groups = {preprocessing.feature_group(n) for n in names}
    assert {"type", "director", "country", "genre", "numeric"} <= groups


def test_categorical_encoding_multi_hot(synthetic_split):
    pipe = _fit(synthetic_split)
    names = list(preprocessing.get_feature_names(pipe))
    row = pd.DataFrame([{"type": "Movie", "director": "Dir A", "country": "United States, United Kingdom",
                         "listed_in": "Dramas, Thrillers", "release_year": 2010, "duration": "100 min",
                         "date_added": "1/1/2015"}])
    vec = pipe[:-1].transform(row)[0]
    for name in ["country__United States", "country__United Kingdom", "genre__Dramas", "genre__Thrillers",
                 "director__Dir A", "type__type_Movie"]:
        assert vec[names.index(name)] == 1.0           # both countries/genres switched on at once
    assert vec[names.index("type__type_TV Show")] == 0.0


def test_unseen_categories_do_not_crash_and_are_ignored(synthetic_split):
    pipe = _fit(synthetic_split)
    weird = pd.DataFrame([{"type": "Podcast", "director": "Nobody Ever", "country": "Atlantis",
                           "listed_in": "Underwater Opera", "release_year": 1850, "duration": "999 min",
                           "date_added": "not a date"}])
    assert pipe.predict(weird)[0] in set(synthetic_split.y_train)
    assert abs(pipe.predict_proba(weird).sum() - 1.0) < 1e-9
    names = list(preprocessing.get_feature_names(pipe))
    vec = pipe[:-1].transform(weird)[0]
    assert all(vec[i] == 0 for i, n in enumerate(names) if n.split("__")[0] in {"director", "country", "genre", "type"})


def test_vocabulary_is_learned_from_training_data_only(synthetic_split):
    """A director that exists only in the test set must not get a column (no leakage)."""
    train_X = synthetic_split.X_train.copy()
    test_X = synthetic_split.X_test.copy()
    test_X["director"] = "Test Only Director"
    pipe = preprocessing.build_pipeline(DecisionTreeClassifier(random_state=0)).fit(train_X, synthetic_split.y_train)
    vocab = pipe.named_steps["preprocess"].named_transformers_["director"].vocabulary_
    assert "Test Only Director" not in vocab
    pipe.predict(test_X)  # and predicting with it still works


def test_scaler_statistics_come_from_training_data(synthetic_split):
    pipe = _fit(synthetic_split)
    scaler = pipe.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    year_idx = preprocessing.NUMERIC_FEATURES.index("release_year")
    assert np.isclose(scaler.mean_[year_idx], synthetic_split.X_train["release_year"].astype(float).mean())


def test_rare_tokens_below_min_df_are_dropped(synthetic_split):
    pipe = _fit(synthetic_split)
    vocab = pipe.named_steps["preprocess"].named_transformers_["director"].vocabulary_
    assert "Dir I" not in vocab        # the NC-17 director appears only ~3 times (< min_df=5)
