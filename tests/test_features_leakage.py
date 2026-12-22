"""Feature selection and target-leakage prevention."""
import numpy as np
import pandas as pd
import pytest

import config
import preprocessing
import train


def test_forbidden_columns_are_not_feature_columns():
    assert not set(config.FEATURE_COLUMNS) & set(config.FORBIDDEN_FEATURES)
    for col in ("rating", "show_id", "title"):
        assert col not in config.FEATURE_COLUMNS


def test_select_feature_columns_removes_target_id_and_title(synthetic_df):
    X = preprocessing.select_feature_columns(synthetic_df)
    assert list(X.columns) == config.FEATURE_COLUMNS
    assert not {"rating", "show_id", "title"} & set(X.columns)


def test_assert_no_leakage_raises_on_target():
    with pytest.raises(ValueError, match="Leakage"):
        preprocessing.assert_no_leakage(["type", "rating"])


def test_prepare_data_separates_target(synthetic_df):
    X, y = train.prepare_data(synthetic_df)
    assert "rating" not in X.columns
    assert y.name == "rating" and len(X) == len(y)


def test_prepare_data_requires_target_column(synthetic_df):
    with pytest.raises(ValueError):
        train.prepare_data(synthetic_df.drop(columns=["rating"]))


def test_feature_builder_output_never_contains_target(synthetic_df):
    out = preprocessing.MetadataFeatureBuilder().fit_transform(synthetic_df)   # whole frame incl. rating
    assert not set(config.FORBIDDEN_FEATURES) & set(out.columns)


def test_model_ignores_rating_column_if_it_is_passed_in(synthetic_split, small_experiment):
    """Passing the true rating alongside the features must not change predictions."""
    pipe = small_experiment.fitted["Decision Tree"]
    X = synthetic_split.X_test
    leaky = X.copy()
    leaky["rating"] = synthetic_split.y_test.to_numpy()
    assert (pipe.predict(X) == pipe.predict(leaky)).all()


@pytest.mark.parametrize("text,expected", [
    ("90 min", (90.0, 0.0)), ("2 Seasons", (0.0, 2.0)), ("1 Season", (0.0, 1.0)),
])
def test_duration_parsing(text, expected):
    assert preprocessing.parse_duration(text) == expected


@pytest.mark.parametrize("bad", [None, np.nan, "", "unknown", "abc"])
def test_duration_parsing_invalid_gives_nan(bad):
    minutes, seasons = preprocessing.parse_duration(bad)
    assert np.isnan(minutes) and np.isnan(seasons)


def test_date_features_are_derived():
    X = pd.DataFrame({"date_added": ["9/25/2021"], "release_year": [2019]})
    out = preprocessing.MetadataFeatureBuilder().fit_transform(X)
    assert (out.loc[0, "year_added"], out.loc[0, "month_added"], out.loc[0, "years_to_netflix"]) == (2021, 9, 2)


def test_multi_value_splitting():
    assert preprocessing.split_multi("India, United States,") == ["India", "United States"]
    assert preprocessing.split_multi(None) == [] and preprocessing.split_multi("") == []


def test_real_data_features_exclude_title_even_though_present(cleaned_real):
    assert "title" in cleaned_real.columns
    assert "title" not in preprocessing.select_feature_columns(cleaned_real).columns
