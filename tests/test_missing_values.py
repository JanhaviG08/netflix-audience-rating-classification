"""Placeholder normalisation, missing values and duplicate handling."""
import numpy as np
import pandas as pd

import config
import preprocessing


def _raw(**overrides):
    row = {c: "x" for c in config.RAW_COLUMNS}
    row.update({"show_id": "s1", "release_year": "2020", "rating": "TV-MA"})
    row.update(overrides)
    return pd.DataFrame([row])


def test_placeholders_become_nan():
    df = preprocessing.normalize_placeholders(_raw(director="Not Given", country="  ", listed_in="N/A"))
    assert pd.isna(df.loc[0, "director"]) and pd.isna(df.loc[0, "country"]) and pd.isna(df.loc[0, "listed_in"])


def test_real_title_called_unknown_is_preserved():
    df = preprocessing.normalize_placeholders(_raw(title="Unknown"))
    assert df.loc[0, "title"] == "Unknown"


def test_rating_label_untouched_and_year_numeric():
    df = preprocessing.normalize_placeholders(_raw(rating=" TV-14 "))
    assert df.loc[0, "rating"] == "TV-14"
    assert df["release_year"].dtype.kind in "fi"


def test_placeholder_counts_on_real_data(raw_df):
    counts = preprocessing.count_placeholders(raw_df)
    assert set(counts) == set(config.RAW_COLUMNS)
    assert counts["director"] > 0  # "Not Given" appears in the dataset


def test_cleaned_real_data_has_no_placeholder_strings(cleaned_real):
    for col in ("director", "country"):
        assert not cleaned_real[col].fillna("").str.lower().eq("not given").any()


def test_duplicates_exact_id_and_near():
    base = {"show_id": "s1", "title": "A", "type": "Movie", "release_year": 2000.0, "rating": "R", "director": "d"}
    rows = [base, dict(base), {**base, "show_id": "s1", "title": "B"},   # exact dup, repeated id
            {**base, "show_id": "s2", "title": "C"}, {**base, "show_id": "s3", "title": "C", "director": "other"}]
    out, info = preprocessing.handle_duplicates(pd.DataFrame(rows))
    assert info["exact_duplicates_removed"] == 1
    assert info["duplicate_show_ids_removed"] == 1
    assert info["near_duplicate_rows_kept"] == 2   # the two "C" rows are flagged but kept
    assert len(out) == 3


def test_feature_builder_handles_missing_values_and_absent_columns():
    X = pd.DataFrame({"type": [None], "director": [np.nan], "country": [None]})
    out = preprocessing.MetadataFeatureBuilder().fit_transform(X)
    assert out.loc[0, "type"] == "Unknown"
    assert out.loc[0, "director_known"] == 0
    assert np.isnan(out.loc[0, "release_year"])
    assert np.isnan(out.loc[0, "duration_minutes"])


def test_missing_values_are_imputed_in_full_pipeline(synthetic_split):
    from sklearn.tree import DecisionTreeClassifier
    pipe = preprocessing.build_pipeline(DecisionTreeClassifier(random_state=0)).fit(synthetic_split.X_train, synthetic_split.y_train)
    holey = synthetic_split.X_test.copy()
    holey.iloc[:, :] = np.nan
    assert len(pipe.predict(holey)) == len(holey)   # all-missing rows do not crash
