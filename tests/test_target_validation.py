"""Target (rating) label validation and class analysis."""
import pandas as pd

import config
import preprocessing


def _frame(ratings):
    return pd.DataFrame({"show_id": [f"s{i}" for i in range(len(ratings))], "rating": ratings})


def test_valid_labels_are_kept_unchanged():
    usable, info = preprocessing.validate_target(_frame(["TV-MA", "PG-13", "NR", "TV-Y7-FV"]))
    assert usable["rating"].tolist() == ["TV-MA", "PG-13", "NR", "TV-Y7-FV"]
    assert info["missing_labels_excluded"] == 0


def test_missing_labels_are_excluded_and_counted():
    usable, info = preprocessing.validate_target(_frame(["R", None, float("nan"), "TV-14"]))
    assert len(usable) == 2
    assert info["missing_labels_excluded"] == 2


def test_unrecognised_labels_are_excluded_not_rewritten():
    usable, info = preprocessing.validate_target(_frame(["R", "74 min", "tv-ma"]))
    assert usable["rating"].tolist() == ["R"]
    assert info["unrecognised_labels_excluded"] == 2
    assert set(info["unrecognised_label_values"]) == {"74 min", "tv-ma"}  # reported verbatim


def test_no_label_is_invented(synthetic_df):
    usable, _ = preprocessing.validate_target(synthetic_df)
    assert set(usable["rating"]) <= set(synthetic_df["rating"])
    assert len(usable) == len(synthetic_df)


def test_real_dataset_labels_are_all_valid(cleaned_real):
    assert set(cleaned_real["rating"]) <= set(config.VALID_RATINGS)
    assert cleaned_real["rating"].notna().all()


def test_class_analysis_percentages_and_rarity():
    y = pd.Series(["A"] * 90 + ["B"] * 25 + ["C"] * 5)
    table = preprocessing.analyze_target(y)
    assert table["percent"].sum() == pytest_approx(100.0)
    rarity = dict(zip(table["rating"], table["rarity"]))
    assert rarity == {"A": "adequate", "B": "rare", "C": "very rare"}
    summary = preprocessing.imbalance_summary(table)
    assert summary["most_common"]["rating"] == "A"
    assert summary["least_common"]["rating"] == "C"
    assert summary["imbalance_ratio_max_to_min"] == 18.0
    assert summary["n_classes"] == 3


def pytest_approx(value):
    import pytest
    return pytest.approx(value, abs=0.01)
