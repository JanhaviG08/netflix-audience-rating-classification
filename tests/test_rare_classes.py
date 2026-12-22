"""Rare-class handling: nothing is silently dropped."""
import pandas as pd

import train


def test_stratified_split_keeps_every_class_in_train(synthetic_df):
    X, y = train.prepare_data(synthetic_df)
    split = train.split_data(X, y, test_size=0.25)
    assert set(split.y_train) == set(y)          # rare NC-17 is still trained on
    assert len(split.y_train) + len(split.y_test) == len(y)


def test_rare_class_appears_on_both_sides_when_possible(synthetic_df):
    X, y = train.prepare_data(synthetic_df)
    split = train.split_data(X, y, test_size=0.34)
    assert "NC-17" in set(split.y_train) and "NC-17" in set(split.y_test)


def test_single_example_class_goes_to_train_and_is_reported(synthetic_df):
    df = synthetic_df.copy()
    df.loc[df.index[0], "rating"] = "UR"          # a class with exactly one row
    X, y = train.prepare_data(df)
    split = train.split_data(X, y, test_size=0.25)
    assert split.train_only_classes == ["UR"]
    assert "UR" in set(split.y_train) and "UR" not in set(split.y_test)


def test_labels_ordered_by_training_frequency(synthetic_split):
    counts = synthetic_split.y_train.value_counts()
    assert synthetic_split.labels == counts.index.tolist()


def test_cv_with_rare_class_runs_without_warning_noise(synthetic_split):
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        train.run_experiment(synthetic_split, ["Decision Tree"], cv_folds=3, tune=False, n_jobs=1)
    assert not [w for w in caught if "least populated class" in str(w.message)]


def test_experiment_notes_document_rare_classes(synthetic_split):
    exp = train.run_experiment(synthetic_split, ["Dummy Baseline"], cv_folds=5, tune=False, n_jobs=1)
    assert any("NC-17" in note for note in exp.notes)
