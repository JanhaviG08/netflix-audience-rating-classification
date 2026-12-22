"""Metric correctness, absent-class handling and plotting."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

import evaluation

LABELS = ["A", "B", "C", "D"]            # "D" never occurs in the examples below


def test_metrics_match_hand_calculation():
    y_true = ["A", "A", "A", "B", "B", "C"]
    y_pred = ["A", "A", "B", "B", "B", "A"]
    m = evaluation.evaluate_predictions(y_true, y_pred, LABELS)
    assert m["accuracy"] == pytest.approx(4 / 6)
    # A: precision 2/3, recall 2/3 -> F1 2/3 ; B: precision 2/3, recall 1 -> F1 0.8 ; C: F1 0
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0.0) / 3)
    assert m["weighted_f1"] == pytest.approx((3 * 2 / 3 + 2 * 0.8 + 1 * 0.0) / 6)
    assert m["macro_precision"] == pytest.approx((2 / 3 + 2 / 3 + 0) / 3)
    assert m["macro_recall"] == pytest.approx((2 / 3 + 1 + 0) / 3)


def test_absent_class_is_excluded_from_macro_not_counted_as_zero():
    y_true, y_pred = ["A", "A", "B"], ["A", "A", "B"]
    m = evaluation.evaluate_predictions(y_true, y_pred, LABELS)
    assert m["macro_f1"] == 1.0                      # not dragged down by C and D
    assert m["classes_absent_from_truth"] == ["C", "D"]
    assert m["n_classes_evaluated"] == 2


def test_no_sklearn_warnings_when_classes_are_missing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # any warning becomes a failure
        evaluation.evaluate_predictions(["A", "B"], ["A", "C"], LABELS)   # model predicts absent class C
        evaluation.per_class_table(["A", "B"], ["A", "C"], LABELS)
        evaluation.classification_report_text(["A", "B"], ["A", "C"])
        evaluation.macro_f1(["A", "B"], ["B", "B"])


def test_per_class_table_marks_non_evaluable_classes():
    table = evaluation.per_class_table(["A", "A", "B"], ["A", "B", "B"], LABELS)
    assert table.set_index("rating").loc["A", "recall"] == 0.5
    absent = table[table["rating"] == "D"].iloc[0]
    assert not absent["evaluable"] and np.isnan(absent["recall"]) and np.isnan(absent["f1"])
    assert table["support"].sum() == 3


def test_classification_report_mentions_predicted_only_classes():
    text = evaluation.classification_report_text(["A", "B"], ["A", "C"])
    assert "predicted classes that have no true examples" in text and "'C'" in text


def test_scorer_matches_sklearn_when_all_classes_present():
    y_true, y_pred = ["A", "B", "C", "A"], ["A", "B", "A", "A"]
    assert evaluation.macro_f1(y_true, y_pred) == pytest.approx(f1_score(y_true, y_pred, average="macro", zero_division=0))


def test_evaluate_rejects_bad_input():
    with pytest.raises(ValueError):
        evaluation.evaluate_predictions(["A"], ["A", "B"], LABELS)
    with pytest.raises(ValueError):
        evaluation.evaluate_predictions([], [], LABELS)


def test_confusion_matrix_and_top_confusions():
    cm = evaluation.confusion_matrix_array(["A", "A", "B", "B", "B"], ["A", "B", "B", "A", "A"], ["A", "B", "C"])
    assert cm.shape == (3, 3) and cm.tolist() == [[1, 1, 0], [2, 1, 0], [0, 0, 0]]
    top = evaluation.top_confusions(cm, ["A", "B", "C"])
    assert top.iloc[0].to_dict() == {"true_rating": "B", "predicted_rating": "A", "count": 2, "share_of_true_class": 0.667}


def test_accuracy_can_mislead_on_imbalanced_data():
    y_true = ["A"] * 95 + ["B"] * 5
    y_pred = ["A"] * 100
    m = evaluation.evaluate_predictions(y_true, y_pred, ["A", "B"])
    assert m["accuracy"] == 0.95 and m["macro_f1"] < 0.5


def test_real_model_metrics_are_in_range(small_experiment, synthetic_split):
    for res in small_experiment.results.values():
        for key in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"):
            assert 0.0 <= res["test"][key] <= 1.0
    assert len(small_experiment.results["Decision Tree"]["confusion_matrix"]) == len(synthetic_split.labels)


def test_importances(small_experiment, synthetic_split):
    pipe = small_experiment.fitted["Decision Tree"]
    fi = evaluation.compute_feature_importance(pipe, top_n=5)
    assert len(fi) == 5 and fi["importance"].is_monotonic_decreasing
    perm = evaluation.compute_permutation_importance(pipe, synthetic_split.X_test, synthetic_split.y_test, n_repeats=2)
    assert set(perm["feature"]) == set(synthetic_split.X_test.columns)
    assert evaluation.compute_feature_importance(small_experiment.fitted["Dummy Baseline"]) is None


def test_plots_return_figures():
    cm = np.array([[3, 1], [0, 4]])
    table = pd.DataFrame({"rating": ["A", "B"], "count": [10, 2], "percent": [83.3, 16.7], "rarity": ["adequate", "very rare"]})
    pc = evaluation.per_class_table(["A", "B", "A"], ["A", "B", "B"], ["A", "B"])
    comparison = pd.DataFrame({"model": ["m1", "m2"], "cv_accuracy_mean": [.5, .6], "cv_accuracy_std": [.01, .02], "test_accuracy": [.4, .5]})
    figs = [evaluation.plot_confusion_matrix(cm, ["A", "B"]), evaluation.plot_confusion_matrix(cm, ["A", "B"], normalize=False),
            evaluation.plot_class_distribution(table), evaluation.plot_per_class(pc),
            evaluation.plot_metric_comparison(comparison, "accuracy", best_model="m2")]
    assert all(isinstance(f, plt.Figure) for f in figs)
    plt.close("all")
