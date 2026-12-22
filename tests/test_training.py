"""Model training, tuning and model selection."""
import pytest

import train


def test_all_requested_models_are_trained(small_experiment):
    assert set(small_experiment.results) == {"Dummy Baseline", "Decision Tree", "Logistic Regression"}
    for name, res in small_experiment.results.items():
        assert 0 <= res["cv"]["macro_f1"]["mean"] <= 1
        assert 0 <= res["test"]["accuracy"] <= 1
        assert name in small_experiment.fitted


def test_trained_models_beat_the_baseline(small_experiment):
    r = small_experiment.results
    assert r["Decision Tree"]["cv"]["macro_f1"]["mean"] > r["Dummy Baseline"]["cv"]["macro_f1"]["mean"]


def test_best_model_is_chosen_by_cv_macro_f1_not_test(small_experiment):
    best = small_experiment.best_model
    cv = {n: r["cv"]["macro_f1"]["mean"] for n, r in small_experiment.results.items()}
    assert cv[best] == max(cv.values())


def test_select_best_model_ignores_test_scores():
    fake = {
        "A": {"cv": {"macro_f1": {"mean": 0.50}, "weighted_f1": {"mean": 0.6}}, "test": {"macro_f1": 0.10}},
        "B": {"cv": {"macro_f1": {"mean": 0.40}, "weighted_f1": {"mean": 0.9}}, "test": {"macro_f1": 0.99}},
    }
    assert train.select_best_model(fake) == "A"
    with pytest.raises(ValueError):
        train.select_best_model({})


def test_hyperparameter_search_runs_and_reports_params(synthetic_split):
    exp = train.run_experiment(synthetic_split, ["Decision Tree"], cv_folds=3, tune=True, n_jobs=1)
    res = exp.results["Decision Tree"]
    assert res["tuned"] and res["tuning_cv_macro_f1"] is not None
    assert set(res["best_params"]) == {"max_depth", "min_samples_leaf", "class_weight"}


def test_random_forest_random_search(synthetic_split):
    exp = train.run_experiment(synthetic_split, ["Random Forest"], cv_folds=3, tune=True, rf_n_iter=2, n_jobs=1)
    assert exp.results["Random Forest"]["best_params"]["n_estimators"] in (100, 200, 300)


def test_invalid_training_arguments(synthetic_split):
    with pytest.raises(ValueError, match="Unknown model"):
        train.run_experiment(synthetic_split, ["Quantum Forest"])
    with pytest.raises(ValueError, match="cv_folds"):
        train.run_experiment(synthetic_split, ["Dummy Baseline"], cv_folds=1)


def test_progress_callback_is_called(synthetic_split):
    calls = []
    train.run_experiment(synthetic_split, ["Dummy Baseline"], cv_folds=3, tune=False, n_jobs=1,
                         progress=lambda f, m: calls.append((f, m)))
    assert calls and calls[-1][0] == 1.0


def test_comparison_table_marks_one_best(small_experiment):
    table = train.build_comparison_table(small_experiment.results, small_experiment.best_model)
    assert table["selected_best"].sum() == 1
    assert {"cv_macro_f1_mean", "test_accuracy", "test_weighted_f1"} <= set(table.columns)


def test_grouped_experiment_is_separate_and_keeps_original_labels(small_experiment):
    grouped = train.run_grouped_experiment(small_experiment, n_jobs=1)
    assert set(grouped["labels"]) <= set(train.config.RATING_GROUPS) | {"Other"}
    assert set(small_experiment.split.y_train) >= {"NC-17", "PG"}   # original labels untouched
    assert train.group_label("TV-14") == "Teens (13/14+)" and train.group_label("???") == "Other"
