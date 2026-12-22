"""Slower end-to-end checks on the real dataset, saved artifacts and the Streamlit app."""
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

import config
import evaluation
import predict
import preprocessing
import train

pytestmark = pytest.mark.slow
ARTIFACTS_READY = config.MODEL_PATH.exists() and config.MODEL_RESULTS_PATH.exists() and config.PREPROCESSING_REPORT_JSON.exists()
needs_artifacts = pytest.mark.skipif(not ARTIFACTS_READY, reason="run 'python preprocessing.py' and 'python train.py' first")


def test_real_data_tree_beats_majority_baseline(cleaned_real):
    X, y = train.prepare_data(cleaned_real)
    split = train.split_data(X, y)
    scores = {}
    for name, clf in {"dummy": DummyClassifier(strategy="most_frequent"),
                      "tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=0)}.items():
        pipe = preprocessing.build_pipeline(clf).fit(split.X_train, split.y_train)
        scores[name] = evaluation.evaluate_predictions(split.y_test, pipe.predict(split.X_test), split.labels)["macro_f1"]
    assert scores["tree"] > scores["dummy"] + 0.1


@needs_artifacts
def test_saved_model_loads_and_predicts_every_sample():
    model = predict.load_model()
    assert not model.warnings, model.warnings
    assert len(model.classes) >= 10
    for rec in predict.SAMPLE_INPUTS.values():
        out = predict.predict_rating(model, rec)
        assert out["predicted_rating"] in model.classes
        assert abs(sum(out["probabilities"].values()) - 1) < 1e-6


@needs_artifacts
def test_saved_best_model_matches_cv_selection_rule():
    import json
    results = json.loads(config.MODEL_RESULTS_PATH.read_text())
    cv = {n: m["cv"]["macro_f1"]["mean"] for n, m in results["models"].items()}
    assert results["best_model"] == max(cv, key=cv.get)
    meta = json.loads(config.MODEL_METADATA_PATH.read_text())
    assert meta["model_name"] == results["best_model"]


# ---------------------------------------------------------------- Streamlit
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=180)


PAGES = ["Home Dashboard", "Data Explorer", "Model Training & Comparison",
         "Rating Prediction Playground", "Model Insights"]


@needs_artifacts
@pytest.mark.parametrize("page", PAGES)
def test_every_dashboard_page_renders_without_errors(page):
    at = _app().run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@needs_artifacts
def test_playground_sample_button_and_prediction():
    at = _app().run()
    at.sidebar.radio[0].set_value("Rating Prediction Playground").run()
    sample = next(b for b in at.button if b.label == "Kids animated series")
    sample.click().run()
    next(b for b in at.button if b.label == "Predict maturity rating").click().run()
    assert not at.exception and not at.error
    assert any("NOT official Netflix" in c.value or "NOT official" in c.value for c in at.markdown)


@needs_artifacts
def test_playground_shows_friendly_error_for_invalid_input():
    at = _app().run()
    at.sidebar.radio[0].set_value("Rating Prediction Playground").run()
    at.number_input(key="pg_year").set_value(2030)       # allowed by the widget, accepted by validation
    at.number_input(key="pg_duration").set_value(500)    # Movie of 500 minutes is plausible -> ok
    at.radio(key="pg_type").set_value("TV Show").run()   # 500 seasons is not plausible
    next(b for b in at.button if b.label == "Predict maturity rating").click().run()
    assert not at.exception
    assert any("check your input" in e.value for e in at.error)


@needs_artifacts
def test_training_page_trains_a_quick_model_from_the_ui():
    at = _app().run()
    at.sidebar.radio[0].set_value("Model Training & Comparison").run()
    at.multiselect[0].set_value(["Dummy Baseline", "Decision Tree"])
    at.checkbox[0].uncheck()
    next(b for b in at.button if "Train selected" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Trained 2 model" in s.value for s in at.success)
