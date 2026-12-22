"""Saving and re-loading the model pipeline."""
import json

import numpy as np
import pytest

import config
import predict
import train


def test_save_and_reload_gives_identical_predictions(small_experiment, synthetic_split, tmp_path):
    model_path, meta_path = train.save_model_artifacts(small_experiment, models_dir=tmp_path, dataset_sha256="abc")
    assert model_path.exists() and meta_path.exists()
    loaded = predict.load_model(model_path, meta_path)
    original = small_experiment.fitted[small_experiment.best_model]
    assert (loaded.pipeline.predict(synthetic_split.X_test) == original.predict(synthetic_split.X_test)).all()
    assert np.allclose(loaded.pipeline.predict_proba(synthetic_split.X_test), original.predict_proba(synthetic_split.X_test))
    assert predict.predict_rating(loaded, {"type": "Movie", "duration": 90})["predicted_rating"] in loaded.classes


def test_metadata_contains_required_sections(small_experiment, tmp_path):
    _, meta_path = train.save_model_artifacts(small_experiment, models_dir=tmp_path, dataset_sha256="abc")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model_name"] == small_experiment.best_model
    assert meta["class_labels"] == sorted(meta["class_labels"]) or len(meta["class_labels"]) > 2
    assert {"model_configuration", "training_metadata", "evaluation", "library_versions", "feature_columns"} <= set(meta)
    assert "rating" not in meta["feature_columns"]
    assert {"cross_validation", "test"} <= set(meta["evaluation"])
    assert meta["training_metadata"]["dataset_sha256"] == "abc"
    assert "scikit-learn" in meta["library_versions"]


def test_a_specific_model_can_be_saved(small_experiment, tmp_path):
    _, meta_path = train.save_model_artifacts(small_experiment, models_dir=tmp_path, model_name="Decision Tree")
    assert json.loads(meta_path.read_text())["model_name"] == "Decision Tree"


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(predict.ModelLoadError, match="python train.py"):
        predict.load_model(tmp_path / "none.joblib", tmp_path / "none.json")


def test_corrupted_model_file_is_reported(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a model")
    with pytest.raises(predict.ModelLoadError):
        predict.load_model(bad, tmp_path / "none.json")


def test_corrupted_metadata_is_reported(small_experiment, tmp_path):
    model_path, meta_path = train.save_model_artifacts(small_experiment, models_dir=tmp_path)
    meta_path.write_text("{not json")
    with pytest.raises(predict.ModelLoadError, match="corrupted"):
        predict.load_model(model_path, meta_path)


def test_library_version_mismatch_produces_warning(small_experiment, tmp_path):
    model_path, meta_path = train.save_model_artifacts(small_experiment, models_dir=tmp_path)
    meta = json.loads(meta_path.read_text())
    meta["library_versions"]["scikit-learn"] = "0.0.1"
    meta_path.write_text(json.dumps(meta))
    assert any("0.0.1" in w for w in predict.load_model(model_path, meta_path).warnings)


def test_write_reports_creates_expected_files(small_experiment, tmp_path):
    train.write_reports(small_experiment, reports_dir=tmp_path)
    for name in [config.MODEL_RESULTS_PATH.name, config.MODEL_COMPARISON_CSV.name, config.PER_CLASS_CSV.name,
                 config.TEST_PREDICTIONS_CSV.name, config.PERMUTATION_IMPORTANCE_CSV.name]:
        assert (tmp_path / name).exists(), name
    assert (tmp_path / "figures" / "confusion_matrix_best.png").exists()
    saved = json.loads((tmp_path / config.MODEL_RESULTS_PATH.name).read_text())
    assert saved["best_model"] == small_experiment.best_model
