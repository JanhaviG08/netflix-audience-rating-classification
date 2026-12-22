"""Dataset loading and raw-file preservation."""
import pandas as pd
import pytest

import config
import preprocessing


def test_raw_dataset_has_expected_columns(raw_df):
    assert list(raw_df.columns) == config.RAW_COLUMNS
    assert len(raw_df) > 1000


def test_loading_does_not_modify_original_csv(tmp_path):
    before = preprocessing.file_sha256(config.RAW_DATA_PATH)
    preprocessing.load_raw_dataset()
    preprocessing.run_preprocessing(processed_dir=tmp_path / "p", reports_dir=tmp_path / "r")
    assert preprocessing.file_sha256(config.RAW_DATA_PATH) == before


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset.csv"):
        preprocessing.load_raw_dataset(tmp_path / "nope.csv")


def test_missing_columns_raise(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"title": ["a"], "rating": ["R"]}).to_csv(path, index=False)
    with pytest.raises(preprocessing.DatasetError, match="missing required columns"):
        preprocessing.load_raw_dataset(path)


def test_header_only_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=config.RAW_COLUMNS).to_csv(path, index=False)
    with pytest.raises(preprocessing.DatasetError, match="no rows"):
        preprocessing.load_raw_dataset(path)


def test_run_preprocessing_writes_outputs(tmp_path):
    cleaned, report = preprocessing.run_preprocessing(processed_dir=tmp_path / "p", reports_dir=tmp_path / "r")
    assert (tmp_path / "p" / "cleaned_dataset.csv").exists()
    assert (tmp_path / "r" / "preprocessing_report.json").exists()
    assert (tmp_path / "r" / "preprocessing_report.md").exists()
    assert report["raw_file_unchanged"] is True
    assert report["rows_cleaned"] == len(cleaned)
