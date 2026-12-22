"""Cached loaders so dashboard pages never recompute or retrain unnecessarily."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import config
import predict
import preprocessing
import train


def _mtime(path: Path) -> float:
    """File modification time (used as a cache key so new files refresh the cache)."""
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _cleaned(_mtime_key: float) -> pd.DataFrame:
    return preprocessing.load_cleaned_dataset()


def load_cleaned() -> pd.DataFrame:
    """Cleaned dataset (created automatically if missing)."""
    return _cleaned(_mtime(config.CLEANED_PATH))


@st.cache_data(show_spinner=False)
def _json(path_str: str, _mtime_key: float) -> dict[str, Any] | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_preprocessing_report() -> dict[str, Any] | None:
    return _json(str(config.PREPROCESSING_REPORT_JSON), _mtime(config.PREPROCESSING_REPORT_JSON))


def load_model_results() -> dict[str, Any] | None:
    return _json(str(config.MODEL_RESULTS_PATH), _mtime(config.MODEL_RESULTS_PATH))


def load_model_metadata() -> dict[str, Any] | None:
    return _json(str(config.MODEL_METADATA_PATH), _mtime(config.MODEL_METADATA_PATH))


@st.cache_data(show_spinner=False)
def _csv(path_str: str, _mtime_key: float) -> pd.DataFrame | None:
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else None


def load_csv(path: Path) -> pd.DataFrame | None:
    """Read a report CSV, or None if it has not been generated."""
    return _csv(str(path), _mtime(path))


@st.cache_resource(show_spinner=False)
def _model(_mtime_key: float) -> predict.LoadedModel | None:
    try:
        return predict.load_model()
    except predict.ModelLoadError:
        return None


def load_saved_model() -> predict.LoadedModel | None:
    """The persisted best model (loaded once per server process)."""
    return _model(_mtime(config.MODEL_PATH))


@st.cache_resource(show_spinner=False)
def get_split() -> train.SplitData:
    """The fixed train/test split used by the Model Training page (built once)."""
    cleaned = preprocessing.load_cleaned_dataset()
    X, y = train.prepare_data(cleaned)
    return train.split_data(X, y, meta=cleaned)


def clear_caches() -> None:
    """Forget cached files after a new model has been saved."""
    st.cache_data.clear()
    st.cache_resource.clear()


@st.cache_data(show_spinner=False)
def vocabulary(column: str, _mtime_key: float) -> list[str]:
    """All distinct comma-separated tokens in a column, most frequent first."""
    df = preprocessing.load_cleaned_dataset()
    tokens = pd.Series([t for v in df[column].dropna() for t in preprocessing.split_multi(v)])
    return tokens.value_counts().index.tolist()


def get_vocabulary(column: str) -> list[str]:
    return vocabulary(column, _mtime(config.CLEANED_PATH))
