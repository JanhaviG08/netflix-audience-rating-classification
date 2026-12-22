"""Central configuration for the Netflix Audience Rating Classification project.

Every path is built with pathlib relative to this file, so the project works
from any folder on any operating system (no hard-coded absolute paths).

A few numeric settings can be overridden with environment variables, e.g. in
PowerShell:  $env:NRC_N_JOBS = "2"
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "Dataset.csv"  # original file, never modified
PROCESSED_DIR = DATA_DIR / "processed"
CLEANED_PATH = PROCESSED_DIR / "cleaned_dataset.csv"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "best_model_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PREPROCESSING_REPORT_JSON = REPORTS_DIR / "preprocessing_report.json"
PREPROCESSING_REPORT_MD = REPORTS_DIR / "preprocessing_report.md"
MODEL_RESULTS_PATH = REPORTS_DIR / "model_results.json"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
PER_CLASS_CSV = REPORTS_DIR / "per_class_metrics_best_model.csv"
FEATURE_IMPORTANCE_CSV = REPORTS_DIR / "feature_importance_best_model.csv"
PERMUTATION_IMPORTANCE_CSV = REPORTS_DIR / "permutation_importance_best_model.csv"
MISCLASSIFICATIONS_CSV = REPORTS_DIR / "top_misclassifications_best_model.csv"
TEST_PREDICTIONS_CSV = REPORTS_DIR / "test_predictions_best_model.csv"
CLASSIFICATION_REPORT_TXT = REPORTS_DIR / "classification_report_best_model.txt"
TARGET_ANALYSIS_CSV = REPORTS_DIR / "target_class_analysis.csv"
GROUPED_EXPERIMENT_JSON = REPORTS_DIR / "grouped_rating_experiment.json"


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to a default."""
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable, falling back to a default."""
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# --------------------------------------------------------------------------
# Reproducibility / experiment settings
# --------------------------------------------------------------------------
RANDOM_STATE = _env_int("NRC_RANDOM_STATE", 42)
TEST_SIZE = _env_float("NRC_TEST_SIZE", 0.20)
CV_FOLDS = _env_int("NRC_CV_FOLDS", 5)
N_JOBS = _env_int("NRC_N_JOBS", -1)  # -1 = use all CPU cores
RF_SEARCH_ITER = _env_int("NRC_RF_SEARCH_ITER", 8)

# --------------------------------------------------------------------------
# Dataset schema
# --------------------------------------------------------------------------
TARGET_COL = "rating"
ID_COL = "show_id"
TITLE_COL = "title"  # kept for display only, never used as a feature
RAW_COLUMNS = [
    "show_id", "type", "title", "director", "country",
    "date_added", "release_year", "rating", "duration", "listed_in",
]
# Raw columns that are allowed to reach the model (target/ID/title excluded)
FEATURE_COLUMNS = [
    "type", "director", "country", "release_year",
    "listed_in", "duration", "date_added",
]
FORBIDDEN_FEATURES = [TARGET_COL, ID_COL, TITLE_COL]

# Values treated as "missing" (compared case-insensitively after stripping)
PLACEHOLDER_VALUES = {"", "not given", "unknown", "n/a", "na", "none", "null", "nan", "-"}

# Known Netflix / US maturity labels. Anything else in the target column is
# reported as an unrecognised label (never silently changed).
VALID_RATINGS = [
    "TV-MA", "TV-14", "TV-PG", "TV-Y", "TV-Y7", "TV-Y7-FV", "TV-G",
    "G", "PG", "PG-13", "R", "NC-17", "NR", "UR",
]

CONTENT_TYPES = ["Movie", "TV Show"]

# --------------------------------------------------------------------------
# Class-imbalance thresholds
# --------------------------------------------------------------------------
RARE_CLASS_THRESHOLD = 30        # fewer samples than this = "rare"
VERY_RARE_CLASS_THRESHOLD = 10   # fewer than this = "very rare" (unreliable)

# --------------------------------------------------------------------------
# Feature engineering: minimum number of training documents a director /
# country / genre token must appear in to get its own column.
# --------------------------------------------------------------------------
MIN_DF_DIRECTOR = 5
MIN_DF_COUNTRY = 5
MIN_DF_GENRE = 5

# --------------------------------------------------------------------------
# OPTIONAL grouped-rating experiment (never replaces the original labels).
# Groups follow the public age guidance attached to each label. TV and film
# systems are not perfectly equivalent, so this is only an experiment.
# --------------------------------------------------------------------------
RATING_GROUPS = {
    "Kids (all ages)": ["TV-Y", "TV-Y7", "TV-Y7-FV", "TV-G", "G"],
    "Parental guidance": ["TV-PG", "PG"],
    "Teens (13/14+)": ["TV-14", "PG-13"],
    "Adults (17/18+)": ["TV-MA", "R", "NC-17"],
    "Unrated": ["NR", "UR"],
}

DISCLAIMER = (
    "Predictions are statistical estimates made by a model trained on public "
    "metadata. They are NOT official Netflix classifications. This is an "
    "independent academic project and is not affiliated with Netflix."
)
