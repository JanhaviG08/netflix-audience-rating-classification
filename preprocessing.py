"""Data loading, cleaning, target analysis and the scikit-learn preprocessing pipeline.

Two halves live in this module:

1. **Dataset cleaning** (``load_raw_dataset`` ... ``run_preprocessing``).
   Row-level, *label-free* operations: normalising placeholders such as
   "Not Given", removing exact duplicates, validating the target labels and
   writing a report. Nothing here learns statistics from the data, so it is
   safe to run before the train/test split.

2. **Model-input pipeline** (``MetadataFeatureBuilder``, ``build_preprocessor``,
   ``build_pipeline``). Everything that *learns* from data (vocabularies,
   imputation medians, scaling) is inside a scikit-learn ``Pipeline`` so it is
   fitted on the training split only. This is what prevents data leakage.

Run from the command line to create the cleaned dataset and the report::

    python preprocessing.py
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

logger = logging.getLogger(__name__)


class DatasetError(ValueError):
    """Raised when the dataset is missing, malformed or unusable."""


# ==========================================================================
# 1. DATASET LOADING AND CLEANING
# ==========================================================================
def file_sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file (used to prove the raw CSV is unchanged)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_dataset(path: Path | str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the original CSV *without modifying it*.

    All columns are read as text (except they are converted later) so no value
    is silently altered by pandas' automatic NA detection.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place Dataset.csv inside the 'data' folder."
        )
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as exc:
        raise DatasetError(f"Could not parse '{path.name}': {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DatasetError(f"Dataset is missing required columns: {missing_cols}")
    if df.empty:
        raise DatasetError("Dataset contains no rows.")
    return df[config.RAW_COLUMNS].copy()


# Free-text / identifier columns: only a truly EMPTY cell counts as missing.
# (A real title such as the 2006 film "Unknown" must not be blanked out.)
_EMPTY_ONLY_COLUMNS = {config.ID_COL, config.TITLE_COL}


def _missing_mask(series: pd.Series, column: str) -> pd.Series:
    """Boolean mask of cells that count as missing for the given column."""
    s = series.astype("string").str.strip().str.lower()
    if column in _EMPTY_ONLY_COLUMNS:
        return s.isna() | (s == "")
    return s.isna() | s.isin(config.PLACEHOLDER_VALUES)


def count_placeholders(df: pd.DataFrame) -> dict[str, int]:
    """Count placeholder/empty cells per column in a *raw* dataframe."""
    return {col: int(_missing_mask(df[col], col).sum()) for col in df.columns}


def normalize_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and convert placeholders ("Not Given", "", "N/A"...) to real NaN.

    ``title`` and ``show_id`` are free text / identifiers, so only empty cells
    are treated as missing there. ``release_year`` is converted to a number. Rating labels that are not
    placeholders are left exactly as they are.
    """
    out = df.copy()
    for col in out.columns:
        s = out[col].astype("string").str.strip()
        s = s.str.replace(r"\s+", " ", regex=True)
        out[col] = s.mask(_missing_mask(s, col)).astype(object)
    out["release_year"] = pd.to_numeric(out["release_year"], errors="coerce")
    return out


def handle_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove exact duplicates and repeated ``show_id`` values; *report* near-duplicates.

    * Exact duplicate rows carry no new information -> dropped.
    * A repeated ``show_id`` is an identifier clash -> keep the first, report.
    * Rows that share title+type+year but differ elsewhere could be genuinely
      different titles (e.g. remakes), so they are reported but KEPT.
    """
    before = len(df)
    exact_mask = df.duplicated(keep="first")
    out = df.loc[~exact_mask]
    id_mask = out.duplicated(subset=[config.ID_COL], keep="first") & out[config.ID_COL].notna()
    out = out.loc[~id_mask]

    near_key = ["title", "type", "release_year"]
    near_mask = out.duplicated(subset=near_key, keep=False) & out["title"].notna()
    near_examples = (
        out.loc[near_mask, [config.ID_COL, "title", "type", "release_year", "rating"]]
        .head(10)
        .to_dict("records")
    )
    info = {
        "rows_before": before,
        "exact_duplicates_removed": int(exact_mask.sum()),
        "duplicate_show_ids_removed": int(id_mask.sum()),
        "near_duplicate_rows_kept": int(near_mask.sum()),
        "near_duplicate_examples": near_examples,
        "rows_after": len(out),
    }
    return out.reset_index(drop=True), info


def validate_target(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check the ``rating`` column and return the rows usable for supervised training.

    * Missing labels (blank / placeholder) are excluded from training and counted.
    * Labels outside ``config.VALID_RATINGS`` (e.g. "74 min" typed into the wrong
      column) are excluded from training and listed. They are never edited or
      re-labelled, and no label is ever invented.
    """
    if config.TARGET_COL not in df.columns:
        raise DatasetError(f"Target column '{config.TARGET_COL}' not found.")
    target = df[config.TARGET_COL]
    missing_mask = target.isna()
    unrecognised_mask = (~missing_mask) & (~target.isin(config.VALID_RATINGS))
    usable = df.loc[~missing_mask & ~unrecognised_mask].reset_index(drop=True)
    info = {
        "rows_checked": len(df),
        "missing_labels_excluded": int(missing_mask.sum()),
        "unrecognised_labels_excluded": int(unrecognised_mask.sum()),
        "unrecognised_label_values": sorted(target[unrecognised_mask].unique().tolist()),
        "rows_usable_for_training": len(usable),
        "valid_label_set": config.VALID_RATINGS,
        "labels_found": sorted(usable[config.TARGET_COL].unique().tolist()),
        "labels_in_valid_set_but_absent": sorted(
            set(config.VALID_RATINGS) - set(usable[config.TARGET_COL].unique())
        ),
    }
    return usable, info


def analyze_target(y: pd.Series) -> pd.DataFrame:
    """Frequency table of the target with percentages and rarity tiers."""
    counts = y.value_counts()
    table = pd.DataFrame({"rating": counts.index, "count": counts.values})
    table["percent"] = (table["count"] / table["count"].sum() * 100).round(3)
    table["rarity"] = np.select(
        [table["count"] < config.VERY_RARE_CLASS_THRESHOLD,
         table["count"] < config.RARE_CLASS_THRESHOLD],
        ["very rare", "rare"],
        default="adequate",
    )
    return table.reset_index(drop=True)


def imbalance_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Headline class-imbalance statistics derived from ``analyze_target``."""
    if table.empty:
        return {}
    top, bottom = table.iloc[0], table.iloc[-1]
    return {
        "n_classes": int(len(table)),
        "most_common": {"rating": top["rating"], "count": int(top["count"]), "percent": float(top["percent"])},
        "least_common": {"rating": bottom["rating"], "count": int(bottom["count"]), "percent": float(bottom["percent"])},
        "imbalance_ratio_max_to_min": round(float(top["count"] / bottom["count"]), 1),
        "majority_class_baseline_accuracy": round(float(top["percent"]) / 100, 4),
        "rare_classes": table.loc[table["rarity"] == "rare", "rating"].tolist(),
        "very_rare_classes": table.loc[table["rarity"] == "very rare", "rating"].tolist(),
        "rare_threshold": config.RARE_CLASS_THRESHOLD,
        "very_rare_threshold": config.VERY_RARE_CLASS_THRESHOLD,
    }


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full label-free cleaning: placeholders -> duplicates -> target validation.

    Returns the cleaned frame (rows with a valid target only; excluded rows are
    counted in the report) and a report dictionary.
    """
    report: dict[str, Any] = {"rows_raw": len(raw)}
    report["placeholder_counts_raw"] = count_placeholders(raw)

    normalized = normalize_placeholders(raw)
    deduped, dup_info = handle_duplicates(normalized)
    report["duplicates"] = dup_info

    usable, target_info = validate_target(deduped)
    report["target_validation"] = target_info
    report["rows_cleaned"] = len(usable)
    report["missing_values_after_cleaning"] = {
        c: int(v) for c, v in usable.isna().sum().items()
    }
    report["missing_percent_after_cleaning"] = {
        c: round(float(v) / max(len(usable), 1) * 100, 2) for c, v in usable.isna().sum().items()
    }
    table = analyze_target(usable[config.TARGET_COL])
    report["target_analysis"] = table.to_dict("records")
    report["imbalance"] = imbalance_summary(table)
    report["cardinality"] = {c: int(usable[c].nunique()) for c in usable.columns}
    return usable, report


def render_report_markdown(report: dict[str, Any]) -> str:
    """Turn the preprocessing report dictionary into a readable Markdown file."""
    dup, tv, imb = report["duplicates"], report["target_validation"], report["imbalance"]
    lines = [
        "# Preprocessing Report", "",
        f"*Generated: {report.get('generated_at', 'n/a')}*  ",
        f"*Raw file SHA-256: `{report.get('raw_file_sha256', 'n/a')}`*", "",
        "## Row accounting", "",
        f"- Raw records: **{report['rows_raw']}**",
        f"- Exact duplicate rows removed: **{dup['exact_duplicates_removed']}**",
        f"- Duplicate `show_id` rows removed: **{dup['duplicate_show_ids_removed']}**",
        f"- Near-duplicates (same title/type/year) kept and flagged: **{dup['near_duplicate_rows_kept']}**",
        f"- Excluded: missing rating label: **{tv['missing_labels_excluded']}**",
        f"- Excluded: unrecognised rating label: **{tv['unrecognised_labels_excluded']}** {tv['unrecognised_label_values'] or ''}",
        f"- **Records usable for supervised learning: {report['rows_cleaned']}**", "",
        "## Placeholder / missing values", "",
        "| Column | Placeholder cells in raw file | Missing after cleaning | % missing |",
        "|---|---:|---:|---:|",
    ]
    for col in config.RAW_COLUMNS:
        lines.append(
            f"| {col} | {report['placeholder_counts_raw'].get(col, 0)} | "
            f"{report['missing_values_after_cleaning'].get(col, 0)} | "
            f"{report['missing_percent_after_cleaning'].get(col, 0)} |"
        )
    lines += ["", "## Target class distribution (`rating`)", "",
              "| Rating | Count | Percent | Rarity |", "|---|---:|---:|---|"]
    for row in report["target_analysis"]:
        lines.append(f"| {row['rating']} | {row['count']} | {row['percent']}% | {row['rarity']} |")
    lines += [
        "", "## Class imbalance", "",
        f"- Number of rating categories: **{imb['n_classes']}**",
        f"- Most common: **{imb['most_common']['rating']}** ({imb['most_common']['count']} rows, {imb['most_common']['percent']}%)",
        f"- Least common: **{imb['least_common']['rating']}** ({imb['least_common']['count']} rows)",
        f"- Imbalance ratio (largest : smallest): **{imb['imbalance_ratio_max_to_min']} : 1**",
        f"- Majority-class baseline accuracy: **{imb['majority_class_baseline_accuracy']:.2%}**",
        f"- Rare classes (< {imb['rare_threshold']} rows): {imb['rare_classes']}",
        f"- Very rare classes (< {imb['very_rare_threshold']} rows): {imb['very_rare_classes']}", "",
        "### Why rare classes matter", "",
        "With only a handful of examples a class cannot be learned reliably, may be missing "
        "from some cross-validation folds, and its test-set precision/recall rest on 0-2 samples. "
        "Such classes are **kept** in the data and reported honestly; they are never merged or deleted "
        "automatically.", "",
        "## Reproducibility", "",
        "Run `python preprocessing.py` to regenerate this report. Cleaning is deterministic.",
    ]
    return "\n".join(lines) + "\n"


def run_preprocessing(
    raw_path: Path | str = config.RAW_DATA_PATH,
    processed_dir: Path | str = config.PROCESSED_DIR,
    reports_dir: Path | str = config.REPORTS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """End-to-end preprocessing: load -> clean -> save cleaned CSV + reports."""
    import datetime as dt

    raw_path, processed_dir, reports_dir = Path(raw_path), Path(processed_dir), Path(reports_dir)
    sha_before = file_sha256(raw_path)
    raw = load_raw_dataset(raw_path)
    cleaned, report = clean_dataset(raw)
    report["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")
    report["raw_file_sha256"] = sha_before
    report["raw_file_unchanged"] = file_sha256(raw_path) == sha_before

    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed_dir / "cleaned_dataset.csv", index=False)
    (reports_dir / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (reports_dir / "preprocessing_report.md").write_text(render_report_markdown(report), encoding="utf-8")
    pd.DataFrame(report["target_analysis"]).to_csv(reports_dir / "target_class_analysis.csv", index=False)
    return cleaned, report


def load_cleaned_dataset(path: Path | str = config.CLEANED_PATH) -> pd.DataFrame:
    """Load the cleaned CSV; create it first if it does not exist yet."""
    path = Path(path)
    if not path.exists():
        logger.info("Cleaned dataset not found, running preprocessing first.")
        cleaned, _ = run_preprocessing()
        return cleaned
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    return df


# ==========================================================================
# 2. FEATURE SELECTION / LEAKAGE GUARDS
# ==========================================================================
def assert_no_leakage(columns: Iterable[str]) -> None:
    """Raise if any forbidden column (target, ID, title) is among the features."""
    bad = [c for c in columns if c in config.FORBIDDEN_FEATURES]
    if bad:
        raise ValueError(f"Leakage risk: forbidden columns used as features: {bad}")


def select_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the allowed raw feature columns (target, show_id, title removed)."""
    assert_no_leakage(config.FEATURE_COLUMNS)
    missing = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(f"Missing feature columns: {missing}")
    return df[config.FEATURE_COLUMNS].copy()


# ==========================================================================
# 3. FEATURE ENGINEERING (stateless -> cannot leak)
# ==========================================================================
DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(min|season)", re.IGNORECASE)


def split_multi(text: Any) -> list[str]:
    """Split a comma-separated field ("India, United States") into clean tokens.

    Defined at module level (not a lambda) so fitted pipelines can be pickled.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    return [part.strip() for part in str(text).split(",") if part.strip()]


def parse_duration(value: Any) -> tuple[float, float]:
    """Convert "90 min" -> (90, 0) and "2 Seasons" -> (0, 2).

    Returns ``(minutes, seasons)``. A value that cannot be parsed gives
    ``(nan, nan)`` so the imputer can handle it.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return (np.nan, np.nan)
    match = DURATION_RE.search(str(value))
    if not match:
        return (np.nan, np.nan)
    number, unit = float(match.group(1)), match.group(2).lower()
    return (number, 0.0) if unit == "min" else (0.0, number)


def _get_column(X: pd.DataFrame, name: str) -> pd.Series:
    """Return a column or an all-missing Series when the column is absent."""
    if name in X.columns:
        return X[name].astype(object)
    return pd.Series([np.nan] * len(X), index=X.index, dtype=object)


class MetadataFeatureBuilder(BaseEstimator, TransformerMixin):
    """Turn the raw metadata columns into clean model-ready columns.

    The transformer is **stateless**: it learns nothing from the data, it only
    parses text (durations, dates, comma-separated lists). Therefore it is safe
    to apply to any data, including the test set and single prediction rows,
    without leakage. It tolerates absent columns and missing values, and it
    ignores any extra column (such as ``rating``) that might be passed in.

    Output columns
    --------------
    type, director_text, country_text, genres_text            (categorical / multi-valued)
    release_year, duration_minutes, n_seasons, year_added,
    month_added, years_to_netflix, n_directors, n_countries,
    n_genres, director_known, country_known                   (numeric)
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "MetadataFeatureBuilder":
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else 0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("MetadataFeatureBuilder expects a pandas DataFrame.")
        out = pd.DataFrame(index=X.index)

        ctype = _get_column(X, "type")
        out["type"] = ctype.where(ctype.notna(), "Unknown").astype(str)

        director = _get_column(X, "director")
        country = _get_column(X, "country")
        genres = _get_column(X, "listed_in")
        out["director_text"] = director.where(director.notna(), "").astype(str)
        out["country_text"] = country.where(country.notna(), "").astype(str)
        out["genres_text"] = genres.where(genres.notna(), "").astype(str)

        out["n_directors"] = out["director_text"].map(lambda t: len(split_multi(t))).astype(float)
        out["n_countries"] = out["country_text"].map(lambda t: len(split_multi(t))).astype(float)
        out["n_genres"] = out["genres_text"].map(lambda t: len(split_multi(t))).astype(float)
        out["director_known"] = (out["n_directors"] > 0).astype(float)
        out["country_known"] = (out["n_countries"] > 0).astype(float)

        out["release_year"] = pd.to_numeric(_get_column(X, "release_year"), errors="coerce").astype(float)

        durations = _get_column(X, "duration").map(parse_duration)
        out["duration_minutes"] = durations.map(lambda t: t[0]).astype(float)
        out["n_seasons"] = durations.map(lambda t: t[1]).astype(float)

        added = pd.to_datetime(_get_column(X, "date_added"), errors="coerce", format="mixed")
        out["year_added"] = added.dt.year.astype(float)
        out["month_added"] = added.dt.month.astype(float)
        out["years_to_netflix"] = (out["year_added"] - out["release_year"]).clip(lower=-1)

        assert_no_leakage(out.columns)  # last line of defence
        return out


NUMERIC_FEATURES = [
    "release_year", "duration_minutes", "n_seasons", "year_added", "month_added",
    "years_to_netflix", "n_directors", "n_countries", "n_genres",
    "director_known", "country_known",
]


def _multi_hot(min_df: int) -> CountVectorizer:
    """Binary multi-hot encoder for comma-separated fields.

    ``min_df`` keeps only tokens seen in at least that many *training* rows.
    This tames high-cardinality fields (there are ~4,500 distinct director
    strings) and makes unseen/rare values map to "all zeros" at prediction time.
    """
    return CountVectorizer(
        tokenizer=split_multi, token_pattern=None, lowercase=False,
        binary=True, min_df=min_df,
    )


def build_preprocessor(
    min_df_director: int = config.MIN_DF_DIRECTOR,
    min_df_country: int = config.MIN_DF_COUNTRY,
    min_df_genre: int = config.MIN_DF_GENRE,
) -> ColumnTransformer:
    """ColumnTransformer that encodes every engineered column.

    * type            -> OneHotEncoder(handle_unknown="ignore")
    * director/country/genres (multi-valued) -> multi-hot CountVectorizer
    * numeric columns -> median imputation (+ missing indicators) -> StandardScaler
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[
            ("type", OneHotEncoder(handle_unknown="ignore"), ["type"]),
            ("director", _multi_hot(min_df_director), "director_text"),
            ("country", _multi_hot(min_df_country), "country_text"),
            ("genre", _multi_hot(min_df_genre), "genres_text"),
            ("numeric", numeric, NUMERIC_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,  # always dense: ~300 columns x 9k rows is small
    )


def build_pipeline(model: Any, **preprocessor_kwargs: Any) -> Pipeline:
    """Complete pipeline: feature builder -> encoders -> variance filter -> classifier."""
    return Pipeline([
        ("features", MetadataFeatureBuilder()),
        ("preprocess", build_preprocessor(**preprocessor_kwargs)),
        ("select", VarianceThreshold(threshold=0.0)),  # drops constant columns
        ("model", model),
    ])


def get_feature_names(pipeline: Pipeline) -> np.ndarray:
    """Names of the columns that actually reach the classifier (after selection)."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    mask = pipeline.named_steps["select"].get_support()
    return np.asarray(names)[mask]


def feature_group(feature_name: str) -> str:
    """Map an encoded column name (e.g. 'genre__Dramas') to its source group."""
    return feature_name.split("__", 1)[0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        cleaned_df, rep = run_preprocessing()
    except (FileNotFoundError, DatasetError) as err:
        raise SystemExit(f"[ERROR] {err}")
    print(f"Raw records:                      {rep['rows_raw']}")
    print(f"Duplicates removed:               {rep['duplicates']['exact_duplicates_removed'] + rep['duplicates']['duplicate_show_ids_removed']}")
    print(f"Excluded (missing/invalid label): "
          f"{rep['target_validation']['missing_labels_excluded'] + rep['target_validation']['unrecognised_labels_excluded']}")
    print(f"Records usable for training:      {rep['rows_cleaned']}")
    print(f"Rating categories:                {rep['imbalance']['n_classes']}")
    print(f"Very rare classes:                {rep['imbalance']['very_rare_classes']}")
    print(f"Raw file unchanged:               {rep['raw_file_unchanged']}")
    print(f"Saved: {config.CLEANED_PATH.relative_to(config.PROJECT_ROOT)}, "
          f"{config.PREPROCESSING_REPORT_MD.relative_to(config.PROJECT_ROOT)}")
