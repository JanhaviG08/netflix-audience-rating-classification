"""Load the saved model and predict the maturity rating of a title from its metadata.

Examples::

    python predict.py --demo
    python predict.py --type Movie --country "India" --release-year 2017 \\
        --genre "Dramas, International Movies" --duration 140 --date-added 2018-05-01

The ``rating`` column is the *target*; supplying it as an input is rejected.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import pickle
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
import preprocessing

logger = logging.getLogger(__name__)

# User-facing keys accepted by the prediction functions (aliases -> raw column)
INPUT_ALIASES = {"genre": "listed_in", "genres": "listed_in", "listed_in": "listed_in"}
ALLOWED_INPUT_KEYS = set(config.FEATURE_COLUMNS) | set(INPUT_ALIASES)

# Ready-made examples for the dashboard's "sample input" buttons and the CLI demo.
SAMPLE_INPUTS: dict[str, dict[str, Any]] = {
    "Kids animated series": {
        "type": "TV Show", "director": None, "country": "United States", "release_year": 2019,
        "listed_in": "Kids' TV", "duration": 2, "date_added": "2020-03-15",
    },
    "Gritty crime drama": {
        "type": "TV Show", "director": None, "country": "United States, United Kingdom", "release_year": 2020,
        "listed_in": "Crime TV Shows, TV Dramas, TV Thrillers", "duration": 3, "date_added": "2021-06-10",
    },
    "Family comedy movie": {
        "type": "Movie", "director": None, "country": "United States", "release_year": 2012,
        "listed_in": "Children & Family Movies, Comedies", "duration": 95, "date_added": "2019-12-01",
    },
    "Bollywood romance": {
        "type": "Movie", "director": "Karan Johar", "country": "India", "release_year": 2016,
        "listed_in": "Dramas, International Movies, Romantic Movies", "duration": 150, "date_added": "2018-05-01",
    },
    "Stand-up special": {
        "type": "Movie", "director": None, "country": "United States", "release_year": 2019,
        "listed_in": "Stand-Up Comedy", "duration": 70, "date_added": "2019-08-20",
    },
    "Horror movie": {
        "type": "Movie", "director": None, "country": "United States", "release_year": 2018,
        "listed_in": "Horror Movies", "duration": 98, "date_added": "2020-10-01",
    },
}


class ModelLoadError(RuntimeError):
    """Raised when the saved model cannot be found or loaded."""


@dataclass
class LoadedModel:
    """A fitted pipeline together with its metadata."""

    pipeline: Any
    metadata: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(self.metadata.get("model_name", type(self.pipeline.named_steps["model"]).__name__))

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.pipeline.classes_]


# ==========================================================================
# Loading
# ==========================================================================
def load_model(model_path: Path | str = config.MODEL_PATH,
               metadata_path: Path | str = config.MODEL_METADATA_PATH) -> LoadedModel:
    """Load the saved pipeline and its metadata, with helpful errors."""
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    if not model_path.exists():
        raise ModelLoadError(f"Saved model not found at '{model_path}'. Run:  python train.py")
    try:
        pipeline = joblib.load(model_path)
    except (ModuleNotFoundError, AttributeError, ImportError, ValueError, EOFError, IndexError,
            KeyError, TypeError, pickle.UnpicklingError) as exc:
        raise ModelLoadError(
            f"Could not load '{model_path.name}' ({exc}). It was probably saved with different library "
            "versions. Re-create it with:  python train.py"
        ) from exc

    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelLoadError(f"Metadata file '{metadata_path.name}' is corrupted: {exc}") from exc

    notes: list[str] = []
    import sklearn
    saved = metadata.get("library_versions", {}).get("scikit-learn")
    if saved and saved != sklearn.__version__:
        notes.append(f"Model was saved with scikit-learn {saved} but {sklearn.__version__} is installed. "
                     "Predictions may fail or differ; run 'python train.py' to rebuild.")
    return LoadedModel(pipeline, metadata, notes)


# ==========================================================================
# Input validation
# ==========================================================================
def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, (list, tuple, set)):
        return len(value) == 0
    return str(value).strip().lower() in config.PLACEHOLDER_VALUES


def _join_list(value: Any) -> str | None:
    """Accept 'a, b' or ['a', 'b'] and return a normalised 'a, b' string."""
    if _is_blank(value):
        return None
    items = value if isinstance(value, (list, tuple, set)) else str(value).split(",")
    cleaned = [str(i).strip() for i in items if str(i).strip()]
    return ", ".join(dict.fromkeys(cleaned)) or None


def build_input_frame(record: Mapping[str, Any]) -> pd.DataFrame:
    """Validate one user record and return a one-row dataframe for the pipeline.

    Missing values are allowed (the pipeline imputes them). Invalid values and
    the forbidden ``rating`` field raise ``ValueError`` with a clear message.
    """
    if not isinstance(record, Mapping):
        raise ValueError("Input must be a mapping of field names to values.")
    keys = {str(k).strip().lower(): v for k, v in record.items()}
    if config.TARGET_COL in keys:
        raise ValueError("'rating' is the prediction target and cannot be supplied as an input.")
    forbidden = [k for k in keys if k in (config.ID_COL, config.TITLE_COL)]
    if forbidden:
        raise ValueError(f"Fields {forbidden} are not model inputs (identifier / free text).")
    unknown = [k for k in keys if k not in ALLOWED_INPUT_KEYS]
    if unknown:
        raise ValueError(f"Unknown input field(s): {unknown}. Allowed: {sorted(config.FEATURE_COLUMNS)}")

    values = {INPUT_ALIASES.get(k, k): v for k, v in keys.items()}

    # --- content type ---------------------------------------------------------
    ctype = None
    if not _is_blank(values.get("type")):
        lookup = {t.lower(): t for t in config.CONTENT_TYPES}
        ctype = lookup.get(str(values["type"]).strip().lower())
        if ctype is None:
            raise ValueError(f"type must be one of {config.CONTENT_TYPES}, got '{values['type']}'.")

    # --- release year ---------------------------------------------------------
    year = None
    if not _is_blank(values.get("release_year")):
        try:
            year_float = float(values["release_year"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"release_year must be a number, got '{values['release_year']}'.") from exc
        if not year_float.is_integer():
            raise ValueError("release_year must be a whole number.")
        year = int(year_float)
        limit = dt.date.today().year + 5
        if not 1888 <= year <= limit:
            raise ValueError(f"release_year must be between 1888 and {limit}, got {year}.")

    # --- duration -------------------------------------------------------------
    duration = None
    raw_dur = values.get("duration")
    if not _is_blank(raw_dur):
        parsed = preprocessing.DURATION_RE.search(str(raw_dur))
        if parsed:  # "90 min" / "2 Seasons"
            number, unit = float(parsed.group(1)), parsed.group(2).lower()
            unit_type = "Movie" if unit == "min" else "TV Show"
            if ctype and ctype != unit_type:
                raise ValueError(f"Duration '{raw_dur}' does not match content type '{ctype}'.")
            ctype = ctype or unit_type
        else:  # bare number -> unit depends on content type
            try:
                number = float(raw_dur)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"duration must be a number or text like '90 min', got '{raw_dur}'.") from exc
            if ctype is None:
                raise ValueError("A numeric duration needs a content type (minutes for Movie, seasons for TV Show).")
            unit_type = ctype
        if number <= 0:
            raise ValueError("duration must be greater than zero.")
        if unit_type == "Movie":
            if number > 600:
                raise ValueError("Movie duration above 600 minutes is not plausible.")
            duration = f"{int(round(number))} min"
        else:
            if number > 60:
                raise ValueError("More than 60 seasons is not plausible.")
            seasons = int(round(number))
            duration = f"{seasons} Season{'s' if seasons != 1 else ''}"

    # --- date added -----------------------------------------------------------
    date_added = None
    if not _is_blank(values.get("date_added")):
        try:
            stamp = pd.to_datetime(values["date_added"], errors="raise")
        except (ValueError, TypeError, pd.errors.ParserError) as exc:
            raise ValueError(f"date_added could not be read as a date: '{values['date_added']}'.") from exc
        if not 1990 <= stamp.year <= dt.date.today().year + 1:
            raise ValueError(f"date_added year {stamp.year} is outside the plausible range.")
        date_added = stamp.strftime("%Y-%m-%d")

    row = {
        "type": ctype,
        "director": _join_list(values.get("director")),
        "country": _join_list(values.get("country")),
        "release_year": year,
        "listed_in": _join_list(values.get("listed_in")),
        "duration": duration,
        "date_added": date_added,
    }
    if all(v is None for v in row.values()):
        raise ValueError("Provide at least one input field.")
    return pd.DataFrame([row], columns=config.FEATURE_COLUMNS)


def find_unseen_values(pipeline: Any, frame: pd.DataFrame) -> dict[str, list[str]]:
    """List directors / countries / genres in the input that the model has no column for.

    These are values never seen in training (or seen fewer than ``min_df`` times).
    The pipeline simply ignores them (all-zero columns), so prediction still works.
    """
    transformers = pipeline.named_steps["preprocess"].named_transformers_
    unseen: dict[str, list[str]] = {}
    for key, column, label in [("director", "director", "director"), ("country", "country", "country"),
                               ("genre", "listed_in", "genre")]:
        vocab = transformers[key].vocabulary_
        text = frame[column].iloc[0]
        tokens = preprocessing.split_multi(text)
        missing = [t for t in tokens if t not in vocab]
        if missing:
            unseen[label] = missing
    return unseen


# ==========================================================================
# Prediction
# ==========================================================================
def predict_rating(model: LoadedModel, record: Mapping[str, Any], top_k: int = 3) -> dict[str, Any]:
    """Predict the maturity rating for one title.

    Returns the predicted label, the full probability distribution (when the
    model supports it), the top-k categories and the model name.
    """
    frame = build_input_frame(record)
    pipeline = model.pipeline
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        predicted = str(pipeline.predict(frame)[0])
        supports_proba = hasattr(pipeline, "predict_proba")
        probs: dict[str, float] = {}
        if supports_proba:
            values = pipeline.predict_proba(frame)[0]
            probs = {str(c): float(p) for c, p in zip(pipeline.classes_, values)}
            probs = dict(sorted(probs.items(), key=lambda kv: kv[1], reverse=True))
    top = [{"rating": r, "probability": p} for r, p in list(probs.items())[:top_k]]
    return {
        "predicted_rating": predicted,
        "probabilities": probs,
        "top_k": top,
        "supports_probabilities": supports_proba,
        "model_name": model.name,
        "unseen_values": find_unseen_values(pipeline, frame),
        "input_used": frame.iloc[0].where(frame.iloc[0].notna(), None).to_dict(),
        "disclaimer": config.DISCLAIMER,
    }


def predict_dataframe(model: LoadedModel, df: pd.DataFrame) -> pd.DataFrame:
    """Predict for many rows. Extra columns (even ``rating``) are ignored, never used."""
    X = df.reindex(columns=config.FEATURE_COLUMNS)
    proba = model.pipeline.predict_proba(X)
    out = pd.DataFrame({
        "predicted_rating": model.pipeline.classes_[proba.argmax(axis=1)],
        "confidence": proba.max(axis=1),
    }, index=df.index)
    return out


# ==========================================================================
# Command line
# ==========================================================================
def _print_result(result: dict[str, Any]) -> None:
    print(f"\nModel: {result['model_name']}")
    print(f"Predicted maturity rating: {result['predicted_rating']}")
    print("Top predictions:")
    for item in result["top_k"]:
        print(f"  {item['rating']:<9} {item['probability']:.1%}")
    if result["unseen_values"]:
        print(f"Values unknown to the model (ignored): {result['unseen_values']}")
    print(f"\n{result['disclaimer']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict a Netflix maturity rating from metadata.")
    parser.add_argument("--demo", action="store_true", help="Run all built-in sample inputs.")
    parser.add_argument("--type", dest="type", help="Movie or 'TV Show'")
    parser.add_argument("--director")
    parser.add_argument("--country", help="One or more countries, comma separated")
    parser.add_argument("--release-year", dest="release_year")
    parser.add_argument("--genre", dest="listed_in", help="One or more genres, comma separated")
    parser.add_argument("--duration", help="Minutes (Movie) or seasons (TV Show), or text like '90 min'")
    parser.add_argument("--date-added", dest="date_added", help="e.g. 2020-05-17")
    args = parser.parse_args(argv)
    try:
        model = load_model()
        for note in model.warnings:
            print(f"[WARNING] {note}")
        if args.demo:
            for name, record in SAMPLE_INPUTS.items():
                print(f"\n=== {name} ===")
                _print_result(predict_rating(model, record))
            return 0
        record = {k: v for k, v in vars(args).items() if k != "demo" and v is not None}
        _print_result(predict_rating(model, record))
    except (ModelLoadError, ValueError) as err:
        print(f"[ERROR] {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
