"""Train, tune, compare and persist the maturity-rating classifiers.

Workflow (this is the story to tell in an interview)
----------------------------------------------------
1. Load the cleaned data and keep only rows with a valid rating label.
2. Make ONE stratified train/test split. The test set is locked away.
3. For every model, build a Pipeline (feature builder -> encoders -> classifier)
   so all learning happens on training folds only (no leakage).
4. Tune Decision Tree / Random Forest (and a small grid for Logistic Regression)
   with cross-validated search that optimises **macro F1**.
5. Re-estimate each tuned model with a *second, independent* cross-validation
   split on the training data. This number is used to choose the best model.
6. Fit the final pipelines on the full training set and score the test set once
   per model for reporting. The test set is never used to choose a model.
7. Save the best pipeline, its metadata, reports and charts.

Usage::

    python train.py                       # all models, with tuning
    python train.py --no-tune             # quick run with default hyper-parameters
    python train.py --models decision_tree random_forest
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import platform
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier

import config
import evaluation
import preprocessing

logger = logging.getLogger(__name__)
ProgressFn = Callable[[float, str], None]

# key -> display name (keys are used on the command line)
MODEL_KEYS = {
    "dummy": "Dummy Baseline",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "gradient_boosting": "Gradient Boosting",
}
DEFAULT_MODELS = list(MODEL_KEYS.values())
BASELINE_NAME = MODEL_KEYS["dummy"]


# ==========================================================================
# Data preparation and splitting
# ==========================================================================
@dataclass
class SplitData:
    """Container for the train/test split."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    labels: list[str]                      # classes ordered by training frequency
    train_only_classes: list[str] = field(default_factory=list)
    meta: pd.DataFrame | None = None       # title / show_id for readable reports


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (features, target) from a cleaned dataframe, dropping unlabeled rows.

    ``rating`` is separated into ``y`` and can never appear in ``X``.
    """
    if config.TARGET_COL not in df.columns:
        raise ValueError(f"Column '{config.TARGET_COL}' not found in data.")
    labeled = df[df[config.TARGET_COL].notna()]
    X = preprocessing.select_feature_columns(labeled)
    y = labeled[config.TARGET_COL].astype(str)
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series,
    test_size: float = config.TEST_SIZE, random_state: int = config.RANDOM_STATE,
    meta: pd.DataFrame | None = None,
) -> SplitData:
    """Stratified train/test split that never silently drops a rating class.

    A class with a single example cannot be stratified (it cannot appear on both
    sides). Such classes are placed entirely in the training set and recorded in
    ``train_only_classes`` so the report can state they were not testable.
    """
    counts = y.value_counts()
    single = counts[counts < 2].index.tolist()
    forced = y.isin(single)
    X_s, y_s = X[~forced], y[~forced]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_s, y_s, test_size=test_size, stratify=y_s, random_state=random_state
    )
    if forced.any():
        X_tr = pd.concat([X_tr, X[forced]])
        y_tr = pd.concat([y_tr, y[forced]])
    labels = y_tr.value_counts().index.tolist()
    return SplitData(X_tr, X_te, y_tr, y_te, labels, single, meta)


# ==========================================================================
# Model definitions
# ==========================================================================
@dataclass
class ModelSpec:
    """Estimator plus (optional) hyper-parameter search definition."""

    estimator: BaseEstimator
    search: str | None = None   # "grid", "random" or None
    params: dict[str, list] | None = None


def get_model_specs(random_state: int = config.RANDOM_STATE) -> dict[str, ModelSpec]:
    """All candidate models and their search spaces (parameter names use the pipeline's
    ``model__`` prefix)."""
    return {
        MODEL_KEYS["dummy"]: ModelSpec(DummyClassifier(strategy="most_frequent")),
        MODEL_KEYS["decision_tree"]: ModelSpec(
            DecisionTreeClassifier(random_state=random_state), "grid",
            {
                "model__max_depth": [5, 10, 20, None],
                "model__min_samples_leaf": [1, 3, 5, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        MODEL_KEYS["random_forest"]: ModelSpec(
            RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1), "random",
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 15, 30],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.3],
                "model__class_weight": [None, "balanced_subsample"],
            },
        ),
        MODEL_KEYS["logistic_regression"]: ModelSpec(
            LogisticRegression(max_iter=2000, random_state=random_state), "grid",
            {"model__C": [0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        MODEL_KEYS["gradient_boosting"]: ModelSpec(
            HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
                l2_regularization=1.0, early_stopping=False, random_state=random_state,
            )
        ),
    }


@contextmanager
def quiet_rare_class_warning():
    """Silence scikit-learn's 'least populated class has only N members' warning.

    The warning is expected here (NC-17, UR and TV-Y7-FV have fewer examples than
    CV folds). It is documented in the report instead of spamming the console.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*least populated class.*", category=UserWarning)
        yield


# ==========================================================================
# Training / tuning / evaluation of one model
# ==========================================================================
def _strip_prefix(params: dict[str, Any]) -> dict[str, Any]:
    return {k.replace("model__", ""): v for k, v in params.items()}


def _summarise_cv(cv_result: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out = {}
    for metric in evaluation.SCORING:
        scores = cv_result[f"test_{metric}"]
        out[metric] = {"mean": float(np.mean(scores)), "std": float(np.std(scores))}
    return out


def train_one_model(
    name: str, spec: ModelSpec, split: SplitData, *, cv_folds: int, tune: bool,
    rf_n_iter: int, random_state: int, n_jobs: int,
) -> tuple[dict[str, Any], Any]:
    """Tune (optionally), cross-validate, fit and test a single model.

    Returns ``(result_dict, fitted_pipeline)``.
    """
    pipeline = preprocessing.build_pipeline(clone(spec.estimator))
    tuning_cv = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)
    eval_cv = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state + 1)
    started = time.perf_counter()
    best_params: dict[str, Any] = {}
    tuning_score = None

    with quiet_rare_class_warning():
        if tune and spec.search and spec.params:
            common = dict(scoring=evaluation.SCORING, refit="macro_f1", cv=tuning_cv,
                          n_jobs=n_jobs, error_score="raise")
            if spec.search == "grid":
                search = GridSearchCV(pipeline, spec.params, **common)
            else:
                search = RandomizedSearchCV(pipeline, spec.params, n_iter=rf_n_iter,
                                            random_state=random_state, **common)
            search.fit(split.X_train, split.y_train)
            fitted = search.best_estimator_
            best_params = _strip_prefix(search.best_params_)
            tuning_score = float(search.best_score_)
            unfitted = clone(fitted)
        else:
            unfitted = pipeline
            fitted = None

        # Independent CV re-estimate used for model selection.
        cv_result = cross_validate(
            clone(unfitted), split.X_train, split.y_train, cv=eval_cv,
            scoring=evaluation.SCORING, n_jobs=n_jobs, error_score="raise",
        )
        if fitted is None:
            fitted = clone(unfitted).fit(split.X_train, split.y_train)
    fit_seconds = time.perf_counter() - started

    y_pred = fitted.predict(split.X_test)
    labels = split.labels
    metrics = evaluation.evaluate_predictions(split.y_test, y_pred, labels)
    per_class = evaluation.per_class_table(split.y_test, y_pred, labels)
    cm = evaluation.confusion_matrix_array(split.y_test, y_pred, labels)

    model = fitted.named_steps["model"]
    result = {
        "name": name,
        "tuned": bool(tune and spec.search),
        "search_type": spec.search if tune else None,
        "best_params": best_params,
        "model_params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                         for k, v in model.get_params().items()},
        "tuning_cv_macro_f1": tuning_score,
        "cv": _summarise_cv(cv_result),
        "test": metrics,
        "per_class": per_class.replace({np.nan: None}).to_dict("records"),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "classification_report": evaluation.classification_report_text(split.y_test, y_pred),
        "fit_seconds": round(fit_seconds, 2),
        "n_features_after_preprocessing": int(len(preprocessing.get_feature_names(fitted))),
    }
    return result, fitted


@dataclass
class ExperimentResult:
    """Everything produced by one training run."""

    results: dict[str, dict[str, Any]]
    fitted: dict[str, Any]
    best_model: str
    split: SplitData
    settings: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    grouped: dict[str, Any] | None = None


def select_best_model(results: dict[str, dict[str, Any]]) -> str:
    """Pick the model with the highest **cross-validated macro F1** (training data only).

    Ties are broken by CV weighted F1, then alphabetically. The test set plays
    no part in this decision.
    """
    if not results:
        raise ValueError("No model results to choose from.")
    return max(
        results,
        key=lambda n: (round(results[n]["cv"]["macro_f1"]["mean"], 10),
                       round(results[n]["cv"]["weighted_f1"]["mean"], 10), n),
    )


def run_experiment(
    split: SplitData, model_names: list[str] | None = None, *,
    cv_folds: int = config.CV_FOLDS, tune: bool = True,
    rf_n_iter: int = config.RF_SEARCH_ITER, random_state: int = config.RANDOM_STATE,
    n_jobs: int = config.N_JOBS, progress: ProgressFn | None = None,
) -> ExperimentResult:
    """Train and compare several models on one split."""
    specs = get_model_specs(random_state)
    model_names = model_names or DEFAULT_MODELS
    unknown = [m for m in model_names if m not in specs]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Choose from {list(specs)}.")
    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2.")
    if split.y_train.nunique() < 2:
        raise ValueError("Training data must contain at least two rating classes.")

    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Any] = {}
    report = progress or (lambda frac, msg: None)
    for i, name in enumerate(model_names):
        report(i / len(model_names), f"Training {name} ({i + 1}/{len(model_names)}) ...")
        logger.info("Training %s", name)
        try:
            results[name], fitted[name] = train_one_model(
                name, specs[name], split, cv_folds=cv_folds, tune=tune,
                rf_n_iter=rf_n_iter, random_state=random_state, n_jobs=n_jobs,
            )
        except ValueError as exc:
            raise RuntimeError(f"Training failed for '{name}': {exc}") from exc
        r = results[name]
        report((i + 1) / len(model_names),
               f"{name}: CV macro-F1 {r['cv']['macro_f1']['mean']:.3f} ({r['fit_seconds']:.0f}s)")

    min_count = int(split.y_train.value_counts().min())
    notes = []
    if min_count < cv_folds:
        rare = split.y_train.value_counts()
        rare = rare[rare < cv_folds].index.tolist()
        notes.append(
            f"Classes {rare} have fewer training examples than the {cv_folds} CV folds, so they "
            "appear in only some validation folds. Fold metrics are averaged over the classes "
            "present in each fold (see evaluation.py)."
        )
    if split.train_only_classes:
        notes.append(f"Classes {split.train_only_classes} have a single example and were kept in "
                     "training only (cannot be stratified or tested).")
    absent = results[next(iter(results))]["test"]["classes_absent_from_truth"]
    if absent:
        notes.append(f"Classes {absent} are absent from the test set; they are excluded from "
                     "test macro averages and shown as 'not evaluable'.")

    best = select_best_model(results)
    settings = {"cv_folds": cv_folds, "tuning_enabled": tune, "rf_search_iterations": rf_n_iter,
                "random_state": random_state, "test_size": config.TEST_SIZE, "n_jobs": n_jobs,
                "selection_metric": "cross-validated macro F1 on the training set"}
    return ExperimentResult(results, fitted, best, split, settings, notes)


# ==========================================================================
# Optional grouped-rating experiment
# ==========================================================================
def group_label(rating: str) -> str:
    """Map an original rating to its experimental group (or 'Other')."""
    for group, members in config.RATING_GROUPS.items():
        if rating in members:
            return group
    return "Other"


def run_grouped_experiment(
    experiment: ExperimentResult, *, random_state: int = config.RANDOM_STATE,
    n_jobs: int = config.N_JOBS,
) -> dict[str, Any]:
    """Re-run the best model's configuration on 5 coarse age groups.

    This is a clearly separate, OPTIONAL experiment. It does not change the
    original labels or the main results; it only shows how much of the
    difficulty comes from distinguishing near-identical ratings (TV-14 vs PG-13).
    """
    split = experiment.split
    yg_train = split.y_train.map(group_label)
    yg_test = split.y_test.map(group_label)
    labels = yg_train.value_counts().index.tolist()
    unfitted = clone(experiment.fitted[experiment.best_model])
    cv = StratifiedKFold(experiment.settings["cv_folds"], shuffle=True, random_state=random_state + 1)
    with quiet_rare_class_warning():
        cv_result = cross_validate(clone(unfitted), split.X_train, yg_train, cv=cv,
                                   scoring=evaluation.SCORING, n_jobs=n_jobs, error_score="raise")
        model = clone(unfitted).fit(split.X_train, yg_train)
    pred = model.predict(split.X_test)
    majority = yg_train.value_counts().idxmax()
    return {
        "model": experiment.best_model,
        "groups": config.RATING_GROUPS,
        "why": ("Ratings within a group carry very similar age guidance (e.g. TV-14 and PG-13), "
                "so confusing them is a smaller mistake. The experiment quantifies how much of the "
                "error comes from those near-neighbour confusions."),
        "caveat": "TV (TV-xx) and film (MPAA) systems are not perfectly equivalent; groups are approximate.",
        "train_group_counts": yg_train.value_counts().to_dict(),
        "cv": _summarise_cv(cv_result),
        "test": evaluation.evaluate_predictions(yg_test, pred, labels),
        "majority_baseline_accuracy_test": float((yg_test == majority).mean()),
        "per_class": evaluation.per_class_table(yg_test, pred, labels).replace({np.nan: None}).to_dict("records"),
        "confusion_matrix": evaluation.confusion_matrix_array(yg_test, pred, labels).tolist(),
        "labels": labels,
    }


# ==========================================================================
# Persistence and reports
# ==========================================================================
def build_comparison_table(results: dict[str, dict[str, Any]], best_model: str) -> pd.DataFrame:
    """One row per model with CV (train) and test metrics."""
    rows = []
    for name, r in results.items():
        row: dict[str, Any] = {"model": name, "tuned": r["tuned"]}
        for metric in evaluation.SCORING:
            row[f"cv_{metric}_mean"] = r["cv"][metric]["mean"]
            row[f"cv_{metric}_std"] = r["cv"][metric]["std"]
        for metric in evaluation.SCORING:
            row[f"test_{metric}"] = r["test"][metric]
        row["fit_seconds"] = r["fit_seconds"]
        row["best_params"] = json.dumps(r["best_params"], default=str)
        row["selected_best"] = name == best_model
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)


def library_versions() -> dict[str, str]:
    """Versions of the libraries needed to load the saved model."""
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__}


def save_model_artifacts(experiment: ExperimentResult, models_dir: Path | str = config.MODELS_DIR,
                         dataset_sha256: str | None = None, model_name: str | None = None) -> tuple[Path, Path]:
    """Save the chosen pipeline (preprocessing + classifier) and a metadata JSON."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    name = model_name or experiment.best_model
    pipeline, res, split = experiment.fitted[name], experiment.results[name], experiment.split
    model_path = models_dir / config.MODEL_PATH.name
    meta_path = models_dir / config.MODEL_METADATA_PATH.name
    joblib.dump(pipeline, model_path, compress=3)

    metadata = {
        "model_name": name,
        "selection_method": experiment.settings["selection_metric"],
        "class_labels": [str(c) for c in pipeline.classes_],
        "feature_columns": config.FEATURE_COLUMNS,
        "excluded_columns": config.FORBIDDEN_FEATURES,
        "model_configuration": {"best_params": res["best_params"], "model_params": res["model_params"],
                                "preprocessing": {"min_df_director": config.MIN_DF_DIRECTOR,
                                                  "min_df_country": config.MIN_DF_COUNTRY,
                                                  "min_df_genre": config.MIN_DF_GENRE}},
        "training_metadata": {
            "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
            "n_train": int(len(split.X_train)), "n_test": int(len(split.X_test)),
            "n_features_after_preprocessing": res["n_features_after_preprocessing"],
            "train_class_counts": split.y_train.value_counts().to_dict(),
            "test_class_counts": split.y_test.value_counts().to_dict(),
            "settings": experiment.settings, "dataset_sha256": dataset_sha256,
            "fit_seconds": res["fit_seconds"],
        },
        "evaluation": {"cross_validation": res["cv"], "test": res["test"]},
        "library_versions": library_versions(),
        "disclaimer": config.DISCLAIMER,
    }
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return model_path, meta_path


def write_reports(experiment: ExperimentResult, reports_dir: Path | str = config.REPORTS_DIR,
                  target_table: pd.DataFrame | None = None) -> None:
    """Write metrics, tables and figures for the whole experiment (all computed, none hard-coded)."""
    reports_dir = Path(reports_dir)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    split, results, best = experiment.split, experiment.results, experiment.best_model
    comparison = build_comparison_table(results, best)
    comparison.to_csv(reports_dir / config.MODEL_COMPARISON_CSV.name, index=False)

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "best_model": best, "selection_rule": experiment.settings["selection_metric"],
        "settings": experiment.settings, "notes": experiment.notes,
        "labels": split.labels, "n_train": len(split.X_train), "n_test": len(split.X_test),
        "train_class_counts": split.y_train.value_counts().to_dict(),
        "test_class_counts": split.y_test.value_counts().to_dict(),
        "models": results, "grouped_experiment": experiment.grouped,
        "library_versions": library_versions(),
    }
    (reports_dir / config.MODEL_RESULTS_PATH.name).write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # --- best-model details ---------------------------------------------------
    pipe, labels = experiment.fitted[best], split.labels
    y_pred = pipe.predict(split.X_test)
    proba = pipe.predict_proba(split.X_test)
    per_class = evaluation.per_class_table(split.y_test, y_pred, labels)
    per_class.to_csv(reports_dir / config.PER_CLASS_CSV.name, index=False)
    (reports_dir / config.CLASSIFICATION_REPORT_TXT.name).write_text(
        f"Model: {best}\n\n" + results[best]["classification_report"], encoding="utf-8")
    cm = np.array(results[best]["confusion_matrix"])
    evaluation.top_confusions(cm, labels, k=15).to_csv(reports_dir / config.MISCLASSIFICATIONS_CSV.name, index=False)

    preds = pd.DataFrame({
        "title": split.meta.loc[split.X_test.index, config.TITLE_COL].to_numpy() if split.meta is not None else "",
        "true_rating": split.y_test.to_numpy(), "predicted_rating": y_pred,
        "confidence": proba.max(axis=1).round(4),
    })
    preds["correct"] = preds["true_rating"] == preds["predicted_rating"]
    preds.to_csv(reports_dir / config.TEST_PREDICTIONS_CSV.name, index=False)

    fi = evaluation.compute_feature_importance(pipe, top_n=40)
    if fi is not None:
        fi.to_csv(reports_dir / config.FEATURE_IMPORTANCE_CSV.name, index=False)
        evaluation.save_figure(evaluation.plot_importance(
            fi, "importance", title=f"Top features - {best} ({fi['kind'].iloc[0]})"),
            figures_dir / "feature_importance.png")
    perm = evaluation.compute_permutation_importance(pipe, split.X_test, split.y_test)
    perm.to_csv(reports_dir / config.PERMUTATION_IMPORTANCE_CSV.name, index=False)
    evaluation.save_figure(evaluation.plot_importance(
        perm, "importance_mean", title="Permutation importance (drop in macro-F1)",
        error_col="importance_std"), figures_dir / "permutation_importance.png")

    # --- figures ----------------------------------------------------------------
    if target_table is not None:
        evaluation.save_figure(evaluation.plot_class_distribution(target_table), figures_dir / "class_distribution.png")
    for metric, fname in [("accuracy", "accuracy_comparison.png"), ("macro_f1", "macro_f1_comparison.png"),
                          ("weighted_f1", "weighted_f1_comparison.png")]:
        evaluation.save_figure(evaluation.plot_metric_comparison(comparison, metric, best_model=best),
                               figures_dir / fname)
    evaluation.save_figure(evaluation.plot_confusion_matrix(cm, labels, True, f"{best} - confusion matrix"),
                           figures_dir / "confusion_matrix_best.png")
    evaluation.save_figure(evaluation.plot_confusion_matrix(cm, labels, False, f"{best} - confusion matrix"),
                           figures_dir / "confusion_matrix_best_counts.png")
    evaluation.save_figure(evaluation.plot_per_class(per_class), figures_dir / "per_class_best.png")

    # Per-model confusion matrices as images too
    for name in results:
        slug = name.lower().replace(" ", "_")
        evaluation.save_figure(
            evaluation.plot_confusion_matrix(np.array(results[name]["confusion_matrix"]), labels, True, name),
            figures_dir / f"confusion_matrix_{slug}.png")

    if experiment.grouped:
        (reports_dir / config.GROUPED_EXPERIMENT_JSON.name).write_text(
            json.dumps(experiment.grouped, indent=2, default=str), encoding="utf-8")


def save_split_csvs(split: SplitData, df: pd.DataFrame, processed_dir: Path | str = config.PROCESSED_DIR) -> None:
    """Write the exact train/test rows to disk so the split can be inspected."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    df.loc[split.y_train.index].to_csv(processed_dir / "train.csv", index=False)
    df.loc[split.y_test.index].to_csv(processed_dir / "test.csv", index=False)


# ==========================================================================
# Command line entry point
# ==========================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Netflix maturity-rating classifiers.")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_KEYS), default=list(MODEL_KEYS),
                        help="Models to train (default: all).")
    parser.add_argument("--cv-folds", type=int, default=config.CV_FOLDS)
    parser.add_argument("--no-tune", action="store_true", help="Skip hyper-parameter search (faster).")
    parser.add_argument("--rf-iter", type=int, default=config.RF_SEARCH_ITER,
                        help="Random-search iterations for Random Forest.")
    parser.add_argument("--skip-grouped", action="store_true", help="Skip the optional grouped-rating experiment.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    try:
        cleaned, prep_report = preprocessing.run_preprocessing()
        X, y = prepare_data(cleaned)
        split = split_data(X, y, meta=cleaned)
        print(f"Train rows: {len(split.X_train)} | Test rows: {len(split.X_test)} | Classes: {len(split.labels)}")

        def show(frac: float, msg: str) -> None:
            print(f"[{frac:5.0%}] {msg}", flush=True)

        names = [MODEL_KEYS[k] for k in args.models]
        experiment = run_experiment(split, names, cv_folds=args.cv_folds, tune=not args.no_tune,
                                    rf_n_iter=args.rf_iter, progress=show)
        if not args.skip_grouped:
            experiment.grouped = run_grouped_experiment(experiment)

        save_split_csvs(split, cleaned)
        table = pd.DataFrame(prep_report["target_analysis"])
        write_reports(experiment, target_table=table)
        model_path, meta_path = save_model_artifacts(experiment, dataset_sha256=prep_report["raw_file_sha256"])
    except (FileNotFoundError, preprocessing.DatasetError, RuntimeError, ValueError) as err:
        raise SystemExit(f"[ERROR] {err}")

    comparison = build_comparison_table(experiment.results, experiment.best_model)
    show_cols = ["model", "cv_accuracy_mean", "cv_macro_f1_mean", "cv_weighted_f1_mean",
                 "test_accuracy", "test_macro_f1", "test_weighted_f1"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n" + comparison[show_cols].round(4).to_string(index=False))
    print(f"\nBest model (highest CV macro-F1): {experiment.best_model}")
    for note in experiment.notes:
        print(f"NOTE: {note}")
    print(f"Saved model:    {model_path}\nSaved metadata: {meta_path}\nReports in:     {config.REPORTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
