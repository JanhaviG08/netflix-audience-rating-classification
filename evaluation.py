"""Metrics, scorers, plots and importance measures for multiclass evaluation.

Key design decision - **how absent classes are handled**
--------------------------------------------------------
With 14 classes and a few classes that have only 3-6 examples, a test set or a
cross-validation fold can contain *zero* examples of a class. For such a class
recall and F1 are undefined (0/0). Treating them as 0 would unfairly drag the
macro average down; treating them as 1 would inflate it.

This module therefore computes every macro / weighted average **only over
classes that actually occur in the true labels of the data being scored**
("evaluable" classes). Classes with no true examples are listed separately and
shown as "not evaluable" in per-class tables. ``zero_division=0`` is passed
everywhere so scikit-learn emits no misleading warnings: a class that has true
examples but is never predicted gets precision 0, which is the honest value.
"""
from __future__ import annotations

from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # headless backend; Streamlit/pytest/CLI all work
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

import config
import preprocessing

# --------------------------------------------------------------------------
# Scorers (used inside GridSearchCV / cross_validate)
# --------------------------------------------------------------------------
def _present(y_true: Sequence[str]) -> np.ndarray:
    return np.unique(np.asarray(y_true))


def macro_f1(y_true, y_pred) -> float:
    """Macro F1 over classes present in ``y_true``."""
    return f1_score(y_true, y_pred, labels=_present(y_true), average="macro", zero_division=0)


def weighted_f1(y_true, y_pred) -> float:
    """Support-weighted F1 over classes present in ``y_true``."""
    return f1_score(y_true, y_pred, labels=_present(y_true), average="weighted", zero_division=0)


def macro_precision(y_true, y_pred) -> float:
    return precision_score(y_true, y_pred, labels=_present(y_true), average="macro", zero_division=0)


def macro_recall(y_true, y_pred) -> float:
    return recall_score(y_true, y_pred, labels=_present(y_true), average="macro", zero_division=0)


SCORING = {
    "accuracy": make_scorer(accuracy_score),
    "macro_f1": make_scorer(macro_f1),
    "weighted_f1": make_scorer(weighted_f1),
    "macro_precision": make_scorer(macro_precision),
    "macro_recall": make_scorer(macro_recall),
}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro F1",
    "weighted_f1": "Weighted F1",
}


# --------------------------------------------------------------------------
# Metric computation
# --------------------------------------------------------------------------
def evaluate_predictions(y_true, y_pred, labels: Sequence[str]) -> dict[str, Any]:
    """Return all headline metrics for one set of predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty predictions.")
    present = set(y_true.tolist())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_precision(y_true, y_pred)),
        "macro_recall": float(macro_recall(y_true, y_pred)),
        "macro_f1": float(macro_f1(y_true, y_pred)),
        "weighted_f1": float(weighted_f1(y_true, y_pred)),
        "n_samples": int(len(y_true)),
        "n_classes_evaluated": len(present),
        "classes_absent_from_truth": [c for c in labels if c not in present],
    }


def per_class_table(y_true, y_pred, labels: Sequence[str]) -> pd.DataFrame:
    """Precision / recall / F1 / support for every label.

    Classes with no true examples (support = 0) get NaN recall and F1 and
    ``evaluable = False`` instead of a misleading 0 or 1.
    """
    labels = list(labels)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    predicted = pd.Series(np.asarray(y_pred)).value_counts().reindex(labels, fill_value=0).to_numpy()
    table = pd.DataFrame({
        "rating": labels, "precision": p, "recall": r, "f1": f,
        "support": s, "predicted_count": predicted,
    })
    table["evaluable"] = table["support"] > 0
    table.loc[~table["evaluable"], ["recall", "f1"]] = np.nan
    return table


def classification_report_text(y_true, y_pred) -> str:
    """sklearn classification report restricted to classes present in ``y_true``."""
    present = sorted(_present(y_true))
    text = classification_report(y_true, y_pred, labels=present, zero_division=0, digits=3)
    all_pred = set(np.asarray(y_pred).tolist())
    absent = sorted(all_pred - set(present))
    if absent:
        text += (
            "\nNote: the model also predicted classes that have no true examples in "
            f"this data: {absent}. These count as errors for the true classes but "
            "have no row above because their recall/F1 are undefined."
        )
    return text


def confusion_matrix_array(y_true, y_pred, labels: Sequence[str]) -> np.ndarray:
    """Confusion matrix with rows = true label, columns = predicted label."""
    return confusion_matrix(y_true, y_pred, labels=list(labels))


def top_confusions(cm: np.ndarray, labels: Sequence[str], k: int = 10) -> pd.DataFrame:
    """Most frequent off-diagonal cells (true -> predicted mistakes)."""
    rows = []
    totals = cm.sum(axis=1)
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and cm[i, j] > 0:
                rows.append({
                    "true_rating": true_label, "predicted_rating": pred_label,
                    "count": int(cm[i, j]),
                    "share_of_true_class": round(float(cm[i, j] / totals[i]), 3),
                })
    out = pd.DataFrame(rows, columns=["true_rating", "predicted_rating", "count", "share_of_true_class"])
    return out.sort_values("count", ascending=False).head(k).reset_index(drop=True)


# --------------------------------------------------------------------------
# Feature / permutation importance
# --------------------------------------------------------------------------
def compute_feature_importance(pipeline, top_n: int = 25) -> pd.DataFrame | None:
    """Model-native importances (trees) or mean |coefficient| (linear), else None."""
    model = pipeline.named_steps["model"]
    names = preprocessing.get_feature_names(pipeline)
    if hasattr(model, "feature_importances_"):
        values, kind = np.asarray(model.feature_importances_), "impurity importance"
    elif hasattr(model, "coef_"):
        values, kind = np.abs(np.asarray(model.coef_)).mean(axis=0), "mean |coefficient|"
    else:
        return None
    if len(values) != len(names):
        return None
    table = pd.DataFrame({
        "feature": names, "importance": values,
        "group": [preprocessing.feature_group(n) for n in names], "kind": kind,
    })
    return table.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def compute_permutation_importance(
    pipeline, X: pd.DataFrame, y, n_repeats: int = 5, random_state: int = config.RANDOM_STATE
) -> pd.DataFrame:
    """Permutation importance on the **raw input columns** (type, director, ...).

    Each raw column is shuffled and the drop in macro-F1 is measured. Working
    at raw-column level avoids listing hundreds of one-hot columns and is
    model-agnostic. Run on held-out data for insight only (never for selection).
    """
    result = permutation_importance(
        pipeline, X, y, scoring=SCORING["macro_f1"], n_repeats=n_repeats,
        random_state=random_state, n_jobs=1,
    )
    table = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Plotting (dark theme, returns matplotlib Figures)
# --------------------------------------------------------------------------
PALETTE = {
    "bg": "#0B1020", "panel": "#131A2E", "text": "#E5E7EB", "muted": "#94A3B8",
    "accent": "#8B5CF6", "accent2": "#22D3EE", "good": "#34D399", "warn": "#FBBF24", "bad": "#F87171",
}


def apply_dark_style() -> None:
    """Apply one consistent dark matplotlib style for every chart."""
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"], "axes.facecolor": PALETTE["panel"],
        "axes.edgecolor": "#2A3552", "axes.labelcolor": PALETTE["text"],
        "text.color": PALETTE["text"], "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"], "grid.color": "#222C48",
        "axes.grid": True, "grid.alpha": 0.5, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold",
        "axes.titlesize": 12, "savefig.facecolor": PALETTE["bg"],
    })


def plot_class_distribution(table: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart of rating frequencies (log scale shows rare classes)."""
    apply_dark_style()
    table = table.sort_values("count")
    colors = table["rarity"].map({
        "adequate": PALETTE["accent"], "rare": PALETTE["warn"], "very rare": PALETTE["bad"]
    }).fillna(PALETTE["accent"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(table["rating"], table["count"], color=colors)
    ax.set_xscale("log")
    for y, (c, p) in enumerate(zip(table["count"], table["percent"])):
        ax.text(c * 1.05, y, f"{c} ({p:.1f}%)", va="center", fontsize=8, color=PALETTE["text"])
    ax.set_xlabel("Number of titles (log scale)")
    ax.set_title("Rating class distribution")
    ax.set_xlim(right=table["count"].max() * 4)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_metric_comparison(comparison: pd.DataFrame, metric: str, title: str | None = None,
                           best_model: str | None = None) -> plt.Figure:
    """Bar chart comparing one metric across models (CV mean with std error bars + test)."""
    apply_dark_style()
    models = comparison["model"].tolist()
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cv_col, sd_col, test_col = f"cv_{metric}_mean", f"cv_{metric}_std", f"test_{metric}"
    width = 0.38
    if cv_col in comparison:
        colors = [PALETTE["good"] if m == best_model else PALETTE["accent"] for m in models]
        ax.bar(x - width / 2, comparison[cv_col], width, yerr=comparison.get(sd_col),
               color=colors, capsize=3, label="Cross-validation (train)")
    if test_col in comparison:
        ax.bar(x + width / 2, comparison[test_col], width, color=PALETTE["accent2"], label="Held-out test")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(title or f"{METRIC_LABELS.get(metric, metric)} by model")
    ax.legend(facecolor=PALETTE["panel"], edgecolor="#2A3552", fontsize=8)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str], normalize: bool = True,
                          title: str = "Confusion matrix") -> plt.Figure:
    """Heat-map confusion matrix. Normalised rows show recall per true class."""
    apply_dark_style()
    cm = np.asarray(cm, dtype=float)
    shown = cm.copy()
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        shown = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6.5, n * 0.62), max(5.5, n * 0.55)))
    im = ax.imshow(shown, cmap="magma", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=60, ha="right"); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted rating"); ax.set_ylabel("True rating")
    ax.set_title(title + (" (row-normalised)" if normalize else " (counts)"))
    ax.grid(False)
    threshold = shown.max() / 2 if shown.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                text = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7,
                        color="black" if shown[i, j] > threshold else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_per_class(table: pd.DataFrame, title: str = "Per-class performance (test set)") -> plt.Figure:
    """Grouped bars of precision / recall / F1 for each rating class."""
    apply_dark_style()
    data = table[table["evaluable"]].copy()
    data = data.sort_values("support", ascending=False)
    x = np.arange(len(data))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x - w, data["precision"], w, label="Precision", color=PALETTE["accent"])
    ax.bar(x, data["recall"], w, label="Recall", color=PALETTE["accent2"])
    ax.bar(x + w, data["f1"], w, label="F1", color=PALETTE["good"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}\n(n={int(s)})" for r, s in zip(data["rating"], data["support"])], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(facecolor=PALETTE["panel"], edgecolor="#2A3552", fontsize=8, ncol=3)
    fig.tight_layout()
    return fig


def plot_importance(table: pd.DataFrame, value_col: str, label_col: str = "feature",
                    title: str = "Feature importance", top_n: int = 15,
                    error_col: str | None = None) -> plt.Figure:
    """Horizontal bar chart of the most important features."""
    apply_dark_style()
    data = table.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(data) + 1)))
    ax.barh(data[label_col], data[value_col], xerr=data[error_col] if error_col else None,
            color=PALETTE["accent"], ecolor=PALETTE["muted"])
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, path) -> None:
    """Save and close a figure."""
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
