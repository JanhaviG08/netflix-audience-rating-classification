"""Section C - Model training & comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
import evaluation
import preprocessing
import train
from ui import data_access, styles

SESSION_KEY = "experiment"


def render_results(results: dict, best: str, labels: list[str], source: str) -> None:
    """Show comparison tables, charts, confusion matrices and reports for a results dict."""
    comparison = train.build_comparison_table(results, best)
    styles.callout(f"{source}. Best model = highest cross-validated macro-F1 on the training data: **{best}**. "
                   "Test-set numbers are reported for transparency but never used to choose.", "good")

    st.subheader("Model comparison")
    shown = comparison.copy()
    shown["CV macro-F1"] = shown.apply(lambda r: f"{r['cv_macro_f1_mean']:.3f} +/- {r['cv_macro_f1_std']:.3f}", axis=1)
    shown["CV accuracy"] = shown["cv_accuracy_mean"].map("{:.3f}".format)
    table = shown[["model", "tuned", "CV accuracy", "CV macro-F1", "cv_weighted_f1_mean",
                   "test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1",
                   "test_weighted_f1", "fit_seconds", "selected_best"]].rename(columns={
        "cv_weighted_f1_mean": "CV weighted F1", "test_accuracy": "Test accuracy",
        "test_macro_precision": "Test macro precision", "test_macro_recall": "Test macro recall",
        "test_macro_f1": "Test macro F1", "test_weighted_f1": "Test weighted F1",
        "fit_seconds": "Time (s)", "selected_best": "Best (CV)"})
    st.dataframe(table, hide_index=True, width="stretch")

    c1, c2, c3 = st.columns(3)
    for col, metric in zip((c1, c2, c3), ("accuracy", "macro_f1", "weighted_f1")):
        with col:
            st.pyplot(evaluation.plot_metric_comparison(comparison, metric, best_model=best), clear_figure=True)
    st.caption("Accuracy alone is misleading here: always predicting the most common class already "
               "scores well on accuracy but its macro-F1 is near zero.")

    with st.expander("Best hyper-parameters found"):
        for name, r in results.items():
            st.markdown(f"**{name}** - " + (f"`{r['best_params']}`" if r["best_params"] else "default parameters"))

    st.subheader("Confusion matrix and classification report")
    pick = st.selectbox("Model", list(results), index=list(results).index(best), key=f"cm_{source}")
    res = results[pick]
    left, right = st.columns([3, 2], gap="large")
    with left:
        normalize = st.toggle("Row-normalised (recall per true class)", value=True, key=f"norm_{source}")
        st.pyplot(evaluation.plot_confusion_matrix(np.array(res["confusion_matrix"]), labels, normalize, pick),
                  clear_figure=True)
    with right:
        st.markdown("**Classification report (test set)**")
        st.code(res["classification_report"], language="text")


def _run_training(models: list[str], tune: bool, cv_folds: int, rf_iter: int) -> None:
    split = data_access.get_split()
    bar = st.progress(0.0, text="Starting ...")

    def progress(frac: float, msg: str) -> None:
        bar.progress(min(max(frac, 0.0), 1.0), text=msg)

    try:
        experiment = train.run_experiment(split, models, cv_folds=cv_folds, tune=tune,
                                          rf_n_iter=rf_iter, progress=progress)
    except (RuntimeError, ValueError) as err:
        bar.empty()
        st.error(f"Training stopped: {err}")
        return
    bar.progress(1.0, text="Done")
    st.session_state[SESSION_KEY] = experiment
    st.success(f"Trained {len(models)} model(s). Best by CV macro-F1: {experiment.best_model}")


def render() -> None:
    styles.hero("Model Training & Comparison",
                "Train several classifiers, tune hyper-parameters, and compare them fairly with cross-validation.")
    specs = train.get_model_specs()
    with st.form("train_form"):
        models = st.multiselect("Algorithms", list(specs), default=list(specs),
                                help="Gradient Boosting and Random Forest are the slowest.")
        c1, c2, c3 = st.columns(3)
        tune = c1.checkbox("Tune hyper-parameters", value=True,
                           help="Decision Tree: grid search. Random Forest: random search. Logistic Regression: small grid.")
        cv_folds = c2.slider("Cross-validation folds", 3, 10, config.CV_FOLDS)
        rf_iter = c3.slider("Random-forest search iterations", 2, 20, 4,
                            help="Each iteration is trained once per fold. Higher = slower but may find a better forest.")
        go = st.form_submit_button("Train selected models", type="primary")
    st.caption(f"Stratified split: {int((1 - config.TEST_SIZE) * 100)}% train / {int(config.TEST_SIZE * 100)}% test, "
               f"random_state={config.RANDOM_STATE}. Scoring metric for tuning and selection: macro-F1. "
               "Full tuning with all models can take several minutes on a laptop.")

    if go:
        if not models:
            st.error("Select at least one algorithm.")
        else:
            _run_training(models, tune, cv_folds, rf_iter)

    experiment = st.session_state.get(SESSION_KEY)
    if experiment is not None:
        render_results(experiment.results, experiment.best_model, experiment.split.labels,
                       "Results of the run you just trained (kept in memory while this tab is open)")
        st.write("")
        if st.button("Save this run's best model as the active model"):
            try:
                cleaned = data_access.load_cleaned()
                report = data_access.load_preprocessing_report() or {}
                target_table = pd.DataFrame(report["target_analysis"]) if report else None
                train.write_reports(experiment, target_table=target_table)
                train.save_model_artifacts(experiment, dataset_sha256=report.get("raw_file_sha256"))
                data_access.clear_caches()
                st.success("Saved. Home, Insights and the Playground now use this model.")
            except (OSError, ValueError, KeyError) as err:
                st.error(f"Could not save the model: {err}")
        return

    saved = data_access.load_model_results()
    if saved:
        render_results(saved["models"], saved["best_model"], saved["labels"],
                       f"Showing results saved by the last `python train.py` run ({saved['generated_at']})")
    else:
        styles.missing_artifacts_message("Saved training results", "python train.py")
