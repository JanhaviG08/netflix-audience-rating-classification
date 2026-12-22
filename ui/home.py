"""Section A - Home dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
import evaluation
from ui import data_access, styles


def render() -> None:
    styles.hero(
        "Netflix Audience Rating Classification",
        "A multiclass machine-learning system that predicts a title's maturity rating "
        "(TV-MA, TV-14, PG-13, ...) from its metadata. Maturity ratings describe content "
        "suitability - not viewer scores or popularity.",
    )
    report = data_access.load_preprocessing_report()
    results = data_access.load_model_results()
    if report is None:
        styles.missing_artifacts_message("Preprocessing report", "python preprocessing.py")
        return

    imb = report["imbalance"]
    n_train = results["n_train"] if results else None
    cols = st.columns(4)
    with cols[0]:
        styles.metric_card("Total dataset records", f"{report['rows_raw']:,}", "rows in the original CSV")
    with cols[1]:
        styles.metric_card("Records used for training",
                           f"{n_train:,}" if n_train else "-",
                           f"of {report['rows_cleaned']:,} labelled rows (rest = held-out test)" if n_train
                           else "run python train.py")
    with cols[2]:
        styles.metric_card("Rating categories", imb["n_classes"], "unique labels, none merged")
    with cols[3]:
        mc = imb["most_common"]
        styles.metric_card("Most common rating", mc["rating"], f"{mc['count']:,} titles ({mc['percent']:.1f}%)")

    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Rating class distribution")
        table = pd.DataFrame(report["target_analysis"])
        st.pyplot(evaluation.plot_class_distribution(table), clear_figure=True, width="stretch")
        st.caption(f"Log scale. Imbalance ratio {imb['imbalance_ratio_max_to_min']}:1. "
                   f"Very rare classes (< {imb['very_rare_threshold']} titles): "
                   f"{', '.join(imb['very_rare_classes']) or 'none'}.")
    with right:
        st.subheader("Best model")
        if results:
            best = results["best_model"]
            res = results["models"][best]
            styles.metric_card("Selected by cross-validation", best,
                               f"CV macro-F1 {res['cv']['macro_f1']['mean']:.3f} "
                               f"+/- {res['cv']['macro_f1']['std']:.3f}")
            st.write("")
            c1, c2 = st.columns(2)
            c1.metric("CV accuracy", f"{res['cv']['accuracy']['mean']:.1%}")
            c2.metric("CV weighted F1", f"{res['cv']['weighted_f1']['mean']:.3f}")
            c3, c4 = st.columns(2)
            c3.metric("Test accuracy", f"{res['test']['accuracy']:.1%}")
            c4.metric("Test macro-F1", f"{res['test']['macro_f1']:.3f}")
            baseline = imb["majority_class_baseline_accuracy"]
            styles.callout(
                f"Selection rule: highest cross-validated macro-F1 on the training data. The test set was "
                f"not used to choose. Always predicting the majority class would score {baseline:.1%} accuracy.")
        else:
            styles.missing_artifacts_message("Trained model results", "python train.py")

    st.subheader("Missing-value summary")
    miss = pd.DataFrame({
        "column": config.RAW_COLUMNS,
        "placeholder / empty cells (raw)": [report["placeholder_counts_raw"].get(c, 0) for c in config.RAW_COLUMNS],
        "missing after cleaning": [report["missing_values_after_cleaning"].get(c, 0) for c in config.RAW_COLUMNS],
        "% missing": [report["missing_percent_after_cleaning"].get(c, 0) for c in config.RAW_COLUMNS],
    })
    st.dataframe(miss, hide_index=True, width="stretch")
    dup = report["duplicates"]
    tv = report["target_validation"]
    st.caption(
        f"Duplicates removed: {dup['exact_duplicates_removed'] + dup['duplicate_show_ids_removed']} - "
        f"records excluded for a missing/invalid rating label: "
        f"{tv['missing_labels_excluded'] + tv['unrecognised_labels_excluded']}. "
        "'Not Given' is treated as missing, not as a category.")
    styles.callout(config.DISCLAIMER)
