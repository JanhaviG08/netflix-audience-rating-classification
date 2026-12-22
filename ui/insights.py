"""Section E - Model insights."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
import evaluation
from ui import data_access, styles


def _strengths_and_weaknesses(per_class: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Best and worst classes by F1, ignoring classes with fewer than 10 test samples."""
    usable = per_class[per_class["evaluable"] & (per_class["support"] >= 10)].sort_values("f1", ascending=False)
    return usable.head(3), usable.tail(3).sort_values("f1")


def render() -> None:
    styles.hero("Model Insights",
                "What the best model learned, where it succeeds, where it fails, and how far to trust it.")
    results = data_access.load_model_results()
    report = data_access.load_preprocessing_report()
    if not results or not report:
        styles.missing_artifacts_message("Training results", "python preprocessing.py\npython train.py")
        return
    best = results["best_model"]
    labels = results["labels"]

    st.subheader("1. Model performance")
    st.markdown(f"Best model by cross-validated macro-F1: **{best}**")
    cmp_ = pd.DataFrame(results["models"][best]["cv"]).T
    cmp_.columns = ["CV mean", "CV std"]
    cmp_["Held-out test"] = [results["models"][best]["test"][m] for m in cmp_.index]
    cmp_.index = [evaluation.METRIC_LABELS[m] for m in cmp_.index]
    st.dataframe(cmp_.round(4), width="stretch")
    for note in results.get("notes", []):
        styles.callout(note, "warn")

    st.subheader("2. Confusion matrix")
    pick = st.selectbox("Model", list(results["models"]), index=list(results["models"]).index(best), key="ins_model")
    res = results["models"][pick]
    normalize = st.toggle("Row-normalised", value=True, key="ins_norm")
    st.pyplot(evaluation.plot_confusion_matrix(np.array(res["confusion_matrix"]), labels, normalize, pick),
              clear_figure=True)

    st.subheader("3. Per-class performance")
    per_class = pd.DataFrame(res["per_class"])
    per_class["evaluable"] = per_class["evaluable"].astype(bool)
    st.pyplot(evaluation.plot_per_class(per_class, f"Per-class performance - {pick} (test set)"), clear_figure=True)
    st.dataframe(per_class.rename(columns={"predicted_count": "times predicted"}), hide_index=True, width="stretch")
    good, hard = _strengths_and_weaknesses(per_class)
    if not good.empty:
        styles.callout("Predicted best (F1, classes with >= 10 test titles): "
                       + ", ".join(f"{r.rating} ({r.f1:.2f})" for r in good.itertuples()), "good")
        styles.callout("Hardest to predict: " + ", ".join(f"{r.rating} ({r.f1:.2f})" for r in hard.itertuples()), "warn")
    unsupported = per_class[~per_class["evaluable"]]["rating"].tolist()
    if unsupported:
        st.caption(f"Not evaluable (no examples in the test set): {', '.join(unsupported)}.")
    small = per_class[per_class["evaluable"] & (per_class["support"] < config.VERY_RARE_CLASS_THRESHOLD)]
    if not small.empty:
        st.caption("Scores for classes with fewer than "
                   f"{config.VERY_RARE_CLASS_THRESHOLD} test titles ({', '.join(small['rating'])}) rest on very few "
                   "samples and should not be over-interpreted.")

    st.subheader("4. Feature importance")
    fi = data_access.load_csv(config.FEATURE_IMPORTANCE_CSV)
    perm = data_access.load_csv(config.PERMUTATION_IMPORTANCE_CSV)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if fi is not None:
            st.pyplot(evaluation.plot_importance(fi, "importance", title=f"Model-native importance ({fi['kind'].iloc[0]})"),
                      clear_figure=True)
            grouped = fi.groupby("group")["importance"].sum().sort_values(ascending=False)
            st.caption("Share of the top-40 importance by input group: "
                       + ", ".join(f"{g} {v / grouped.sum():.0%}" for g, v in grouped.items()))
        else:
            st.info(f"{best} does not expose native feature importances. See permutation importance instead.")
    with c2:
        if perm is not None:
            st.pyplot(evaluation.plot_importance(perm, "importance_mean", title="Permutation importance (macro-F1 drop)",
                                                 error_col="importance_std"), clear_figure=True)
            st.caption("Each raw input column is shuffled on the test set; a bigger drop in macro-F1 means the model "
                       "relies on that column more. Values near zero = little effect.")

    st.subheader("5. Class imbalance analysis")
    table = pd.DataFrame(report["target_analysis"])
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.pyplot(evaluation.plot_class_distribution(table), clear_figure=True)
    with right:
        imb = report["imbalance"]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"Imbalance ratio {imb['imbalance_ratio_max_to_min']}:1; always guessing "
                   f"{imb['most_common']['rating']} gives {imb['majority_class_baseline_accuracy']:.1%} accuracy.")
    evaluable = per_class[per_class["evaluable"]]
    if len(evaluable) > 3:
        rho = evaluable[["support", "f1"]].corr(method="spearman").iloc[0, 1]
        st.markdown(f"Correlation between class size and F1 (Spearman): **{rho:.2f}**. "
                    + ("Larger classes tend to be predicted better." if rho > 0.3 else
                       "Class size explains only part of the difference between classes."))

    st.subheader("6. Common misclassification patterns")
    conf = evaluation.top_confusions(np.array(res["confusion_matrix"]), labels, k=12)
    st.dataframe(conf, hide_index=True, width="stretch")
    if not conf.empty:
        top = conf.iloc[0]
        st.markdown(f"The most frequent mistake is **{top.true_rating} predicted as {top.predicted_rating}** "
                    f"({top['count']} titles, {top.share_of_true_class:.0%} of all {top.true_rating} test titles). "
                    "Mistakes mostly happen between neighbouring maturity levels (e.g. TV-14 vs TV-MA, "
                    "TV-PG vs TV-14, R vs TV-MA), which share genres, countries and runtimes.")

    grouped_exp = results.get("grouped_experiment")
    if grouped_exp:
        st.subheader("7. Optional experiment: grouped age categories")
        g_cv, g_test = grouped_exp["cv"]["macro_f1"]["mean"], grouped_exp["test"]
        st.markdown(f"Using the same {grouped_exp['model']} settings on {len(grouped_exp['labels'])} coarse groups "
                    f"-> CV macro-F1 **{g_cv:.3f}**, test accuracy **{g_test['accuracy']:.1%}** "
                    f"(majority baseline {grouped_exp['majority_baseline_accuracy_test']:.1%}).")
        st.caption(grouped_exp["why"] + " " + grouped_exp["caveat"] + " Original labels are untouched; "
                   "this experiment's scores are not comparable with the 14-class scores.")
        st.json({k: v for k, v in grouped_exp["groups"].items()}, expanded=False)

    st.subheader("8. Limitations and interpretation")
    st.markdown(
        "- **Metadata is only a proxy for content.** The model never sees plot, language of dialogue, violence or "
        "nudity, which are what raters actually assess.\n"
        "- **Rare ratings (NC-17, UR, TV-Y7-FV)** have so few titles that they cannot be learned or evaluated reliably.\n"
        "- **Neighbouring ratings overlap** heavily; many mistakes are one level away.\n"
        "- **Accuracy can mislead** on imbalanced data; macro-F1 treats each class equally and is the primary metric.\n"
        "- **Dataset bias:** the catalogue reflects Netflix's library up to the date of the snapshot and its mix of countries.\n"
        "- **Not official:** outputs are estimates, not Netflix classifications.")
    styles.callout(config.DISCLAIMER)
