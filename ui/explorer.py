"""Section B - Data explorer."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
import evaluation
import preprocessing
from ui import data_access, styles


def _contains_any(series: pd.Series, wanted: list[str]) -> pd.Series:
    """True where a comma-separated cell contains at least one wanted token."""
    wanted_set = set(wanted)
    return series.map(lambda v: bool(wanted_set.intersection(preprocessing.split_multi(v))))


def render() -> None:
    styles.hero("Data Explorer", "Search, filter and profile the cleaned dataset.")
    df = data_access.load_cleaned()

    with st.sidebar.expander("Explorer filters", expanded=True):
        query = st.text_input("Search title / director", placeholder="e.g. Mike Flanagan")
        types = st.multiselect("Content type", config.CONTENT_TYPES)
        countries = st.multiselect("Country", data_access.get_vocabulary("country")[:60])
        genres = st.multiselect("Genre", data_access.get_vocabulary("listed_in"))
        y_min, y_max = int(df["release_year"].min()), int(df["release_year"].max())
        years = st.slider("Release year", y_min, y_max, (y_min, y_max))

    mask = df["release_year"].between(*years)
    if types:
        mask &= df["type"].isin(types)
    if countries:
        mask &= _contains_any(df["country"], countries)
    if genres:
        mask &= _contains_any(df["listed_in"], genres)
    if query.strip():
        q = query.strip().lower()
        mask &= (df["title"].fillna("").str.lower().str.contains(q, regex=False)
                 | df["director"].fillna("").str.lower().str.contains(q, regex=False))
    view = df[mask]

    c1, c2, c3 = st.columns(3)
    with c1:
        styles.metric_card("Matching records", f"{len(view):,}", f"of {len(df):,}")
    with c2:
        styles.metric_card("Rating categories in view", view[config.TARGET_COL].nunique())
    with c3:
        styles.metric_card("Movies / TV shows",
                           f"{(view['type'] == 'Movie').sum():,} / {(view['type'] == 'TV Show').sum():,}")
    if view.empty:
        st.info("No records match the current filters. Relax a filter to see data.")
        return

    tab_data, tab_dist, tab_missing, tab_stats = st.tabs(
        ["Dataset preview", "Rating distribution", "Missing values", "Summary statistics"])
    with tab_data:
        st.dataframe(view.head(500), hide_index=True, width="stretch")
        st.caption("Showing at most the first 500 matching rows.")
        st.download_button("Download filtered rows (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="filtered_netflix_titles.csv", mime="text/csv")
    with tab_dist:
        table = preprocessing.analyze_target(view[config.TARGET_COL])
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.pyplot(evaluation.plot_class_distribution(table), clear_figure=True, width="stretch")
        with right:
            st.markdown("**Rating category frequency table**")
            st.dataframe(table.rename(columns={"count": "titles", "percent": "% of view"}),
                         hide_index=True, width="stretch")
    with tab_missing:
        miss = pd.DataFrame({"missing": view.isna().sum(), "% missing": (view.isna().mean() * 100).round(2)})
        st.dataframe(miss, width="stretch")
        st.caption("'Not Given' placeholders were converted to missing values during cleaning.")
    with tab_stats:
        st.markdown("**Numeric columns**")
        st.dataframe(view[["release_year"]].describe().T, width="stretch")
        st.markdown("**Categorical columns**")
        cat = view[["type", "director", "country", "date_added", "rating", "duration", "listed_in"]].describe().T
        st.dataframe(cat.astype(str), width="stretch")
