"""Streamlit entry point.  Run with:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

import config
from ui import data_access, explorer, home, insights, playground, styles, training

PAGES = {
    "Home Dashboard": home.render,
    "Data Explorer": explorer.render,
    "Model Training & Comparison": training.render,
    "Rating Prediction Playground": playground.render,
    "Model Insights": insights.render,
}


def main() -> None:
    st.set_page_config(page_title="Audience Rating Classifier", page_icon="🎬", layout="wide",
                       initial_sidebar_state="expanded")
    styles.inject_css()
    with st.sidebar:
        st.markdown("### 🎬 Audience Rating Classifier")
        st.caption("Maturity-rating prediction from title metadata")
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
        st.divider()
        saved = data_access.load_model_metadata()
        if saved:
            st.caption(f"Active model: **{saved['model_name']}**")
        st.caption(config.DISCLAIMER)
    try:
        PAGES[page]()
    except FileNotFoundError as err:
        st.error(f"A required file is missing: {err}")
    except (KeyError, ValueError) as err:
        st.error(f"Could not display this page ({type(err).__name__}: {err}). "
                 "If you changed the data or code, re-run `python preprocessing.py` and `python train.py`.")


main()
