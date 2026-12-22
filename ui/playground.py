"""Section D - Rating prediction playground."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

import config
import evaluation
import predict
from ui import data_access, styles


def _apply_sample(name: str) -> None:
    """Callback: copy a sample record into the form widgets."""
    s = predict.SAMPLE_INPUTS[name]
    st.session_state["pg_type"] = s["type"]
    st.session_state["pg_director"] = s.get("director") or ""
    st.session_state["pg_country"] = [c.strip() for c in (s.get("country") or "").split(",") if c.strip()]
    st.session_state["pg_year"] = int(s["release_year"])
    st.session_state["pg_genres"] = [g.strip() for g in (s.get("listed_in") or "").split(",") if g.strip()]
    st.session_state["pg_date_unknown"] = s.get("date_added") is None
    if s.get("date_added"):
        st.session_state["pg_date"] = dt.date.fromisoformat(s["date_added"])
    st.session_state["pg_dur_unknown"] = s.get("duration") is None
    if s.get("duration") is not None:
        st.session_state["pg_duration"] = int(s["duration"])


def _model_choices() -> dict[str, predict.LoadedModel]:
    choices: dict[str, predict.LoadedModel] = {}
    saved = data_access.load_saved_model()
    if saved is not None:
        choices[f"Saved best model - {saved.name}"] = saved
    experiment = st.session_state.get("experiment")
    if experiment is not None:
        for name, pipe in experiment.fitted.items():
            choices[f"This session - {name}"] = predict.LoadedModel(pipe, {"model_name": name})
    return choices


def render() -> None:
    styles.hero("Rating Prediction Playground",
                "Enter a title's metadata and see which maturity rating the model considers most likely.")
    choices = _model_choices()
    if not choices:
        styles.missing_artifacts_message("A trained model", "python train.py")
        return
    for key, default in {"pg_type": "Movie", "pg_director": "", "pg_country": ["United States"], "pg_year": 2018,
                         "pg_genres": ["Dramas"], "pg_date_unknown": False, "pg_date": dt.date(2020, 1, 1),
                         "pg_dur_unknown": False, "pg_duration": 100}.items():
        st.session_state.setdefault(key, default)

    st.markdown("**Try a sample**")
    cols = st.columns(len(predict.SAMPLE_INPUTS))
    for col, name in zip(cols, predict.SAMPLE_INPUTS):
        col.button(name, on_click=_apply_sample, args=(name,), key=f"sample_{name}", width="stretch")

    model_label = st.selectbox("Model used for prediction", list(choices))
    model = choices[model_label]
    for note in model.warnings:
        st.warning(note)

    left, right = st.columns(2, gap="large")
    with left:
        ctype = st.radio("Content type", config.CONTENT_TYPES, horizontal=True, key="pg_type")
        st.text_input("Director(s)", key="pg_director", placeholder="Leave empty if unknown; separate several with commas")
        st.multiselect("Country / countries", data_access.get_vocabulary("country")[:80], key="pg_country",
                       accept_new_options=True, help="Type to add a country that is not listed.")
        st.multiselect("Genre / category", data_access.get_vocabulary("listed_in"), key="pg_genres",
                       accept_new_options=True)
    with right:
        st.number_input("Release year", 1900, dt.date.today().year + 3, key="pg_year", step=1)
        unit = "minutes" if ctype == "Movie" else "seasons"
        st.checkbox("Duration unknown", key="pg_dur_unknown")
        st.number_input(f"Duration ({unit})", 1, 600, key="pg_duration", step=1,
                        disabled=st.session_state["pg_dur_unknown"])
        st.checkbox("Date added unknown", key="pg_date_unknown")
        st.date_input("Date added to the platform", key="pg_date", min_value=dt.date(2000, 1, 1),
                      max_value=dt.date.today() + dt.timedelta(days=365),
                      disabled=st.session_state["pg_date_unknown"])
        st.caption("The rating itself is never an input: it is what the model predicts.")

    if not st.button("Predict maturity rating", type="primary"):
        return

    record = {
        "type": ctype,
        "director": st.session_state["pg_director"],
        "country": st.session_state["pg_country"],
        "release_year": st.session_state["pg_year"],
        "listed_in": st.session_state["pg_genres"],
        "duration": None if st.session_state["pg_dur_unknown"] else st.session_state["pg_duration"],
        "date_added": None if st.session_state["pg_date_unknown"] else st.session_state["pg_date"],
    }
    try:
        result = predict.predict_rating(model, record, top_k=3)
    except ValueError as err:
        st.error(f"Please check your input: {err}")
        return
    except Exception as err:  # noqa: BLE001 - last-resort guard so the UI never crashes on a bad model
        st.error(f"Prediction failed unexpectedly ({type(err).__name__}): {err}")
        return

    st.divider()
    a, b = st.columns([1, 2], gap="large")
    with a:
        top = result["top_k"][0]
        st.markdown(f'<div class="result-card"><div class="sub">Most likely maturity rating</div>'
                    f'<div class="rating">{result["predicted_rating"]}</div>'
                    f'<div class="sub">{top["probability"]:.1%} estimated probability</div></div>',
                    unsafe_allow_html=True)
        st.caption(f"Model: **{result['model_name']}**")
    with b:
        st.markdown("**Top 3 predicted categories**")
        st.dataframe(pd.DataFrame([{"Rank": i + 1, "Rating": t["rating"], "Probability": f"{t['probability']:.1%}"}
                                   for i, t in enumerate(result["top_k"])]), hide_index=True, width="stretch")
    if result["supports_probabilities"]:
        probs = pd.DataFrame({"rating": list(result["probabilities"]),
                              "probability": list(result["probabilities"].values())})
        fig = evaluation.plot_importance(probs, "probability", "rating",
                                         "Estimated class probabilities (top 8)", top_n=8)
        st.pyplot(fig, clear_figure=True)
    if result["unseen_values"]:
        styles.callout("Values the model has no column for (new or very rare in training) were safely ignored: "
                       + "; ".join(f"{k}: {', '.join(v)}" for k, v in result["unseen_values"].items()), "warn")
    missing = [k for k, v in result["input_used"].items() if v is None]
    if missing:
        styles.callout("Missing inputs filled automatically by the pipeline: " + ", ".join(missing), "warn")
    styles.callout(result["disclaimer"])
