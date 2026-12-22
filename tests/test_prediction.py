"""Multiclass prediction, probabilities and input validation."""
import numpy as np
import pandas as pd
import pytest

import predict

GOOD = {"type": "Movie", "director": "Dir A", "country": "United States", "release_year": 2015,
        "listed_in": "Dramas, Thrillers", "duration": 100, "date_added": "2018-05-01"}


def test_prediction_is_a_known_class(loaded_model):
    out = predict.predict_rating(loaded_model, GOOD)
    assert out["predicted_rating"] in loaded_model.classes
    assert out["model_name"] == loaded_model.name


def test_probabilities_sum_to_one_and_are_sorted(loaded_model):
    out = predict.predict_rating(loaded_model, GOOD)
    probs = list(out["probabilities"].values())
    assert len(probs) == len(loaded_model.classes) > 2           # genuinely multiclass
    assert pytest.approx(sum(probs), abs=1e-9) == 1.0
    assert probs == sorted(probs, reverse=True)
    assert out["predicted_rating"] == next(iter(out["probabilities"]))


def test_top3_has_three_distinct_ratings(loaded_model):
    top = predict.predict_rating(loaded_model, GOOD, top_k=3)["top_k"]
    assert len(top) == 3 and len({t["rating"] for t in top}) == 3
    assert top[0]["probability"] >= top[1]["probability"] >= top[2]["probability"]


def test_obvious_kids_show_is_predicted_as_kids(loaded_model):
    rec = {"type": "TV Show", "country": "United States", "listed_in": "Kids' TV", "duration": 2,
           "release_year": 2015, "date_added": "2016-01-01"}
    assert predict.predict_rating(loaded_model, rec)["predicted_rating"] == "TV-Y"


def test_incomplete_input_is_accepted(loaded_model):
    out = predict.predict_rating(loaded_model, {"type": "Movie"})
    assert out["predicted_rating"] in loaded_model.classes
    assert "director" in [k for k, v in out["input_used"].items() if v is None]


def test_unseen_values_are_reported_not_fatal(loaded_model):
    rec = {**GOOD, "director": "Brand New Person", "country": "Atlantis", "listed_in": "Underwater Opera"}
    out = predict.predict_rating(loaded_model, rec)
    assert set(out["unseen_values"]) == {"director", "country", "genre"}
    assert out["predicted_rating"] in loaded_model.classes


def test_list_inputs_and_aliases(loaded_model):
    rec = {"type": "movie", "country": ["United States", "Canada"], "genres": ["Comedies"], "duration": "95 min"}
    frame = predict.build_input_frame(rec)
    assert frame.loc[0, "country"] == "United States, Canada" and frame.loc[0, "type"] == "Movie"
    assert frame.loc[0, "listed_in"] == "Comedies" and frame.loc[0, "duration"] == "95 min"


def test_numeric_duration_uses_type_unit():
    assert predict.build_input_frame({"type": "TV Show", "duration": 1}).loc[0, "duration"] == "1 Season"
    assert predict.build_input_frame({"type": "TV Show", "duration": 3}).loc[0, "duration"] == "3 Seasons"
    assert predict.build_input_frame({"type": "Movie", "duration": 88}).loc[0, "duration"] == "88 min"


@pytest.mark.parametrize("bad,match", [
    ({"rating": "R", "type": "Movie"}, "target"),
    ({"type": "Podcast"}, "type must be"),
    ({"type": "Movie", "release_year": "abc"}, "release_year"),
    ({"type": "Movie", "release_year": 1500}, "between"),
    ({"type": "Movie", "release_year": 2000.5}, "whole number"),
    ({"type": "Movie", "duration": -5}, "greater than zero"),
    ({"type": "Movie", "duration": 5000}, "plausible"),
    ({"type": "TV Show", "duration": 200}, "plausible"),
    ({"duration": 90}, "needs a content type"),
    ({"type": "Movie", "duration": "2 Seasons"}, "does not match"),
    ({"type": "Movie", "date_added": "never"}, "date_added"),
    ({"type": "Movie", "date_added": "1950-01-01"}, "plausible range"),
    ({"type": "Movie", "colour": "blue"}, "Unknown input"),
    ({"title": "Secret Title"}, "not model inputs"),
    ({}, "at least one"),
    ({"director": None, "country": ""}, "at least one"),
])
def test_invalid_or_incomplete_inputs_are_rejected(bad, match):
    with pytest.raises(ValueError, match=match):
        predict.build_input_frame(bad)


def test_non_mapping_input_rejected():
    with pytest.raises(ValueError):
        predict.build_input_frame(["Movie"])


def test_rating_key_is_rejected_in_any_case(loaded_model):
    with pytest.raises(ValueError, match="target"):
        predict.predict_rating(loaded_model, {**GOOD, "Rating": "TV-MA"})


def test_all_sample_inputs_are_valid(loaded_model):
    for name, rec in predict.SAMPLE_INPUTS.items():
        assert predict.predict_rating(loaded_model, rec)["predicted_rating"] in loaded_model.classes, name


def test_batch_prediction_ignores_rating_column(loaded_model, synthetic_df):
    out = predict.predict_dataframe(loaded_model, synthetic_df.head(20))
    assert len(out) == 20 and set(out["predicted_rating"]) <= set(loaded_model.classes)
    assert out["confidence"].between(0, 1).all()
