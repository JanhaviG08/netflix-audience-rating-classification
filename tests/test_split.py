"""Train/test split behaviour."""
import numpy as np

import train


def test_split_is_disjoint_and_complete(synthetic_df):
    X, y = train.prepare_data(synthetic_df)
    s = train.split_data(X, y, test_size=0.25)
    assert not set(s.X_train.index) & set(s.X_test.index)
    assert len(s.X_train) + len(s.X_test) == len(X)


def test_split_is_reproducible(synthetic_df):
    X, y = train.prepare_data(synthetic_df)
    a = train.split_data(X, y, random_state=7)
    b = train.split_data(X, y, random_state=7)
    c = train.split_data(X, y, random_state=8)
    assert a.X_test.index.equals(b.X_test.index)
    assert not a.X_test.index.equals(c.X_test.index)


def test_split_is_stratified(synthetic_df):
    X, y = train.prepare_data(synthetic_df)
    s = train.split_data(X, y, test_size=0.25)
    for label in ["TV-MA", "TV-14", "PG"]:
        full = (y == label).mean()
        assert abs((s.y_test == label).mean() - full) < 0.03
        assert abs((s.y_train == label).mean() - full) < 0.03


def test_real_split_sizes_follow_config(cleaned_real):
    import config
    X, y = train.prepare_data(cleaned_real)
    s = train.split_data(X, y)
    assert abs(len(s.X_test) / len(X) - config.TEST_SIZE) < 0.01
    assert np.array_equal(s.y_train.index, s.X_train.index)
