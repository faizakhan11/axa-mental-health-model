"""One-hot encoding: train and test always get the same columns."""
import pandas as pd

from src.data import add_features
from src.features import learn_levels, prepare_features
from tests.conftest import make_person


def test_test_matrix_has_train_columns_even_if_a_level_is_missing(raw_people):
    train = add_features(raw_people)
    test = add_features(pd.DataFrame([make_person()]))          # one person, so many levels are absent
    levels = learn_levels(train)                                  # levels come from train
    X_train, _ = prepare_features(train, levels)
    X_test, _ = prepare_features(test, levels)
    assert list(X_test.columns) == list(X_train.columns)
