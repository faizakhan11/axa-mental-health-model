"""One-hot feature matrix for the naive logistic regression and LightGBM (the segment model does not need it)."""
import re

import pandas as pd

from src.config import BINARY_COLS, CAT_REFERENCE


def clean_name(s):
    """Column-name-safe string (LightGBM rejects some special characters)."""
    return re.sub(r'[^0-9a-zA-Z]+', '_', s).strip('_')


def learn_levels(train):
    """Non-reference levels of each categorical, learned on the TRAINING set only."""
    return {col: sorted(lvl for lvl in train[col].unique() if lvl != ref) for col, ref in CAT_REFERENCE.items()}


def prepare_features(data, levels):
    """Return (X, feature_groups): the one-hot feature matrix and a map of column → original variable.

    The columns depend only on `levels` (from train), so train and test always get the same columns.
    """
    X = pd.DataFrame(index=data.index)
    groups = {}
    for name, src in [('Age_10y', 'Age'), ('Income_10k', 'Income'), ('Number_of_Children', 'Number of Children')]:
        X[name] = data['Number of Children'] if src == 'Number of Children' else data[name]
        groups[name] = src
    for col in BINARY_COLS:
        name = f'{clean_name(col)}_Yes'
        X[name] = (data[col] == 'Yes').astype(int)
        groups[name] = col
    for col, col_levels in levels.items():
        for lvl in col_levels:
            name = f'{clean_name(col)}_{clean_name(lvl)}'
            X[name] = (data[col] == lvl).astype(int)
            groups[name] = col
    return X, groups
