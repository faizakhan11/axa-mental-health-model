"""Load the data, add derived columns, split, and add train-based income quartiles."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (AGE_BINS, AGE_LABELS, DATA_PATH, DEGREE_LEVELS, QUARTILE_LABELS,
                        RANDOM_STATE, TARGET, TEST_SIZE)


def load_data(path=DATA_PATH):
    """Read the raw CSV as-is."""
    return pd.read_csv(path)


def add_features(data):
    """Drop Name and add every derived column used later. Fixed rules only, so no leakage."""
    out = data.drop(columns=['Name']).copy()
    out['Target'] = (out[TARGET] == 'Yes').astype(int)
    out['Unemployed'] = (out['Employment Status'] == 'Unemployed').astype(int)
    out['Current_Smoker'] = (out['Smoking Status'] == 'Current').astype(int)
    out['No_Degree'] = (~out['Education Level'].isin(DEGREE_LEVELS)).astype(int)
    out['Degree'] = np.where(out['No_Degree'] == 1, 'HS/Associate', 'Bachelor+')
    out['Age_10y'] = out['Age'] / 10
    out['Income_10k'] = out['Income'] / 10_000
    out['Age Group'] = pd.cut(out['Age'], bins=AGE_BINS, labels=AGE_LABELS)
    return out


def split_data(data, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified train/test split on the target, so both parts have the same Yes rate."""
    return train_test_split(data, test_size=test_size, stratify=data['Target'], random_state=random_state)


def income_edges(train):
    """Income quartile cut-points (25th, 50th, 75th percentiles), learned on the TRAINING set only."""
    return np.quantile(train['Income'], [0.25, 0.50, 0.75])


def add_income_quartile(data, edges):
    """Income quartile using cut-points learned on the training set."""
    out = data.copy()
    out['Income Quartile'] = pd.cut(out['Income'], bins=[-np.inf, *edges, np.inf], labels=QUARTILE_LABELS)
    return out
