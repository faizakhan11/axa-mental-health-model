"""Derived flags and the train-only income quartiles."""
import numpy as np
import pandas as pd

from src.data import add_features, add_income_quartile, income_edges


def test_derived_flags(raw_people):
    feat = add_features(raw_people)
    assert 'Name' not in feat.columns
    assert feat['Target'].tolist() == [0, 0, 0, 0, 0, 1]
    assert feat['Unemployed'].tolist() == [0, 0, 1, 1, 0, 0]
    assert feat['Current_Smoker'].tolist() == [0, 0, 0, 1, 0, 1]   # the former smoker (row 5) is NOT a current smoker
    # Education: Bachelor's, High School, PhD, Associate, Master's, Bachelor's → Master's and PhD count as Bachelor+
    assert feat['No_Degree'].tolist() == [0, 1, 0, 1, 0, 0]


def test_income_edges_come_from_train_only():
    train = pd.DataFrame({'Income': [10.0, 20.0, 30.0, 40.0, 50.0]})
    test = pd.DataFrame({'Income': [1_000_000.0, 0.0]})
    edges = income_edges(train)
    assert np.allclose(edges, [20.0, 30.0, 40.0])
    # The test rows are cut with the TRAIN edges; extreme test values still get a quartile.
    assert add_income_quartile(test, edges)['Income Quartile'].astype(str).tolist() == ['Q4 (highest)', 'Q1 (lowest)']
