"""Small hand-made datasets shared by the tests. No test needs the real CSV."""
import pandas as pd
import pytest


def make_person(**overrides):
    """One raw row with every column of the real data; override any field."""
    row = {
        'Name': 'Test Person', 'Age': 35, 'Marital Status': 'Married', 'Education Level': "Bachelor's Degree",
        'Number of Children': 1, 'Smoking Status': 'Non-smoker', 'Physical Activity Level': 'Active',
        'Employment Status': 'Employed', 'Income': 50_000.0, 'Alcohol Consumption': 'Low',
        'Dietary Habits': 'Healthy', 'Sleep Patterns': 'Good', 'History of Mental Illness': 'No',
        'History of Substance Abuse': 'No', 'Family History of Depression': 'No', 'Chronic Medical Conditions': 'No',
    }
    row.update(overrides)
    return row


@pytest.fixture
def raw_people():
    """Six people covering every segment, including a former smoker and an unemployed smoker."""
    return pd.DataFrame([
        make_person(),                                                            # employed graduate → 3
        make_person(**{'Education Level': 'High School'}),                       # employed, no degree → 4
        make_person(**{'Education Level': 'PhD', 'Employment Status': 'Unemployed'}),   # unemployed → 2
        make_person(**{'Smoking Status': 'Current', 'Employment Status': 'Unemployed',
                       'Education Level': 'Associate Degree'}),                   # smoker → 1 regardless
        make_person(**{'Smoking Status': 'Former', 'Education Level': "Master's Degree"}),  # former = non-smoker → 3
        make_person(**{'Smoking Status': 'Current', 'History of Mental Illness': 'Yes'}),   # smoker → 1
    ])
