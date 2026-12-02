"""The segment rule, the tiers, and train-only rates."""
import pandas as pd

from src.config import SEGMENTS
from src.data import add_features
from src.segments import assign_segment, assign_tier, fit_rates, lookup_rate


def test_segment_rule_order_and_tiers(raw_people):
    seg = assign_segment(add_features(raw_people))
    assert seg.tolist() == [SEGMENTS[2],   # employed graduate
                            SEGMENTS[3],   # employed, High School
                            SEGMENTS[1],   # unemployed non-smoker (a PhD does not matter)
                            SEGMENTS[0],   # unemployed smoker: smoking is checked first
                            SEGMENTS[2],   # former smoker is treated as a non-smoker
                            SEGMENTS[0]]   # employed smoker
    # Tiers: segment 2 → High, segments 1 and 4 → Medium, segment 3 → Low
    assert list(assign_tier(seg)) == ['Low', 'Medium', 'High', 'Medium', 'Low', 'Medium']


def test_rates_learned_on_train_are_used_for_test():
    train = pd.DataFrame({'Tier': ['High'] * 4 + ['Low'] * 4, 'Target': [1, 1, 0, 0, 1, 0, 0, 0]})
    test = pd.DataFrame({'Tier': ['High'] * 2 + ['Low'] * 2, 'Target': [1, 1, 1, 1]})
    rates = fit_rates(train['Target'], train['Tier'])
    assert rates == {'High': 0.5, 'Low': 0.25}
    # Test predictions are the TRAIN rates; the test labels (all 1 here) play no part.
    assert lookup_rate(test['Tier'], rates).tolist() == [0.5, 0.5, 0.25, 0.25]
