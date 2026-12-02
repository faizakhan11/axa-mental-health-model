"""The final model: a fixed segment rule, merged into three risk tiers whose rates are learned on train."""
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.config import SEGMENTS, TIER_OF_SEGMENT, TIERS


def assign_segment(data):
    """Rule order matters: smoking first, then employment, then degree. Uses only the person's features."""
    return pd.Series(np.select([data['Current_Smoker'] == 1, data['Unemployed'] == 1, data['No_Degree'] == 0],
                               SEGMENTS[:3], default=SEGMENTS[3]), index=data.index)


def assign_tier(segments):
    """Map each segment to its tier (segments 1 and 4 share the Medium tier)."""
    return pd.Categorical(segments.map(TIER_OF_SEGMENT), categories=TIERS, ordered=True)


def add_segment_columns(data):
    """0/1 segment indicators for the segment logistic regression. Reference = segment 3 (employed graduates)."""
    out = data.copy()
    s, u, n = out['Current_Smoker'], out['Unemployed'], out['No_Degree']   # short names for the three flags
    out['Seg1_Smoker'] = s                                   # smoker
    out['Seg2_Unemployed'] = (1 - s) * u                     # NOT smoker AND unemployed
    out['Seg4_Employed_NoDegree'] = (1 - s) * (1 - u) * n    # NOT smoker AND employed AND no degree
    return out


def rate_with_ci(y, groups):
    """n, % of people, % Yes and a 95% Wilson confidence interval for each group."""
    g = y.groupby(groups, observed=True).agg(['sum', 'size'])
    lo, hi = proportion_confint(g['sum'], g['size'], alpha=0.05, method='wilson')
    return pd.DataFrame({'n': g['size'], '% of people': g['size'] / g['size'].sum() * 100,
                         '% Yes': g['sum'] / g['size'] * 100, 'CI 2.5%': lo * 100, 'CI 97.5%': hi * 100})


def fit_rates(y, groups):
    """Yes rate per group as a dict. Pass TRAINING data only: these rates are the model's predictions."""
    return y.groupby(groups, observed=True).mean().to_dict()


def tier_cutoffs(tier_rate):
    """Cut-offs halfway between neighbouring tier rates: (flag High, flag High + Medium)."""
    cut_high = (tier_rate['High'] + tier_rate['Medium']) / 2
    cut_medium = (tier_rate['Medium'] + tier_rate['Low']) / 2
    return cut_high, cut_medium


def lookup_rate(groups, rates):
    """Predicted probability for each person: the (training) rate of their segment or tier."""
    return pd.Series(groups).map(rates).astype(float).values
