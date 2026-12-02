"""End-to-end run of the final model (three risk tiers): load → split → learn tier rates on train → test metrics.

Run from the repo root:  python -m src.train
The full analysis (EDA, checks, statistical tests, LightGBM challenger, bias) is in notebooks/mental_health_model.ipynb.
"""
import pandas as pd

from src.config import TIERS
from src.data import add_features, add_income_quartile, income_edges, load_data, split_data
from src.evaluation import overall_metrics, precision_recall
from src.segments import assign_segment, assign_tier, fit_rates, lookup_rate, rate_with_ci, tier_cutoffs


def main():
    feat = add_features(load_data())
    train_df, test_df = split_data(feat)
    edges = income_edges(train_df)
    train_df, test_df = add_income_quartile(train_df, edges), add_income_quartile(test_df, edges)

    for d in (train_df, test_df):
        d['Segment'] = assign_segment(d)
        d['Tier'] = assign_tier(d['Segment'])

    tier_rate = fit_rates(train_df['Target'], train_df['Tier'])        # learned on TRAIN only
    cut_high, cut_medium = tier_cutoffs(tier_rate)
    p_test = lookup_rate(test_df['Tier'], tier_rate)
    y_test = test_df['Target']

    print(f'Train {len(train_df):,} rows, test {len(test_df):,} rows\n')
    print('Tier rates learned on train: ' + ', '.join(f'{t} {tier_rate[t]*100:.1f}%' for t in TIERS))
    print(f'Cut-offs: High ≥ {cut_high:.3f}, Medium ≥ {cut_medium:.3f}\n')

    tier_test = rate_with_ci(y_test, test_df['Tier'])
    tier_test.insert(2, 'Train % Yes (prediction)', pd.Series(tier_rate) * 100)
    print('Tiers on the test set:')
    print(tier_test.round(2).to_string(), '\n')

    print('Overall metrics (test):')
    print('  ' + ', '.join(f'{k} {v:.4f}' for k, v in overall_metrics(y_test, p_test).items()), '\n')

    print('Precision and recall (test):')
    for option, cut in [('A: flag High', cut_high), ('B: flag High + Medium', cut_medium)]:
        pr = precision_recall(y_test, p_test >= cut)
        print(f'  {option:<22} ' + ', '.join(f'{k} {v:.1f}' for k, v in pr.items()))


if __name__ == '__main__':
    main()
