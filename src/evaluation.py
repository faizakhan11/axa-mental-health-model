"""Evaluation on the test set: overall metrics, precision and recall at a cut-off, and the bias report."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.config import TIERS


def overall_metrics(y_true, p):
    """Metrics that need no cut-off: ranking (ROC-AUC, PR-AUC) and probability quality (log loss)."""
    return {'ROC-AUC': roc_auc_score(y_true, p),
            'PR-AUC': average_precision_score(y_true, p),
            'Log loss': log_loss(y_true, p)}


def precision_recall(y_true, flagged):
    """Share flagged, precision and recall (all in %) for a True/False flag per person."""
    y_true, flagged = np.asarray(y_true), np.asarray(flagged, dtype=bool)
    tp = (flagged & (y_true == 1)).sum()                       # flagged AND has a history
    return {'Share flagged %': flagged.mean() * 100,
            'Precision %': tp / flagged.sum() * 100,
            'Recall %': tp / (y_true == 1).sum() * 100}


def matched_cutoff(p_train, share):
    """Score that flags `share` of the TRAINING set, so models can be compared at the same share flagged."""
    return np.quantile(p_train, 1 - share)


def bias_report(test_df, y_test, p_tier, p_lgbm, cut_high, cut_medium, groups):
    """Per group: actual vs predicted rate, tier mix, recall and false positive rate at both options."""
    rows = []
    flag_a, flag_b = p_tier >= cut_high, p_tier >= cut_medium
    for col in groups:
        for level, idx in test_df.groupby(col, observed=True).indices.items():
            yt = np.asarray(y_test)[idx]
            tiers = np.asarray(test_df['Tier'])[idx]
            row = {'Variable': col, 'Group': level, 'n': len(idx), 'Actual %': yt.mean() * 100,
                   'Predicted % (tiers)': p_tier[idx].mean() * 100,
                   'Predicted % (LightGBM)': p_lgbm[idx].mean() * 100}
            for t in TIERS:
                row[f'% {t}'] = (tiers == t).mean() * 100
            for opt, flag in [('A', flag_a[idx]), ('B', flag_b[idx])]:
                row[f'Recall {opt}'] = flag[yt == 1].mean() * 100
                row[f'FPR {opt}'] = flag[yt == 0].mean() * 100
            row['LightGBM AUC within'] = roc_auc_score(yt, p_lgbm[idx])
            rows.append(row)
    return pd.DataFrame(rows)
