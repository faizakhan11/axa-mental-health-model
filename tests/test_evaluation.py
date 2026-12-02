"""Precision and recall, and the matched cut-off used to compare models at the same share flagged."""
import numpy as np
import pytest

from src.evaluation import matched_cutoff, precision_recall


def test_precision_recall_hand_example():
    # 10 people, 4 with a history. Flag 5: 3 of them have a history.
    y = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    flagged = [True, True, True, True, True, False, False, False, False, False]
    out = precision_recall(y, flagged)
    assert out['Share flagged %'] == pytest.approx(50.0)
    assert out['Precision %'] == pytest.approx(60.0)     # 3 of the 5 flagged
    assert out['Recall %'] == pytest.approx(75.0)        # 3 of the 4 with a history


def test_matched_cutoff_flags_the_requested_share():
    p_train = np.linspace(0, 1, 1001)
    cut = matched_cutoff(p_train, share=0.30)
    assert (p_train >= cut).mean() == pytest.approx(0.30, abs=0.002)
