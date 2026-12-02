# Predicting History of Mental Illness

A data science case study. The task is to predict `History of Mental Illness` (Yes / No) from the [Kaggle Depression Dataset](https://www.kaggle.com/datasets/anthonytherrien/depression-dataset/data) (413,768 people, 30.4% Yes).

## Summary

- **Three characteristics carry all the usable signal:** current smoking, employment status and degree, applied in that order.
- **Final model: three risk tiers**, whose rates are learned on the training set.

  | Tier | Who | Rate (train) | Rate (test) | Share of people |
  |---|---|---|---|---|
  | High | Unemployed, not a current smoker | 40.0% | 39.6% | 33% |
  | Medium | Current smokers, and employed people without a degree | 30.0% | 30.3% | 38% |
  | Low | Employed graduates | 20.1% | 20.2% | 29% |

- **It matches a tuned LightGBM on all 24 features.** Both score ROC-AUC 0.597 and log loss 0.600 on the test set, and LightGBM flags exactly the same people at both operating points. A naive logistic regression on all features is slightly worse (AUC 0.592).
- **Operating points (test set):**
  - Contacting the High tier (33% of people) gives precision 39.6% and recall 42.6%.
  - Contacting High + Medium (71%) gives precision 34.5% and recall 80.9%.
  - Random selection would give precision 30.4%, with recall equal to the share contacted.
- **The signal is weak** (AUC 0.60). The model is suited to prioritising supportive outreach by group, not to decisions about individuals or to pricing.

## How the answer was reached

All of this is in the notebook, with a reading note under each step.

1. **Data quality** (section 1): no missing values or duplicates. The data is synthetic.
2. **EDA on the training set** (sections 3–4): an 80/20 stratified split comes first, so **every rate, cut-off, quartile edge and coefficient is learned on train only**.
3. **Confounding and interaction checks A–F** (section 5):
   - Income is a proxy for degree and employment.
   - Sleep and diet have no effect of their own.
   - Smoking has a crossover with employment.
   - Together these reduce 14 variables to 3.
4. **Statistical models** (section 7):
   - Naive logistic regression.
   - The 4-segment model, with a likelihood-ratio test against all 8 combinations (p = 0.75) and against adding all 22 other columns (p = 0.25).
   - Merging segments 1 and 4 into three tiers, after a two-proportion z-test (p = 0.49).
5. **LightGBM challenger** (section 8): a 40-setting random search, which chose small trees (20 trees of 8 leaves), plus SHAP.
6. **Cross-validation on the training set** (section 9): 5 folds comparing the tiers, the naive LR and LightGBM.
7. **Test-set evaluation** (section 10): ROC-AUC, PR-AUC and log loss, then precision and recall at two operating points, tier calibration, and AUC within each tier.
8. **Bias** (section 11):
   - Calibration and recall by age, marital status and income.
   - Age effects through employment and smoking (proxies).
   - Label bias.
9. **Limitations and improvements** (section 12).

## Repository structure

```
├── README.md
├── requirements.txt
├── pytest.ini
├── notebooks/
│   └── mental_health_model.ipynb   full analysis: EDA, checks, models, evaluation, bias, conclusions
├── src/
│   ├── config.py                   constants: target, seed, segment and tier definitions, encoding references
│   ├── data.py                     load, derived columns, stratified split, train-based income quartiles
│   ├── segments.py                 segment rule, tiers, train-only rates, cut-offs, Wilson confidence intervals
│   ├── features.py                 one-hot encoding for the naive LR and LightGBM (levels from train)
│   ├── evaluation.py               overall metrics, precision/recall, matched cut-offs, bias report
│   └── train.py                    end-to-end run of the final tier model with test-set results
└── tests/                          pytest checks on small hand-made data (no CSV needed)
```

The notebook imports its core functions from `src/`, so the notebook, the training script and the tests all use the same code. Analysis helpers (EDA plots, statistical tests, LightGBM tuning) stay in the notebook.

## Setup

Requires Python 3.14 (the versions in `requirements.txt` were tested on 3.14.5).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Data:** download `depression_data.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/anthonytherrien/depression-dataset/data) and save it as `data/depression_data.csv`. The data is not included in this repository.

## Running

```bash
# Final model, end to end: tier rates learned on train, results on test (a few seconds)
python -m src.train

# Tests
pytest

# Full analysis (about 2 minutes to run end to end)
jupyter notebook notebooks/mental_health_model.ipynb
```

## Tests

Seven tests, one for each rule the results depend on that could go wrong silently:

| File | What it checks |
|---|---|
| `test_data.py` | Derived flags are correct (Master's and PhD count as Bachelor+; former smokers are not current smokers); income-quartile edges come from train only |
| `test_segments.py` | The segment rule asks its questions in order (smoking → employment → degree) and the tiers merge segments 1 and 4; rates are learned on train and used for test predictions |
| `test_features.py` | The test feature matrix gets exactly the train columns, even when levels are missing |
| `test_evaluation.py` | Precision and recall match a hand-worked example; the matched cut-off flags the requested share |

## Limitations and next steps

- **Synthetic data:**
  - family history of depression has no link to the target, contrary to research
  - there are no current smokers over 49
  - the segment rates are clean step functions
- **Cross-sectional, with a "history" target:** there's no time ordering, so no causal claims can be made.
- **Weak signal and coarse output:** three scores, so there's no ranking within a tier.
- **The ceiling is the data, not the model.** Better performance needs real linked data:
  - claims, prescriptions, GP contact
  - a forward-looking target (onset in the next 12 months)
  - validation on a later time period
