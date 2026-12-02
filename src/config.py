"""Constants shared by the notebook, the training script and the tests."""
from pathlib import Path

# ── Data ──────────────────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).resolve().parent.parent / 'data' / 'depression_data.csv'
TARGET = 'History of Mental Illness'
RANDOM_STATE = 42    # one seed for every random step, so results are reproducible
TEST_SIZE = 0.20     # 80/20 train/test split

# ── Derived columns (fixed rules, nothing learned from the data) ──────────────────
DEGREE_LEVELS = ["Bachelor's Degree", "Master's Degree", 'PhD']     # counted as Bachelor+
AGE_BINS = [17, 29, 39, 49, 59, 69, 80]
AGE_LABELS = ['18-29', '30-39', '40-49', '50-59', '60-69', '70-80']
QUARTILE_LABELS = ['Q1 (lowest)', 'Q2', 'Q3', 'Q4 (highest)']

# ── Segments and tiers ────────────────────────────────────────────────────────────
SEGMENTS = ['1. Current smoker', '2. Unemployed (not current smoker)',
            '3. Employed, Bachelor+', '4. Employed, HS/Associate']
TIERS = ['High', 'Medium', 'Low']
TIER_OF_SEGMENT = {SEGMENTS[1]: 'High',      # unemployed non-smokers, about 40%
                   SEGMENTS[0]: 'Medium',    # current smokers, about 30%
                   SEGMENTS[3]: 'Medium',    # employed without a degree, about 30%
                   SEGMENTS[2]: 'Low'}       # employed graduates, about 20%

# ── One-hot encoding (naive LR and LightGBM) ──────────────────────────────────────
CAT_REFERENCE = {                       # dropped (reference) level for each multi-level categorical
    'Marital Status': 'Married',
    'Education Level': 'High School',
    'Smoking Status': 'Non-smoker',
    'Physical Activity Level': 'Active',
    'Employment Status': 'Employed',
    'Alcohol Consumption': 'Low',
    'Dietary Habits': 'Healthy',
    'Sleep Patterns': 'Good',
}
BINARY_COLS = ['History of Substance Abuse', 'Family History of Depression', 'Chronic Medical Conditions']
