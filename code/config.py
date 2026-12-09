"""
Project Configuration — Complaint-Driven Recall Analyzer
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
# BASE_DIR = the folder containing this config.py (code/); PROJECT_ROOT = repo root.
# Override with env vars NHTSA_DATA_DIR / NHTSA_OUTPUT_DIR if your data lives elsewhere.
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR     = os.environ.get("NHTSA_DATA_DIR",   os.path.join(PROJECT_ROOT, "data"))
OUTPUT_DIR   = os.environ.get("NHTSA_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "outputs"))
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Feature engineering ────────────────────────────────────────────────────────
MIN_COMPLAINTS_PER_GROUP = 3    # drop groups with fewer complaints than this
TFIDF_MAX_FEATURES       = 200  # top-N TF-IDF terms kept per group document

# ── Train / val / test split ───────────────────────────────────────────────────
TEST_SIZE    = 0.20
VAL_SIZE     = 0.10
RANDOM_STATE = 42

# ── Model hyperparameters ──────────────────────────────────────────────────────
LR_LEARNING_RATE = 0.10
LR_MAX_ITER      = 2000
LR_LAMBDA        = 0.001   # L2 regularisation strength

DT_MAX_DEPTH   = 7
DT_MIN_SAMPLES = 5

RF_N_TREES = 60

# ── Domain knowledge: component base-risk weights ─────────────────────────────
# Fixed a priori by the author from automotive diagnostic practice, BEFORE looking
# at recall rates in this dataset. Not fitted to any labels.
# Higher = judged more safety-critical / more recall-prone.
COMPONENT_RISK = {
    "AIRBAGS":            0.72,
    "ENGINE":             0.58,
    "BRAKES":             0.55,
    "FUEL SYSTEM":        0.50,
    "ELECTRICAL SYSTEM":  0.42,
    "STEERING":           0.40,
    "TRANSMISSION":       0.38,
    "SUSPENSION":         0.32,
    "TIRES":              0.30,
    "STRUCTURE":          0.28,
}

COMPONENT_LIST = list(COMPONENT_RISK.keys())
