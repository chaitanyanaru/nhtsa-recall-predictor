"""
Feature Engineering
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
====================
Transforms raw complaint + recall rows into an ML-ready dataset.

Unit of analysis: (make, model, year, component)
Label: 1 if a recall was issued for that group within RECALL_WINDOW_MONTHS

Features engineered:
  Structural  — complaint_count, complaint_velocity, complaint_age_mean
  Safety      — crash_rate, fire_rate, injury_rate, death_count
  Mileage     — miles_mean, miles_std, miles_p10, miles_p90
  Component   — component_risk_score (domain knowledge weight)
  Text (TF-IDF) — top TFIDF_MAX_FEATURES unigrams from complaint descriptions

LEARNING POINT ──────────────────────────────────────────────────────────────
TF-IDF (Term Frequency–Inverse Document Frequency) converts raw text into
numeric vectors. For each word w in document d:
    TF(w,d)  = count(w in d) / total_words(d)
    IDF(w)   = log( N / (1 + df(w)) )   where N=total docs, df=docs with w
    TFIDF    = TF × IDF
High-IDF words are rare across the corpus but frequent in one document —
they're the most discriminative signal. "AIRBAG RUPTURED SHRAPNEL" is high-IDF;
"VEHICLE DRIVING SPEED" is low-IDF (appears everywhere).
"""

import numpy as np
import pandas as pd
import os
from datetime import date
from config import *


# ─────────────────────────────────────────────────────────────────────────────
#  TFIDF implementation (pure numpy — no sklearn dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _tokenize(text: str):
    """Lowercase, remove punctuation, split on whitespace."""
    import re
    return re.sub(r"[^a-z ]", " ", str(text).lower()).split()


def fit_tfidf(train_texts, max_features=TFIDF_MAX_FEATURES):
    """
    FIT step — build vocabulary and IDF weights from TRAINING texts only.
    Call this once on X_train texts; pass the returned (vocab, idf) to
    transform_tfidf for val/test to prevent data leakage.

    Returns:
        vocab : dict  {token: column_index}
        idf   : np.array  shape (max_features,)
    """
    print(f"  Fitting TF-IDF on {len(train_texts):,} training docs "
          f"(top {max_features} terms) …")
    df_count = {}
    for t in train_texts:
        for tok in set(_tokenize(t)):
            df_count[tok] = df_count.get(tok, 0) + 1

    N         = len(train_texts)
    # tie-break alphabetically so the vocabulary is identical on every run
    top_vocab = sorted(df_count, key=lambda w: (-df_count[w], w))[:max_features]
    vocab     = {w: i for i, w in enumerate(top_vocab)}
    idf       = np.array([
        np.log((N + 1) / (df_count[w] + 1)) + 1.0 for w in top_vocab
    ])
    return vocab, idf


def transform_tfidf(texts, vocab, idf):
    """
    TRANSFORM step — apply pre-fitted vocab and IDF weights to any text list.
    Safe to call on val/test; uses only information learned from training data.

    Returns:
        matrix : np.float32 array  shape (len(texts), len(vocab))
    """
    N, V   = len(texts), len(vocab)
    matrix = np.zeros((N, V), dtype=np.float32)

    for d, t in enumerate(texts):
        tokens = _tokenize(t)
        if not tokens:
            continue
        for tok in tokens:
            if tok in vocab:
                matrix[d, vocab[tok]] += 1.0
        matrix[d] /= len(tokens)          # TF normalisation
    matrix *= idf                          # × IDF

    # L2 row normalisation
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix /= norms
    return matrix


# ─────────────────────────────────────────────────────────────────────────────
#  Main feature engineering pipeline
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(complaints_df: pd.DataFrame,
                      recalls_df: pd.DataFrame):
    """
    Returns X (feature matrix), y (labels), feature_names list.
    """
    print("\n── Feature Engineering ──────────────────────────────────────────")

    # ── normalise column names ────────────────────────────────────────
    c = complaints_df.copy()
    c.columns = c.columns.str.upper()
    r = recalls_df.copy()
    r.columns = r.columns.str.upper()

    # ── cast types ───────────────────────────────────────────────────
    c["YEARTXT"]  = pd.to_numeric(c["YEARTXT"],  errors="coerce").fillna(0).astype(int)
    c["MILES"]    = pd.to_numeric(c["MILES"],    errors="coerce").fillna(0)
    c["INJURED"]  = pd.to_numeric(c["INJURED"],  errors="coerce").fillna(0)
    c["DEATHS"]   = pd.to_numeric(c["DEATHS"],   errors="coerce").fillna(0)
    # Handle both "Y"/"N" strings (NHTSA flat files) and 0/1 ints (Kaggle)
    def _to_binary(col):
        if col.dtype == object:
            return (col.str.upper() == "Y").astype(int)
        return col.fillna(0).astype(int)
    c["CRASH"]    = _to_binary(c["CRASH"])
    c["FIRE"]     = _to_binary(c["FIRE"])
    c["FAILDATE"] = pd.to_datetime(c["FAILDATE"], errors="coerce")

    # ── build recall lookup: set of (make, model, year, component) ────
    comp_col = "COMPNAME" if "COMPNAME" in r.columns else "COMPDESC"
    r["YEARTXT"] = pd.to_numeric(r["YEARTXT"], errors="coerce").fillna(0).astype(int)
    recalled_set = set(
        zip(r["MAKETXT"].str.upper(),
            r["MODELTXT"].str.upper(),
            r["YEARTXT"],
            r[comp_col].str.upper())
    )
    print(f"  Recalled (make,model,year,component) groups: {len(recalled_set):,}")

    # ── group complaints ──────────────────────────────────────────────
    grp_keys = ["MAKETXT", "MODELTXT", "YEARTXT", "COMPDESC"]
    g = c.groupby(grp_keys)

    agg = g.agg(
        complaint_count  = ("CMPLID",   "count"),
        crash_rate       = ("CRASH",    "mean"),
        fire_rate        = ("FIRE",     "mean"),
        injury_rate      = ("INJURED",  lambda x: (x > 0).mean()),
        death_count      = ("DEATHS",   "sum"),
        miles_mean       = ("MILES",    "mean"),
        miles_std        = ("MILES",    "std"),
        miles_p10        = ("MILES",    lambda x: np.percentile(x, 10)),
        miles_p90        = ("MILES",    lambda x: np.percentile(x, 90)),
        combined_text    = ("CDESCR",   lambda x: " ".join(x.dropna().astype(str))),
    ).reset_index()

    agg["miles_std"] = agg["miles_std"].fillna(0)

    # ── filter groups with too few complaints ─────────────────────────
    agg = agg[agg["complaint_count"] >= MIN_COMPLAINTS_PER_GROUP].copy()
    print(f"  Groups after min-complaints filter: {len(agg):,}")

    # ── complaint velocity: complaints per year of model age ──────────
    # Reference year = year of the latest complaint filing in the data snapshot,
    # NOT today's date — so features (and results) do not change with run date.
    filed = pd.to_datetime(c["DATEA"], errors="coerce", format="mixed")
    current_year = int(filed.dt.year.max()) if filed.notna().any() else date.today().year
    print(f"  Reference year for model age: {current_year} (latest complaint filing)")
    agg["model_age"]           = current_year - agg["YEARTXT"].clip(upper=current_year)
    agg["model_age"]           = agg["model_age"].clip(lower=1)
    agg["complaint_velocity"]  = agg["complaint_count"] / agg["model_age"]

    # ── log transform skewed counts ───────────────────────────────────
    agg["log_complaint_count"]    = np.log1p(agg["complaint_count"])
    agg["log_complaint_velocity"] = np.log1p(agg["complaint_velocity"])
    agg["log_miles_mean"]         = np.log1p(agg["miles_mean"])
    agg["log_death_count"]        = np.log1p(agg["death_count"])

    # ── component risk score (domain knowledge) ───────────────────────
    comp_upper = agg["COMPDESC"].str.upper()
    agg["component_risk"] = comp_upper.map(
        {k.upper(): v for k, v in COMPONENT_RISK.items()}
    ).fillna(0.35)

    # ── label: recalled or not ────────────────────────────────────────
    agg["label"] = agg.apply(
        lambda row: int((
            row["MAKETXT"].upper(),
            row["MODELTXT"].upper(),
            int(row["YEARTXT"]),
            row["COMPDESC"].upper()
        ) in recalled_set),
        axis=1
    )
    print(f"  Label distribution  — recalled: {agg['label'].mean():.1%}")

    # ── structural + safety feature matrix ───────────────────────────
    # NOTE: The Kaggle dataset does not include the MILES field — it is set
    # to 0 for all complaints in generate_data.py.  Including zero-valued
    # mileage features (log_miles_mean, miles_std, miles_p10, miles_p90)
    # adds four dead columns that contribute no signal to any model.
    # They are retained in `agg` (and group_features.csv) for completeness
    # and to document where real mileage signal would appear if the NHTSA
    # flat-file data were used instead.  They are intentionally excluded
    # from the model feature matrix below.
    struct_cols = [
        "log_complaint_count", "log_complaint_velocity",
        "crash_rate", "fire_rate", "injury_rate",
        "log_death_count",
        "component_risk",
        # mileage features excluded — zero-valued in this dataset
        # (re-enable when using NHTSA flat-file data with real MILES field)
        # "log_miles_mean", "miles_std", "miles_p10", "miles_p90",
    ]
    X_struct = agg[struct_cols].values.astype(np.float32)
    y        = agg["label"].values.astype(np.float32)
    texts    = agg["combined_text"].tolist()

    print(f"  Structural features : {len(struct_cols)} (mileage excluded — not in Kaggle dataset)")
    print(f"  Groups: {X_struct.shape[0]:,}  |  "
          f"TF-IDF will be fitted on train split only (leakage-free)")

    # save group metadata for analysis
    agg.to_csv(os.path.join(DATA_DIR, "group_features.csv"), index=False)

    # Return struct features + raw texts separately.
    # TF-IDF is fitted AFTER the split in main.py to prevent data leakage.
    return X_struct, y, texts, struct_cols, agg
