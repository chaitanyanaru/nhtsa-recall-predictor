"""
leakage.py — Temporal leakage audit + prospective (temporal) evaluation
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
=========================================================================
Run:  python3 leakage.py

Part A — Audit of the main (random-split) setup
  Labels are joined on (make, model, year, component) with no date ordering.
  For every positive group we find the earliest recall date for that key and
  measure how many of its complaints were filed AFTER the recall.
  Also reports how often complaint text mentions "recall".

Part B — Prospective evaluation (rolling origin, no future information),
  repeated over 5 cutoff pairs and the 4 prior-ablation arms of ablation.py.
  Train cutoff T1, test cutoff T2, label horizon H years:
    train: features from complaints filed < T1, label = recall issued in [T1, T1+H)
    test : features from complaints filed < T2, label = recall issued in [T2, T2+H)
  Groups already recalled before their cutoff are excluded (nothing to predict).
  TF-IDF, standardisation and make_recall_history are fitted on the train set.

Part C — Same random split as main.py, but complaints filed on/after each
  group's first recall are removed first (isolates the post-recall leak).

Outputs: outputs/leakage_audit.json, temporal_results.csv, pre_recall_split_results.csv
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import generate_data as gd
from config import (DT_MAX_DEPTH, DT_MIN_SAMPLES, LR_LAMBDA, LR_LEARNING_RATE,
                    LR_MAX_ITER, MIN_COMPLAINTS_PER_GROUP, OUTPUT_DIR, RF_N_TREES,
                    RANDOM_STATE, TFIDF_MAX_FEATURES)
from evaluate import classification_report
from feature_engineering import engineer_features, fit_tfidf, transform_tfidf
from models import (DecisionTreeClassifier, LogisticRegression, MajorityClassBaseline,
                    RandomForestClassifier, standardise)

KEY = ["MAKETXT", "MODELTXT", "YEARTXT", "COMP"]


# ─────────────────────────────────────────────────────────────────────────────
#  Recall dates per (make, model, year, component), from both raw sources
# ─────────────────────────────────────────────────────────────────────────────

def recall_dates():
    frames = []
    if os.path.exists(gd.KAGGLE_RECALLS_1):
        r = pd.read_csv(gd.KAGGLE_RECALLS_1, low_memory=False)
        frames.append(pd.DataFrame({
            "MAKETXT": r["Make"].str.upper().str.strip(),
            "MODELTXT": r["Model"].str.upper().str.strip(),
            "YEARTXT": pd.to_numeric(r["ModelYear"], errors="coerce"),
            "COMP": r["Component"].apply(gd._norm_component),
            "RDATE": pd.to_datetime(r["ReportReceivedDate"], format="%d/%m/%Y", errors="coerce"),
        }))
    r = pd.read_csv(gd.KAGGLE_RECALLS_2, low_memory=False)
    frames.append(pd.DataFrame({
        "MAKETXT": r["Vehicle Make"].str.upper().str.strip(),
        "MODELTXT": r["Vehicle Model"].str.upper().str.strip(),
        "YEARTXT": pd.to_numeric(r["Model Year"], errors="coerce"),
        "COMP": r["Recall Component"].apply(gd._norm_component),
        "RDATE": pd.to_datetime(pd.to_numeric(r["Recall Notification Date"], errors="coerce")
                                .astype("Int64").astype(str), format="%Y%m%d", errors="coerce"),
    }))
    d = pd.concat(frames, ignore_index=True).dropna(subset=["COMP", "YEARTXT"])
    d["YEARTXT"] = d["YEARTXT"].astype(int)
    return d   # one row per recall record (may be several per key)


# ─────────────────────────────────────────────────────────────────────────────
#  Part A — audit
# ─────────────────────────────────────────────────────────────────────────────

def audit(complaints, rd):
    c = complaints.rename(columns={"COMPDESC": "COMP"}).copy()
    c["FILED"] = pd.to_datetime(c["DATEA"], errors="coerce", format="mixed")
    g = c.groupby(KEY).agg(n=("CMPLID", "count"), first=("FILED", "min"),
                           median=("FILED", "median")).reset_index()
    g = g[g.n >= MIN_COMPLAINTS_PER_GROUP]

    keys_all = set(map(tuple, rd[KEY].values))
    g["label"] = [tuple(k) in keys_all for k in g[KEY].values]
    first_recall = rd.dropna(subset=["RDATE"]).groupby(KEY)["RDATE"].min().reset_index()
    pos = g[g.label].merge(first_recall, on=KEY, how="left")

    dated = pos.dropna(subset=["RDATE"])
    cp = c.merge(dated[KEY + ["RDATE"]], on=KEY, how="inner")
    out = {
        "n_groups": int(len(g)),
        "n_positive_groups": int(len(pos)),
        "positive_groups_with_recall_date": int(len(dated)),
        "share_pos_recall_before_first_complaint": float((dated.RDATE < dated["first"]).mean()),
        "share_pos_recall_before_median_complaint": float((dated.RDATE < dated["median"]).mean()),
        "share_pos_complaints_filed_after_recall": float((cp.FILED > cp.RDATE).mean()),
    }

    # "recall" mentioned in complaint text
    has_recall = c["CDESCR"].fillna("").str.contains(r"\brecall", flags=re.I, regex=True)
    c["pos"] = [tuple(k) in keys_all for k in c[KEY].values]
    out["share_complaints_mentioning_recall_pos"] = float(has_recall[c.pos].mean())
    out["share_complaints_mentioning_recall_neg"] = float(has_recall[~c.pos].mean())
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Part B — prospective evaluation
# ─────────────────────────────────────────────────────────────────────────────

def snapshot(complaints, recalls_df, rd, cutoff, horizon_end):
    """Features from complaints filed before cutoff; label = recall in [cutoff, horizon_end)."""
    filed = pd.to_datetime(complaints["DATEA"], errors="coerce", format="mixed")
    c = complaints[filed < cutoff].copy()

    in_window = rd[(rd.RDATE >= cutoff) & (rd.RDATE < horizon_end)]
    before = set(map(tuple, rd[rd.RDATE < cutoff][KEY].values))
    r_win = in_window.rename(columns={"COMP": "COMPNAME"})[["MAKETXT", "MODELTXT", "YEARTXT", "COMPNAME"]]

    X, y, texts, names, agg = engineer_features(c, r_win)
    agg = agg.reset_index(drop=True)
    keep = np.array([(m, mo, int(yr), comp) not in before for m, mo, yr, comp in
                     agg[["MAKETXT", "MODELTXT", "YEARTXT", "COMPDESC"]].values])
    return X[keep], y[keep], [t for t, k in zip(texts, keep) if k], names, agg[keep].reset_index(drop=True)


CUTOFFS = [(2019, 2022, 3), (2019, 2021, 2), (2020, 2022, 2), (2020, 2023, 2), (2021, 2023, 2)]


def _models():
    return {
        "Majority Baseline": MajorityClassBaseline(),
        "Logistic Regression": LogisticRegression(lr=LR_LEARNING_RATE, max_iter=LR_MAX_ITER, lam=LR_LAMBDA),
        "Decision Tree": DecisionTreeClassifier(max_depth=DT_MAX_DEPTH, min_samples=DT_MIN_SAMPLES, seed=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_trees=RF_N_TREES, max_depth=DT_MAX_DEPTH,
                                                min_samples=DT_MIN_SAMPLES, seed=RANDOM_STATE),
    }


def _arm_matrix(arm, X, names, agg, mh, tf, rng):
    """Same arm definitions as ablation.py (full / no_prior / onehot / shuffled)."""
    from ablation import build_arm
    M, _ = build_arm(arm, X, names, agg, mh.astype(np.float32), tf, rng)
    return M


def _fit_eval(A, ya, B, yb, models=None):
    A_s, _, B_s, _, _ = standardise(A, A[:1], B)
    rows = []
    for name, m in (models or _models()).items():
        m.fit(A_s, ya)
        p = m.predict_proba(B_s)
        r = classification_report(yb, m.predict(B_s), p)
        rows.append({"Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
                     "Recall": r["recall"], "F1": r["f1"], "AUC-ROC": r["auc"]})
    return rows


def temporal_eval(complaints, recalls_df, rd, t1, t2, h, arms=("full",)):
    H = pd.DateOffset(years=h)
    T1_, T2_ = pd.Timestamp(f"{t1}-01-01"), pd.Timestamp(f"{t2}-01-01")
    Xtr, ytr, ttr, names, atr = snapshot(complaints, recalls_df, rd, T1_, T1_ + H)
    Xte, yte, tte, _, ate = snapshot(complaints, recalls_df, rd, T2_, T2_ + H)

    rate = atr.assign(label=ytr).groupby("MAKETXT")["label"].mean()
    mh_tr = atr["MAKETXT"].map(rate).fillna(ytr.mean()).values
    mh_te = ate["MAKETXT"].map(rate).fillna(ytr.mean()).values
    vocab, idf = fit_tfidf(ttr, max_features=TFIDF_MAX_FEATURES)
    tf_tr, tf_te = transform_tfidf(ttr, vocab, idf), transform_tfidf(tte, vocab, idf)

    rows = []
    for arm in arms:
        # same shuffled permutation for train and test within an arm
        A = _arm_matrix(arm, Xtr, names, atr, mh_tr, tf_tr, np.random.default_rng(t1 * 100 + t2))
        B = _arm_matrix(arm, Xte, names, ate, mh_te, tf_te, np.random.default_rng(t1 * 100 + t2))
        for r in _fit_eval(A, ytr, B, yte):
            rows.append({"T1": t1, "T2": t2, "H": h, "arm": arm,
                         "n_train": len(ytr), "pos_train": round(float(ytr.mean()), 4),
                         "n_test": len(yte), "pos_test": round(float(yte.mean()), 4), **r})
    return rows


def pre_recall_random_split(complaints, recalls_df, rd):
    """Part C: random split as in main.py, but every complaint filed on/after the
    group's first recall date is removed before aggregation (isolates the leak)."""
    from models import train_test_split
    c = complaints.copy()
    filed = pd.to_datetime(c["DATEA"], errors="coerce", format="mixed")
    first = rd.dropna(subset=["RDATE"]).groupby(KEY)["RDATE"].min()
    key = list(zip(c.MAKETXT, c.MODELTXT, c.YEARTXT.astype(int), c.COMPDESC))
    fr = pd.Series(key).map(first.to_dict()).values
    fr = pd.to_datetime(fr)
    keep = pd.isna(fr) | (filed.values < fr)
    c = c[keep]
    X, y, texts, names, agg = engineer_features(c, recalls_df)
    agg = agg.reset_index(drop=True)
    _, _, _, ytr, _, yte, tr, va, te = train_test_split(X, y, seed=RANDOM_STATE)
    rate = agg.iloc[tr].groupby("MAKETXT")["label"].mean()
    mh = agg["MAKETXT"].map(rate).fillna(float(y[tr].mean())).values
    vocab, idf = fit_tfidf([texts[i] for i in tr], max_features=TFIDF_MAX_FEATURES)
    A = np.hstack([X[tr], mh[tr, None], transform_tfidf([texts[i] for i in tr], vocab, idf)])
    B = np.hstack([X[te], mh[te, None], transform_tfidf([texts[i] for i in te], vocab, idf)])
    rows = _fit_eval(A, ytr, B, yte)
    meta = {"complaints_kept": int(keep.sum()), "complaints_removed": int((~keep).sum()),
            "n_groups": int(len(y)), "pos_rate": float(y.mean()), "n_test": int(len(yte)),
            "recall_in_vocab": "recall" in vocab, "nhtsa_in_vocab": "nhtsa" in vocab}
    return rows, meta


def main():
    complaints, recalls_df = gd.get_data()
    rd = recall_dates()

    print("\n── Part A: leakage audit (random-split setup) ──")
    a = audit(complaints, rd)
    for k, v in a.items():
        print(f"  {k:<45} {v:.3f}" if isinstance(v, float) else f"  {k:<45} {v:,}")

    print("\n── Part B: prospective evaluation, 5 cutoffs × 4 arms ──")
    rows = []
    for t1, t2, h in CUTOFFS:
        rows += temporal_eval(complaints, recalls_df, rd, t1, t2, h,
                              arms=("full", "no_prior", "onehot", "shuffled"))
    tdf = pd.DataFrame(rows)
    tdf.to_csv(os.path.join(OUTPUT_DIR, "temporal_results.csv"), index=False)
    print(tdf[tdf.arm == "full"][["T1", "T2", "H", "n_train", "pos_train", "n_test", "pos_test",
                                  "Model", "F1", "AUC-ROC"]].to_string(index=False))
    piv = (tdf[tdf.Model != "Majority Baseline"]
           .pivot_table(index=["Model"], columns="arm", values="AUC-ROC", aggfunc=["mean", "std"]))
    print("\n  Prospective AUC by arm (mean / std over 5 cutoffs):\n", piv.round(4).to_string())

    print("\n── Part C: random split, post-recall complaints removed ──")
    crow, cmeta = pre_recall_random_split(complaints, recalls_df, rd)
    cdf = pd.DataFrame(crow)
    cdf.to_csv(os.path.join(OUTPUT_DIR, "pre_recall_split_results.csv"), index=False)
    print(cmeta); print(cdf.to_string(index=False))

    with open(os.path.join(OUTPUT_DIR, "leakage_audit.json"), "w") as f:
        json.dump({"audit": a, "pre_recall_split": cmeta}, f, indent=2)
    print("\n  Saved → outputs/leakage_audit.json, temporal_results.csv, pre_recall_split_results.csv")


if __name__ == "__main__":
    main()
