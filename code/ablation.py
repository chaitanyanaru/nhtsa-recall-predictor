"""
ablation.py — Ablation for the component_risk_score prior (Review item M1)
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
==========================================================================
Run:  python3 ablation.py                 # 10 seeds, all arms, 3 models
      python3 ablation.py --seeds 3 --rf-trees 20   # quick check

Question: does the hand-set prior add predictive value, and is it the
*expert values* that help, or just knowing which component the group is?

Arms (each uses identical splits per seed, so differences are paired):
  full        structural + component_risk + make_recall_history + TF-IDF  (paper setup)
  no_prior    full minus component_risk
  onehot      full minus component_risk, plus 10 component one-hot columns
              → model knows the component but gets no expert ordering/values
  shuffled    component_risk with the 10 weights randomly permuted across
              components (new permutation per seed)
              → same value set, wrong assignment; tests the values themselves
  struct_full / struct_no_prior
              same as full / no_prior but WITHOUT TF-IDF
              → checks whether TF-IDF component words make the prior redundant

Reading the results:
  full > no_prior            prior adds signal over the rest of the features
  full ≈ onehot              gain comes from component identity, not expert values
  full > shuffled            the specific expert weights matter

Every model is trained AND evaluated on the same standardised features
(same convention as main.py).

Outputs (in outputs/):
  ablation_runs.csv     one row per seed × arm × model
  ablation_summary.csv  mean ± std per arm × model, paired Δ vs. full, p-value
  ablation_table.md     paper-ready markdown table
"""

import argparse
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import config
from config import (COMPONENT_LIST, COMPONENT_RISK, DT_MAX_DEPTH, DT_MIN_SAMPLES,
                    LR_LAMBDA, LR_LEARNING_RATE, LR_MAX_ITER, OUTPUT_DIR,
                    RF_N_TREES, TEST_SIZE, TFIDF_MAX_FEATURES, VAL_SIZE)
import generate_data
from feature_engineering import engineer_features, fit_tfidf, transform_tfidf
from models import (DecisionTreeClassifier, LogisticRegression,
                    RandomForestClassifier, standardise, train_test_split)
from evaluate import classification_report

ARMS = ["full", "no_prior", "onehot", "shuffled", "struct_full", "struct_no_prior"]
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest"]
METRICS = ["auc", "f1", "precision", "recall", "accuracy"]


# ─────────────────────────────────────────────────────────────────────────────
#  Feature assembly per arm
# ─────────────────────────────────────────────────────────────────────────────

def _make_hist(agg, y, train_idx):
    """Per-make recall rate from training groups only (same as main.py)."""
    rate = agg.iloc[train_idx].groupby("MAKETXT")["label"].mean()
    return (agg["MAKETXT"].map(rate).fillna(float(y[train_idx].mean()))
            .values.astype(np.float32))


def _onehot(agg):
    comp = agg["COMPDESC"].str.upper().values
    return np.column_stack([(comp == c).astype(np.float32) for c in COMPONENT_LIST])


def _shuffled_risk(agg, rng):
    """Permute the 10 weights across components; guaranteed ≠ identity."""
    vals = np.array([COMPONENT_RISK[c] for c in COMPONENT_LIST])
    while True:
        perm = rng.permutation(len(vals))
        if not np.array_equal(perm, np.arange(len(vals))):
            break
    mapping = dict(zip(COMPONENT_LIST, vals[perm]))
    return (agg["COMPDESC"].str.upper().map(mapping).fillna(0.35)
            .values.astype(np.float32))


def build_arm(arm, X_struct, struct_names, agg, make_hist, X_tfidf, rng):
    """Return (X_all_rows, feature_names) for one arm, before splitting."""
    risk_col = struct_names.index("component_risk")
    keep = [i for i in range(X_struct.shape[1]) if i != risk_col]
    base = X_struct[:, keep]
    base_names = [struct_names[i] for i in keep]

    blocks, names = [base], list(base_names)

    if arm in ("full", "struct_full"):
        blocks.append(X_struct[:, [risk_col]]); names.append("component_risk")
    elif arm == "shuffled":
        blocks.append(_shuffled_risk(agg, rng)[:, None]); names.append("component_risk_shuffled")
    elif arm == "onehot":
        blocks.append(_onehot(agg)); names += [f"comp_{c}" for c in COMPONENT_LIST]
    # no_prior / struct_no_prior: nothing added

    blocks.append(make_hist[:, None]); names.append("make_recall_history")

    if not arm.startswith("struct_"):
        blocks.append(X_tfidf); names += [f"tfidf_{i}" for i in range(X_tfidf.shape[1])]

    return np.hstack(blocks).astype(np.float64), names


# ─────────────────────────────────────────────────────────────────────────────
#  One seed
# ─────────────────────────────────────────────────────────────────────────────

def run_seed(seed, X_struct, y, texts, struct_names, agg, rf_trees, arms, models):
    # identical split for every arm in this seed → paired comparison
    (_, _, _, y_tr, _, y_te, tr, va, te) = train_test_split(
        X_struct, y, test_size=TEST_SIZE, val_size=VAL_SIZE, seed=seed)

    make_hist = _make_hist(agg, y, tr)

    # TF-IDF fit on this seed's training texts only; full-row matrix
    vocab, idf = fit_tfidf([texts[i] for i in tr], max_features=TFIDF_MAX_FEATURES)
    X_tfidf = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for part in (tr, va, te):
        X_tfidf[part] = transform_tfidf([texts[i] for i in part], vocab, idf)

    rng = np.random.default_rng(seed + 10_000)
    rows = []
    for arm in arms:
        X, _ = build_arm(arm, X_struct, struct_names, agg, make_hist, X_tfidf, rng)
        Xtr_s, _, Xte_s, _, _ = standardise(X[tr], X[va], X[te])

        for m in models:
            t0 = time.time()
            if m == "Logistic Regression":
                model = LogisticRegression(lr=LR_LEARNING_RATE, max_iter=LR_MAX_ITER,
                                           lam=LR_LAMBDA)
            elif m == "Decision Tree":
                model = DecisionTreeClassifier(max_depth=DT_MAX_DEPTH,
                                               min_samples=DT_MIN_SAMPLES, seed=seed)
            else:
                model = RandomForestClassifier(n_trees=rf_trees, max_depth=DT_MAX_DEPTH,
                                               min_samples=DT_MIN_SAMPLES, seed=seed)
            # train and test on the SAME representation (fixes main.py mismatch)
            model.fit(Xtr_s, y_tr)
            proba = model.predict_proba(Xte_s)
            r = classification_report(y_te, model.predict(Xte_s), proba)
            rows.append({"seed": seed, "arm": arm, "model": m,
                         "n_features": X.shape[1], "secs": round(time.time() - t0, 1),
                         **{k: r[k] for k in METRICS}})
            print(f"    seed {seed} | {arm:<16} | {m:<19} | "
                  f"AUC {r['auc']:.4f}  F1 {r['f1']:.4f}")
    return rows


# ─────────────────────────────────────────────────────────────────────────────
#  Paired statistics (no scipy needed)
# ─────────────────────────────────────────────────────────────────────────────

def paired_signflip_p(d, max_exact=16, n_mc=20_000, seed=0):
    """Two-sided sign-flip permutation test on paired differences d.
    Exact for n ≤ max_exact, Monte-Carlo otherwise."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2 or np.allclose(d, 0):
        return float("nan") if n < 2 else 1.0
    obs = abs(d.mean())
    if n <= max_exact:
        signs = np.array(list(itertools.product([1, -1], repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice([1, -1], size=(n_mc, n))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= obs - 1e-12).mean())


def summarise(df):
    out = []
    for (arm, m), g in df.groupby(["arm", "model"], sort=False):
        ref_arm = "struct_full" if arm.startswith("struct_") else "full"
        ref = df[(df.arm == ref_arm) & (df.model == m)].set_index("seed")
        cur = g.set_index("seed")
        row = {"arm": arm, "model": m, "ref_arm": ref_arm, "n_seeds": len(g)}
        for k in METRICS:
            row[f"{k}_mean"] = cur[k].mean()
            row[f"{k}_std"] = cur[k].std(ddof=1) if len(g) > 1 else 0.0
        for k in ("auc", "f1"):
            if ref.empty:                                  # reference arm not run
                row[f"d_{k}_mean"] = row[f"d_{k}_std"] = row[f"d_{k}_p"] = np.nan
                continue
            d = (cur[k] - ref.loc[cur.index, k]).values   # arm − reference
            row[f"d_{k}_mean"] = d.mean()
            row[f"d_{k}_std"] = d.std(ddof=1) if len(d) > 1 else 0.0
            row[f"d_{k}_p"] = np.nan if arm == ref_arm else paired_signflip_p(d)
        out.append(row)
    return pd.DataFrame(out)


def to_markdown(s):
    lines = ["| Model | Arm | AUC (mean ± sd) | ΔAUC vs ref | p | F1 (mean ± sd) | ΔF1 vs ref | p |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        is_ref = r.arm == r.ref_arm
        dauc = "—" if is_ref else f"{r.d_auc_mean:+.4f} ± {r.d_auc_std:.4f}"
        df1 = "—" if is_ref else f"{r.d_f1_mean:+.4f} ± {r.d_f1_std:.4f}"
        pa = "—" if is_ref else f"{r.d_auc_p:.3f}"
        pf = "—" if is_ref else f"{r.d_f1_p:.3f}"
        lines.append(f"| {r.model} | {r.arm} | {r.auc_mean:.4f} ± {r.auc_std:.4f} | {dauc} | {pa} "
                     f"| {r.f1_mean:.4f} ± {r.f1_std:.4f} | {df1} | {pf} |")
    lines.append("")
    lines.append("Δ = arm − reference on the same seed/split (ref = `full`, or `struct_full` "
                 "for struct_* arms). p = two-sided paired sign-flip permutation test over seeds.")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds (default 10)")
    ap.add_argument("--seed-start", type=int, default=42)
    ap.add_argument("--rf-trees", type=int, default=RF_N_TREES)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--data-dir", default=None,
                    help="folder holding nhtsa-complaints/ and Safety-recalls/ "
                         f"(default: {config.DATA_DIR})")
    args = ap.parse_args()

    if args.data_dir:
        generate_data.KAGGLE_COMPLAINTS = os.path.join(args.data_dir, "nhtsa-complaints", "complaints.csv")
        generate_data.KAGGLE_RECALLS_1 = os.path.join(args.data_dir, "nhtsa-complaints", "recalls.csv")
        generate_data.KAGGLE_RECALLS_2 = os.path.join(args.data_dir, "Safety-recalls", "database.csv")

    complaints_df, recalls_df = generate_data.get_data()
    X_struct, y, texts, struct_names, agg = engineer_features(complaints_df, recalls_df)
    agg = agg.reset_index(drop=True)

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    print(f"\n── Ablation: {len(seeds)} seeds × {len(args.arms)} arms × "
          f"{len(args.models)} models (RF trees = {args.rf_trees}) ──")

    rows = []
    for s in seeds:
        print(f"  Seed {s}")
        rows += run_seed(s, X_struct, y, texts, struct_names, agg,
                         args.rf_trees, args.arms, args.models)
        # checkpoint after every seed so a long run is never lost
        pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "ablation_runs.csv"), index=False)

    df = pd.DataFrame(rows)
    summ = summarise(df)
    summ.to_csv(os.path.join(OUTPUT_DIR, "ablation_summary.csv"), index=False)
    md = to_markdown(summ)
    with open(os.path.join(OUTPUT_DIR, "ablation_table.md"), "w") as f:
        f.write(md + "\n")

    print("\n" + md)
    print(f"\n  Saved → {OUTPUT_DIR}/ablation_runs.csv, ablation_summary.csv, ablation_table.md")


if __name__ == "__main__":
    main()
