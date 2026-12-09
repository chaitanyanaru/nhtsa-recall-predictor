"""
main.py — End-to-end pipeline
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
==============================
Run: python3 main.py

Steps
  1. Load (or generate) NHTSA data
  2. Engineer features
  3. Train/evaluate four models
  4. Generate all figures
  5. Print final results table
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from config import *
from generate_data        import get_data
from feature_engineering  import engineer_features, fit_tfidf, transform_tfidf
from models               import (LogisticRegression,
                                   DecisionTreeClassifier,
                                   RandomForestClassifier,
                                   MajorityClassBaseline,
                                   train_test_split, standardise)
from evaluate             import (classification_report, roc_curve,
                                   roc_auc_score, print_results_table)
from visualize            import (plot_eda, plot_roc_curves,
                                   plot_confusion_matrices,
                                   plot_feature_importance,
                                   plot_learning_curve,
                                   plot_metric_comparison)


def main():
    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║  NHTSA Recall Predictor — main pipeline (seed 42)            ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    # ── 1. Data ───────────────────────────────────────────────────────────
    complaints_df, recalls_df = get_data()

    # ── 2. Structural features + raw texts (TF-IDF deferred until after split)
    X_struct, y, texts, struct_names, agg_df = engineer_features(
        complaints_df, recalls_df
    )

    # ── 3. Stratified split — returns arrays AND row indices ──────────────
    (X_str_tr, X_str_val, X_str_te,
     y_train,  y_val,     y_test,
     train_idx, val_idx,  test_idx) = train_test_split(
        X_struct, y, test_size=TEST_SIZE, val_size=VAL_SIZE, seed=RANDOM_STATE
    )
    print(f"\n── Split (stratified) ───────────────────────────────────────────")
    print(f"  Train: {len(y_train):,}  Val: {len(y_val):,}  Test: {len(y_test):,}")
    print(f"  Positive rate — train: {y_train.mean():.1%}  "
          f"val: {y_val.mean():.1%}  test: {y_test.mean():.1%}")

    # ── 4. make_recall_history — fit on training groups ONLY ─────────────
    # Per-make historical recall rate derived from training labels only.
    # Mapped to val/test without exposing their labels → zero leakage.
    import pandas as pd
    train_agg  = agg_df.iloc[train_idx]
    make_rate  = train_agg.groupby("MAKETXT")["label"].mean()
    fill_rate  = float(y_train.mean())          # fallback for unseen makes
    make_hist  = (agg_df["MAKETXT"]
                  .map(make_rate)
                  .fillna(fill_rate)
                  .values.astype(np.float32))

    X_str_tr  = np.column_stack([X_str_tr,  make_hist[train_idx]])
    X_str_val = np.column_stack([X_str_val, make_hist[val_idx]])
    X_str_te  = np.column_stack([X_str_te,  make_hist[test_idx]])
    struct_names = struct_names + ["make_recall_history"]
    print(f"\n── make_recall_history added ({len(make_rate):,} unique makes) ───")

    # ── 5. TF-IDF — fit on training texts only, transform val/test ────────
    train_texts = [texts[i] for i in train_idx]
    val_texts   = [texts[i] for i in val_idx]
    test_texts  = [texts[i] for i in test_idx]

    vocab, idf      = fit_tfidf(train_texts, max_features=TFIDF_MAX_FEATURES)
    X_tfidf_tr      = transform_tfidf(train_texts, vocab, idf)
    X_tfidf_val     = transform_tfidf(val_texts,   vocab, idf)
    X_tfidf_te      = transform_tfidf(test_texts,  vocab, idf)
    tfidf_names     = [f"tfidf_{w}" for w in vocab]

    # ── 6. Concatenate struct + TF-IDF for each partition ─────────────────
    X_train = np.hstack([X_str_tr,  X_tfidf_tr])
    X_val   = np.hstack([X_str_val, X_tfidf_val])
    X_test  = np.hstack([X_str_te,  X_tfidf_te])
    feature_names = struct_names + tfidf_names

    print(f"\n── Feature Matrix ───────────────────────────────────────────────")
    print(f"  Shape: {X_train.shape[0]:,} train × {X_train.shape[1]:,} features")
    print(f"    Structural (incl. make_recall_history): {len(struct_names)}")
    print(f"    TF-IDF                                : {len(tfidf_names)}")

    # ── Standardise (fit on train only) ──────────────────────────────────
    X_train_s, X_val_s, X_test_s, mu, sigma = standardise(X_train, X_val, X_test)

    # ── 7. Train models ───────────────────────────────────────────────────
    print("\n── Training ─────────────────────────────────────────────────────")

    models = {}

    # Baseline
    print("  [1/4] Majority-class baseline")
    bl = MajorityClassBaseline().fit(X_train_s, y_train)
    models["Majority Baseline"] = bl

    # Logistic Regression
    print("  [2/4] Logistic Regression")
    lr = LogisticRegression(lr=LR_LEARNING_RATE,
                             max_iter=LR_MAX_ITER,
                             lam=LR_LAMBDA)
    lr.fit(X_train_s, y_train)
    models["Logistic Regression"] = lr

    # Decision Tree
    print("  [3/4] Decision Tree (CART)")
    dt = DecisionTreeClassifier(max_depth=DT_MAX_DEPTH,
                                 min_samples=DT_MIN_SAMPLES,
                                 seed=RANDOM_STATE)   # seeded: feature subsets are random
    # Trees are trained on the SAME standardised matrix they are evaluated on.
    # (Earlier versions trained on raw X_train but scored on X_test_s, which
    #  misaligned every split threshold — fixed.)
    dt.fit(X_train_s, y_train)
    models["Decision Tree"] = dt

    # Random Forest
    print(f"  [4/4] Random Forest ({RF_N_TREES} trees)")
    rf = RandomForestClassifier(n_trees=RF_N_TREES,
                                 max_depth=DT_MAX_DEPTH,
                                 min_samples=DT_MIN_SAMPLES,
                                 seed=RANDOM_STATE)
    rf.fit(X_train_s, y_train)
    models["Random Forest"] = rf

    # ── 5. Evaluate on test set ───────────────────────────────────────────
    print("\n── Evaluation on Test Set ───────────────────────────────────────")
    results  = {}
    roc_data = {}
    cm_data  = {}

    for name, model in models.items():
        # All models now use the same standardised test set
        Xte = X_test_s

        proba = model.predict_proba(Xte)
        pred  = model.predict(Xte)

        r = classification_report(y_test, pred, proba)
        results[name] = r
        cm_data[name] = r["confusion_matrix"]

        fpr, tpr = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        roc_data[name] = (fpr, tpr, auc)

    print_results_table(results)

    # ── 6. Save results table to CSV ─────────────────────────────────────
    rows = []
    for name, r in results.items():
        rows.append({"Model": name,
                     "Accuracy":  r["accuracy"],
                     "Precision": r["precision"],
                     "Recall":    r["recall"],
                     "F1":        r["f1"],
                     "AUC-ROC":   r["auc"]})
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "results_table.csv"), index=False
    )
    print(f"\n  Results saved → outputs/results_table.csv")

    # ── 6b. Feature importances for all three learned models (review M9) ──
    imp = pd.DataFrame({
        "feature": feature_names,
        "lr_abs_weight": np.abs(lr.w),
        "lr_weight": lr.w,
        "dt_gini": dt.feature_importances_,
        "rf_gini": rf.feature_importances_,
    })
    for col in ["lr_abs_weight", "dt_gini", "rf_gini"]:
        imp[col.replace("_abs_weight", "").replace("_gini", "") + "_rank"] = (
            imp[col].rank(ascending=False, method="min").astype(int))
    imp.sort_values("lr_abs_weight", ascending=False).to_csv(
        os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)
    print("  Feature importances → outputs/feature_importance.csv")
    print(imp[imp.feature.isin(struct_names)]
          [["feature", "lr_rank", "dt_rank", "rf_rank"]].to_string(index=False))

    # ── 6c. Run facts for the paper (counts, convergence, confusion) ──────
    facts = {
        "n_groups": len(y), "pos_rate": float(y.mean()),
        "n_recall_keys": int(len(recalls_df)),
        "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
        "pos_train": float(y_train.mean()), "pos_val": float(y_val.mean()),
        "pos_test": float(y_test.mean()),
        "n_features": X_train.shape[1],
        "lr_iters": len(lr.loss_history), "lr_final_loss": float(lr.loss_history[-1]),
    }
    for name, r in results.items():
        (tn, fp), (fn, tp) = r["confusion_matrix"]
        facts[f"cm_{name}"] = dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))
    import json
    with open(os.path.join(OUTPUT_DIR, "run_facts.json"), "w") as f:
        json.dump(facts, f, indent=2)
    pd.Series(agg_df.index[test_idx]).to_csv(
        os.path.join(OUTPUT_DIR, "test_group_index.csv"), index=False, header=["row"])

    # ── 7. Figures ────────────────────────────────────────────────────────
    print("\n── Generating Figures ───────────────────────────────────────────")
    plot_eda(agg_df)
    plot_roc_curves(roc_data)
    plot_confusion_matrices(cm_data)
    plot_feature_importance(feature_names, rf.feature_importances_)
    plot_learning_curve(lr.loss_history, "Logistic Regression")
    plot_metric_comparison(results)

    print("\n  All outputs saved to outputs/")

    return results


if __name__ == "__main__":
    main()
