"""
Evaluation Metrics — pure NumPy
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
=================================
Implements confusion matrix, precision, recall, F1, and AUC-ROC from scratch.

LEARNING POINT ──────────────────────────────────────────────────────────────
For an imbalanced recall-prediction problem, accuracy is misleading.
If only 28 % of groups are recalled, a model that always predicts 0
achieves 72 % accuracy — but is completely useless.

Better metrics:
  Precision  = TP / (TP + FP)   — "of all we flagged, how many truly recalled?"
  Recall     = TP / (TP + FN)   — "of all true recalls, how many did we find?"
  F1         = 2·P·R / (P+R)    — harmonic mean, balances both
  AUC-ROC    — area under Receiver Operating Characteristic curve
               measures ranking quality independent of threshold
               Random = 0.50, Perfect = 1.00
"""

import numpy as np


def confusion_matrix(y_true, y_pred):
    """Returns [[TN, FP], [FN, TP]] as 2×2 array."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    TN = int(((y_true == 0) & (y_pred == 0)).sum())
    FP = int(((y_true == 0) & (y_pred == 1)).sum())
    FN = int(((y_true == 1) & (y_pred == 0)).sum())
    TP = int(((y_true == 1) & (y_pred == 1)).sum())
    return np.array([[TN, FP], [FN, TP]])


def classification_report(y_true, y_pred, y_proba=None):
    """Returns dict of accuracy, precision, recall, F1, AUC."""
    cm  = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]

    acc  = (TP + TN) / max(1, TP + TN + FP + FN)
    prec = TP / max(1, TP + FP)
    rec  = TP / max(1, TP + FN)
    f1   = 2 * prec * rec / max(1e-9, prec + rec)
    auc  = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    return {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1":        round(f1,   4),
        "auc":       round(auc,  4) if auc is not None else None,
        "confusion_matrix": cm,
    }


def roc_curve(y_true, y_proba):
    """
    Returns (fpr, tpr) arrays for plotting ROC.
    Sweeps thresholds from 1→0, recording FPR and TPR at each.
    """
    y_true  = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    thresholds = np.sort(np.unique(y_proba))[::-1]

    fprs, tprs = [0.0], [0.0]
    P = max(1, y_true.sum())
    N = max(1, (1 - y_true).sum())

    for thr in thresholds:
        pred = (y_proba >= thr).astype(int)
        TP = ((y_true == 1) & (pred == 1)).sum()
        FP = ((y_true == 0) & (pred == 1)).sum()
        fprs.append(FP / N)
        tprs.append(TP / P)

    fprs.append(1.0); tprs.append(1.0)
    return np.array(fprs), np.array(tprs)


def roc_auc_score(y_true, y_proba):
    """Trapezoidal AUC."""
    fpr, tpr = roc_curve(y_true, y_proba)
    return float(np.trapezoid(tpr, fpr))


def precision_recall_curve(y_true, y_proba):
    """Returns (precision, recall) arrays for PR curve."""
    y_true  = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    thresholds = np.sort(np.unique(y_proba))[::-1]

    precisions, recalls = [], []
    for thr in thresholds:
        pred = (y_proba >= thr).astype(int)
        TP = ((y_true == 1) & (pred == 1)).sum()
        FP = ((y_true == 0) & (pred == 1)).sum()
        FN = ((y_true == 1) & (pred == 0)).sum()
        p = TP / max(1, TP + FP)
        r = TP / max(1, TP + FN)
        precisions.append(p)
        recalls.append(r)

    return np.array(precisions), np.array(recalls)


def print_results_table(results: dict):
    """Pretty-print a comparison table of all models."""
    print("\n" + "=" * 72)
    print(f"{'Model':<28} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 72)
    for name, r in results.items():
        auc_str = f"{r['auc']:.4f}" if r["auc"] else "  n/a "
        print(f"{name:<28} {r['accuracy']:>6.4f} {r['precision']:>6.4f} "
              f"{r['recall']:>6.4f} {r['f1']:>6.4f} {auc_str:>6}")
    print("=" * 72)
