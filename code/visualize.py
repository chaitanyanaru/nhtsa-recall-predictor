"""
Visualisation — Matplotlib, seaborn
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
==========================================================
All figures saved to outputs/ as high-res PNGs.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
from config import OUTPUT_DIR

# ── consistent plot style ──────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "font.size":          11,
    "axes.titlesize":     13,
    "axes.labelsize":     11,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "figure.dpi":         150,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
})
PALETTE = ["#2c7bb6", "#d7191c", "#1a9641", "#fdae61", "#abd9e9"]


# ──────────────────────────────────────────────────────────────────────────────
def plot_eda(agg_df: pd.DataFrame):
    """Four-panel EDA figure."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("EDA: NHTSA Complaint Dataset Overview", fontsize=14, fontweight="bold")

    # 1. Complaints per component
    ax = axes[0, 0]
    comp_counts = agg_df.groupby("COMPDESC")["complaint_count"].sum().sort_values()
    comp_counts.plot(kind="barh", ax=ax, color=PALETTE[0], edgecolor="white")
    ax.set_title("Total Complaints by Component")
    ax.set_xlabel("Total Complaint Count")
    ax.set_ylabel("")

    # 2. Recall rate per component
    ax = axes[0, 1]
    recall_rate = agg_df.groupby("COMPDESC")["label"].mean().sort_values()
    bars = recall_rate.plot(kind="barh", ax=ax, color=PALETTE[1], edgecolor="white")
    ax.set_title("Recall Rate by Component")
    ax.set_xlabel("Fraction of Groups Recalled")
    ax.axvline(agg_df["label"].mean(), color="black", ls="--", lw=1, label="Overall mean")
    ax.legend(fontsize=9)

    # 3. Complaint count distribution (recalled vs not)
    ax = axes[1, 0]
    recalled     = agg_df[agg_df["label"] == 1]["complaint_count"]
    not_recalled = agg_df[agg_df["label"] == 0]["complaint_count"]
    bins = np.linspace(0, np.percentile(agg_df["complaint_count"], 95), 30)
    ax.hist(not_recalled.clip(upper=bins[-1]), bins=bins, alpha=0.6,
            label="Not Recalled", color=PALETTE[0], density=True)
    ax.hist(recalled.clip(upper=bins[-1]),     bins=bins, alpha=0.6,
            label="Recalled",     color=PALETTE[1], density=True)
    ax.set_title("Complaint Count Distribution")
    ax.set_xlabel("Complaint Count (clipped at 95th pct)")
    ax.set_ylabel("Density")
    ax.legend()

    # 4. Crash rate vs recall label
    ax = axes[1, 1]
    crash_by_label = agg_df.groupby("label")["crash_rate"].mean()
    fire_by_label  = agg_df.groupby("label")["fire_rate"].mean()
    x = np.arange(2)
    w = 0.35
    ax.bar(x - w/2, crash_by_label.values, w, label="Crash Rate", color=PALETTE[0])
    ax.bar(x + w/2, fire_by_label.values,  w, label="Fire Rate",  color=PALETTE[1])
    ax.set_xticks(x)
    ax.set_xticklabels(["Not Recalled", "Recalled"])
    ax.set_title("Crash & Fire Rate by Recall Label")
    ax.set_ylabel("Mean Rate")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig1_eda.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_roc_curves(roc_data: dict):
    """Overlay ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")

    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), PALETTE):
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC={auc:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models on Test Set")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    path = os.path.join(OUTPUT_DIR, "fig2_roc.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_confusion_matrices(cm_data: dict):
    """Side-by-side confusion matrices."""
    n = len(cm_data)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cm_data.items()):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ticks = [0, 1]
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_xticklabels(["No Recall", "Recall"])
        ax.set_yticklabels(["No Recall", "Recall"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]),
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig3_confusion.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_feature_importance(feature_names, importances, top_n=20):
    """Top-N feature importances from Random Forest."""
    idx = np.argsort(importances)[-top_n:]
    names = [feature_names[i] for i in idx]
    vals  = importances[idx]

    # shorten tfidf_ prefix for readability
    names = [n.replace("tfidf_", "TF-IDF: ") for n in names]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [PALETTE[2] if "TF-IDF" in n else PALETTE[0] for n in names]
    ax.barh(names, vals, color=colors, edgecolor="white")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)", fontweight="bold")
    ax.set_xlabel("Mean Impurity Decrease (normalized)")

    patches = [
        mpatches.Patch(color=PALETTE[0], label="Structural / Safety Feature"),
        mpatches.Patch(color=PALETTE[2], label="TF-IDF Text Feature"),
    ]
    ax.legend(handles=patches, fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig4_feature_importance.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_learning_curve(loss_history: list, model_name: str):
    """Training loss vs iteration."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(loss_history, color=PALETTE[0], lw=2)
    ax.set_title(f"{model_name} — Training Loss Curve")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cross-entropy Loss")
    path = os.path.join(OUTPUT_DIR, "fig5_lr_loss.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


def plot_metric_comparison(results: dict):
    """Bar chart comparing F1 and AUC across models."""
    names  = list(results.keys())
    f1s    = [results[n]["f1"]  for n in names]
    aucs   = [results[n]["auc"] if results[n]["auc"] else 0 for n in names]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, f1s,  w, label="F1 Score", color=PALETTE[0])
    ax.bar(x + w/2, aucs, w, label="AUC-ROC",  color=PALETTE[1])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim([0, 1.05])
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: F1 and AUC-ROC on Test Set", fontweight="bold")
    ax.legend()
    ax.axhline(0.5, color="black", ls="--", lw=1, alpha=0.5)

    path = os.path.join(OUTPUT_DIR, "fig6_model_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")
