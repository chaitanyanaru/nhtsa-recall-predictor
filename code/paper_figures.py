"""
paper_figures.py — Figures specific to the leakage audit (run after main.py and leakage.py)
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
==========================================================================================
  fig7_protocols.png  AUC of each model under the three evaluation protocols
  fig8_timing.png     When complaints in recalled groups were filed, relative to the recall
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import generate_data as gd
import leakage as L
from config import MIN_COMPLAINTS_PER_GROUP, OUTPUT_DIR

MODELS = ["Logistic Regression", "Decision Tree", "Random Forest"]
COLORS = ["#2a6f97", "#a9a9a9", "#d1495b"]


def fig_protocols():
    rnd = pd.read_csv(os.path.join(OUTPUT_DIR, "results_table.csv")).set_index("Model")
    pre = pd.read_csv(os.path.join(OUTPUT_DIR, "pre_recall_split_results.csv")).set_index("Model")
    tmp = pd.read_csv(os.path.join(OUTPUT_DIR, "temporal_results.csv"))
    tmp = tmp[tmp.arm == "full"].groupby("Model")["AUC-ROC"].agg(["mean", "std"])

    labels = ["Random split\n(standard)", "Random split,\npost-recall complaints removed",
              "Prospective\n(mean of 5 cutoffs)"]
    x = np.arange(len(labels)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, m in enumerate(MODELS):
        vals = [rnd.loc[m, "AUC-ROC"], pre.loc[m, "AUC-ROC"], tmp.loc[m, "mean"]]
        err = [0, 0, tmp.loc[m, "std"]]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[i], label=m)
        ax.errorbar(x[2] + (i - 1) * w, vals[2], yerr=err[2], color="black", capsize=3, lw=1)
        for b, v, e in zip(bars, vals, err):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="black", lw=0.8, ls="--"); ax.text(-0.45, 0.505, "chance (0.5)", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.4, 0.9); ax.set_ylabel("Test AUC-ROC")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8, loc="upper right")
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "fig7_protocols.png"); plt.savefig(p, dpi=200); plt.close()
    print("  Saved", p)


def fig_timing():
    complaints, _ = gd.get_data()
    rd = L.recall_dates()
    c = complaints.rename(columns={"COMPDESC": "COMP"}).copy()
    c["FILED"] = pd.to_datetime(c["DATEA"], errors="coerce", format="mixed")
    n = c.groupby(L.KEY)["CMPLID"].transform("count")
    c = c[n >= MIN_COMPLAINTS_PER_GROUP]
    first = rd.dropna(subset=["RDATE"]).groupby(L.KEY)["RDATE"].min().reset_index()
    cp = c.merge(first, on=L.KEY, how="inner")
    delta_years = (cp.FILED - cp.RDATE).dt.days / 365.25
    delta_years = delta_years.clip(-6, 10)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(delta_years[delta_years < 0], bins=np.arange(-6, 0.01, 0.25), color="#2a6f97", label="filed before recall")
    ax.hist(delta_years[delta_years >= 0], bins=np.arange(0, 10.01, 0.25), color="#d1495b", label="filed after recall")
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("Complaint filing date minus first recall date (years; clipped to [-6, 10])")
    ax.set_ylabel("Complaints in recalled groups")
    share = float((delta_years > 0).mean())
    ax.set_title(f"{share:.0%} of complaints in recalled groups were filed after the recall", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "fig8_timing.png"); plt.savefig(p, dpi=200); plt.close()
    print("  Saved", p)


if __name__ == "__main__":
    fig_protocols()
    fig_timing()
