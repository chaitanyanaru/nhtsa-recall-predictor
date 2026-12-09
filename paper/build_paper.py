"""
build_paper.py — Fill every number in the manuscript from the pipeline outputs, then build LaTeX + PDF.
Run after: main.py, leakage.py, ablation.py, paper_figures.py
  python3 build_paper.py            → paper.md, paper.tex, paper.pdf (in this folder)
Fails loudly if any placeholder is left unfilled or a claim in the text no longer matches the data.
"""

import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.environ.get("NHTSA_OUTPUT_DIR", os.path.join(ROOT, "outputs"))
DATA = os.environ.get("NHTSA_DATA_DIR", os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(ROOT, "code"))


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def f3(x):
    return f"{x:.3f}"


def no_pos_predicted(row, pos_rate):
    return row["Recall"] == 0 and abs(row["Accuracy"] - (1 - pos_rate)) < 6e-4


def metric_table(df, pos_rate):
    lines = ["| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        prec = f3(r["Precision"]) + ("†" if no_pos_predicted(r, pos_rate) else "")
        lines.append(f"| {r['Model']} | {f3(r['Accuracy'])} | {prec} | {f3(r['Recall'])} | "
                     f"{f3(r['F1'])} | {f3(r['AUC-ROC'])} |")
    lines.append("")
    lines.append("† No positive predictions; precision is undefined and shown as 0.")
    return "\n".join(lines)


def main():
    V = {"DATE": "December 2026"}

    # ── raw data facts ───────────────────────────────────────────────────────
    import generate_data as gd
    gd.KAGGLE_COMPLAINTS = os.path.join(DATA, "nhtsa-complaints", "complaints.csv")
    gd.KAGGLE_RECALLS_1 = os.path.join(DATA, "nhtsa-complaints", "recalls.csv")
    gd.KAGGLE_RECALLS_2 = os.path.join(DATA, "Safety-recalls", "database.csv")
    c = pd.read_csv(gd.KAGGLE_COMPLAINTS, low_memory=False,
                    usecols=["components", "dateComplaintFiled", "modelYear"])
    filed = pd.to_datetime(c.dateComplaintFiled, errors="coerce")
    my = pd.to_numeric(c.modelYear, errors="coerce")
    r1 = pd.read_csv(gd.KAGGLE_RECALLS_1, low_memory=False, usecols=["Component"])
    r2 = pd.read_csv(gd.KAGGLE_RECALLS_2, low_memory=False, usecols=["Recall Component"])
    V.update({
        "N_COMPLAINTS_RAW": f"{len(c):,}",
        "N_COMPLAINTS_KEPT": f"{int(c.components.apply(gd._norm_component).notna().sum()):,}",
        "FILED_MIN": filed.min().strftime("%B %Y"), "FILED_MAX": filed.max().strftime("%B %Y"),
        "MY_MIN": str(int(my.min())), "MY_MAX": str(int(my.max())),
        "N_REC1_RAW": f"{len(r1):,}", "N_REC2_RAW": f"{len(r2):,}",
        "N_REC1_KEPT": f"{int(r1.Component.apply(gd._norm_component).notna().sum()):,}",
        "N_REC2_KEPT": f"{int(r2['Recall Component'].apply(gd._norm_component).notna().sum()):,}",
    })
    facts0 = json.load(open(os.path.join(OUT, "run_facts.json")))
    V["N_RECALL_KEYS"] = f"{facts0['n_recall_keys']:,}"

    # ── P1 (main.py) ─────────────────────────────────────────────────────────
    facts = json.load(open(os.path.join(OUT, "run_facts.json")))
    p1 = pd.read_csv(os.path.join(OUT, "results_table.csv"))
    P1 = p1.set_index("Model")
    V.update({
        "N_GROUPS": f"{facts['n_groups']:,}", "POS_RATE": pct(facts["pos_rate"], 1),
        "N_FEATURES": str(facts["n_features"]),
        "N_TRAIN": f"{facts['n_train']:,}", "N_VAL": f"{facts['n_val']:,}", "N_TEST": f"{facts['n_test']:,}",
        "RS_LR_AUC": f"{P1.loc['Logistic Regression', 'AUC-ROC']:.2f}",
        "RS_RF_AUC": f3(P1.loc["Random Forest", "AUC-ROC"]),
        "RS_LR_F1": f3(P1.loc["Logistic Regression", "F1"]),
        "RS_BEST_AUC": f"{P1['AUC-ROC'].max():.2f}",
        "TABLE_P1": metric_table(p1, facts["pos_test"]),
        "LR_ITERS": str(facts["lr_iters"]), "LR_LOSS": f"{facts['lr_final_loss']:.2f}",
    })
    cm_lr, cm_rf = facts["cm_Logistic Regression"], facts["cm_Random Forest"]
    V.update({"LR_TP": str(cm_lr["TP"]), "LR_FP": str(cm_lr["FP"]),
              "RF_TP": str(cm_rf["TP"]), "RF_FP": str(cm_rf["FP"]),
              "N_TEST_POS": str(cm_lr["TP"] + cm_lr["FN"])})

    imp = pd.read_csv(os.path.join(OUT, "feature_importance.csv"))
    rf_top = imp.sort_values("rf_gini", ascending=False).feature.head(3).str.replace("tfidf_", "").tolist()
    lr_top = imp.sort_values("lr_abs_weight", ascending=False).feature.head(3).tolist()
    assert lr_top == ["make_recall_history", "tfidf_recall", "tfidf_nhtsa"], lr_top  # sentence in §5.2
    assert set(rf_top) == {"nhtsa", "recall", "number"}, rf_top               # abstract sentence
    V.update({"RF_TOP1": rf_top[0], "RF_TOP2": rf_top[1], "RF_TOP3": rf_top[2]})
    I = imp.set_index("feature")
    for key, feat in [("CRASH", "crash_rate"), ("FIRE", "fire_rate"), ("PRIOR", "component_risk")]:
        V[f"RANK_{key}_LR"] = str(int(I.loc[feat, "lr_rank"]))
        V[f"RANK_{key}_RF"] = str(int(I.loc[feat, "rf_rank"]))

    # ── audit + P2 (leakage.py) ──────────────────────────────────────────────
    la = json.load(open(os.path.join(OUT, "leakage_audit.json")))
    a, pre = la["audit"], la["pre_recall_split"]
    V.update({
        "PCT_AFTER": pct(a["share_pos_complaints_filed_after_recall"]),
        "PCT_BEFORE_MEDIAN": pct(a["share_pos_recall_before_median_complaint"]),
        "PCT_BEFORE_FIRST": pct(a["share_pos_recall_before_first_complaint"]),
        "PCT_RECALL_POS": pct(a["share_complaints_mentioning_recall_pos"]),
        "PCT_RECALL_NEG": pct(a["share_complaints_mentioning_recall_neg"]),
        "N_POS": f"{a['n_positive_groups']:,}", "N_POS_DATED": f"{a['positive_groups_with_recall_date']:,}",
        "P2_REMOVED": f"{pre['complaints_removed']:,}", "P2_GROUPS": f"{pre['n_groups']:,}",
        "P2_POS": pct(pre["pos_rate"], 1),
    })
    assert pre["recall_in_vocab"] is True  # sentence in §5.3
    p2 = pd.read_csv(os.path.join(OUT, "pre_recall_split_results.csv"))
    P2 = p2.set_index("Model")
    V.update({"PRE_LR_AUC": f"{P2.loc['Logistic Regression', 'AUC-ROC']:.2f}",
              "PRE_DT_AUC": f"{P2.loc['Decision Tree', 'AUC-ROC']:.2f}",
              "PRE_RF_AUC": f"{P2.loc['Random Forest', 'AUC-ROC']:.2f}"})
    pos_test_p2 = 1 - P2.loc["Majority Baseline", "Accuracy"]
    V["TABLE_P2"] = metric_table(p2, pos_test_p2)

    # ── P3 ───────────────────────────────────────────────────────────────────
    t = pd.read_csv(os.path.join(OUT, "temporal_results.csv"))
    tf = t[(t.arm == "full") & (t.Model != "Majority Baseline")]
    g = tf.groupby("Model")["AUC-ROC"]
    for m, k in [("Logistic Regression", "LR"), ("Decision Tree", "DT"), ("Random Forest", "RF")]:
        V[f"P3_{k}_MEAN"] = f"{g.mean()[m]:.2f}"
        V[f"P3_{k}_STD"] = f"{g.std(ddof=1)[m]:.2f}"
    assert tf[tf.Model == "Logistic Regression"]["AUC-ROC"].min() > 0.55        # "consistently above chance"
    rf_zero = int(((tf.Model == "Random Forest") & (tf.F1 == 0)).sum())
    assert rf_zero >= 3, rf_zero                                                # "most settings"
    V["P3_MAX_F1"] = f"{np.ceil(tf.F1.max() * 100) / 100:.2f}"
    V.update({"P3_NTR_MIN": f"{t.n_train.min():,}", "P3_NTR_MAX": f"{t.n_train.max():,}",
              "P3_POS_MIN": pct(min(t.pos_train.min(), t.pos_test.min()), 1),
              "P3_POS_MAX": pct(max(t.pos_train.max(), t.pos_test.max()), 1)})
    piv = tf.pivot_table(index=["T1", "T2", "H", "n_train", "n_test", "pos_test"], columns="Model",
                         values=["AUC-ROC", "F1"]).reset_index()
    lines = ["| T₁ → T₂ (H) | train / test groups | test pos. | LR AUC | DT AUC | RF AUC | LR F1 | DT F1 | RF F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in piv.iterrows():
        lines.append(f"| {int(r.T1.iloc[0])} → {int(r.T2.iloc[0])} ({int(r.H.iloc[0])}y) | "
                     f"{int(r.n_train.iloc[0]):,} / {int(r.n_test.iloc[0]):,} | {pct(r.pos_test.iloc[0], 1)} | "
                     + " | ".join(f3(r[("AUC-ROC", m)]) for m in ["Logistic Regression", "Decision Tree", "Random Forest"])
                     + " | " + " | ".join(f3(r[("F1", m)]) for m in ["Logistic Regression", "Decision Tree", "Random Forest"]) + " |")
    lines.append(f"| **Mean ± sd** | | | {V['P3_LR_MEAN']} ± {V['P3_LR_STD']} | {V['P3_DT_MEAN']} ± {V['P3_DT_STD']} | "
                 f"{V['P3_RF_MEAN']} ± {V['P3_RF_STD']} | | | |")
    V["TABLE_P3"] = "\n".join(lines)
    ta = t[(t.Model == "Logistic Regression")].groupby("arm")["AUC-ROC"].mean()
    for arm in ["full", "no_prior", "shuffled", "onehot"]:
        V[f"P3A_LR_{arm}"] = f3(ta[arm])

    # ── ablation (P1, 10 seeds) ──────────────────────────────────────────────
    s = pd.read_csv(os.path.join(OUT, "ablation_summary.csv"))
    assert (s.n_seeds == 10).all(), s.n_seeds.unique()
    S = s.set_index(["arm", "model"])
    V["ABL_LR_FULL_AUC"] = f"{S.loc[('full', 'Logistic Regression'), 'auc_mean']:.3f} ± {S.loc[('full', 'Logistic Regression'), 'auc_std']:.3f}"
    V["ABL_RF_FULL_AUC"] = f"{S.loc[('full', 'Random Forest'), 'auc_mean']:.3f} ± {S.loc[('full', 'Random Forest'), 'auc_std']:.3f}"
    order = ["full", "no_prior", "onehot", "shuffled", "struct_full", "struct_no_prior"]
    lines = ["| Model | Variant | AUC | ΔAUC | p | F1 | ΔF1 | p |", "|---|---|---|---|---|---|---|---|"]
    for m in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        for arm in order:
            r = S.loc[(arm, m)]
            ref = arm == r.ref_arm
            d = lambda k: "—" if ref else f"{r[f'd_{k}_mean']:+.3f} ± {r[f'd_{k}_std']:.3f}"
            p = lambda k: "—" if ref else f"{r[f'd_{k}_p']:.3f}"
            lines.append(f"| {m if arm == 'full' else ''} | {arm} | {r.auc_mean:.3f} ± {r.auc_std:.3f} | {d('auc')} | {p('auc')} | "
                         f"{r.f1_mean:.3f} ± {r.f1_std:.3f} | {d('f1')} | {p('f1')} |")
    lines.append("")
    lines.append("Reference for `struct_*` rows is `struct_full` (no TF-IDF); for the others, `full`. "
                 "p: two-sided paired sign-flip permutation test over 10 seeds (smallest attainable p ≈ 0.002).")
    V["TABLE_ABL"] = "\n".join(lines)
    txt = s[s.arm.isin(["no_prior", "shuffled"])]
    V["ABL_MAX_ABS_D"] = f"{txt.d_auc_mean.abs().max():.3f}"
    sl = S.loc[("struct_no_prior", "Logistic Regression")]; sr = S.loc[("struct_no_prior", "Random Forest")]
    ol = S.loc[("onehot", "Logistic Regression")]; orf = S.loc[("onehot", "Random Forest")]
    V["ABL_ONEHOT_SENTENCE"] = (
        f"Replacing the prior with a one-hot component encoding changes mean AUC by {ol.d_auc_mean:+.3f} "
        f"(LR, p = {ol.d_auc_p:.3f}) and {orf.d_auc_mean:+.3f} (RF, p = {orf.d_auc_p:.3f}).")
    V["ABL_STRUCT_SENTENCE"] = (
        f"Without text features, the structured-only models are much weaker "
        f"(LR AUC {S.loc[('struct_full', 'Logistic Regression'), 'auc_mean']:.3f}), and removing the prior changes "
        f"mean AUC by {sl.d_auc_mean:+.3f} (LR, p = {sl.d_auc_p:.3f}) and {sr.d_auc_mean:+.3f} (RF, p = {sr.d_auc_p:.3f}). "
        "There, the prior is the only feature that identifies the component, so this comparison cannot separate the "
        "expert values from component identity.")

    # ── fill ─────────────────────────────────────────────────────────────────
    tpl = open(os.path.join(HERE, "paper_template.md")).read()
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: V[m.group(1)], tpl)
    left = re.findall(r"\{\{\w+\}\}|\[GitHub|TODO|XXX", out)
    assert not left, left
    open(os.path.join(HERE, "paper.md"), "w").write(out)
    print("  paper.md written")

    # ── figures + LaTeX + PDF ────────────────────────────────────────────────
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    for f in ["fig2_roc.png", "fig3_confusion.png", "fig4_feature_importance.png", "fig7_protocols.png", "fig8_timing.png"]:
        shutil.copy(os.path.join(OUT, f), os.path.join(HERE, "figures", f))
    subprocess.run(["pandoc", "paper.md", "-s", "-o", "paper.tex", "--number-sections",
                    "--columns=200"], cwd=HERE, check=True)
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
                       cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    print("  paper.tex, paper.pdf written")


if __name__ == "__main__":
    main()
