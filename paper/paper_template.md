---
title: "Post-Recall Complaints Inflate Random-Split Evaluation of Vehicle Recall Prediction: An Audit and a Prospective Benchmark on NHTSA Consumer Complaints"
author: '`Chaitanya Naru\\ Independent Researcher\\ \texttt{chaitanya.naru@gmail.com}`{=latex}'
date: "{{DATE}}"
documentclass: article
classoption: [11pt]
geometry: margin=1in
fontfamily: lmodern
colorlinks: true
linkcolor: blue
urlcolor: blue
header-includes: |
  \usepackage{newunicodechar}
  \newunicodechar{±}{\ensuremath{\pm}}
  \newunicodechar{Δ}{\ensuremath{\Delta}}
  \newunicodechar{→}{\ensuremath{\rightarrow}}
  \newunicodechar{≤}{\ensuremath{\leq}}
  \newunicodechar{≥}{\ensuremath{\geq}}
  \newunicodechar{−}{\ensuremath{-}}
  \newunicodechar{†}{\ensuremath{^\dagger}}
  \newunicodechar{≈}{\ensuremath{\approx}}
  \newunicodechar{λ}{\ensuremath{\lambda}}
  \newunicodechar{₁}{\ensuremath{_1}}
  \newunicodechar{₂}{\ensuremath{_2}}
  \usepackage{caption}
  \captionsetup{font=small}
  \usepackage{float}
  \usepackage{xurl}
  \floatplacement{figure}{htbp}
abstract: |
  Consumer complaints filed with the U.S. National Highway Traffic Safety Administration (NHTSA) are widely proposed as an early-warning signal for vehicle safety recalls, and supervised models that predict recalls from complaints are typically evaluated with a random train/test split over vehicle groups. We show that this protocol substantially overstates predictive value on public NHTSA data. Using {{N_COMPLAINTS_KEPT}} complaints aggregated into {{N_GROUPS}} (make, model, model year, component) groups, three classifiers implemented in NumPy reach a test AUC-ROC of up to {{RS_BEST_AUC}} under a random split. A date-aware audit, however, finds that {{PCT_AFTER}} of complaints in recalled groups were filed *after* the recall was issued, and the most important features are the tokens "nhtsa", "recall" and "number" — owners citing an existing recall. Removing post-recall complaints lowers AUC to {{PRE_LR_AUC}} (logistic regression), and a prospective rolling-origin evaluation, in which models see only complaints filed before a cutoff and must predict recalls issued afterwards, yields AUC {{P3_LR_MEAN}} ± {{P3_LR_STD}} for logistic regression across five cutoffs, with F1 below {{P3_MAX_F1}} at the default threshold. A hand-specified component-risk prior, which we originally proposed as a contribution, adds nothing measurable to the full feature set under either protocol; a plain one-hot encoding of the component does at least as well. We release the deterministic pipeline, the leakage audit and the prospective protocol so that future work on complaint-driven recall prediction can be evaluated without post-outcome information.

  \textbf{Keywords:} vehicle recall prediction; NHTSA consumer complaints; data leakage; temporal evaluation; text classification; automotive safety.
---

# Introduction

Vehicle safety recalls are a central instrument of U.S. motor-vehicle safety regulation; NHTSA's annual report states that recalls issued in 2023 covered nearly 35 million vehicles [20]. Owner complaints submitted to NHTSA contain free-text narratives together with structured flags for crashes, fires and injuries, and they are often described as a leading indicator of defects [1, 8]. This has motivated supervised models that predict, for a vehicle group, whether a recall will occur from the complaints filed about it [2, 3].

The value of such a model depends on *when* its inputs become available. A complaint written after a recall is announced is not an early warning: it often cites the recall itself. If such complaints are aggregated into the features of the group whose recall is the prediction target, and the data are split at random, a classifier can score well by recognising post-recall language. This is a textbook case of target leakage [10, 11]. Public complaint and recall tables are joined on vehicle attributes, not on dates, so the problem is easy to introduce and hard to notice.

This paper began as a conventional recall predictor with a hand-specified component-risk prior. A date-aware re-analysis showed that most of its apparent skill came from post-recall complaints. We therefore report the analysis as an audit, with four contributions:

1. **A leakage audit** of the standard (make, model, year, component) labelling of NHTSA complaints, quantifying how many complaints in recalled groups post-date the recall and showing that the most predictive features are post-recall vocabulary (Section 5.2).
2. **A three-protocol comparison** — random split, random split with post-recall complaints removed, and a prospective rolling-origin split — showing AUC falling from {{RS_LR_AUC}} to {{PRE_LR_AUC}} to {{P3_LR_MEAN}} for logistic regression (Sections 5.3–5.4).
3. **An ablation of an expert component-risk prior**, including one-hot and shuffled-weight controls, finding no benefit beyond component identity under either protocol (Section 5.5).
4. **An open, deterministic NumPy pipeline** with the audit and the prospective protocol, intended as a leakage-controlled baseline for this task (Section 9).

# Related Work

**Mining NHTSA complaints.** Ghazizadeh et al. [1] applied latent semantic analysis to complaint narratives involving fatalities and injuries to identify clusters of vehicle problems. Das et al. [9] mined large contingency tables of severe-incident complaints to find vehicle–defect combinations with high relative reporting ratios.

**Predicting recalls.** Zhang et al. [2] predicted vehicle recalls from online discussion-forum posts, correctly anticipating roughly one in two recall events. Li et al. [3] trained XGBoost models on NHTSA consumer complaints to identify risk factors for large recalls. Fong et al. [4] combined recurrent networks and topic models to surface defect information in customer reviews for recall-insurance analysis. Shi et al. [5] found that negative affective and social cues in online defect reports are associated with faster recalls. Outside the automotive domain, Bhat and Culotta [8] identified Amazon reviews reporting safety hazards and found such reviews before the recall date for 45% of recalled products. RECALL-MM [6] provides a multimodal dataset of consumer-product recalls, and Maione et al. [7] applied clustering to automotive recall records. The studies above that evaluate prediction differ in whether and how they control the timing of inputs relative to the outcome. Our results suggest that this choice deserves explicit reporting.

**Leakage.** Kaufman et al. [10] define leakage as the use of information about the target that would not be legitimately available at prediction time. Kapoor and Narayanan [11] document leakage across hundreds of ML-based scientific papers and include temporal leakage (random splits of time-ordered data) in their taxonomy. Our setting is an instance of both: the features include text written after, and in response to, the outcome.

# Data and Task

## Sources

We use two public Kaggle mirrors of NHTSA data [21–23]. The complaints file contains {{N_COMPLAINTS_RAW}} complaints filed between {{FILED_MIN}} and {{FILED_MAX}} for model years {{MY_MIN}}–{{MY_MAX}}. Recall ground truth combines the recalls table distributed with the complaints mirror ({{N_REC1_RAW}} records) and the NHTSA Safety Recalls database ({{N_REC2_RAW}} records).

Component strings are mapped by keyword to ten categories (Airbags, Engine, Brakes, Fuel System, Electrical System, Steering, Transmission, Suspension, Tires, Structure); records that match no category are dropped. This leaves {{N_COMPLAINTS_KEPT}} complaints and {{N_REC1_KEPT}} + {{N_REC2_KEPT}} recall records, or {{N_RECALL_KEYS}} unique recalled (make, model, year, component) keys after de-duplication.

## Unit of analysis and label

Complaints are grouped by (make, model, model year, component). Groups with fewer than three complaints are discarded, leaving **{{N_GROUPS}} groups**. Following common practice, a group is labelled positive if its key appears in the recall table; {{POS_RATE}} of groups are positive. This label carries **no date information**, which is the source of the leakage studied in Section 5.

## Features

Table 1 lists the eight structured features. Per-complaint mileage is absent from the Kaggle mirror and is not used. Complaint velocity divides the group's complaint count by model age, measured from the latest filing year in the data snapshot so that features do not depend on the run date. `make_recall_history` is the per-make positive rate computed on training groups only. Group narratives are concatenated and represented by TF-IDF [16, 17] over the 200 most document-frequent training-set tokens (ties broken alphabetically), with L2 row normalisation; vocabulary and IDF are fitted on training groups only. The full matrix has {{N_FEATURES}} columns.

: Structured features.

| Feature | Definition |
|---|---|
| `log_complaint_count` | log(1 + number of complaints in the group) |
| `log_complaint_velocity` | log(1 + complaints per year of model age) |
| `crash_rate` | share of complaints flagging a crash |
| `fire_rate` | share of complaints flagging a fire |
| `injury_rate` | share of complaints reporting at least one injury |
| `log_death_count` | log(1 + total deaths reported) |
| `component_risk` | fixed expert prior per component (Table 2) |
| `make_recall_history` | per-make positive rate in the training set |

## The component-risk prior

`component_risk` assigns each component category a weight in [0, 1] (Table 2). The author set these weights before examining recall rates in this dataset, from experience in automotive diagnostics; they were not fitted to any labels. Because the feature is a deterministic function of the component category, a model could recover the same information from a one-hot encoding. Section 5.5 tests whether the specific expert values add anything beyond the component identity.

: Component-risk prior (set a priori by the author).

| Component | Weight | Component | Weight |
|---|---|---|---|
| Airbags | 0.72 | Steering | 0.40 |
| Engine | 0.58 | Transmission | 0.38 |
| Brakes | 0.55 | Suspension | 0.32 |
| Fuel System | 0.50 | Tires | 0.30 |
| Electrical System | 0.42 | Structure | 0.28 |

# Models and Evaluation Protocols

## Models

All models are implemented in NumPy [18] and pandas [19]. Inputs are standardised with training-set statistics, and every model is trained and evaluated on the same standardised matrix.

- **Logistic regression (LR) [14]:** full-batch gradient descent on cross-entropy with an L2 penalty (λ = 0.001), learning rate 0.10, at most 2,000 iterations, stopping when the loss changes by less than $10^{-4}$.
- **Decision tree (DT):** a binary tree grown with the Gini criterion of CART [13] to depth 7, with minimum node size 5. Unlike standard CART, each split considers a random subset of $\lfloor\sqrt{d}\rfloor$ features, as in a random-forest member. Candidate thresholds are at most 20 percentiles per feature.
- **Random forest (RF):** 60 such trees on bootstrap samples, averaging leaf probabilities [12].
- **Majority baseline:** predicts the training positive rate.

Hyperparameters were fixed before experimentation and **not tuned**. The 10% validation partition of the random split is therefore unused. It is retained only so that the split matches the released group indices. All randomness is seeded, and repeated runs are bit-identical.

## Protocols

**P1 — Random split.** Groups are split 70/10/20 into train/validation/test, stratified by label ({{N_TRAIN}} / {{N_VAL}} / {{N_TEST}} groups). Variability is estimated over 10 split seeds (42–51).

**P2 — Random split without post-recall complaints.** Each recall key receives the earliest recall date found in either source (report-received date or notification date). Before aggregation, every complaint filed on or after its group's first recall date is removed. Grouping, labelling and the P1 split are then repeated. This removes the direct leak but still mixes time periods.

**P3 — Prospective (rolling origin).** For a training cutoff T₁, a test cutoff T₂ > T₁ and a horizon H, training features use only complaints filed before T₁, and a training group is positive if its key is recalled in [T₁, T₁ + H). Test features use complaints filed before T₂, with positives recalled in [T₂, T₂ + H). Groups already recalled before their cutoff are excluded, because there is nothing left to predict for them. TF-IDF, standardisation and `make_recall_history` are fitted on the training snapshot. We use five (T₁, T₂, H) settings: (2019, 2022, 3y), (2019, 2021, 2y), (2020, 2022, 2y), (2020, 2023, 2y) and (2021, 2023, 2y), always with T₂ + H before the end of the data.

## Metrics

AUC-ROC (trapezoidal [15]) is the primary metric because it does not depend on a threshold and is comparable across protocols with different positive rates. We also report accuracy, precision, recall and F1 at a fixed threshold of 0.5. When a model predicts no positives, precision is undefined; we report it as 0 and mark it with †.

# Results

## P1: random split

Table 3 reports the seed-42 test results; Table 6 gives 10-seed means. Under P1, every learned model clearly beats the baseline. LR has the best F1 ({{RS_LR_F1}}), and RF has the best AUC ({{RS_RF_AUC}}). Over 10 seeds, LR reaches AUC {{ABL_LR_FULL_AUC}} and RF {{ABL_RF_FULL_AUC}} (mean ± sd; Table 6).

: P1 (random split, seed 42) test results on {{N_TEST}} groups.

{{TABLE_P1}}

In the LR confusion matrix, {{LR_TP}} of {{N_TEST_POS}} recalled groups are detected, with {{LR_FP}} false positives. RF is more conservative ({{RF_TP}} detected, {{RF_FP}} false positives). Figure 1 shows the ROC curves and Figure 2 the confusion matrices. LR training converged after {{LR_ITERS}} iterations at a cross-entropy of {{LR_LOSS}}.

![ROC curves under P1 (seed 42).](figures/fig2_roc.png){width=70%}

![Confusion matrices under P1 (seed 42).](figures/fig3_confusion.png){width=95%}

## Leakage audit

Joining recall dates to the P1 groups ({{N_POS_DATED}} of {{N_POS}} positive groups have a recall date) shows the following:

- {{PCT_AFTER}} of complaints in positive groups were filed after the group's first recall (Figure 3).
- For {{PCT_BEFORE_MEDIAN}} of positive groups, the recall predates the group's median complaint, and for {{PCT_BEFORE_FIRST}} it predates even the first complaint. For the latter groups, no complaint in the data could have served as an early warning.
- The word "recall" appears in {{PCT_RECALL_POS}} of complaints in positive groups versus {{PCT_RECALL_NEG}} in negative groups.

The models exploit this. The three most important RF features are the tokens *{{RF_TOP1}}*, *{{RF_TOP2}}* and *{{RF_TOP3}}* (Figure 4), typical of narratives citing an "NHTSA recall number". The top LR weights are `make_recall_history`, *recall* and *nhtsa*. By contrast, the severity signals that motivated the feature design rank low: among the 208 features, `crash_rate` is ranked {{RANK_CRASH_LR}} by LR \|w\| and {{RANK_CRASH_RF}} by RF importance, `fire_rate` {{RANK_FIRE_LR}} and {{RANK_FIRE_RF}}, and `component_risk` {{RANK_PRIOR_LR}} and {{RANK_PRIOR_RF}}.

![Complaint filing date relative to the group's first recall, for complaints in recalled groups.](figures/fig8_timing.png){width=90%}

![Top-20 random-forest feature importances under P1 (seed 42).](figures/fig4_feature_importance.png){width=75%}

## P2: removing post-recall complaints

Removing complaints filed on or after the first recall drops {{P2_REMOVED}} complaints. {{P2_GROUPS}} groups still have at least three complaints, of which {{P2_POS}} are positive. Many recalled groups vanish because almost all their complaints were post-recall. On the same random-split design, AUC falls to {{PRE_LR_AUC}} (LR), {{PRE_DT_AUC}} (DT) and {{PRE_RF_AUC}} (RF), and F1 at the 0.5 threshold collapses (Table 4). The token *recall* remains in the vocabulary, because complaints can mention earlier recalls of other components.

: P2 (random split, post-recall complaints removed, seed 42).

{{TABLE_P2}}

## P3: prospective evaluation

Table 5 reports the prospective results. Training sets are small ({{P3_NTR_MIN}}–{{P3_NTR_MAX}} groups) because the complaint data begin in 2015 and cover model years from 2016. Positive rates are {{P3_POS_MIN}}–{{P3_POS_MAX}}. Mean AUC over the five settings is {{P3_LR_MEAN}} ± {{P3_LR_STD}} (LR), {{P3_DT_MEAN}} ± {{P3_DT_STD}} (DT) and {{P3_RF_MEAN}} ± {{P3_RF_STD}} (RF). At the 0.5 threshold, F1 never exceeds {{P3_MAX_F1}}, and RF predicts no positives in most settings. Figure 5 summarises the three protocols. Only LR is consistently above chance, and only by a modest margin.

```{=latex}
\begingroup\footnotesize\setlength{\tabcolsep}{4pt}
```

: P3 (prospective) AUC-ROC and F1 by cutoff setting (`full` feature set).

{{TABLE_P3}}

```{=latex}
\endgroup
```

![Test AUC under the three protocols. P3 bars show mean ± sd over five cutoff settings.](figures/fig7_protocols.png){width=85%}

## Does the component-risk prior help?

Table 6 compares four variants of the feature set under P1 over 10 seeds:

- **full:** the full feature set;
- **no_prior:** the prior removed;
- **onehot:** the prior replaced by a one-hot encoding of the component;
- **shuffled:** the ten weights randomly permuted across components.

We also compare the same variants without TF-IDF. Differences are paired by seed and tested with a two-sided sign-flip permutation test.

```{=latex}
\begingroup\footnotesize\setlength{\tabcolsep}{3pt}
```

: P1 ablation of the component prior, 10 seeds (mean ± sd; Δ = variant − reference on the same seed).

{{TABLE_ABL}}

```{=latex}
\endgroup
```

With text features present, removing or shuffling the prior changes AUC by at most {{ABL_MAX_ABS_D}}. {{ABL_ONEHOT_SENTENCE}} Under P3, mean LR AUC is {{P3A_LR_full}} (full), {{P3A_LR_no_prior}} (no prior), {{P3A_LR_shuffled}} (shuffled) and {{P3A_LR_onehot}} (one-hot), so the expert values add nothing measurable here either. {{ABL_STRUCT_SENTENCE}}

# Discussion

**What the P1 numbers measure.** Under a random split with undated labels, a complaint-driven recall model largely detects groups whose recall has already happened. That is a legitimate retrieval task, but it is not early warning. The gap between P1 ({{RS_LR_AUC}}) and P3 ({{P3_LR_MEAN}}) for the same LR model shows that the evaluation protocol, not the model family, drives the headline number. This matches the general finding of Kapoor and Narayanan [11] that correcting leakage removes most of the reported gains.

**Recommendations.** For work on complaint-driven recall prediction, we suggest the following:

1. Attach recall dates to labels and drop or flag complaints filed after the outcome.
2. Evaluate prospectively, with explicit cutoffs and horizons.
3. Report the most important text features, since tokens like *recall* or *nhtsa* are an immediate warning sign.
4. Report AUC alongside a threshold-free precision measure when positives are rare.

**Domain priors.** The expert prior did not help beyond what component identity provides. Under P1 the text features already identify the component, and a one-hot encoding matches or beats the prior under both P1 and P3. This does not show that domain knowledge is useless for this task. It shows that a per-component constant is too coarse to add information beyond the component identity.

**Relation to prior results.** We do not know the exact protocols of earlier studies, and we make no claim that their results are affected. We only note that any evaluation joining complaints to recalls by vehicle key, without dates, is exposed to the effect measured here.

# Limitations

- **Short history.** The Kaggle complaints mirror covers filings from 2015 and model years from 2016, so P3 training sets are small (≤ {{P3_NTR_MAX}} groups) and positives are rare. The NHTSA flat files [21] cover decades and include mileage, and would allow a stronger prospective benchmark.
- **Label noise.** Recall keys are matched to complaints by string equality on make, model and year, plus a keyword component mapping. A positive label means *some* recall exists for that key, not that the recall addresses the complained defect. Recall dates come from two sources with different date semantics.
- **Thresholds and variance.** F1 is reported at a fixed 0.5 threshold. P2 and P3 use one model seed per setting; P3 variability is estimated across cutoff settings, not seeds.
- **Model families.** Only linear and tree models with bag-of-words features are evaluated. Stronger models may extract more pre-recall signal, but they would be just as exposed to the leakage if evaluated under P1.

# Conclusion

On public NHTSA data, random-split evaluation of complaint-driven recall prediction is inflated by complaints written after the recall: AUC falls from about {{RS_LR_AUC}} to {{PRE_LR_AUC}} when those complaints are removed, and to {{P3_LR_MEAN}} under a prospective protocol. A hand-specified component prior adds nothing beyond component identity. We release the pipeline, audit and prospective protocol as a leakage-controlled baseline for future work.

# Code and Data Availability

Code: <https://github.com/chaitanyanaru/nhtsa-recall-predictor> (MIT License). `main.py` reproduces P1 and Figures 1–2 and 4, `ablation.py` reproduces Table 6, `leakage.py` reproduces the audit and Tables 4–5 (P2, P3), and `paper_figures.py` reproduces Figures 3 and 5. The data are the Kaggle mirrors [22, 23] of NHTSA records [21], as downloaded in April 2026.

# Acknowledgements {-}

Code review, the analysis scripts for the leakage audit and the manuscript revision were assisted by an AI assistant (Claude, Anthropic). The author reviewed and verified all code, results and text and takes full responsibility for them.

# References {-}

[1] Ghazizadeh, M., McDonald, A. D., & Lee, J. D. (2014). Text mining to decipher free-response consumer complaints: Insights from the NHTSA vehicle owner's complaint database. *Human Factors*, 56(6), 1189–1203. <https://doi.org/10.1177/0018720813519473>

[2] Zhang, X., Niu, S., Zhang, D., Wang, G. A., & Fan, W. (2015). Predicting vehicle recalls with user-generated contents: A text mining approach. In *Intelligence and Security Informatics (PAISI 2015)*, LNCS 9074. Springer. <https://doi.org/10.1007/978-3-319-18455-5_3>

[3] Li, Y.-N., Jiang, M., Wang, L., & Wei, J. (2025). XGBoost-based risk prediction model for massive vehicle recalls using consumer complaints. *Risk Analysis*, 45(12), 4408–4422. <https://doi.org/10.1111/risa.70052>

[4] Fong, T. H. Y., Sarkani, S., & Fossaceca, J. (2021). Auto defect detection using customer reviews for product recall insurance analysis. *Frontiers in Applied Mathematics and Statistics*, 7, 632847. <https://doi.org/10.3389/fams.2021.632847>

[5] Shi, W., Ni, J. Z., Huang, X., & Tian, J. (2026). From complaints to recalls: How online linguistic cues influence product recall speed. *International Journal of Operations & Production Management*, 46(5). <https://doi.org/10.1108/IJOPM-02-2025-0152>

[6] Bolanos, D., Ataei, M., Grandi, D., & Goucher-Lambert, K. (2025). RECALL-MM: A multimodal dataset of consumer product recalls for risk analysis using computational methods and large language models. arXiv:2503.23213.

[7] Maione, B. F., Kaminski, P. C., & Baraldi, E. C. (2023). The automotive recall data search and its analysis applying machine learning. *Production*, 33, e20220117. <https://doi.org/10.1590/0103-6513.20220117>

[8] Bhat, S., & Culotta, A. (2017). Identifying leading indicators of product recalls from online reviews using positive unlabeled learning and domain adaptation. *Proceedings of the International AAAI Conference on Web and Social Media*, 11(1). <https://doi.org/10.1609/icwsm.v11i1.14919>

[9] Das, S., Mudgal, A., Dutta, A., & Geedipally, S. R. (2018). Vehicle consumer complaint reports involving severe incidents: Mining large contingency tables. *Transportation Research Record*. <https://doi.org/10.1177/0361198118788464>

[10] Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15. <https://doi.org/10.1145/2382577.2382579>

[11] Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. <https://doi.org/10.1016/j.patter.2023.100804>

[12] Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. <https://doi.org/10.1023/A:1010933404324>

[13] Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth.

[14] Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. <https://doi.org/10.1007/978-0-387-84858-7>

[15] Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874. <https://doi.org/10.1016/j.patrec.2005.10.010>

[16] Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.

[17] Sparck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation*, 28(1), 11–21.

[18] Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362. <https://doi.org/10.1038/s41586-020-2649-2>

[19] McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61.

[20] National Highway Traffic Safety Administration. (2024). *NHTSA 2023 Annual Report: Safety Recalls*. U.S. Department of Transportation.

[21] National Highway Traffic Safety Administration. NHTSA datasets and APIs. <https://www.nhtsa.gov/nhtsa-datasets-and-apis> (accessed 2026).

[22] Kaggle. NHTSA complaints (mirror of NHTSA complaint and recall records). <https://www.kaggle.com/datasets/alshival/nhtsa-complaints> (accessed April 2026).

[23] Kaggle. NHTSA Safety Recalls. <https://www.kaggle.com/datasets/nhtsa/safety-recalls> (accessed April 2026).
