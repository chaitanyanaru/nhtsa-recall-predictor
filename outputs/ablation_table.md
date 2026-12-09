| Model | Arm | AUC (mean ± sd) | ΔAUC vs ref | p | F1 (mean ± sd) | ΔF1 vs ref | p |
|---|---|---|---|---|---|---|---|
| Logistic Regression | full | 0.8032 ± 0.0121 | — | — | 0.6063 ± 0.0141 | — | — |
| Decision Tree | full | 0.7137 ± 0.0170 | — | — | 0.5195 ± 0.0351 | — | — |
| Random Forest | full | 0.8023 ± 0.0118 | — | — | 0.5530 ± 0.0170 | — | — |
| Logistic Regression | no_prior | 0.8034 ± 0.0121 | +0.0001 ± 0.0002 | 0.062 | 0.6065 ± 0.0138 | +0.0002 ± 0.0021 | 0.750 |
| Decision Tree | no_prior | 0.7046 ± 0.0189 | -0.0090 ± 0.0244 | 0.273 | 0.4994 ± 0.0349 | -0.0201 ± 0.0568 | 0.285 |
| Random Forest | no_prior | 0.7996 ± 0.0130 | -0.0027 ± 0.0053 | 0.145 | 0.5516 ± 0.0182 | -0.0014 ± 0.0113 | 0.695 |
| Logistic Regression | onehot | 0.8102 ± 0.0118 | +0.0070 ± 0.0018 | 0.002 | 0.6143 ± 0.0115 | +0.0081 ± 0.0047 | 0.004 |
| Decision Tree | onehot | 0.7220 ± 0.0158 | +0.0084 ± 0.0242 | 0.309 | 0.5378 ± 0.0341 | +0.0183 ± 0.0563 | 0.326 |
| Random Forest | onehot | 0.8011 ± 0.0110 | -0.0012 ± 0.0058 | 0.545 | 0.5538 ± 0.0175 | +0.0008 ± 0.0090 | 0.801 |
| Logistic Regression | shuffled | 0.8036 ± 0.0116 | +0.0004 ± 0.0008 | 0.215 | 0.6040 ± 0.0120 | -0.0022 ± 0.0038 | 0.105 |
| Decision Tree | shuffled | 0.7122 ± 0.0175 | -0.0015 ± 0.0038 | 0.277 | 0.5205 ± 0.0362 | +0.0011 ± 0.0051 | 0.531 |
| Random Forest | shuffled | 0.8015 ± 0.0118 | -0.0008 ± 0.0022 | 0.355 | 0.5535 ± 0.0158 | +0.0005 ± 0.0031 | 0.619 |
| Logistic Regression | struct_full | 0.6681 ± 0.0154 | — | — | 0.3404 ± 0.0113 | — | — |
| Decision Tree | struct_full | 0.6527 ± 0.0141 | — | — | 0.3359 ± 0.0352 | — | — |
| Random Forest | struct_full | 0.7059 ± 0.0113 | — | — | 0.3588 ± 0.0128 | — | — |
| Logistic Regression | struct_no_prior | 0.6661 ± 0.0151 | -0.0020 ± 0.0014 | 0.006 | 0.3371 ± 0.0127 | -0.0033 ± 0.0039 | 0.035 |
| Decision Tree | struct_no_prior | 0.6476 ± 0.0156 | -0.0052 ± 0.0110 | 0.176 | 0.3163 ± 0.0705 | -0.0196 ± 0.0628 | 0.355 |
| Random Forest | struct_no_prior | 0.6756 ± 0.0131 | -0.0303 ± 0.0045 | 0.002 | 0.3221 ± 0.0189 | -0.0367 ± 0.0250 | 0.004 |

Δ = arm − reference on the same seed/split (ref = `full`, or `struct_full` for struct_* arms). p = two-sided paired sign-flip permutation test over seeds.
