# NHTSA Recall Predictor: a leakage audit and prospective benchmark

Code for the paper *"Post-Recall Complaints Inflate Random-Split Evaluation of Vehicle Recall Prediction: An Audit and a Prospective Benchmark on NHTSA Consumer Complaints"* (Chaitanya Naru, 2026).

The paper predicts whether a vehicle group (make, model, model year, component) will be recalled from the NHTSA consumer complaints filed about it. It then shows that the usual random-split evaluation is inflated by complaints written *after* the recall.

| Protocol | Logistic regression AUC |
|---|---|
| P1: random split | 0.81 |
| P2: random split, post-recall complaints removed | 0.72 |
| P3: prospective (rolling origin, mean of 5 cutoffs) | 0.61 |

All models (logistic regression, a CART-style decision tree, a random forest) and TF-IDF are implemented in NumPy. Runs are deterministic: every random step is seeded, and TF-IDF vocabulary ties are broken alphabetically.

## Setup

```bash
pip install -r requirements.txt     # numpy>=2.0, pandas>=2.0, matplotlib
```

Download the two Kaggle datasets and unzip them into `data/`:

```
data/nhtsa-complaints/complaints.csv    https://www.kaggle.com/datasets/alshival/nhtsa-complaints
data/nhtsa-complaints/recalls.csv       (same dataset)
data/Safety-recalls/database.csv        https://www.kaggle.com/datasets/nhtsa/safety-recalls
```

The paper uses the snapshot downloaded in April 2026: 258,151 complaints filed March 2015 to April 2026. A later snapshot will give slightly different numbers. To keep the data elsewhere, set `NHTSA_DATA_DIR`. To change where results go, set `NHTSA_OUTPUT_DIR`.

## Reproduce the paper

```bash
cd code
python3 main.py           # P1 (Table 3), Figures 1, 2 and 4, feature importances  (~1 min)
python3 leakage.py        # audit, P2 (Table 4), P3 + prior ablation under P3 (Table 5)  (~3 min)
python3 ablation.py       # P1 prior ablation, 10 seeds (Table 6)  (~40-60 min single core)
python3 paper_figures.py  # Figures 3 and 5
cd ../paper
python3 build_paper.py    # fills every number from outputs/ and builds paper.tex + paper.pdf
```

`build_paper.py` stops with an error if any number or claim in the text no longer matches the outputs.

## Layout

```
code/
  config.py               paths, hyperparameters (fixed a priori, not tuned), component prior
  generate_data.py        loads and normalises the Kaggle files
  feature_engineering.py  grouping, labels, structured features, NumPy TF-IDF
  models.py               NumPy logistic regression, decision tree, random forest, split, scaling
  evaluate.py             metrics (confusion matrix, F1, ROC/AUC)
  main.py                 P1 pipeline
  ablation.py             component-prior ablation (full / no_prior / onehot / shuffled), paired tests
  leakage.py              date-aware audit, P2 and P3 protocols
  visualize.py, paper_figures.py
paper/                    manuscript source, figures, build script
outputs/                  results from the April 2026 snapshot (CSV/JSON/PNG)
```

## Citation

```bibtex
@misc{naru2026recallleakage,
  title  = {Post-Recall Complaints Inflate Random-Split Evaluation of Vehicle Recall Prediction:
            An Audit and a Prospective Benchmark on NHTSA Consumer Complaints},
  author = {Naru, Chaitanya},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

MIT. See `LICENSE`. The NHTSA data are U.S. government records, redistributed by Kaggle under the dataset owners' terms. This repository does not include the data.
