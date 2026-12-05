# Online Shoppers’ Purchase Intention Prediction Using Explainable AI

CAI320 — Machine Learning and Pattern Recognition

## Overview
Binary classification of purchase intention using the [UCI Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q). The project compares Linear SVM, KNN, Extra Trees, and Histogram Gradient Boosting, with ANOVA, mutual information, and equal-weight soft voting. Additional experiments examine PageValues sensitivity, duplicate overlap and expanded SHAP explanations.

## Results
| Model | CV F1 | Test F1 | ROC-AUC |
|---|---:|---:|---:|
| Soft Voting (all features) | 0.6721 | 0.6573 | 0.9278 |
| HistGradientBoosting (all features) | 0.6666 | 0.6618 | 0.9329 |

Soft voting had the highest observed CV F1; HGB had the highest test F1. No statistical superiority is established. Removing PageValues reduced voting test F1 to 0.2369 under fixed settings; this does not establish leakage. Expanded SHAP uses 200 test sessions and 100 training background rows, with approximate permutation explanations for HGB. Independent masking can produce unrealistic one-hot combinations.

![Soft voting SHAP](figures/expanded_shap/soft_voting_bar.png)

## Run locally
Use Python 3.11 or 3.12. From the repository root:

```bash
python -m pip install -r requirements.txt
jupyter lab
```
Open `notebooks/01_model_comparison.ipynb`, then `notebooks/02_expanded_shap.ipynb`, and run all cells in each. The setup cells locate the bundled CSV or download it if missing. In Colab, upload each notebook separately and run all cells. Saved outputs are retained from the verified runs. To repeat the sensitivity and duplicate-overlap analysis:

```bash
python scripts/sensitivity.py
```

Both notebooks were rerun in Google Colab after downloading the dataset into the runtime. All 13 configurations matched the original displayed metrics to four decimal places. Expanded SHAP reconstruction errors matched the original run (SHAP 0.54.1 versus 0.49.1). A supplementary Colab sensitivity rerun matched all eight metrics for both configurations to four decimal places (16/16 values). The executed [Colab sensitivity notebook](notebooks/03_sensitivity_colab.ipynb) and its [recomputed CSV](results/sensitivity_recomputed.csv) are included. See [verified sensitivity results](results/sensitivity_verified.csv); the original results are retained. The standalone script and local environment were not rerun. Dependency versions are proposed for reproduction, not a complete environment lock.

## Repository layout
- `dataset/`: original UCI data and source information
- `notebooks/`: model comparison, expanded SHAP, and executed Colab sensitivity analysis
- `scripts/`: sensitivity and overlap analysis
- `results/`: original and additional experiment outputs
- `figures/`: original and expanded SHAP plots

The final academic report is included in this private Blackboard submission and provides a comprehensive overview of the project methodology, experimental results, model evaluation, SHAP analysis, limitations, and conclusions.

The `reproduction/` folder retains the report-referenced sensitivity results path. The report contains student identifiers; do not publish this private submission ZIP publicly.

## References
- [UCI dataset](https://doi.org/10.24432/C5F88Q)
- [Sakar et al.](https://doi.org/10.1007/s00521-018-3523-0)
- [Satu & Islam](https://doi.org/10.1007/s44163-023-00086-0)
- [Wang](https://doi.org/10.54254/2755-2721/2026.GL34621)
- [SHAP documentation](https://shap.readthedocs.io/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
