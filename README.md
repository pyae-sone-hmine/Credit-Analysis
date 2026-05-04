# Credit Approval Analysis

A machine-learning analysis of the UCI Credit Approval dataset (`crx.data`, 690 applications, 15 anonymized features).

## What this does

`credit_analysis.ipynb` walks through a full ML pipeline:

1. **Data loading & cleaning** — handles the 37 rows with missing values (median imputation for numeric features, mode for categorical), then label-encodes all categoricals.
2. **EDA** — class distribution, missing-value overview, numeric feature distributions split by approval outcome, and a correlation heatmap.
3. **Three models trained and compared:**
   - Logistic Regression (scaled features)
   - Decision Tree (max depth 5)
   - Random Forest (100 trees)
4. **Evaluation** — test-set accuracy, ROC-AUC, 5-fold cross-validation, confusion matrices, and ROC curves for all three models side-by-side.
5. **Interpretability** — Random Forest feature importances and a shallow decision tree visualization showing the key splits that drive approval decisions.
6. **Learning curve** — shows how Random Forest performance scales with training data size.

## Figures produced

| File | Contents |
|------|----------|
| `fig1_class_and_missing.png` | Class balance + missing values by feature |
| `fig2_numeric_distributions.png` | Histograms of A2, A3, A8, A11, A14, A15 by class |
| `fig3_correlation_heatmap.png` | Correlation matrix of numeric features + target |
| `fig4_model_comparison.png` | Accuracy / AUC / CV bar chart for all models |
| `fig5_roc_curves.png` | ROC curves overlaid |
| `fig6_confusion_matrices.png` | Confusion matrices for all three models |
| `fig7_feature_importance.png` | Random Forest feature importances |
| `fig8_decision_tree.png` | Decision tree (depth ≤ 3) |
| `fig9_learning_curve.png` | Learning curve for Random Forest |

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook credit_analysis.ipynb
```

## Data

- `crx.data` — UCI Credit Approval dataset (690 rows, no header)
- `crx.names` — attribute descriptions (all names anonymized for confidentiality)
