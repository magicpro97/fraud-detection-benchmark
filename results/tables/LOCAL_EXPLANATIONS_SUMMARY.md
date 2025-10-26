# Local Explanations Summary

**Generated**: 2025-10-26 01:02  
**Total Plots**: 45 (5 models × 9 plots each)

## Coverage

| Model | TP Cases | FP Cases | FN Cases | Total |
|-------|----------|----------|----------|-------|
| XGB | 3 | 3 | 3 | 9 |
| LGBM | 3 | 3 | 3 | 9 |
| CATBOOST | 3 | 3 | 3 | 9 |
| EBM | 3 | 3 | 3 | 9 |
| LR | 3 | 3 | 3 | 9 |

## Output Directories

- `results/figs/local_explanations_xgb/` - XGBoost waterfall plots
- `results/figs/local_explanations_lgbm/` - LightGBM waterfall plots  
- `results/figs/local_explanations_catboost/` - CatBoost waterfall plots
- `results/figs/local_explanations_ebm/` - EBM waterfall plots
- `results/figs/local_explanations_lr/` - Logistic Regression waterfall plots

## Case Selection Logic

- **True Positives (TP)**: Top 3 most confident fraud predictions (highest probability scores)
- **False Positives (FP)**: Top 3 most confident wrong predictions (legitimate flagged as fraud)
- **False Negatives (FN)**: Top 3 missed frauds with lowest scores (frauds predicted as legitimate)

## Technical Notes

- All plots use SHAP waterfall visualization (more readable than force plots)
- SHAP values computed using `shap.Explainer(model.predict_proba, background)`
- Background dataset: 500 samples from test set
- PermutationExplainer used for model-agnostic compatibility
- Computation time: ~10-15 seconds per model

## Interpretation Guide

**Waterfall plots show:**
- E[f(X)] = Expected value (baseline prediction)
- Feature contributions pushing prediction higher (red) or lower (blue)
- Final prediction f(x)

**Example patterns to look for:**
- TP: Which features strongly indicate fraud?
- FP: What misleads the model?
- FN: Why did the model miss these frauds?

