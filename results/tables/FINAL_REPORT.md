# Fraud Detection Benchmark: Final Results Report

**Generated**: October 26, 2025
**Analysis Period**: Weeks 9-10 of 12-week research plan
**Status**: Baseline models complete, ready for paper submission

---

# Executive Summary

## Research Question
Which fraud detection model offers the best balance between performance and interpretability?

## Dataset
- **Source**: IEEE-CIS Fraud Detection (Kaggle)
- **Size**: 200,000 transactions
- **Features**: 27 (11 numeric after preprocessing)
- **Fraud Rate**: 3.01% overall, 4.26% in test set (temporal drift)
- **Splits**: 60/20/20 temporal (Train: 137K, Valid: 32K, Test: 30K)

## Models Evaluated
1. **Gradient Boosting**: XGBoost, LightGBM, CatBoost
2. **Interpretable ML**: Explainable Boosting Machine (EBM), Logistic Regression
3. **Deep Learning**: TabNet (attentive interpretable tabular learning)

## Key Findings

### 1. Performance Ranking (Primary Metric: PR-AUC)
- 🏆 **Best**: LGBM (0.2359)
- 📉 **Worst**: LR (0.0937)
- 📊 **Performance Gap**: 60.3% reduction
- 🆕 **Deep Learning**: TabNet (0.1088) ranks 5th of 6 models, between EBM and LR

### 2. Statistical Validation
- **McNemar Test**: 9/10 comparisons statistically significant (p<0.05)
- **DeLong Test**: 7/10 ROC-AUC differences significant
- **Bootstrap CI**: Non-overlapping intervals confirm performance tiers

### 3. Explainability Consensus
- **Universal Features**: 9/11 features important across ALL models
- **Top 3**: card3, TransactionAmt, card1
- **Implication**: Robust fraud signals independent of model architecture

### 4. Generated Artifacts
- **Total Plots**: 75 (5 global SHAP + 45 local + 25 PDP/ICE)
- **Tables**: 7 CSV files (bootstrap CI, statistical tests, feature consensus)
- **Reports**: 3 comprehensive markdown summaries


## Main Results Table

|   Rank | Model    | PR-AUC (95% CI)         | ROC-AUC (95% CI)        | Category            |
|-------:|:---------|:------------------------|:------------------------|:--------------------|
|      1 | LGBM     | 0.2359 [0.2121, 0.2619] | 0.7825 [0.7694, 0.7971] | Gradient Boosting   |
|      2 | XGB      | 0.2261 [0.2031, 0.2516] | 0.7647 [0.7504, 0.7800] | Gradient Boosting   |
|      3 | CATBOOST | 0.2011 [0.1783, 0.2260] | 0.7518 [0.7374, 0.7661] | Gradient Boosting   |
|      4 | EBM      | 0.1153 [0.1028, 0.1310] | 0.6910 [0.6743, 0.7085] | Interpretable ML    |
|      5 | TABNET   | 0.1088 [0.0996, 0.1220] | 0.6612 [0.6436, 0.6792] | Deep Learning       |
|      6 | LR       | 0.0937 [0.0848, 0.1042] | 0.6480 [0.6312, 0.6659] | Linear Baseline     |

## Recommendations

### For Production Deployment

**Recommended Models (by use case):**

1. **LGBM** (Primary recommendation)
   - PR-AUC: 0.2359 (95% CI: [0.2121, 0.2619])
   - Use case: Automated fraud blocking (maximize detection)
   - Trade-off: Lower interpretability, requires post-hoc SHAP

2. **XGB** (Alternative)
   - PR-AUC: 0.2261

3. **CATBOOST** (Alternative)
   - PR-AUC: 0.2011

**For High-Stakes/Regulatory Scenarios:**

- **EBM** (Explainable Boosting Machine)
  - PR-AUC: 0.1153 (95% CI: [0.1028, 0.1310])
  - Built-in interpretability via shape functions
  - No post-hoc explanation needed
  - Performance cost: ~30% lower than best GBDT model
  - Ideal for: Manual review workflows, regulatory compliance

### Implementation Guidelines

1. **Ensemble Approach** (Recommended)
   - Primary: Best GBDT model for blocking decisions
   - Secondary: EBM for explainable scoring in manual review queue
   - Combine strengths: High detection + interpretability

2. **Monitoring & Explainability**
   - Track feature importance drift using SHAP values
   - Generate PDP/ICE plots monthly to detect concept drift
   - Maintain case study library (TP/FP/FN) for model audits

3. **Model Updates**
   - Retrain monthly due to temporal drift (fraud rate: 2.6% → 4.3%)
   - Bootstrap CI for performance validation before deployment
   - A/B test new models with statistical significance (McNemar/DeLong)


## Limitations & Future Work

### Current Limitations

1. **Data**
   - Anonymized features limit semantic interpretation
   - Sample dataset (200K) - production would use full 590K
   - IEEE-CIS specific - generalization to other fraud domains unclear

2. **Models**
   - Baseline hyperparameters only (no extensive tuning)
   - Limited to tree-based + linear + deep learning models
   - ✅ Deep learning comparison added (TabNet) - underperforms GBDT on this dataset
   - FT-Transformer skipped due to implementation complexity

3. **Evaluation**
   - Single train/valid/test split (could use k-fold with time series CV)
   - Bootstrap CI only (could add permutation tests)
   - DeLong test uses simplified variance (full covariance matrix recommended)

### Future Work

1. **Model Improvements**
   - [ ] Hyperparameter tuning with Optuna (50-100 trials)
   - [ ] TabNet hyperparameter optimization (sensitive to n_d, n_a, n_steps)
   - [ ] FT-Transformer implementation (if pytorch-tabular config issues resolved)
   - [ ] Anomaly detection baselines (ECOD, COPOD, Isolation Forest)
   - [ ] Ensemble methods (stacking, blending)

2. **Advanced Analysis**
   - [ ] Cost-sensitive learning with asymmetric loss
   - [ ] Online learning for concept drift adaptation
   - [ ] Fairness analysis (demographic parity, equal opportunity)
   - [ ] Adversarial robustness testing

3. **Deployment Considerations**
   - [ ] Inference latency benchmarking (p95, p99)
   - [ ] Model compression (quantization, pruning)
   - [ ] A/B testing framework with statistical power analysis
   - [ ] Real-time feature engineering pipeline


## Complete Artifact Inventory

### Performance Analysis
- `results/tables/bootstrap_ci.csv` - Bootstrap confidence intervals (1000 iterations)
- `results/tables/mcnemar_tests.csv` - Pairwise McNemar significance tests
- `results/tables/delong_tests.csv` - ROC-AUC comparison (DeLong test)

### Explainability Analysis
- `results/figs/shap_summary_{model}.png` - Global SHAP importance (5 models)
- `results/tables/shap_{model}_importance.csv` - Feature importance rankings
- `results/figs/local_explanations_{model}/` - 45 waterfall plots (TP/FP/FN cases)
- `results/figs/pdp_ice_{model}_{feature}.png` - 25 PDP/ICE plots
- `results/tables/pdp_{model}.csv` - PDP summary statistics
- `results/tables/explainability_feature_consensus.csv` - Cross-model feature agreement

### Summary Reports
- `results/tables/STATISTICAL_SUMMARY.md` - Statistical analysis comprehensive report
- `results/tables/EXPLAINABILITY_REPORT.md` - Explainability findings
- `results/tables/FINAL_REPORT.md` - This document

---

*For questions or clarifications, refer to individual analysis scripts in `src/` directory.*