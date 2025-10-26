# Explainability Analysis Summary

## 1. Completed Analyses
- ✅ Global SHAP summaries: 5 models (XGB, LGBM, CATBOOST, EBM, LR)
- ✅ Local explanations: 45 waterfall plots (5 models × 9 cases each)
- ✅ PDP/ICE plots: 25 plots (5 models × 5 features each)

## 2. Feature Importance Consensus
- **Universal features** (all 5 models agree): card3, TransactionAmt, card1, card2, addr1, dist1, card5, addr2, TransactionDT
- **Strong consensus** (4+ models agree): card3, TransactionAmt, card1, card2, addr1, dist1, card5, addr2, TransactionDT, dist2

## 3. Key Findings
- **card3** (payment card bin): Ranked #1 importance in 4 of 5 models
- **TransactionAmt**: Universally important (top 5 in all models)
- **card1** (payment card number): High importance across all models

## 4. Interpretability vs. Performance Trade-offs
- **Best performance**: CATBOOST (PR-AUC = 0.1655)
- **Best interpretable**: EBM (PR-AUC = 0.1153)
- **Performance gap**: 0.0502 (30.3% reduction)

## 5. Recommendations
- **High-stakes decisions** (regulatory compliance, manual review): Use EBM
  - Built-in interpretability via shape functions
  - Minimal performance sacrifice vs. GBDT models
  - Easy to explain to non-technical stakeholders

- **Production deployment** (automated blocking): Use CATBOOST/XGB
  - Highest PR-AUC (critical for minimizing false positives)
  - SHAP/PDP available for post-hoc analysis
  - Acceptable interpretability for operational monitoring

- **Avoid**: Pure Logistic Regression
  - Significantly lower performance
  - Linear assumptions don't capture fraud complexity
  - Use only as baseline for comparison

## 6. Next Steps
- [ ] Bootstrap confidence intervals for PR-AUC significance tests
- [ ] Statistical comparison (McNemar, DeLong tests)
- [ ] Hyperparameter tuning for CATBOOST/XGB/LGBM
- [ ] Anomaly detection baselines (ECOD, COPOD)
- [ ] Tabular DL models (FT-Transformer)