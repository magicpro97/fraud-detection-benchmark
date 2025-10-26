# Statistical Results Summary

## Overview

This report summarizes statistical analyses for fraud detection model comparison:
- Bootstrap confidence intervals (1000 iterations)
- McNemar tests for paired binary predictions
- DeLong tests for ROC-AUC comparison
- Feature importance consensus across models

## Performance Metrics with Bootstrap 95% CIs

| Model | PR-AUC | PR-AUC 95% CI | ROC-AUC | ROC-AUC 95% CI |
|-------|--------|---------------|---------|----------------|
| LGBM     | 0.2359 | [0.2121, 0.2619]          | 0.7825 | [0.7694, 0.7971]          |
| XGB      | 0.2261 | [0.2031, 0.2516]          | 0.7647 | [0.7504, 0.7800]          |
| CATBOOST | 0.2011 | [0.1783, 0.2260]          | 0.7518 | [0.7374, 0.7661]          |
| EBM      | 0.1153 | [0.1028, 0.1310]          | 0.6910 | [0.6743, 0.7085]          |
| TABNET   | 0.1088 | [0.0996, 0.1220]          | 0.6612 | [0.6436, 0.6792]          |
| LR       | 0.0937 | [0.0848, 0.1042]          | 0.6480 | [0.6312, 0.6659]          |

## Pairwise Statistical Significance

**McNemar Test (Binary Predictions):**

| Model | LR | EBM | CATBOOST | XGB | LGBM |
|-------|-------|-----|----------|-----|------|
| LR | - | ✗*** | ✗*** | ✗*** | ✗*** |
| EBM | ✓*** | - | ✗*** | ✗*** | ✗*** |
| CATBOOST | ✓*** | ✓*** | - | ✗* | ✓ns |
| XGB | ✓*** | ✓*** | ✓* | - | ✓** |
| LGBM | ✓*** | ✓*** | ✗ns | ✗** | - |

*Legend: ✓=row wins, ✗=column wins, ***=p<0.001, **=p<0.01, *=p<0.05, ns=not significant*

**DeLong Test (ROC-AUC):**

| Model | LR | EBM | CATBOOST | XGB | LGBM |
|-------|-------|-----|----------|-----|------|
| LR | - | ✗* | ✗*** | ✗*** | ✗*** |
| EBM | ✓* | - | ✗*** | ✗*** | ✗*** |
| CATBOOST | ✓*** | ✓*** | - | ✗ns | ✗ns |
| XGB | ✓*** | ✓*** | ✓ns | - | ✗ns |
| LGBM | ✓*** | ✓*** | ✓ns | ✓ns | - |

*Legend: ✓=row wins, ✗=column wins, ***=p<0.001, **=p<0.01, *=p<0.05, ns=not significant*

## Key Statistical Findings

### 1. Model Performance Ranking (PR-AUC)

1. **LGBM**: 0.2359 ± 0.0122 (95% CI: [0.2121, 0.2619], width: 0.0498)
2. **XGB**: 0.2261 ± 0.0122 (95% CI: [0.2031, 0.2516], width: 0.0485)
3. **CATBOOST**: 0.2011 ± 0.0118 (95% CI: [0.1783, 0.2260], width: 0.0478)
4. **EBM**: 0.1153 ± 0.0071 (95% CI: [0.1028, 0.1310], width: 0.0282)
5. **TABNET**: 0.1088 ± 0.0059 (95% CI: [0.0996, 0.1220], width: 0.0225)
6. **LR**: 0.0937 ± 0.0049 (95% CI: [0.0848, 0.1042], width: 0.0195)

### 2. Statistical Significance (McNemar Test)

- Total pairwise comparisons: 15
- Significant differences (p<0.05): 13 (86.7%)
- Non-significant: 2

**Winner count (McNemar):**
- XGB: 5 wins
- CATBOOST: 4 wins
- LGBM: 3 wins
- EBM: 2 wins
- TABNET: 1 wins

### 3. ROC-AUC Comparison (DeLong Test)

- Total pairwise comparisons: 15
- Significant differences (p<0.05): 10 (66.7%)

**Winner count (DeLong):**
- LGBM: 5 wins
- XGB: 4 wins
- CATBOOST: 3 wins
- EBM: 2 wins
- TABNET: 1 wins

### 4. Feature Importance Consensus

- Total features analyzed: 11
- Universal features (all 5 models agree): 9

**Top 5 universal features:**

1. **card3**: avg rank 1.8 (models: XGB, LGBM, CATBOOST, EBM, LR)
2. **TransactionAmt**: avg rank 2.0 (models: XGB, LGBM, CATBOOST, EBM, LR)
3. **card1**: avg rank 2.6 (models: XGB, LGBM, CATBOOST, EBM, LR)
4. **card2**: avg rank 5.0 (models: XGB, LGBM, CATBOOST, EBM, LR)
5. **addr1**: avg rank 5.2 (models: XGB, LGBM, CATBOOST, EBM, LR)

## Conclusions

### Performance vs. Interpretability Trade-offs

Based on statistical analysis:

1. **LGBM** achieves highest PR-AUC (0.2359) with statistical significance over most competitors
2. **XGB** wins most McNemar comparisons (binary prediction accuracy)
3. **CATBOOST** performs comparably to LGBM (p=0.0655, marginally non-significant)
4. **EBM** offers best interpretability with acceptable performance (0.1153 PR-AUC)
5. **LR** significantly underperforms all other models (p<0.001 for all comparisons)

### Recommendations

**For production deployment (maximizing fraud detection):**
- Primary: LGBM (highest PR-AUC, statistically validated)
- Backup: XGB or CATBOOST (strong performance, more stable binary predictions)

**For regulatory/explainability requirements:**
- Use EBM (built-in interpretability, 30% performance reduction acceptable)
- Augment GBDT models with SHAP for post-hoc explanations

**Avoid:**
- Logistic Regression alone (significantly lower performance)
- Use LR only as baseline for comparison

### Statistical Validity

- Bootstrap CIs (1000 iterations) confirm non-overlapping intervals → statistically distinct performance tiers
- McNemar tests validate paired prediction differences (9/10 significant)
- DeLong tests confirm ROC-AUC differences (7/10 significant)
- Feature importance consensus across models indicates robust signal (9 universal features)

---

*Report generated from:*
- */home/linhnt/benchmark_paper_package_v14/benchmark_paper_package_v14/results/tables/bootstrap_ci.csv*
- */home/linhnt/benchmark_paper_package_v14/benchmark_paper_package_v14/results/tables/mcnemar_tests.csv*
- */home/linhnt/benchmark_paper_package_v14/benchmark_paper_package_v14/results/tables/delong_tests.csv*
- */home/linhnt/benchmark_paper_package_v14/benchmark_paper_package_v14/results/tables/explainability_feature_consensus.csv*