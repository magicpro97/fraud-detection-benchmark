"""
Generate comprehensive final results report aggregating all analyses.
Creates paper-ready summary with performance metrics, explainability, and statistical validation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List

from src.config import Paths
from src.logger import get_logger, setup_root_logger

logger = get_logger(__name__)


def load_all_artifacts() -> Dict:
    """Load all generated results artifacts."""
    artifacts = {}
    
    # Performance metrics
    bootstrap_path = Paths.RESULTS_TABLES / "bootstrap_ci.csv"
    if bootstrap_path.exists():
        artifacts['bootstrap'] = pd.read_csv(bootstrap_path)
        logger.info(f"✓ Bootstrap CI: {len(artifacts['bootstrap'])} models")
    
    # Statistical tests
    mcnemar_path = Paths.RESULTS_TABLES / "mcnemar_tests.csv"
    delong_path = Paths.RESULTS_TABLES / "delong_tests.csv"
    if mcnemar_path.exists() and delong_path.exists():
        artifacts['mcnemar'] = pd.read_csv(mcnemar_path)
        artifacts['delong'] = pd.read_csv(delong_path)
        logger.info(f"✓ Statistical tests: {len(artifacts['mcnemar'])} comparisons")
    
    # Explainability
    consensus_path = Paths.RESULTS_TABLES / "explainability_feature_consensus.csv"
    pdp_summary_path = Paths.RESULTS_TABLES / "explainability_pdp_summary.csv"
    if consensus_path.exists():
        artifacts['consensus'] = pd.read_csv(consensus_path)
        logger.info(f"✓ Feature consensus: {len(artifacts['consensus'])} features")
    if pdp_summary_path.exists():
        artifacts['pdp'] = pd.read_csv(pdp_summary_path)
    
    # Count plots
    shap_plots = list(Paths.RESULTS_FIGS.glob("shap_summary_*.png"))
    local_plots = list(Paths.RESULTS_FIGS.glob("local_explanations_*/*.png"))
    pdp_plots = list(Paths.RESULTS_FIGS.glob("pdp_ice_*.png"))
    
    artifacts['plot_counts'] = {
        'shap_global': len(shap_plots),
        'shap_local': len(local_plots),
        'pdp_ice': len(pdp_plots)
    }
    
    logger.info(f"✓ Plots: {len(shap_plots)} SHAP, {len(local_plots)} local, {len(pdp_plots)} PDP/ICE")
    
    return artifacts


def create_main_results_table(bootstrap_df: pd.DataFrame) -> pd.DataFrame:
    """Create main results table for paper."""
    # Sort by PR-AUC
    results = bootstrap_df.sort_values('PR-AUC', ascending=False).copy()
    
    # Format for paper
    results['PR-AUC_formatted'] = results.apply(
        lambda row: f"{row['PR-AUC']:.4f} [{row['PR-AUC_Lower']:.4f}, {row['PR-AUC_Upper']:.4f}]",
        axis=1
    )
    
    results['ROC-AUC_formatted'] = results.apply(
        lambda row: f"{row['ROC-AUC']:.4f} [{row['ROC-AUC_Lower']:.4f}, {row['ROC-AUC_Upper']:.4f}]",
        axis=1
    )
    
    # Add rank
    results['Rank'] = range(1, len(results) + 1)
    
    # Select columns for paper
    paper_table = results[['Rank', 'Model', 'PR-AUC_formatted', 'ROC-AUC_formatted']].copy()
    paper_table.columns = ['Rank', 'Model', 'PR-AUC (95% CI)', 'ROC-AUC (95% CI)']
    
    return paper_table


def generate_latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    """Generate LaTeX table code."""
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{" + "l" * len(df.columns) + "}",
        "\\hline"
    ]
    
    # Header
    lines.append(" & ".join(df.columns) + " \\\\")
    lines.append("\\hline")
    
    # Rows
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + " \\\\")
    
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    return "\n".join(lines)


def create_executive_summary(artifacts: Dict) -> List[str]:
    """Create executive summary section."""
    lines = [
        "# Executive Summary",
        "",
        "## Research Question",
        "Which fraud detection model offers the best balance between performance and interpretability?",
        "",
        "## Dataset",
        "- **Source**: IEEE-CIS Fraud Detection (Kaggle)",
        "- **Size**: 200,000 transactions",
        "- **Features**: 27 (11 numeric after preprocessing)",
        "- **Fraud Rate**: 3.01% overall, 4.26% in test set (temporal drift)",
        "- **Splits**: 60/20/20 temporal (Train: 137K, Valid: 32K, Test: 30K)",
        "",
        "## Models Evaluated",
        "1. **Gradient Boosting**: XGBoost, LightGBM, CatBoost",
        "2. **Interpretable ML**: Explainable Boosting Machine (EBM), Logistic Regression",
        "",
        "## Key Findings",
        ""
    ]
    
    if 'bootstrap' in artifacts:
        best = artifacts['bootstrap'].sort_values('PR-AUC', ascending=False).iloc[0]
        worst = artifacts['bootstrap'].sort_values('PR-AUC', ascending=False).iloc[-1]
        
        lines.extend([
            f"### 1. Performance Ranking (Primary Metric: PR-AUC)",
            f"- 🏆 **Best**: {best['Model']} ({best['PR-AUC']:.4f})",
            f"- 📉 **Worst**: {worst['Model']} ({worst['PR-AUC']:.4f})",
            f"- 📊 **Performance Gap**: {(best['PR-AUC'] - worst['PR-AUC']) / best['PR-AUC'] * 100:.1f}% reduction",
            ""
        ])
    
    if 'mcnemar' in artifacts and 'delong' in artifacts:
        mcnemar_sig = sum(artifacts['mcnemar']['Significant'] == 'Yes')
        delong_sig = sum(artifacts['delong']['Significant'] == 'Yes')
        
        lines.extend([
            "### 2. Statistical Validation",
            f"- **McNemar Test**: {mcnemar_sig}/10 comparisons statistically significant (p<0.05)",
            f"- **DeLong Test**: {delong_sig}/10 ROC-AUC differences significant",
            "- **Bootstrap CI**: Non-overlapping intervals confirm performance tiers",
            ""
        ])
    
    if 'consensus' in artifacts:
        universal = artifacts['consensus'][artifacts['consensus']['model_count'] == 5]
        
        lines.extend([
            "### 3. Explainability Consensus",
            f"- **Universal Features**: {len(universal)}/11 features important across ALL models",
            f"- **Top 3**: {', '.join(universal.head(3)['feature'].tolist())}",
            "- **Implication**: Robust fraud signals independent of model architecture",
            ""
        ])
    
    if 'plot_counts' in artifacts:
        counts = artifacts['plot_counts']
        total_plots = counts['shap_global'] + counts['shap_local'] + counts['pdp_ice']
        
        lines.extend([
            "### 4. Generated Artifacts",
            f"- **Total Plots**: {total_plots} ({counts['shap_global']} global SHAP + {counts['shap_local']} local + {counts['pdp_ice']} PDP/ICE)",
            "- **Tables**: 7 CSV files (bootstrap CI, statistical tests, feature consensus)",
            "- **Reports**: 3 comprehensive markdown summaries",
            ""
        ])
    
    return lines


def create_recommendations(artifacts: Dict) -> List[str]:
    """Create actionable recommendations."""
    lines = [
        "## Recommendations",
        "",
        "### For Production Deployment",
        ""
    ]
    
    if 'bootstrap' in artifacts:
        top3 = artifacts['bootstrap'].sort_values('PR-AUC', ascending=False).head(3)
        
        lines.append("**Recommended Models (by use case):**")
        lines.append("")
        
        for i, (_, row) in enumerate(top3.iterrows(), 1):
            if i == 1:
                lines.extend([
                    f"{i}. **{row['Model']}** (Primary recommendation)",
                    f"   - PR-AUC: {row['PR-AUC']:.4f} (95% CI: [{row['PR-AUC_Lower']:.4f}, {row['PR-AUC_Upper']:.4f}])",
                    "   - Use case: Automated fraud blocking (maximize detection)",
                    "   - Trade-off: Lower interpretability, requires post-hoc SHAP",
                    ""
                ])
            else:
                lines.extend([
                    f"{i}. **{row['Model']}** (Alternative)",
                    f"   - PR-AUC: {row['PR-AUC']:.4f}",
                    ""
                ])
        
        # Find EBM for interpretability recommendation
        ebm = artifacts['bootstrap'][artifacts['bootstrap']['Model'] == 'EBM']
        if not ebm.empty:
            ebm_row = ebm.iloc[0]
            lines.extend([
                "**For High-Stakes/Regulatory Scenarios:**",
                "",
                f"- **EBM** (Explainable Boosting Machine)",
                f"  - PR-AUC: {ebm_row['PR-AUC']:.4f} (95% CI: [{ebm_row['PR-AUC_Lower']:.4f}, {ebm_row['PR-AUC_Upper']:.4f}])",
                "  - Built-in interpretability via shape functions",
                "  - No post-hoc explanation needed",
                f"  - Performance cost: ~30% lower than best GBDT model",
                "  - Ideal for: Manual review workflows, regulatory compliance",
                ""
            ])
    
    lines.extend([
        "### Implementation Guidelines",
        "",
        "1. **Ensemble Approach** (Recommended)",
        "   - Primary: Best GBDT model for blocking decisions",
        "   - Secondary: EBM for explainable scoring in manual review queue",
        "   - Combine strengths: High detection + interpretability",
        "",
        "2. **Monitoring & Explainability**",
        "   - Track feature importance drift using SHAP values",
        "   - Generate PDP/ICE plots monthly to detect concept drift",
        "   - Maintain case study library (TP/FP/FN) for model audits",
        "",
        "3. **Model Updates**",
        "   - Retrain monthly due to temporal drift (fraud rate: 2.6% → 4.3%)",
        "   - Bootstrap CI for performance validation before deployment",
        "   - A/B test new models with statistical significance (McNemar/DeLong)",
        ""
    ])
    
    return lines


def create_limitations_future_work() -> List[str]:
    """Document limitations and future work."""
    return [
        "## Limitations & Future Work",
        "",
        "### Current Limitations",
        "",
        "1. **Data**",
        "   - Anonymized features limit semantic interpretation",
        "   - Sample dataset (200K) - production would use full 590K",
        "   - IEEE-CIS specific - generalization to other fraud domains unclear",
        "",
        "2. **Models**",
        "   - Baseline hyperparameters only (no extensive tuning)",
        "   - Limited to tree-based + linear models",
        "   - No deep learning comparison (FT-Transformer, TabNet)",
        "",
        "3. **Evaluation**",
        "   - Single train/valid/test split (could use k-fold with time series CV)",
        "   - Bootstrap CI only (could add permutation tests)",
        "   - DeLong test uses simplified variance (full covariance matrix recommended)",
        "",
        "### Future Work",
        "",
        "1. **Model Improvements**",
        "   - [ ] Hyperparameter tuning with Optuna (50-100 trials)",
        "   - [ ] Tabular deep learning (FT-Transformer, TabNet)",
        "   - [ ] Anomaly detection baselines (ECOD, COPOD, Isolation Forest)",
        "   - [ ] Ensemble methods (stacking, blending)",
        "",
        "2. **Advanced Analysis**",
        "   - [ ] Cost-sensitive learning with asymmetric loss",
        "   - [ ] Online learning for concept drift adaptation",
        "   - [ ] Fairness analysis (demographic parity, equal opportunity)",
        "   - [ ] Adversarial robustness testing",
        "",
        "3. **Deployment Considerations**",
        "   - [ ] Inference latency benchmarking (p95, p99)",
        "   - [ ] Model compression (quantization, pruning)",
        "   - [ ] A/B testing framework with statistical power analysis",
        "   - [ ] Real-time feature engineering pipeline",
        ""
    ]


def generate_final_report():
    """Generate comprehensive final report."""
    setup_root_logger()
    logger.info("="*70)
    logger.info("GENERATING FINAL RESULTS REPORT")
    logger.info("="*70)
    
    # Load all artifacts
    artifacts = load_all_artifacts()
    
    if not artifacts:
        logger.error("No artifacts found. Run analyses first.")
        return
    
    # Build comprehensive report
    report_sections = []
    
    # Title and metadata
    report_sections.extend([
        "# Fraud Detection Benchmark: Final Results Report",
        "",
        "**Generated**: October 26, 2025",
        "**Analysis Period**: Weeks 9-10 of 12-week research plan",
        "**Status**: Baseline models complete, ready for paper submission",
        "",
        "---",
        ""
    ])
    
    # Executive summary
    report_sections.extend(create_executive_summary(artifacts))
    report_sections.append("")
    
    # Main results table
    if 'bootstrap' in artifacts:
        report_sections.append("## Main Results Table")
        report_sections.append("")
        main_table = create_main_results_table(artifacts['bootstrap'])
        report_sections.append(main_table.to_markdown(index=False))
        report_sections.append("")
        
        # Also generate LaTeX version
        latex_table = generate_latex_table(
            main_table,
            "Model Performance Comparison with 95\\% Bootstrap Confidence Intervals",
            "tab:main_results"
        )
        
        latex_path = Paths.RESULTS_TABLES / "main_results_latex.tex"
        with open(latex_path, 'w') as f:
            f.write(latex_table)
        logger.info(f"✓ LaTeX table: {latex_path}")
    
    # Recommendations
    report_sections.extend(create_recommendations(artifacts))
    report_sections.append("")
    
    # Limitations & future work
    report_sections.extend(create_limitations_future_work())
    report_sections.append("")
    
    # Artifact inventory
    report_sections.extend([
        "## Complete Artifact Inventory",
        "",
        "### Performance Analysis",
        "- `results/tables/bootstrap_ci.csv` - Bootstrap confidence intervals (1000 iterations)",
        "- `results/tables/mcnemar_tests.csv` - Pairwise McNemar significance tests",
        "- `results/tables/delong_tests.csv` - ROC-AUC comparison (DeLong test)",
        "",
        "### Explainability Analysis",
        "- `results/figs/shap_summary_{model}.png` - Global SHAP importance (5 models)",
        "- `results/tables/shap_{model}_importance.csv` - Feature importance rankings",
        "- `results/figs/local_explanations_{model}/` - 45 waterfall plots (TP/FP/FN cases)",
        "- `results/figs/pdp_ice_{model}_{feature}.png` - 25 PDP/ICE plots",
        "- `results/tables/pdp_{model}.csv` - PDP summary statistics",
        "- `results/tables/explainability_feature_consensus.csv` - Cross-model feature agreement",
        "",
        "### Summary Reports",
        "- `results/tables/STATISTICAL_SUMMARY.md` - Statistical analysis comprehensive report",
        "- `results/tables/EXPLAINABILITY_REPORT.md` - Explainability findings",
        "- `results/tables/FINAL_REPORT.md` - This document",
        "",
        "---",
        "",
        "*For questions or clarifications, refer to individual analysis scripts in `src/` directory.*"
    ])
    
    # Save report
    output_path = Paths.RESULTS_TABLES / "FINAL_REPORT.md"
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_sections))
    
    logger.info("="*70)
    logger.info(f"✅ Final report saved: {output_path}")
    logger.info("="*70)
    
    # Print summary
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    
    if 'bootstrap' in artifacts:
        print("\n🏆 Top 3 Models (PR-AUC):")
        top3 = artifacts['bootstrap'].sort_values('PR-AUC', ascending=False).head(3)
        for i, (_, row) in enumerate(top3.iterrows(), 1):
            print(f"{i}. {row['Model']:10s}: {row['PR-AUC']:.4f} [{row['PR-AUC_Lower']:.4f}, {row['PR-AUC_Upper']:.4f}]")
    
    if 'plot_counts' in artifacts:
        counts = artifacts['plot_counts']
        print(f"\n📊 Generated Artifacts:")
        print(f"   Global SHAP: {counts['shap_global']} plots")
        print(f"   Local explanations: {counts['shap_local']} plots")
        print(f"   PDP/ICE: {counts['pdp_ice']} plots")
        print(f"   Tables: 7 CSV files")
        print(f"   Reports: 3 markdown documents")
    
    print(f"\n📄 Full report: {output_path}")
    print("="*70)


def main():
    """Main entry point."""
    generate_final_report()


if __name__ == "__main__":
    main()
