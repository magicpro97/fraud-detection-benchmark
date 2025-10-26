"""
Generate comprehensive comparison report across all models.
Creates detailed analysis tables for Precision@K and Recall@FPR.
"""

import pandas as pd
from pathlib import Path

from src.config import Paths
from src.logger import get_logger, setup_root_logger

logger = get_logger(__name__)


def generate_comparison_report():
    """Generate comprehensive model comparison report."""
    setup_root_logger(log_dir="logs")
    
    logger.info("Generating comprehensive comparison report...")
    
    # Read all metrics
    main_results_path = Paths.RESULTS_TABLES / "main_results.csv"
    pak_path = Paths.RESULTS_TABLES / "all_models_precision_at_k.csv"
    rfpr_path = Paths.RESULTS_TABLES / "all_models_recall_at_fpr.csv"
    
    if not main_results_path.exists():
        logger.error(f"Main results not found: {main_results_path}")
        return
    
    df_main = pd.read_csv(main_results_path)
    logger.info(f"✓ Loaded main results: {len(df_main)} models")
    
    # Build report content
    lines = []
    lines.append("=" * 80)
    lines.append("📊 COMPREHENSIVE MODEL COMPARISON")
    lines.append("=" * 80)
    lines.append("")
    
    # Section 1: Overall Performance
    lines.append("### 1. Overall Performance Metrics")
    lines.append(df_main.to_markdown(index=False, floatfmt='.4f'))
    lines.append("")
    
    # Section 2: Precision@K Analysis
    if pak_path.exists():
        df_pak = pd.read_csv(pak_path)
        logger.info(f"✓ Loaded Precision@K data: {len(df_pak)} records")
        
        lines.append("### 2. Precision@K Analysis (Top-K Alerts)")
        lines.append("")
        
        for k in [50, 100, 200, 500]:
            subset = df_pak[df_pak['K'] == k][['Model', 'K', 'Precision@K', 'Recall@K']]
            subset = subset.sort_values('Precision@K', ascending=False)
            lines.append(f"**K = {k}:**")
            lines.append(subset.to_markdown(index=False, floatfmt='.4f'))
            lines.append("")
    else:
        logger.warning(f"Precision@K data not found: {pak_path}")
    
    # Section 3: Recall@FPR Analysis
    if rfpr_path.exists():
        df_rfpr = pd.read_csv(rfpr_path)
        logger.info(f"✓ Loaded Recall@FPR data: {len(df_rfpr)} records")
        
        lines.append("### 3. Recall@FPR Analysis (False Positive Rate Constraints)")
        lines.append("")
        
        for fpr in [0.001, 0.005, 0.01]:
            subset = df_rfpr[df_rfpr['FPR_Threshold'] == fpr][
                ['Model', 'FPR_Threshold', 'Recall', 'Precision', 'Alerts']
            ]
            subset = subset.sort_values('Recall', ascending=False)
            lines.append(f"**FPR ≤ {fpr} ({fpr*100}%):**")
            lines.append(subset.to_markdown(index=False, floatfmt='.4f'))
            lines.append("")
    else:
        logger.warning(f"Recall@FPR data not found: {rfpr_path}")
    
    # Section 4: Key Insights
    lines.append("=" * 80)
    lines.append("💡 KEY INSIGHTS:")
    lines.append("=" * 80)
    
    # Find best models for each metric
    best_pr_auc = df_main.loc[df_main['PR-AUC'].idxmax()]
    best_roc_auc = df_main.loc[df_main['ROC-AUC'].idxmax()]
    best_prec_k = df_main.loc[df_main['Prec@K=50'].idxmax()]
    best_recall_fpr = df_main.loc[df_main['Recall@FPR≤0.005'].idxmax()]
    worst_model = df_main.loc[df_main['PR-AUC'].idxmin()]
    
    lines.append(f"- **Best PR-AUC**: {best_pr_auc['Model']} ({best_pr_auc['PR-AUC']:.4f}) - best overall ranking performance")
    lines.append(f"- **Best ROC-AUC**: {best_roc_auc['Model']} ({best_roc_auc['ROC-AUC']:.4f}) - best discrimination ability")
    lines.append(f"- **Best Prec@50**: {best_prec_k['Model']} ({best_prec_k['Prec@K=50']:.1%}) - most precise on top 50 alerts")
    lines.append(f"- **Best Recall@FPR≤0.005**: {best_recall_fpr['Model']} ({best_recall_fpr['Recall@FPR≤0.005']:.1%}) - catches most fraud at low FPR")
    lines.append(f"- **Worst performer**: {worst_model['Model']} - baseline performance")
    lines.append("")
    
    # Write report
    report_content = "\n".join(lines)
    output_path = Paths.RESULTS_TABLES / "COMPREHENSIVE_COMPARISON.txt"
    output_path.write_text(report_content)
    logger.info(f"\n✅ Saved comprehensive comparison to {output_path}")
    
    # Also print to console
    print("\n" + report_content)
    
    return output_path


def main():
    """Main entry point."""
    generate_comparison_report()


if __name__ == "__main__":
    main()
