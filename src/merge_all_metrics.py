"""
Merge all individual model metrics into a comprehensive main_results.csv
Integrates PR-AUC, ROC-AUC, Recall@FPR, and Prec@K for each model.
"""

import pandas as pd
from pathlib import Path

from src.config import Paths
from src.logger import get_logger, setup_root_logger

logger = get_logger(__name__)


def main():
    """Merge all model metrics into main_results.csv"""
    setup_root_logger(log_dir="logs")
    
    logger.info("Reading individual model metrics...")
    
    # Read base metrics (PR-AUC, ROC-AUC) from individual model files
    metrics = []
    for model_file in ['xgb', 'lgbm', 'catboost', 'ebm', 'lr']:
        metrics_path = Paths.RESULTS_TABLES / f"{model_file}_metrics.csv"
        if metrics_path.exists():
            df = pd.read_csv(metrics_path)
            metrics.append(df)
            logger.info(f"  ✓ Loaded {model_file}_metrics.csv")
        else:
            logger.warning(f"  ✗ Missing {model_file}_metrics.csv")
    
    if not metrics:
        logger.error("No model metrics found!")
        return
    
    df_base = pd.concat(metrics, ignore_index=True)
    df_base['Model'] = df_base['Model'].str.upper()
    logger.info(f"Combined {len(df_base)} models: {', '.join(df_base['Model'].tolist())}")
    
    # Read per-model summary metrics (Prec@K, Recall@FPR)
    summary_path = Paths.RESULTS_TABLES / "per_model_summary_metrics.csv"
    if summary_path.exists():
        df_summary = pd.read_csv(summary_path)
        logger.info(f"Loaded per-model summary metrics from {summary_path.name}")
        
        # Merge with base metrics
        df_final = df_base.merge(df_summary, on='Model', how='left')
    else:
        logger.warning(f"Per-model summary not found at {summary_path}")
        logger.info("Creating placeholders for Recall@FPR and Prec@K...")
        df_final = df_base.copy()
        df_final['Recall@FPR≤0.005'] = float('nan')
        df_final['Prec@K=50'] = float('nan')
    
    # Reorder columns and sort by PR-AUC
    df_final = df_final[['Model', 'PR-AUC', 'ROC-AUC', 'Recall@FPR≤0.005', 'Prec@K=50']]
    df_final = df_final.sort_values('PR-AUC', ascending=False)
    
    # Save to main_results.csv
    output_path = Paths.RESULTS_TABLES / "main_results.csv"
    df_final.to_csv(output_path, index=False)
    logger.info(f"\n✅ Saved main results to {output_path}")
    
    # Display table
    logger.info("\n" + "="*70)
    logger.info("MAIN RESULTS TABLE")
    logger.info("="*70)
    print(df_final.to_markdown(index=False, floatfmt='.4f'))
    logger.info("="*70)
    
    return df_final


if __name__ == "__main__":
    main()
