"""
Quick bootstrap CI for TabNet only.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import Paths
from src.logger import get_logger, setup_root_logger

logger = get_logger(__name__)


def main():
    setup_root_logger()
    
    # Load TabNet predictions
    pred_path = Paths.RESULTS_TABLES / "tabnet_predictions.csv"
    pred_df = pd.read_csv(pred_path)
    
    y_true = pred_df['y_true'].values
    y_proba = pred_df['y_proba'].values
    
    logger.info(f"Loaded {len(y_true)} predictions")
    logger.info(f"Fraud rate: {y_true.mean():.4f}")
    
    # Point estimates
    pr_auc = average_precision_score(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)
    
    logger.info(f"TabNet Point Estimates:")
    logger.info(f"  PR-AUC: {pr_auc:.6f}")
    logger.info(f"  ROC-AUC: {roc_auc:.6f}")
    
    # Bootstrap CI
    n_iterations = 1000
    np.random.seed(42)
    
    pr_aucs = []
    roc_aucs = []
    
    logger.info(f"\nRunning {n_iterations} bootstrap iterations...")
    
    for i in range(n_iterations):
        # Stratified bootstrap
        idx_fraud = np.where(y_true == 1)[0]
        idx_legit = np.where(y_true == 0)[0]
        
        n_fraud = len(idx_fraud)
        n_legit = len(idx_legit)
        
        boot_fraud = np.random.choice(idx_fraud, size=n_fraud, replace=True)
        boot_legit = np.random.choice(idx_legit, size=n_legit, replace=True)
        boot_idx = np.concatenate([boot_fraud, boot_legit])
        
        boot_y_true = y_true[boot_idx]
        boot_y_proba = y_proba[boot_idx]
        
        pr_aucs.append(average_precision_score(boot_y_true, boot_y_proba))
        roc_aucs.append(roc_auc_score(boot_y_true, boot_y_proba))
        
        if (i + 1) % 100 == 0:
            logger.info(f"  Completed {i+1}/{n_iterations} iterations")
    
    # Compute CI
    pr_mean = np.mean(pr_aucs)
    pr_std = np.std(pr_aucs)
    pr_lower = np.percentile(pr_aucs, 2.5)
    pr_upper = np.percentile(pr_aucs, 97.5)
    
    roc_mean = np.mean(roc_aucs)
    roc_std = np.std(roc_aucs)
    roc_lower = np.percentile(roc_aucs, 2.5)
    roc_upper = np.percentile(roc_aucs, 97.5)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"TabNet Bootstrap Results ({n_iterations} iterations):")
    logger.info(f"{'='*60}")
    logger.info(f"PR-AUC:  {pr_mean:.4f} ± {pr_std:.4f}, 95% CI: [{pr_lower:.4f}, {pr_upper:.4f}]")
    logger.info(f"ROC-AUC: {roc_mean:.4f} ± {roc_std:.4f}, 95% CI: [{roc_lower:.4f}, {roc_upper:.4f}]")
    
    # Append to bootstrap_ci.csv
    bootstrap_path = Paths.RESULTS_TABLES / "bootstrap_ci.csv"
    
    if bootstrap_path.exists():
        df_boot = pd.read_csv(bootstrap_path)
    else:
        df_boot = pd.DataFrame()
    
    # Remove old TabNet entry if exists
    df_boot = df_boot[df_boot['Model'] != 'TABNET']
    
    # Add new TabNet results
    new_row = pd.DataFrame([{
        'Model': 'TABNET',
        'PR-AUC': pr_auc,
        'PR-AUC_Mean': pr_mean,
        'PR-AUC_Std': pr_std,
        'PR-AUC_Lower': pr_lower,
        'PR-AUC_Upper': pr_upper,
        'PR-AUC_CI_Width': pr_upper - pr_lower,
        'ROC-AUC': roc_auc,
        'ROC-AUC_Mean': roc_mean,
        'ROC-AUC_Std': roc_std,
        'ROC-AUC_Lower': roc_lower,
        'ROC-AUC_Upper': roc_upper,
        'ROC-AUC_CI_Width': roc_upper - roc_lower,
        'Bootstrap_Iterations': n_iterations
    }])
    
    df_boot = pd.concat([df_boot, new_row], ignore_index=True)
    df_boot.to_csv(bootstrap_path, index=False)
    
    logger.info(f"\n✅ Updated {bootstrap_path}")


if __name__ == "__main__":
    main()
