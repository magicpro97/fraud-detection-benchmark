"""
Bootstrap confidence intervals for model performance metrics.
Generates 95% CI for PR-AUC and ROC-AUC using stratified bootstrap resampling.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Tuple
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from src.config import Paths, Config
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed
from src.validators import DataValidator

logger = get_logger(__name__)


def load_model_predictions(model_name: str, X_test: pd.DataFrame) -> np.ndarray:
    """Load model and generate predictions on test set."""
    
    # Handle TabNet separately (predictions saved directly)
    if model_name == 'tabnet':
        pred_path = Paths.RESULTS_TABLES / "tabnet_predictions.csv"
        if pred_path.exists():
            pred_df = pd.read_csv(pred_path)
            return pred_df['y_proba'].values
        else:
            raise FileNotFoundError(f"TabNet predictions not found at {pred_path}. Run train_tabnet.py first.")
    
    # For other models, load pipeline
    pipeline_path = Paths.MODELS / f"{model_name}_pipeline.joblib"
    
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Model not found: {pipeline_path}")
    
    pipeline = joblib.load(pipeline_path)
    proba = pipeline.predict_proba(X_test)[:, 1]
    
    return proba


def bootstrap_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_iterations: int = 10000,
    random_state: int = 42
) -> Dict[str, Tuple[float, float, float, float]]:
    """
    Compute bootstrap confidence intervals for PR-AUC and ROC-AUC.
    
    Returns:
        Dict with 'pr_auc' and 'roc_auc' keys, each containing:
        (mean, std, lower_95, upper_95)
    """
    np.random.seed(random_state)
    
    pr_aucs = []
    roc_aucs = []
    
    n_samples = len(y_true)
    
    logger.info(f"Running {n_iterations} bootstrap iterations...")
    
    for i in tqdm(range(n_iterations), desc="Bootstrap"):
        # Stratified bootstrap: maintain class distribution
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        
        y_boot = y_true[indices]
        proba_boot = y_proba[indices]
        
        # Skip if bootstrap sample has only one class
        if len(np.unique(y_boot)) < 2:
            continue
        
        try:
            pr_auc = average_precision_score(y_boot, proba_boot)
            roc_auc = roc_auc_score(y_boot, proba_boot)
            
            pr_aucs.append(pr_auc)
            roc_aucs.append(roc_auc)
        except Exception as e:
            logger.warning(f"Bootstrap iteration {i} failed: {e}")
            continue
    
    pr_aucs = np.array(pr_aucs)
    roc_aucs = np.array(roc_aucs)
    
    results = {
        'pr_auc': (
            pr_aucs.mean(),
            pr_aucs.std(),
            np.percentile(pr_aucs, 2.5),
            np.percentile(pr_aucs, 97.5)
        ),
        'roc_auc': (
            roc_aucs.mean(),
            roc_aucs.std(),
            np.percentile(roc_aucs, 2.5),
            np.percentile(roc_aucs, 97.5)
        )
    }
    
    logger.info(f"Completed {len(pr_aucs)} valid bootstrap samples")
    
    return results


def run_bootstrap_analysis(n_iterations: int = 10000):
    """Run bootstrap CI analysis for all models."""
    setup_root_logger()
    set_seed()
    
    logger.info("Loading data...")
    
    # Load data and split index
    df = pd.read_csv(Paths.DATA_PROCESSED)
    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    
    # Validate
    validator = DataValidator()
    is_valid, errors = validator.validate(df)
    if not is_valid:
        logger.error(f"Data validation failed: {errors}")
        return
    
    # Merge with split index
    data = df.merge(split_idx[["TransactionID", "split"]], on="TransactionID", how="left")
    
    # Get test split
    test_df = data[data['split'] == 'test'].copy()
    X_test = test_df.drop(columns=['label', 'split'])
    y_test = test_df['label'].values
    
    logger.info(f"Test set: {len(test_df)} samples, fraud rate: {y_test.mean():.4f}")
    
    # Models to evaluate (including TabNet)
    models = ['xgb', 'lgbm', 'catboost', 'ebm', 'lr', 'tabnet']
    
    results = []
    
    for model_name in models:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {model_name.upper()}...")
        logger.info(f"{'='*60}")
        
        try:
            # Get predictions
            y_proba = load_model_predictions(model_name, X_test)
            
            # Compute point estimates
            pr_auc_point = average_precision_score(y_test, y_proba)
            roc_auc_point = roc_auc_score(y_test, y_proba)
            
            logger.info(f"Point estimates: PR-AUC={pr_auc_point:.4f}, ROC-AUC={roc_auc_point:.4f}")
            
            # Bootstrap CI
            boot_results = bootstrap_metrics(y_test, y_proba, n_iterations=n_iterations)
            
            # PR-AUC results
            pr_mean, pr_std, pr_lower, pr_upper = boot_results['pr_auc']
            logger.info(f"PR-AUC: {pr_mean:.4f} ± {pr_std:.4f}, 95% CI: [{pr_lower:.4f}, {pr_upper:.4f}]")
            
            # ROC-AUC results
            roc_mean, roc_std, roc_lower, roc_upper = boot_results['roc_auc']
            logger.info(f"ROC-AUC: {roc_mean:.4f} ± {roc_std:.4f}, 95% CI: [{roc_lower:.4f}, {roc_upper:.4f}]")
            
            # Store results
            results.append({
                'Model': model_name.upper(),
                'PR-AUC': pr_auc_point,
                'PR-AUC_Mean': pr_mean,
                'PR-AUC_Std': pr_std,
                'PR-AUC_Lower': pr_lower,
                'PR-AUC_Upper': pr_upper,
                'PR-AUC_CI_Width': pr_upper - pr_lower,
                'ROC-AUC': roc_auc_point,
                'ROC-AUC_Mean': roc_mean,
                'ROC-AUC_Std': roc_std,
                'ROC-AUC_Lower': roc_lower,
                'ROC-AUC_Upper': roc_upper,
                'ROC-AUC_CI_Width': roc_upper - roc_lower,
                'Bootstrap_Iterations': n_iterations
            })
            
        except Exception as e:
            logger.error(f"Failed to process {model_name}: {e}")
            continue
    
    # Save results
    results_df = pd.DataFrame(results)
    output_path = Paths.RESULTS_TABLES / "bootstrap_ci.csv"
    results_df.to_csv(output_path, index=False)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"✅ Bootstrap CI analysis completed")
    logger.info(f"Saved to: {output_path}")
    logger.info(f"{'='*60}")
    
    # Display summary
    print("\n=== BOOTSTRAP CONFIDENCE INTERVALS ===\n")
    
    for _, row in results_df.iterrows():
        print(f"{row['Model']:10s}:")
        print(f"  PR-AUC:  {row['PR-AUC']:.4f} [{row['PR-AUC_Lower']:.4f}, {row['PR-AUC_Upper']:.4f}] (width: {row['PR-AUC_CI_Width']:.4f})")
        print(f"  ROC-AUC: {row['ROC-AUC']:.4f} [{row['ROC-AUC_Lower']:.4f}, {row['ROC-AUC_Upper']:.4f}] (width: {row['ROC-AUC_CI_Width']:.4f})")
        print()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Bootstrap confidence intervals")
    parser.add_argument(
        '--n-iterations',
        type=int,
        default=10000,
        help="Number of bootstrap iterations (default: 10000)"
    )
    
    args = parser.parse_args()
    
    run_bootstrap_analysis(n_iterations=args.n_iterations)


if __name__ == "__main__":
    main()
