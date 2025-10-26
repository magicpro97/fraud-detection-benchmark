"""
Statistical significance tests for model comparison.
- McNemar test: Paired predictions (binary classification)
- DeLong test: ROC-AUC comparison
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Tuple
from scipy import stats
from sklearn.metrics import roc_auc_score
from itertools import combinations

from src.config import Paths, Config
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed

logger = get_logger(__name__)


def load_all_predictions(models: list, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Dict]:
    """Load predictions for all models."""
    predictions = {}
    
    for model_name in models:
        # Handle TabNet separately (predictions from CSV)
        if model_name == 'tabnet':
            pred_path = Paths.RESULTS_TABLES / "tabnet_predictions.csv"
            if not pred_path.exists():
                logger.warning(f"TabNet predictions not found at {pred_path}")
                continue
            
            pred_df = pd.read_csv(pred_path)
            proba = pred_df['y_proba'].values
            pred = (proba >= 0.5).astype(int)
            roc_auc = roc_auc_score(y_test, proba)
            
            predictions[model_name] = {
                'proba': proba,
                'pred': pred,
                'roc_auc': roc_auc
            }
            
            logger.info(f"Loaded {model_name}: ROC-AUC={roc_auc:.4f}")
            continue
        
        # Load other models from pipeline
        pipeline_path = Paths.MODELS / f"{model_name}_pipeline.joblib"
        
        if not pipeline_path.exists():
            logger.warning(f"Model not found: {pipeline_path}")
            continue
        
        pipeline = joblib.load(pipeline_path)
        
        # Get probabilities and predictions
        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = pipeline.predict(X_test)
        
        # Compute metrics
        roc_auc = roc_auc_score(y_test, proba)
        
        predictions[model_name] = {
            'proba': proba,
            'pred': pred,
            'roc_auc': roc_auc
        }
        
        logger.info(f"Loaded {model_name}: ROC-AUC={roc_auc:.4f}")
    
    return predictions


def mcnemar_test(pred1: np.ndarray, pred2: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """
    McNemar test for comparing two classifiers.
    
    Returns:
        (statistic, p_value)
    """
    # Contingency table
    # n01: model1 wrong, model2 correct
    # n10: model1 correct, model2 wrong
    
    correct1 = (pred1 == y_true)
    correct2 = (pred2 == y_true)
    
    n01 = np.sum(~correct1 & correct2)  # Model 1 wrong, Model 2 right
    n10 = np.sum(correct1 & ~correct2)  # Model 1 right, Model 2 wrong
    
    # McNemar statistic (with continuity correction)
    if (n01 + n10) == 0:
        return 0.0, 1.0  # No disagreement
    
    statistic = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p_value = 1 - stats.chi2.cdf(statistic, df=1)
    
    return statistic, p_value


def delong_test(y_true: np.ndarray, proba1: np.ndarray, proba2: np.ndarray) -> Tuple[float, float]:
    """
    DeLong test for comparing two ROC curves.
    
    Simplified implementation using normal approximation.
    For full implementation, see: https://github.com/yandexdataschool/roc_comparison
    
    Returns:
        (z_score, p_value)
    """
    from sklearn.metrics import roc_auc_score
    
    # Compute AUCs
    auc1 = roc_auc_score(y_true, proba1)
    auc2 = roc_auc_score(y_true, proba2)
    
    # For large samples, use simplified variance estimation
    # This is an approximation; full DeLong requires covariance matrix computation
    n = len(y_true)
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    
    # Approximate standard error (simplified)
    # Full DeLong requires computing kernel matrix
    se_auc1 = np.sqrt((auc1 * (1 - auc1)) / min(n_pos, n_neg))
    se_auc2 = np.sqrt((auc2 * (1 - auc2)) / min(n_pos, n_neg))
    
    # Approximate SE of difference (assuming independence for simplicity)
    # In practice, should use DeLong covariance
    se_diff = np.sqrt(se_auc1**2 + se_auc2**2)
    
    if se_diff == 0:
        return 0.0, 1.0
    
    z_score = (auc1 - auc2) / se_diff
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))  # Two-tailed
    
    return z_score, p_value


def run_statistical_tests():
    """Run all statistical significance tests."""
    setup_root_logger()
    set_seed()
    
    logger.info("Loading data...")
    
    # Load data
    df = pd.read_csv(Paths.DATA_PROCESSED)
    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    data = df.merge(split_idx[["TransactionID", "split"]], on="TransactionID", how="left")
    
    # Get test split
    test_df = data[data['split'] == 'test'].copy()
    X_test = test_df.drop(columns=['label', 'split'])
    y_test = test_df['label'].values
    
    logger.info(f"Test set: {len(test_df)} samples")
    
    # Load predictions for all models (including TabNet)
    models = ['xgb', 'lgbm', 'catboost', 'ebm', 'lr', 'tabnet']
    predictions = load_all_predictions(models, X_test, y_test)
    
    if len(predictions) < 2:
        logger.error("Need at least 2 models for comparison")
        return
    
    # McNemar tests (pairwise)
    logger.info("\n" + "="*60)
    logger.info("McNemar Tests (Binary Predictions)")
    logger.info("="*60)
    
    mcnemar_results = []
    
    for model1, model2 in combinations(predictions.keys(), 2):
        pred1 = predictions[model1]['pred']
        pred2 = predictions[model2]['pred']
        
        stat, p_value = mcnemar_test(pred1, pred2, y_test)
        
        # Determine winner
        acc1 = np.mean(pred1 == y_test)
        acc2 = np.mean(pred2 == y_test)
        winner = model1 if acc1 > acc2 else model2
        
        mcnemar_results.append({
            'Model_1': model1.upper(),
            'Model_2': model2.upper(),
            'Statistic': stat,
            'P_Value': p_value,
            'Significant': 'Yes' if p_value < 0.05 else 'No',
            'Winner': winner.upper()
        })
        
        logger.info(f"{model1.upper()} vs {model2.upper()}: stat={stat:.4f}, p={p_value:.4f}, winner={winner.upper()}")
    
    mcnemar_df = pd.DataFrame(mcnemar_results)
    mcnemar_path = Paths.RESULTS_TABLES / "mcnemar_tests.csv"
    mcnemar_df.to_csv(mcnemar_path, index=False)
    logger.info(f"\nSaved McNemar results to {mcnemar_path}")
    
    # DeLong tests (ROC-AUC comparison)
    logger.info("\n" + "="*60)
    logger.info("DeLong Tests (ROC-AUC Comparison)")
    logger.info("="*60)
    
    delong_results = []
    
    for model1, model2 in combinations(predictions.keys(), 2):
        proba1 = predictions[model1]['proba']
        proba2 = predictions[model2]['proba']
        
        auc1 = predictions[model1]['roc_auc']
        auc2 = predictions[model2]['roc_auc']
        
        z_score, p_value = delong_test(y_test, proba1, proba2)
        
        winner = model1 if auc1 > auc2 else model2
        
        delong_results.append({
            'Model_1': model1.upper(),
            'Model_2': model2.upper(),
            'AUC_1': auc1,
            'AUC_2': auc2,
            'AUC_Diff': abs(auc1 - auc2),
            'Z_Score': z_score,
            'P_Value': p_value,
            'Significant': 'Yes' if p_value < 0.05 else 'No',
            'Winner': winner.upper()
        })
        
        logger.info(f"{model1.upper()} vs {model2.upper()}: AUC1={auc1:.4f}, AUC2={auc2:.4f}, z={z_score:.4f}, p={p_value:.4f}")
    
    delong_df = pd.DataFrame(delong_results)
    delong_path = Paths.RESULTS_TABLES / "delong_tests.csv"
    delong_df.to_csv(delong_path, index=False)
    logger.info(f"\nSaved DeLong results to {delong_path}")
    
    # Summary
    print("\n" + "="*70)
    print("STATISTICAL SIGNIFICANCE SUMMARY")
    print("="*70)
    
    print("\n📊 McNemar Tests (Binary Predictions):")
    print(f"Total comparisons: {len(mcnemar_df)}")
    print(f"Significant differences (p<0.05): {sum(mcnemar_df['Significant'] == 'Yes')}")
    print("\nTop 5 most significant:")
    print(mcnemar_df.nsmallest(5, 'P_Value')[['Model_1', 'Model_2', 'P_Value', 'Winner']].to_string(index=False))
    
    print("\n📊 DeLong Tests (ROC-AUC):")
    print(f"Total comparisons: {len(delong_df)}")
    print(f"Significant differences (p<0.05): {sum(delong_df['Significant'] == 'Yes')}")
    print("\nTop 5 most significant:")
    print(delong_df.nsmallest(5, 'P_Value')[['Model_1', 'Model_2', 'AUC_Diff', 'P_Value', 'Winner']].to_string(index=False))
    
    # Key findings
    print("\n🔍 Key Findings:")
    
    # Which model wins most comparisons?
    mcnemar_winners = mcnemar_df['Winner'].value_counts()
    delong_winners = delong_df['Winner'].value_counts()
    
    print(f"\nMcNemar winners: {mcnemar_winners.to_dict()}")
    print(f"DeLong winners: {delong_winners.to_dict()}")
    
    # Best overall model
    best_mcnemar = mcnemar_winners.idxmax()
    best_delong = delong_winners.idxmax()
    
    print(f"\n✅ Best model (McNemar): {best_mcnemar}")
    print(f"✅ Best model (DeLong): {best_delong}")
    
    logger.info("\n✅ Statistical significance tests completed")


def main():
    """Main entry point."""
    run_statistical_tests()


if __name__ == "__main__":
    main()
