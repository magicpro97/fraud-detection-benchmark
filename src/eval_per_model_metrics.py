"""
Evaluate Precision@K and Recall@FPR for each individual model.
This allows fair comparison across models at different operating points.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.config import Config, Paths
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed

logger = get_logger(__name__)

# Constants
FPR_THRESHOLDS = [0.001, 0.005, 0.01]  # FPR constraints to evaluate
TOP_K_VALUES = [50, 100, 200, 500]      # Top-K values to evaluate


def load_data_with_splits():
    """Load data with temporal splits."""
    df = pd.read_csv(Paths.DATA_PROCESSED)
    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    df = df.merge(split_idx, on="TransactionID", how="inner")
    
    # Use train for training, test for evaluation
    df_train = df[df["split"] == "train"].copy()
    df_test = df[df["split"] == "test"].copy()
    
    y_train = df_train["label"].values
    X_train = df_train.drop(columns=["label", "split", "TransactionID"])
    
    y_test = df_test["label"].values
    X_test = df_test.drop(columns=["label", "split", "TransactionID"])
    
    return X_train, y_train, X_test, y_test


def get_preprocessing_pipeline(X):
    """Create preprocessing pipeline."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols)
    ], remainder="drop")


def get_models():
    """Return dictionary of models to evaluate."""
    return {
        "XGB": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            tree_method="hist", random_state=Config.RANDOM_SEED
        ),
        "LGBM": LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, verbose=-1,
            random_state=Config.RANDOM_SEED
        ),
        "CATBOOST": CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            verbose=False, random_state=Config.RANDOM_SEED
        ),
        "EBM": ExplainableBoostingClassifier(
            max_bins=256, interactions=10, random_state=Config.RANDOM_SEED
        ),
        "LR": LogisticRegression(
            max_iter=200, class_weight="balanced", solver="lbfgs",
            random_state=Config.RANDOM_SEED
        )
    }


def compute_precision_at_k(y_true, scores, k_values):
    """Compute Precision@K and Recall@K for given K values."""
    order = np.argsort(scores)[::-1]
    results = []
    
    for k in k_values:
        idx = order[:k]
        y_pred = np.zeros_like(y_true)
        y_pred[idx] = 1
        
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = k - tp
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        
        precision = tp / max(k, 1)
        recall = tp / max(tp + fn, 1)
        
        results.append({
            "K": k,
            "Precision@K": precision,
            "Recall@K": recall
        })
    
    return pd.DataFrame(results)


def compute_recall_at_fpr(y_true, scores, fpr_thresholds):
    """Compute Recall at given FPR thresholds."""
    results = []
    
    # Sort by score descending
    order = np.argsort(scores)[::-1]
    sorted_y = y_true[order]
    sorted_scores = scores[order]
    
    n_negative = (y_true == 0).sum()
    n_positive = (y_true == 1).sum()
    
    for target_fpr in fpr_thresholds:
        # Find threshold where FPR ≤ target_fpr
        max_fp = int(target_fpr * n_negative)
        
        # Count cumulative FP and TP
        cumsum_y = np.cumsum(sorted_y)
        cumsum_fp = np.arange(1, len(sorted_y) + 1) - cumsum_y
        
        # Find first position where FP exceeds max_fp
        valid_idx = np.where(cumsum_fp <= max_fp)[0]
        
        if len(valid_idx) > 0:
            best_idx = valid_idx[-1]  # Last valid position
            tp = cumsum_y[best_idx]
            fp = cumsum_fp[best_idx]
            threshold = sorted_scores[best_idx]
            recall = tp / n_positive
            precision = tp / max(tp + fp, 1)
            alerts = tp + fp
        else:
            # No threshold satisfies FPR constraint
            threshold = 1.0
            recall = 0.0
            precision = 0.0
            alerts = 0
            tp = 0
            fp = 0
        
        results.append({
            "FPR_Threshold": target_fpr,
            "Score_Threshold": threshold,
            "Alerts": int(alerts),
            "Precision": precision,
            "Recall": recall,
            "TP": int(tp),
            "FP": int(fp)
        })
    
    return pd.DataFrame(results)


def main():
    """Evaluate all models and save per-model metrics."""
    setup_root_logger(log_dir="logs")
    set_seed(Config.RANDOM_SEED)
    
    logger.info("Loading data with temporal splits...")
    X_train, y_train, X_test, y_test = load_data_with_splits()
    logger.info(f"Train: {len(y_train)} samples, Test: {len(y_test)} samples")
    
    # Create preprocessing pipeline
    preprocessor = get_preprocessing_pipeline(X_train)
    
    # Get models
    models = get_models()
    
    # Storage for aggregated results
    all_prec_k = []
    all_recall_fpr = []
    
    for model_name, model in models.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating model: {model_name}")
        logger.info(f"{'='*60}")
        
        # Create pipeline
        pipe = Pipeline([("pre", preprocessor), ("clf", model)])
        
        # Train
        logger.info(f"Training {model_name}...")
        pipe.fit(X_train, y_train)
        
        # Predict
        logger.info(f"Predicting with {model_name}...")
        proba = pipe.predict_proba(X_test)[:, 1]
        
        # Compute Precision@K
        logger.info(f"Computing Precision@K for {model_name}...")
        df_prec_k = compute_precision_at_k(y_test, proba, TOP_K_VALUES)
        df_prec_k.insert(0, "Model", model_name)
        all_prec_k.append(df_prec_k)
        
        # Log top-50 for quick reference
        top50 = df_prec_k[df_prec_k["K"] == 50].iloc[0]
        logger.info(f"  {model_name} Precision@50: {top50['Precision@K']:.4f}, Recall@50: {top50['Recall@K']:.4f}")
        
        # Compute Recall@FPR
        logger.info(f"Computing Recall@FPR for {model_name}...")
        df_recall_fpr = compute_recall_at_fpr(y_test, proba, FPR_THRESHOLDS)
        df_recall_fpr.insert(0, "Model", model_name)
        all_recall_fpr.append(df_recall_fpr)
        
        # Log FPR≤0.005 for quick reference
        fpr005 = df_recall_fpr[df_recall_fpr["FPR_Threshold"] == 0.005].iloc[0]
        logger.info(f"  {model_name} Recall@FPR≤0.005: {fpr005['Recall']:.4f}, Precision: {fpr005['Precision']:.4f}")
    
    # Combine and save results
    logger.info("\nSaving aggregated results...")
    
    df_all_prec_k = pd.concat(all_prec_k, ignore_index=True)
    prec_k_path = Paths.RESULTS_TABLES / "all_models_precision_at_k.csv"
    df_all_prec_k.to_csv(prec_k_path, index=False)
    logger.info(f"Saved Precision@K results to {prec_k_path}")
    
    df_all_recall_fpr = pd.concat(all_recall_fpr, ignore_index=True)
    recall_fpr_path = Paths.RESULTS_TABLES / "all_models_recall_at_fpr.csv"
    df_all_recall_fpr.to_csv(recall_fpr_path, index=False)
    logger.info(f"Saved Recall@FPR results to {recall_fpr_path}")
    
    # Create summary table for main_results.csv
    logger.info("\nCreating summary for main_results...")
    summary = []
    
    for model_name in models.keys():
        # Get Prec@K=50
        prec50_row = df_all_prec_k[(df_all_prec_k["Model"] == model_name) & 
                                     (df_all_prec_k["K"] == 50)]
        prec_at_50 = prec50_row["Precision@K"].values[0] if len(prec50_row) > 0 else np.nan
        
        # Get Recall@FPR≤0.005
        recall_fpr_row = df_all_recall_fpr[(df_all_recall_fpr["Model"] == model_name) & 
                                             (df_all_recall_fpr["FPR_Threshold"] == 0.005)]
        recall_at_fpr = recall_fpr_row["Recall"].values[0] if len(recall_fpr_row) > 0 else np.nan
        
        summary.append({
            "Model": model_name,
            "Prec@K=50": prec_at_50,
            "Recall@FPR≤0.005": recall_at_fpr
        })
    
    df_summary = pd.DataFrame(summary)
    summary_path = Paths.RESULTS_TABLES / "per_model_summary_metrics.csv"
    df_summary.to_csv(summary_path, index=False)
    logger.info(f"Saved summary metrics to {summary_path}")
    
    logger.info("\n" + "="*60)
    logger.info("Per-model metrics evaluation complete!")
    logger.info("="*60)
    logger.info(f"\nGenerated files:")
    logger.info(f"  - {prec_k_path}")
    logger.info(f"  - {recall_fpr_path}")
    logger.info(f"  - {summary_path}")


if __name__ == "__main__":
    main()
