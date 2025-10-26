"""
SHAP Explanations for TabNet using KernelExplainer

TabNet is a neural network, so we use KernelExplainer (model-agnostic)
instead of TreeExplainer.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from pathlib import Path

from src.config import Paths
from src.logger import get_logger, setup_root_logger

logger = get_logger(__name__)


def load_tabnet_model_and_data():
    """Load TabNet model and test data."""
    from pytorch_tabnet.tab_model import TabNetClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    
    # Load data
    df = pd.read_csv(Paths.DATA_PROCESSED)
    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    data = df.merge(split_idx[["TransactionID", "split"]], on="TransactionID")
    
    train_df = data[data["split"] == "train"].copy()
    test_df = data[data["split"] == "test"].copy()
    
    # Prepare features
    X_train = train_df.drop(columns=["label", "split"])
    X_test = test_df.drop(columns=["label", "split"])
    
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    
    # Preprocessing (same as training)
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train[num_cols])
    X_test_imp = imputer.transform(X_test[num_cols])
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    
    # Load model
    model_path = Paths.ROOT / "models" / "tabnet_model.zip"
    tabnet = TabNetClassifier()
    tabnet.load_model(str(model_path))
    
    logger.info(f"Loaded TabNet model from {model_path}")
    logger.info(f"Test set: {X_test_scaled.shape}")
    
    return tabnet, X_train_scaled, X_test_scaled, num_cols


def create_predict_function(model):
    """Create prediction function for SHAP."""
    def predict_proba(X):
        """Wrapper for TabNet predict_proba."""
        return model.predict_proba(X)[:, 1]
    return predict_proba


def main():
    setup_root_logger()
    
    logger.info("="*60)
    logger.info("SHAP ANALYSIS FOR TABNET")
    logger.info("="*60)
    
    # Load model and data
    logger.info("\nLoading TabNet model and data...")
    tabnet, X_train, X_test, feature_names = load_tabnet_model_and_data()
    
    # Create prediction function
    predict_fn = create_predict_function(tabnet)
    
    # Test prediction function
    test_pred = predict_fn(X_test[:5])
    logger.info(f"Test predictions shape: {test_pred.shape}")
    
    # Use KernelExplainer (model-agnostic, works with any black-box model)
    # Use subset of train data as background for speed
    logger.info("\nCreating SHAP KernelExplainer...")
    logger.info("Note: KernelExplainer is slow. Using 100 background samples.")
    
    background_size = 100
    np.random.seed(42)
    background_idx = np.random.choice(X_train.shape[0], background_size, replace=False)
    background = X_train[background_idx]
    
    explainer = shap.KernelExplainer(predict_fn, background)
    
    # Compute SHAP values for subset of test data (KernelExplainer is slow)
    test_subset_size = 100
    logger.info(f"\nComputing SHAP values for {test_subset_size} test samples...")
    logger.info("This may take 5-10 minutes...")
    
    test_subset_idx = np.random.choice(X_test.shape[0], test_subset_size, replace=False)
    X_test_subset = X_test[test_subset_idx]
    
    shap_values = explainer.shap_values(X_test_subset)
    
    logger.info(f"SHAP values shape: {shap_values.shape}")
    
    # Calculate mean absolute SHAP values (global importance)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': mean_abs_shap
    }).sort_values('importance', ascending=False)
    
    logger.info("\nTop 10 Features by SHAP importance:")
    for _, row in importance_df.head(10).iterrows():
        logger.info(f"  {row['feature']:20s} {row['importance']:.6f}")
    
    # Save SHAP importance
    Paths.RESULTS_TABLES.mkdir(exist_ok=True)
    shap_imp_path = Paths.RESULTS_TABLES / "shap_tabnet_importance.csv"
    importance_df.to_csv(shap_imp_path, index=False)
    logger.info(f"\nSaved SHAP importance to {shap_imp_path}")
    
    # Generate SHAP summary plot
    logger.info("\nGenerating SHAP summary plot...")
    Paths.RESULTS_FIGS.mkdir(exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, 
        X_test_subset, 
        feature_names=feature_names,
        show=False,
        max_display=15
    )
    plt.tight_layout()
    
    fig_path = Paths.RESULTS_FIGS / "shap_summary_tabnet.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved SHAP summary plot to {fig_path}")
    plt.close()
    
    # Generate SHAP bar plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test_subset,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=15
    )
    plt.tight_layout()
    
    bar_path = Paths.RESULTS_FIGS / "shap_bar_tabnet.png"
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved SHAP bar plot to {bar_path}")
    plt.close()
    
    logger.info("\n✅ SHAP analysis for TabNet complete!")
    logger.info(f"Note: Used {test_subset_size} samples due to KernelExplainer computational cost")


if __name__ == "__main__":
    main()
