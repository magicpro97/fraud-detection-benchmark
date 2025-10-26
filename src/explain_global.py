"""
Generate global SHAP summary plots and feature importance for each model.
Computes global feature importance across the entire test set.
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

from src.explain_core import load_data_splits, load_model_pipeline
from src.config import Paths
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed

logger = get_logger(__name__)


def compute_global_shap(model_name: str, n_samples: int = 1000):
    """Compute global SHAP values and generate summary plot."""
    setup_root_logger()
    set_seed()
    
    logger.info(f"Computing global SHAP for {model_name}...")
    
    # Load data and model
    _, _, test_df = load_data_splits()
    pipeline = load_model_pipeline(model_name)
    
    X_test = test_df.drop(columns=["label", "split"])
    
    # Transform data
    preprocessor = pipeline.named_steps['pre']
    X_test_transformed = pd.DataFrame(
        preprocessor.transform(X_test),
        columns=preprocessor.get_feature_names_out()
    )
    
    # Sample for efficiency
    if len(X_test_transformed) > n_samples:
        logger.info(f"Sampling {n_samples} from {len(X_test_transformed)} test samples")
        X_sample = X_test_transformed.sample(n=n_samples, random_state=42)
    else:
        X_sample = X_test_transformed
    
    # Compute SHAP values using model-agnostic explainer
    model = pipeline.named_steps['clf']
    logger.info("Creating SHAP explainer...")
    
    # Use smaller background for efficiency
    background = shap.sample(X_sample, min(100, len(X_sample)))
    explainer = shap.Explainer(model.predict_proba, background)
    
    logger.info(f"Computing SHAP values for {len(X_sample)} samples...")
    shap_values = explainer(X_sample)
    
    # Save summary plot
    logger.info("Generating SHAP summary plot...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values[:, :, 1],  # Class 1 (fraud)
        X_sample,
        show=False,
        max_display=15
    )
    
    output_path = Paths.RESULTS_FIGS / f"shap_summary_{model_name}.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved SHAP summary plot to {output_path}")
    
    # Compute mean absolute SHAP values for feature importance
    mean_abs_shap = np.abs(shap_values[:, :, 1].values).mean(axis=0)
    feature_names = X_sample.columns
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': mean_abs_shap
    }).sort_values('importance', ascending=False)
    
    # Save feature importance CSV
    importance_path = Paths.RESULTS_TABLES / f"shap_{model_name}_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    logger.info(f"Saved feature importance to {importance_path}")
    
    # Display top 10 features
    logger.info(f"\nTop 10 features for {model_name.upper()}:")
    print(importance_df.head(10).to_string(index=False))
    
    return importance_df


def main(model_name: str):
    """Main entry point."""
    compute_global_shap(model_name, n_samples=1000)
    logger.info(f"\n✅ Global SHAP analysis completed for {model_name.upper()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate global SHAP summaries.")
    parser.add_argument("--model", type=str, required=True, 
                       help="Model to explain (xgb, lgbm, catboost, ebm, lr)")
    args = parser.parse_args()
    
    main(args.model)
