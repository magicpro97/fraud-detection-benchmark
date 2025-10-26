"""
Compute Partial Dependence Plots (PDP) and Individual Conditional Expectation (ICE) 
for top features identified by SHAP importance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from sklearn.inspection import partial_dependence, PartialDependenceDisplay

from src.explain_core import load_data_splits, load_model_pipeline
from src.config import Paths
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed

logger = get_logger(__name__)


def get_top_features(model_name: str, n_features: int = 5):
    """Get top N features from SHAP importance."""
    importance_path = Paths.RESULTS_TABLES / f"shap_{model_name}_importance.csv"
    
    if not importance_path.exists():
        logger.warning(f"SHAP importance not found for {model_name} at {importance_path}")
        logger.info("Run explain_global.py first to generate SHAP importances")
        return None
    
    importance_df = pd.read_csv(importance_path)
    top_features = importance_df.head(n_features)['feature'].tolist()
    
    logger.info(f"Top {n_features} features for {model_name}: {top_features}")
    return top_features


def compute_pdp_ice(model_name: str, n_features: int = 5, n_ice_samples: int = 50):
    """Compute PDP and ICE plots for top features."""
    setup_root_logger()
    set_seed()
    
    logger.info(f"Computing PDP/ICE for {model_name}...")
    
    # Get top features
    top_features = get_top_features(model_name, n_features)
    if top_features is None:
        return
    
    # Load data and model
    _, _, test_df = load_data_splits()
    pipeline = load_model_pipeline(model_name)
    
    X_test = test_df.drop(columns=["label", "split"])
    
    # Map SHAP feature names (with 'num__' prefix) to original feature names
    # SHAP CSV has 'num__card1' but X_test has 'card1'
    original_features = []
    for f in top_features:
        if f.startswith('num__'):
            original_features.append(f.replace('num__', ''))
        else:
            original_features.append(f)
    
    # Validate features exist in X_test
    available_features = X_test.columns.tolist()
    matched_features = [f for f in original_features if f in available_features]
    
    if not matched_features:
        logger.error(f"No matching features. SHAP features: {top_features[:3]}")
        logger.error(f"Available in X_test: {available_features[:5]}")
        return
    
    # Get feature indices from X_test
    feature_indices = [available_features.index(f) for f in matched_features]
    
    logger.info(f"Computing PDP for {len(feature_indices)} features: {matched_features}")
    
    # Sample for efficiency (use raw X_test, pipeline will transform)
    X_sample = X_test.sample(n=min(1000, len(X_test)), random_state=42)
    
    # Compute PDP for each feature individually
    pdp_results = []
    
    for idx, feature_name in zip(feature_indices, matched_features):
        logger.info(f"Computing PDP for feature: {feature_name}")
        
        # Compute partial dependence (pass raw X, pipeline handles preprocessing)
        pd_result = partial_dependence(
            pipeline,
            X_test,  # Raw data, pipeline will transform
            features=[idx],
            kind='both',  # both average and individual
            grid_resolution=20
        )
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot PDP (average)
        ax1.plot(pd_result['grid_values'][0], pd_result['average'][0], linewidth=2)
        ax1.set_xlabel(feature_name)
        ax1.set_ylabel('Partial Dependence')
        ax1.set_title(f'PDP: {feature_name} ({model_name.upper()})')
        ax1.grid(True, alpha=0.3)
        
        # Plot ICE (individual) - sample subset for clarity
        ice_data = pd_result['individual'][0]
        n_samples_to_plot = min(n_ice_samples, ice_data.shape[0])
        sample_indices = np.random.choice(ice_data.shape[0], n_samples_to_plot, replace=False)
        
        for i in sample_indices:
            ax2.plot(pd_result['grid_values'][0], ice_data[i, :], 
                    alpha=0.2, color='steelblue', linewidth=0.5)
        
        # Plot average on top
        ax2.plot(pd_result['grid_values'][0], pd_result['average'][0], 
                linewidth=2, color='red', label='Average (PDP)')
        ax2.set_xlabel(feature_name)
        ax2.set_ylabel('Prediction')
        ax2.set_title(f'ICE: {feature_name} ({model_name.upper()})')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = Paths.RESULTS_FIGS / f"pdp_ice_{model_name}_{feature_name}.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved PDP/ICE plot to {output_path}")
        
        # Store results
        pdp_results.append({
            'model': model_name,
            'feature': feature_name,
            'feature_index': idx,
            'grid_min': pd_result['grid_values'][0].min(),
            'grid_max': pd_result['grid_values'][0].max(),
            'pd_min': pd_result['average'][0].min(),
            'pd_max': pd_result['average'][0].max(),
            'pd_range': pd_result['average'][0].max() - pd_result['average'][0].min()
        })
    
    # Save summary CSV
    summary_df = pd.DataFrame(pdp_results)
    summary_path = Paths.RESULTS_TABLES / f"pdp_{model_name}.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Saved PDP summary to {summary_path}")
    
    logger.info(f"\n✅ PDP/ICE analysis completed for {model_name.upper()}")
    logger.info(f"Generated {len(feature_indices)} plots")


def main(model_name: str, n_features: int = 5):
    """Main entry point."""
    compute_pdp_ice(model_name, n_features=n_features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute PDP/ICE plots.")
    parser.add_argument("--model", type=str, required=True,
                       help="Model to analyze (xgb, lgbm, catboost, ebm, lr)")
    parser.add_argument("--n-features", type=int, default=5,
                       help="Number of top features to analyze (default: 5)")
    args = parser.parse_args()
    
    main(args.model, args.n_features)
