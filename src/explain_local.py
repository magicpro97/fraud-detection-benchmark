import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

from src.explain_core import load_data_splits, load_model_pipeline
from src.config import Paths
from src.logger import get_logger, setup_root_logger

logger = get_logger(__name__)

def find_case_studies(test_df, preds, proba, n=3):
    """Finds TP, FP, FN cases for local explanation."""
    y_true = test_df["label"].values
    
    tp_mask = (y_true == 1) & (preds == 1)
    fp_mask = (y_true == 0) & (preds == 1)
    fn_mask = (y_true == 1) & (preds == 0)
    
    # Sort by probability score to get most confident/wrong cases
    # np.where returns tuple, take first element to get 1D array of indices
    tp_base_indices = np.where(tp_mask)[0]
    fp_base_indices = np.where(fp_mask)[0]
    fn_base_indices = np.where(fn_mask)[0]

    # Get the indices of the sorted probabilities within the masked arrays
    # For TP/FP: highest probabilities (most confident predictions)
    # For FN: lowest probabilities (missed frauds with low scores)
    if len(tp_base_indices) >= n:
        tp_sorted_local = np.argsort(proba[tp_base_indices])[-n:]
        tp_indices = tp_base_indices[tp_sorted_local]
    else:
        tp_indices = tp_base_indices
    
    if len(fp_base_indices) >= n:
        fp_sorted_local = np.argsort(proba[fp_base_indices])[-n:]
        fp_indices = fp_base_indices[fp_sorted_local]
    else:
        fp_indices = fp_base_indices
    
    if len(fn_base_indices) >= n:
        fn_sorted_local = np.argsort(proba[fn_base_indices])[:n]
        fn_indices = fn_base_indices[fn_sorted_local]
    else:
        fn_indices = fn_base_indices
    
    return {"TP": tp_indices, "FP": fp_indices, "FN": fn_indices}

def plot_force_plots(shap_values, X_test_transformed, case_indices, feature_names, out_dir):
    """Generate and save SHAP waterfall plots for given cases."""
    # Build mapping from original indices to position in shap_values
    all_case_indices = np.concatenate([
        case_indices["TP"], 
        case_indices["FP"], 
        case_indices["FN"]
    ])
    idx_to_pos = {orig_idx: pos for pos, orig_idx in enumerate(all_case_indices)}
    
    for case_type, indices in case_indices.items():
        for i, orig_idx in enumerate(indices):
            shap_pos = idx_to_pos[orig_idx]
            
            # Use waterfall plot (better than force plot for readability)
            shap.plots.waterfall(
                shap_values[shap_pos, :, 1],  # For binary classification, use class 1
                max_display=10,
                show=False
            )
            
            filename = out_dir / f"waterfall_{case_type.lower()}_{i+1}.png"
            plt.tight_layout()
            plt.savefig(filename, dpi=200, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved waterfall plot to {filename}")

def main(model_name: str):
    setup_root_logger()
    
    _, _, test_df = load_data_splits()
    pipeline = load_model_pipeline(model_name)
    
    X_test = test_df.drop(columns=["label", "split"])
    
    # Get predictions and probabilities
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Find interesting cases
    case_indices = find_case_studies(test_df, preds, proba)
    
    # Transform data for SHAP
    preprocessor = pipeline.named_steps['pre']
    X_test_transformed = pd.DataFrame(
        preprocessor.transform(X_test),
        columns=preprocessor.get_feature_names_out()
    )
    
    # Get SHAP values
    # Use Explainer API with predict_proba for XGBoost 3.x compatibility
    # (TreeExplainer fails on XGBoost 3.x base_score array format)
    logger.info("Computing SHAP values for case studies...")
    model = pipeline.named_steps['clf']
    
    # Sample background for efficiency (500 samples)
    background = shap.sample(X_test_transformed, min(500, len(X_test_transformed)))
    explainer = shap.Explainer(model.predict_proba, background)
    
    # Only compute SHAP for selected cases (not all test set)
    all_case_indices = np.concatenate([
        case_indices["TP"], 
        case_indices["FP"], 
        case_indices["FN"]
    ])
    X_cases = X_test_transformed.iloc[all_case_indices]
    shap_values = explainer(X_cases)
    
    logger.info(f"Computed SHAP values for {len(all_case_indices)} cases")
    
    # Create output directory
    out_dir = Paths.RESULTS_FIGS / f"local_explanations_{model_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    plot_force_plots(shap_values, X_test_transformed, case_indices, X_test_transformed.columns, out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate local SHAP explanations for a model.")
    parser.add_argument("--model", type=str, default="xgb", help="Model to explain (e.g., xgb, lgbm).")
    args = parser.parse_args()
    
    main(args.model)