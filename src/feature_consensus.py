"""
Feature Importance Consensus Analysis - Updated with TabNet

Aggregates feature importance from all models including TabNet's attention-based importance.
"""

import pandas as pd
import numpy as np
from pathlib import Path

from src.config import Paths
from src.logger import get_logger, setup_root_logger

logger = get_logger(__name__)


def load_feature_importances():
    """Load feature importance from all models."""
    importances = {}
    
    # SHAP-based importances (GBDT + interpretable models)
    shap_models = ['xgb', 'lgbm', 'catboost', 'ebm', 'lr']
    
    for model in shap_models:
        path = Paths.RESULTS_TABLES / f"shap_{model}_importance.csv"
        if path.exists():
            df = pd.read_csv(path)
            importances[model.upper()] = df.set_index('feature')['importance'].to_dict()
            logger.info(f"Loaded SHAP importance for {model.upper()}: {len(df)} features")
        else:
            logger.warning(f"SHAP importance not found for {model}")
    
    # TabNet attention-based importance
    tabnet_path = Paths.RESULTS_TABLES / "tabnet_feature_importance.csv"
    if tabnet_path.exists():
        df = pd.read_csv(tabnet_path)
        importances['TABNET'] = df.set_index('feature')['importance'].to_dict()
        logger.info(f"Loaded attention importance for TABNET: {len(df)} features")
    else:
        logger.warning("TabNet importance not found")
    
    return importances


def create_consensus_matrix(importances):
    """Create feature importance matrix across all models."""
    # Get all features
    all_features = set()
    for model_imp in importances.values():
        all_features.update(model_imp.keys())
    
    all_features = sorted(all_features)
    
    # Create matrix
    matrix = []
    for feature in all_features:
        row = {'Feature': feature}
        for model, imp_dict in importances.items():
            row[model] = imp_dict.get(feature, 0.0)
        matrix.append(row)
    
    df = pd.DataFrame(matrix)
    
    # Add statistics
    model_cols = [col for col in df.columns if col != 'Feature']
    df['Mean_Importance'] = df[model_cols].mean(axis=1)
    df['Std_Importance'] = df[model_cols].std(axis=1)
    df['Num_Models_Top10'] = (df[model_cols].rank(ascending=False) <= 10).sum(axis=1)
    
    # Sort by mean importance
    df = df.sort_values('Mean_Importance', ascending=False)
    
    return df


def identify_universal_features(df, threshold=0.8):
    """Identify features important across most models."""
    model_cols = [col for col in df.columns if col not in 
                  ['Feature', 'Mean_Importance', 'Std_Importance', 'Num_Models_Top10']]
    
    n_models = len(model_cols)
    min_models = int(np.ceil(threshold * n_models))
    
    universal = df[df['Num_Models_Top10'] >= min_models].copy()
    
    logger.info(f"\nUniversal Features (top-10 in ≥{min_models}/{n_models} models):")
    logger.info(f"Found {len(universal)} universal features")
    
    return universal


def analyze_model_agreement():
    """Analyze agreement between models on feature importance."""
    setup_root_logger()
    
    logger.info("="*60)
    logger.info("FEATURE IMPORTANCE CONSENSUS ANALYSIS (WITH TABNET)")
    logger.info("="*60)
    
    # Load importances
    importances = load_feature_importances()
    
    if len(importances) < 2:
        logger.error("Need at least 2 models for consensus analysis")
        return
    
    logger.info(f"\nAnalyzing {len(importances)} models")
    
    # Create consensus matrix
    consensus_df = create_consensus_matrix(importances)
    
    # Save full matrix
    output_path = Paths.RESULTS_TABLES / "feature_importance_consensus.csv"
    consensus_df.to_csv(output_path, index=False)
    logger.info(f"\nSaved consensus matrix to {output_path}")
    
    # Identify universal features
    universal_df = identify_universal_features(consensus_df, threshold=0.8)
    
    # Save universal features
    universal_path = Paths.RESULTS_TABLES / "universal_features.csv"
    universal_df.to_csv(universal_path, index=False)
    logger.info(f"Saved universal features to {universal_path}")
    
    # Display top features
    print("\n" + "="*80)
    print("TOP 15 FEATURES BY MEAN IMPORTANCE (ALL MODELS)")
    print("="*80)
    print(consensus_df.head(15).to_string(index=False))
    
    print("\n" + "="*80)
    print(f"UNIVERSAL FEATURES (Top-10 in ≥80% of models)")
    print("="*80)
    print(universal_df.to_string(index=False))
    
    # Model-specific insights
    print("\n" + "="*80)
    print("MODEL-SPECIFIC TOP 5 FEATURES")
    print("="*80)
    
    for model in importances.keys():
        top5 = consensus_df.nlargest(5, model)[['Feature', model]]
        print(f"\n{model}:")
        for _, row in top5.iterrows():
            print(f"  {row['Feature']:20s} {row[model]:.6f}")
    
    # Compare TabNet vs GBDT consensus
    print("\n" + "="*80)
    print("TABNET VS GBDT FEATURE RANKING COMPARISON")
    print("="*80)
    
    if 'TABNET' in importances:
        tabnet_top10 = consensus_df.nlargest(10, 'TABNET')['Feature'].tolist()
        gbdt_cols = ['XGB', 'LGBM', 'CATBOOST']
        
        for col in gbdt_cols:
            if col in consensus_df.columns:
                gbdt_top10 = consensus_df.nlargest(10, col)['Feature'].tolist()
                overlap = len(set(tabnet_top10) & set(gbdt_top10))
                print(f"\nTabNet vs {col} overlap: {overlap}/10 features")
                print(f"  TabNet exclusive: {set(tabnet_top10) - set(gbdt_top10)}")
                print(f"  {col} exclusive: {set(gbdt_top10) - set(tabnet_top10)}")
    
    logger.info("\n✅ Feature consensus analysis completed")


if __name__ == "__main__":
    analyze_model_agreement()
