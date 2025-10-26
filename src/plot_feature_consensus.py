"""
Plot feature importance consensus heatmap across all models.

Creates heatmap showing normalized feature importance for 11 features
across 6 models (XGB, LGBM, CATBOOST, EBM, LR, TABNET).

Output: results/figs/feature_importance_consensus.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys

from src.config import Paths
from src.logger import get_logger, setup_root_logger

setup_root_logger(log_dir="logs")
logger = get_logger(__name__)


def load_consensus_matrix():
    """Load feature importance consensus matrix."""
    consensus_path = Paths.RESULTS_TABLES / "feature_importance_consensus.csv"
    
    if not consensus_path.exists():
        logger.error(f"Consensus file not found: {consensus_path}")
        logger.error("Run feature_consensus.py first!")
        sys.exit(1)
    
    df = pd.read_csv(consensus_path)
    logger.info(f"Loaded consensus for {len(df)} features")
    
    return df


def clean_feature_names(features):
    """
    Remove num__ prefix for cleaner display.
    
    Args:
        features: List of feature names
        
    Returns:
        Cleaned list
    """
    return [f.replace('num__', '') for f in features]


def plot_consensus_heatmap(df, output_path):
    """
    Create heatmap of feature importance across models.
    
    Args:
        df: DataFrame with columns [Feature, XGB, LGBM, CATBOOST, EBM, LR, TABNET, ...]
        output_path: Path to save figure
    """
    # Select model columns
    model_cols = ['XGB', 'LGBM', 'CATBOOST', 'EBM', 'LR', 'TABNET']
    
    # Check if TABNET column exists (backward compatibility)
    if 'TABNET' not in df.columns:
        logger.warning("TABNET column not found, using 5-model consensus")
        model_cols = ['XGB', 'LGBM', 'CATBOOST', 'EBM', 'LR']
    
    # Extract matrix
    matrix = df[model_cols].values
    features = clean_feature_names(df['Feature'].values)
    
    # Normalize by column (so each model sums to 1.0)
    # This shows relative importance within each model
    matrix_normalized = matrix / matrix.sum(axis=0, keepdims=True)
    
    logger.info(f"Heatmap size: {len(features)} features × {len(model_cols)} models")
    
    # Setup figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(
        matrix_normalized,
        annot=True,               # Show values
        fmt='.3f',                # 3 decimal places
        cmap='YlOrRd',            # Yellow-Orange-Red colormap
        cbar_kws={'label': 'Normalized Importance'},
        linewidths=0.5,
        linecolor='gray',
        xticklabels=model_cols,
        yticklabels=features,
        ax=ax
    )
    
    # Styling
    ax.set_title(
        'Feature Importance Consensus Across Models\n(Normalized within each model)',
        fontsize=14,
        fontweight='bold',
        pad=15
    )
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Feature', fontsize=12, fontweight='bold')
    
    # Rotate labels
    plt.setp(ax.get_xticklabels(), rotation=0, ha='center', fontsize=11)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=10)
    
    # Add footnote about normalization
    fig.text(
        0.5, 0.02,
        'Note: Values normalized so each column (model) sums to 1.0. Darker colors indicate higher relative importance.',
        ha='center',
        fontsize=9,
        style='italic',
        color='gray'
    )
    
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved consensus heatmap to {output_path}")
    plt.close()


def plot_mean_importance_bar(df, output_path):
    """
    Create bar chart of mean importance across all models.
    
    Args:
        df: DataFrame with Mean_Importance column
        output_path: Path to save figure
    """
    features = clean_feature_names(df['Feature'].values)
    mean_importance = df['Mean_Importance'].values
    
    # Sort by mean importance
    sorted_idx = np.argsort(mean_importance)[::-1]
    features_sorted = [features[i] for i in sorted_idx]
    importance_sorted = mean_importance[sorted_idx]
    
    # Setup figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create horizontal bar chart
    bars = ax.barh(
        range(len(features_sorted)),
        importance_sorted,
        color='steelblue',
        alpha=0.8,
        edgecolor='black',
        linewidth=1.5
    )
    
    # Add value labels
    for i, val in enumerate(importance_sorted):
        ax.text(
            val + 0.001,
            i,
            f'{val:.4f}',
            va='center',
            fontsize=9,
            fontweight='bold'
        )
    
    ax.set_yticks(range(len(features_sorted)))
    ax.set_yticklabels(features_sorted, fontsize=10)
    ax.set_xlabel('Mean Importance (Average Across All Models)', fontsize=12, fontweight='bold')
    ax.set_title(
        'Average Feature Importance Across All Models',
        fontsize=14,
        fontweight='bold',
        pad=15
    )
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='black', linewidth=0.8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved mean importance bar chart to {output_path}")
    plt.close()


def main():
    """Main execution."""
    logger.info("=" * 60)
    logger.info("FEATURE IMPORTANCE CONSENSUS HEATMAP")
    logger.info("=" * 60)
    
    # Load data
    df = load_consensus_matrix()
    
    # Display top features by mean importance
    logger.info(f"\nTop features by mean importance:")
    df_sorted = df.sort_values('Mean_Importance', ascending=False)
    for idx, row in df_sorted.head(8).iterrows():
        logger.info(f"  {row['Feature']:25s} | Mean: {row['Mean_Importance']:.4f}")
    
    # Create heatmap
    heatmap_path = Paths.RESULTS_FIGS / "feature_importance_consensus.png"
    plot_consensus_heatmap(df, heatmap_path)
    
    # Create mean importance bar chart (bonus)
    bar_path = Paths.RESULTS_FIGS / "feature_importance_mean.png"
    plot_mean_importance_bar(df, bar_path)
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Feature importance plots complete!")
    logger.info(f"   - Heatmap: {heatmap_path}")
    logger.info(f"   - Bar chart: {bar_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
