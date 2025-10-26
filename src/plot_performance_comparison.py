"""
Plot performance comparison across all models with bootstrap CI error bars.

Creates grouped bar chart showing PR-AUC and ROC-AUC for all 6 models
with 95% confidence intervals as error bars.

Output: results/figs/performance_comparison.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

from src.config import Paths
from src.logger import get_logger, setup_root_logger

setup_root_logger(log_dir="logs")
logger = get_logger(__name__)


def parse_ci(ci_str):
    """
    Parse confidence interval string '[0.1234, 0.5678]' to tuple.
    
    Args:
        ci_str: String like '[0.1234, 0.5678]'
        
    Returns:
        Tuple (lower, upper)
    """
    ci_str = ci_str.strip('[]')
    parts = ci_str.split(',')
    return float(parts[0].strip()), float(parts[1].strip())


def load_bootstrap_results():
    """Load bootstrap CI results for all models."""
    ci_path = Paths.RESULTS_TABLES / "bootstrap_ci.csv"
    
    if not ci_path.exists():
        logger.error(f"Bootstrap CI file not found: {ci_path}")
        logger.error("Run bootstrap analysis first!")
        sys.exit(1)
    
    df = pd.read_csv(ci_path)
    logger.info(f"Loaded bootstrap CI for {len(df)} models")
    
    return df


def plot_performance_comparison(df, output_path):
    """
    Create grouped bar chart with error bars.
    
    Args:
        df: DataFrame with columns [Model, PR-AUC, ROC-AUC, PR-AUC_Lower, PR-AUC_Upper, ROC-AUC_Lower, ROC-AUC_Upper]
        output_path: Path to save figure
    """
    # Calculate error bar sizes (distance from point estimate)
    df['PR_error_lower'] = df['PR-AUC'] - df['PR-AUC_Lower']
    df['PR_error_upper'] = df['PR-AUC_Upper'] - df['PR-AUC']
    df['ROC_error_lower'] = df['ROC-AUC'] - df['ROC-AUC_Lower']
    df['ROC_error_upper'] = df['ROC-AUC_Upper'] - df['ROC-AUC']
    
    # Model order (best to worst by PR-AUC)
    df = df.sort_values('PR-AUC', ascending=False)
    models = df['Model'].values
    
    # Setup figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    x_pos = np.arange(len(models))
    width = 0.6
    
    # Color scheme based on model category
    colors = {
        'XGB': '#e74c3c',        # Red - GBDT
        'LGBM': '#c0392b',       # Dark red - GBDT
        'CATBOOST': '#e67e22',   # Orange - GBDT
        'EBM': '#3498db',        # Blue - Interpretable
        'LR': '#95a5a6',         # Gray - Linear baseline
        'TABNET': '#9b59b6'      # Purple - Deep learning
    }
    
    bar_colors = [colors.get(m, '#34495e') for m in models]
    
    # === PR-AUC Plot ===
    bars1 = ax1.bar(
        x_pos, 
        df['PR-AUC'], 
        width,
        color=bar_colors,
        alpha=0.8,
        edgecolor='black',
        linewidth=1.5
    )
    
    # Error bars (asymmetric)
    ax1.errorbar(
        x_pos, 
        df['PR-AUC'],
        yerr=[df['PR_error_lower'], df['PR_error_upper']],
        fmt='none',
        ecolor='black',
        elinewidth=2,
        capsize=5,
        capthick=2
    )
    
    # Add value labels on bars
    for i, (idx, row) in enumerate(df.iterrows()):
        ax1.text(
            i, 
            row['PR-AUC'] + 0.01,
            f"{row['PR-AUC']:.4f}",
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold'
        )
    
    ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax1.set_ylabel('PR-AUC', fontsize=12, fontweight='bold')
    ax1.set_title('PR-AUC Comparison (Primary Metric)', fontsize=13, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(models, rotation=0, fontsize=11)
    ax1.set_ylim(0, max(df['PR-AUC']) * 1.2)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.axhline(y=0, color='black', linewidth=0.8)
    
    # === ROC-AUC Plot ===
    bars2 = ax2.bar(
        x_pos, 
        df['ROC-AUC'], 
        width,
        color=bar_colors,
        alpha=0.8,
        edgecolor='black',
        linewidth=1.5
    )
    
    # Error bars (asymmetric)
    ax2.errorbar(
        x_pos, 
        df['ROC-AUC'],
        yerr=[df['ROC_error_lower'], df['ROC_error_upper']],
        fmt='none',
        ecolor='black',
        elinewidth=2,
        capsize=5,
        capthick=2
    )
    
    # Add value labels on bars
    for i, (idx, row) in enumerate(df.iterrows()):
        ax2.text(
            i, 
            row['ROC-AUC'] + 0.01,
            f"{row['ROC-AUC']:.4f}",
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold'
        )
    
    ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax2.set_ylabel('ROC-AUC', fontsize=12, fontweight='bold')
    ax2.set_title('ROC-AUC Comparison (Secondary Metric)', fontsize=13, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(models, rotation=0, fontsize=11)
    ax2.set_ylim(0.5, 1.0)  # ROC-AUC typically 0.5-1.0
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.axhline(y=0.5, color='gray', linewidth=1, linestyle='--', alpha=0.5)
    
    # Add legend explaining colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#c0392b', edgecolor='black', label='GBDT'),
        Patch(facecolor='#3498db', edgecolor='black', label='Interpretable ML'),
        Patch(facecolor='#9b59b6', edgecolor='black', label='Deep Learning'),
        Patch(facecolor='#95a5a6', edgecolor='black', label='Linear Baseline')
    ]
    fig.legend(
        handles=legend_elements, 
        loc='upper center', 
        ncol=4, 
        bbox_to_anchor=(0.5, 0.98),
        fontsize=10,
        frameon=True
    )
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved performance comparison plot to {output_path}")
    plt.close()


def main():
    """Main execution."""
    logger.info("=" * 60)
    logger.info("PERFORMANCE COMPARISON PLOT")
    logger.info("=" * 60)
    
    # Load data
    df = load_bootstrap_results()
    
    # Display loaded data
    logger.info(f"\nModels loaded:")
    for idx, row in df.iterrows():
        ci_pr = f"[{row['PR-AUC_Lower']:.4f}, {row['PR-AUC_Upper']:.4f}]"
        ci_roc = f"[{row['ROC-AUC_Lower']:.4f}, {row['ROC-AUC_Upper']:.4f}]"
        logger.info(f"  {row['Model']:10s} | PR-AUC: {row['PR-AUC']:.4f} {ci_pr:25s} | ROC-AUC: {row['ROC-AUC']:.4f} {ci_roc:25s}")
    
    # Create plot
    output_path = Paths.RESULTS_FIGS / "performance_comparison.png"
    plot_performance_comparison(df, output_path)
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Performance comparison plot complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
