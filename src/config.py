"""
Centralized configuration for the fraud detection benchmark project.

This module provides all configuration constants, paths, and hyperparameters
in one place for easy management and modification.

Usage:
    from src.config import Config, Paths, ModelDefaults
    
    # Access paths
    data_path = Paths.DATA_PROCESSED
    
    # Access constants
    seed = Config.RANDOM_SEED
    
    # Access model defaults
    xgb_params = ModelDefaults.XGBOOST
"""

import os
from pathlib import Path
from typing import Dict, Any


class Paths:
    """File paths and directories."""
    
    # Project root (benchmark_paper_package_v14)
    ROOT = Path(__file__).parent.parent
    
    # Data directories
    DATA_DIR = ROOT / "data"
    DATA_RAW = DATA_DIR / "raw"
    DATA_PROCESSED = DATA_DIR / "ieeecis_processed_sample.csv"
    SPLIT_INDEX = DATA_DIR / "split_index.csv"
    
    # Results directories
    RESULTS_DIR = ROOT / "results"
    RESULTS_TABLES = RESULTS_DIR / "tables"
    RESULTS_FIGS = RESULTS_DIR / "figs"
    
    # Logs directory
    LOGS_DIR = ROOT / "logs"
    
    # Config directory
    CONFIGS_DIR = ROOT / "configs"
    
    # Models directory (for saved models)
    MODELS = ROOT / "models"
    
    @classmethod
    def ensure_dirs(cls):
        """Create all necessary directories if they don't exist."""
        dirs = [
            cls.DATA_RAW,
            cls.RESULTS_TABLES,
            cls.RESULTS_FIGS,
            cls.LOGS_DIR,
            cls.MODELS,
        ]
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)


class Config:
    """General configuration constants."""
    
    # Reproducibility
    RANDOM_SEED = 42
    
    # Data processing
    SAMPLE_ROWS_DEFAULT = 200000  # For quick demos
    MAX_MISSING_RATE = 0.95  # Maximum allowed missing rate per column
    
    # Temporal split ratios (by time, not rows)
    TRAIN_RATIO = 0.6  # 60% of time range for training
    VALID_RATIO = 0.2  # 20% of time range for validation
    TEST_RATIO = 0.2   # 20% of time range for testing
    
    # Categorical columns to keep from raw data
    KEEP_CATEGORICALS = [
        "ProductCD", "DeviceType", "DeviceInfo", 
        "id_12", "id_15", "id_16", "id_28", "id_29", 
        "id_31", "id_35", "id_36", "id_37", "id_38"
    ]
    
    # Numeric columns to prioritize
    NUMERIC_PRIORITY = [
        "card1", "card2", "card3", "card4", "card5", "card6",
        "addr1", "addr2", "dist1", "dist2"
    ]
    
    # Evaluation metrics
    PRIMARY_METRIC = "pr_auc"  # Primary metric for model selection
    METRICS_TO_COMPUTE = [
        "pr_auc",           # PR-AUC
        "roc_auc",          # ROC-AUC
        "f1",               # F1 score
        "precision",        # Precision
        "recall",           # Recall
        "brier_score",      # Calibration
    ]
    
    # Class imbalance handling
    RESAMPLING_STRATEGY = "oversample"  # "oversample", "undersample", "smote", "class_weight"
    
    # Cross-validation
    CV_FOLDS = 5
    CV_STRATIFIED = True


class ModelDefaults:
    """Default hyperparameters for various models."""
    
    XGBOOST: Dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "gamma": 0,
        "random_state": Config.RANDOM_SEED,
        "n_jobs": -1,
        "tree_method": "hist",
        "eval_metric": "logloss",
    }
    
    LIGHTGBM: Dict[str, Any] = {
        "n_estimators": 200,
        "num_leaves": 63,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_child_samples": 20,
        "random_state": Config.RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    
    CATBOOST: Dict[str, Any] = {
        "iterations": 200,
        "depth": 6,
        "learning_rate": 0.05,
        "random_state": Config.RANDOM_SEED,
        "verbose": False,
        "thread_count": -1,
    }
    
    EBM: Dict[str, Any] = {
        "max_bins": 256,
        "max_interaction_bins": 32,
        "interactions": 10,
        "outer_bags": 8,
        "inner_bags": 0,
        "learning_rate": 0.01,
        "validation_size": 0.15,
        "early_stopping_rounds": 50,
        "random_state": Config.RANDOM_SEED,
        "n_jobs": -1,
    }
    
    LOGISTIC_REGRESSION: Dict[str, Any] = {
        "penalty": "l2",
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": Config.RANDOM_SEED,
        "n_jobs": -1,
    }
    
    DECISION_TREE: Dict[str, Any] = {
        "max_depth": 4,
        "min_samples_split": 20,
        "min_samples_leaf": 10,
        "random_state": Config.RANDOM_SEED,
    }


class OptunaConfig:
    """Configuration for Optuna hyperparameter tuning."""
    
    N_TRIALS_DEFAULT = 50
    TIMEOUT_SECONDS = None  # No timeout by default
    
    # Optuna study settings
    DIRECTION = "maximize"  # Maximize PR-AUC
    SAMPLER = "TPE"  # Tree-structured Parzen Estimator
    PRUNER = "MedianPruner"
    
    # XGBoost search space
    XGBOOST_SEARCH_SPACE = {
        "n_estimators": (100, 500),
        "max_depth": (3, 10),
        "learning_rate": (0.01, 0.3),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.6, 1.0),
        "min_child_weight": (1, 10),
        "gamma": (0, 5),
    }
    
    # LightGBM search space
    LIGHTGBM_SEARCH_SPACE = {
        "n_estimators": (100, 500),
        "num_leaves": (20, 100),
        "learning_rate": (0.01, 0.3),
        "feature_fraction": (0.6, 1.0),
        "bagging_fraction": (0.6, 1.0),
        "min_child_samples": (5, 50),
    }
    
    # CatBoost search space
    CATBOOST_SEARCH_SPACE = {
        "iterations": (100, 500),
        "depth": (4, 10),
        "learning_rate": (0.01, 0.3),
        "l2_leaf_reg": (1, 10),
    }


class ExplainabilityConfig:
    """Configuration for explainability analysis."""
    
    # SHAP settings
    SHAP_SAMPLE_SIZE = 1000  # Number of samples for SHAP background
    SHAP_MAX_DISPLAY = 20    # Max features to display in plots
    
    # PDP/ICE settings
    PDP_FEATURES = 5         # Number of top features for PDP
    ICE_SAMPLE_SIZE = 100    # Number of ICE lines to plot
    
    # Feature importance
    FEATURE_IMPORTANCE_TOP_K = 20


class PlotConfig:
    """Configuration for plots and visualizations."""
    
    FIGURE_DPI = 300
    FIGURE_FORMAT = "png"
    
    PLOT_STYLE = "seaborn-v0_8-darkgrid"
    FIGURE_SIZE = (10, 6)
    
    # Color palette
    COLOR_TRAIN = "#1f77b4"
    COLOR_VALID = "#ff7f0e"
    COLOR_TEST = "#2ca02c"
    COLOR_FRAUD = "#d62728"
    COLOR_NORMAL = "#9467bd"


def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get default configuration for a specific model.
    
    Args:
        model_name: Name of the model (xgboost, lightgbm, catboost, ebm, lr, dt)
        
    Returns:
        Dictionary of hyperparameters
        
    Raises:
        ValueError: If model_name is not recognized
    """
    model_configs = {
        "xgboost": ModelDefaults.XGBOOST,
        "xgb": ModelDefaults.XGBOOST,
        "lightgbm": ModelDefaults.LIGHTGBM,
        "lgbm": ModelDefaults.LIGHTGBM,
        "catboost": ModelDefaults.CATBOOST,
        "cat": ModelDefaults.CATBOOST,
        "ebm": ModelDefaults.EBM,
        "lr": ModelDefaults.LOGISTIC_REGRESSION,
        "logistic": ModelDefaults.LOGISTIC_REGRESSION,
        "dt": ModelDefaults.DECISION_TREE,
        "tree": ModelDefaults.DECISION_TREE,
    }
    
    model_name_lower = model_name.lower()
    if model_name_lower not in model_configs:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(set(model_configs.keys()))}"
        )
    
    return model_configs[model_name_lower].copy()


# Initialize directories on import
Paths.ensure_dirs()
