"""
Unit tests for configuration module.

Run with: python -m pytest tests/test_config.py -v
"""

import pytest
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.config import Config, Paths, ModelDefaults, get_model_config


class TestConfig:
    """Tests for Config class."""
    
    def test_random_seed(self):
        """Test that random seed is set."""
        assert Config.RANDOM_SEED == 42
    
    def test_split_ratios_sum_to_one(self):
        """Test that train/valid/test ratios sum to 1.0."""
        total = Config.TRAIN_RATIO + Config.VALID_RATIO + Config.TEST_RATIO
        assert abs(total - 1.0) < 1e-6
    
    def test_primary_metric(self):
        """Test that primary metric is defined."""
        assert Config.PRIMARY_METRIC in Config.METRICS_TO_COMPUTE


class TestPaths:
    """Tests for Paths class."""
    
    def test_root_exists(self):
        """Test that ROOT path exists."""
        assert Paths.ROOT.exists()
    
    def test_paths_are_pathlib(self):
        """Test that all paths are Path objects."""
        assert isinstance(Paths.DATA_DIR, Path)
        assert isinstance(Paths.RESULTS_DIR, Path)
        assert isinstance(Paths.LOGS_DIR, Path)
    
    def test_ensure_dirs_creates_directories(self):
        """Test that ensure_dirs creates necessary directories."""
        Paths.ensure_dirs()
        
        # Check that key directories exist
        assert Paths.RESULTS_TABLES.exists()
        assert Paths.RESULTS_FIGS.exists()
        assert Paths.LOGS_DIR.exists()


class TestModelDefaults:
    """Tests for ModelDefaults class."""
    
    def test_xgboost_has_required_params(self):
        """Test that XGBoost config has essential parameters."""
        assert "n_estimators" in ModelDefaults.XGBOOST
        assert "max_depth" in ModelDefaults.XGBOOST
        assert "learning_rate" in ModelDefaults.XGBOOST
        assert "random_state" in ModelDefaults.XGBOOST
    
    def test_lightgbm_has_required_params(self):
        """Test that LightGBM config has essential parameters."""
        assert "n_estimators" in ModelDefaults.LIGHTGBM
        assert "num_leaves" in ModelDefaults.LIGHTGBM
        assert "learning_rate" in ModelDefaults.LIGHTGBM
    
    def test_all_models_have_random_state(self):
        """Test that all model configs include random_state for reproducibility."""
        models_to_check = [
            ModelDefaults.XGBOOST,
            ModelDefaults.LIGHTGBM,
            ModelDefaults.CATBOOST,
            ModelDefaults.EBM,
            ModelDefaults.LOGISTIC_REGRESSION,
            ModelDefaults.DECISION_TREE,
        ]
        
        for model_config in models_to_check:
            assert "random_state" in model_config or "random_seed" in model_config


class TestGetModelConfig:
    """Tests for get_model_config function."""
    
    def test_get_xgboost_config(self):
        """Test getting XGBoost config."""
        config = get_model_config("xgboost")
        assert config == ModelDefaults.XGBOOST
    
    def test_get_config_with_alias(self):
        """Test that model aliases work."""
        config_full = get_model_config("xgboost")
        config_alias = get_model_config("xgb")
        assert config_full == config_alias
    
    def test_get_config_case_insensitive(self):
        """Test that model names are case-insensitive."""
        config_lower = get_model_config("xgboost")
        config_upper = get_model_config("XGBOOST")
        assert config_lower == config_upper
    
    def test_get_config_returns_copy(self):
        """Test that get_model_config returns a copy, not reference."""
        config1 = get_model_config("xgboost")
        config2 = get_model_config("xgboost")
        
        config1["n_estimators"] = 999
        assert config2["n_estimators"] != 999
    
    def test_invalid_model_raises_error(self):
        """Test that invalid model name raises ValueError."""
        with pytest.raises(ValueError):
            get_model_config("invalid_model_name")
    
    def test_all_common_models_available(self):
        """Test that all common models are available."""
        common_models = ["xgboost", "lightgbm", "catboost", "ebm", "lr", "dt"]
        for model_name in common_models:
            config = get_model_config(model_name)
            assert isinstance(config, dict)
            assert len(config) > 0
