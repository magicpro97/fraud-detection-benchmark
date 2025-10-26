"""
Unit tests for data validators.

Run with: python -m pytest tests/test_validators.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.validators import DataValidator


class TestDataValidator:
    """Tests for DataValidator class."""
    
    @pytest.fixture
    def valid_dataframe(self):
        """Create a valid test DataFrame."""
        np.random.seed(42)
        n = 1000
        return pd.DataFrame({
            "TransactionID": range(1, n + 1),
            "TransactionDT": range(1000, 1000 + n),
            "TransactionAmt": np.random.uniform(10, 1000, n),
            "label": np.random.choice([0, 1], n, p=[0.95, 0.05]),
            "card1": np.random.randint(1000, 9999, n),
        })
    
    def test_validate_valid_dataframe(self, valid_dataframe):
        """Test that a valid DataFrame passes validation."""
        validator = DataValidator()
        is_valid, errors = validator.validate(valid_dataframe)
        
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_empty_dataframe(self):
        """Test that empty DataFrame fails validation."""
        validator = DataValidator()
        df = pd.DataFrame()
        
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert "empty" in errors[0].lower()
    
    def test_validate_missing_required_columns(self, valid_dataframe):
        """Test that missing required columns are detected."""
        df = valid_dataframe.drop(columns=["label"])
        validator = DataValidator()
        
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("Missing required columns" in err for err in errors)
    
    def test_validate_duplicate_transaction_ids(self, valid_dataframe):
        """Test that duplicate TransactionIDs are detected."""
        df = valid_dataframe.copy()
        df.loc[10, "TransactionID"] = df.loc[5, "TransactionID"]
        
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("duplicate" in err.lower() for err in errors)
    
    def test_validate_invalid_label_values(self, valid_dataframe):
        """Test that invalid label values are detected."""
        df = valid_dataframe.copy()
        df.loc[10, "label"] = 5  # Invalid label
        
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("Invalid label" in err for err in errors)
    
    def test_validate_all_fraud_labels(self, valid_dataframe):
        """Test that all-fraud dataset is flagged."""
        df = valid_dataframe.copy()
        df["label"] = 1
        
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("All cases are fraud" in err for err in errors)
    
    def test_validate_no_fraud_labels(self, valid_dataframe):
        """Test that no-fraud dataset is flagged."""
        df = valid_dataframe.copy()
        df["label"] = 0
        
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("No fraud cases" in err for err in errors)
    
    def test_validate_excessive_missing_values(self, valid_dataframe):
        """Test that excessive missing values are detected."""
        df = valid_dataframe.copy()
        df["new_col"] = np.nan  # 100% missing
        
        validator = DataValidator(max_missing_rate=0.95)
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("missing values" in err for err in errors)
    
    def test_validate_negative_transaction_dt(self, valid_dataframe):
        """Test that negative TransactionDT is detected."""
        df = valid_dataframe.copy()
        df.loc[0, "TransactionDT"] = -100
        
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("negative" in err.lower() for err in errors)
    
    def test_validate_infinite_values(self, valid_dataframe):
        """Test that infinite values are detected."""
        df = valid_dataframe.copy()
        df.loc[10, "TransactionAmt"] = np.inf
        
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        
        assert not is_valid
        assert any("infinite" in err.lower() for err in errors)


class TestSplitValidation:
    """Tests for split validation."""
    
    @pytest.fixture
    def dataframe_with_split(self):
        """Create DataFrame with temporal split."""
        np.random.seed(42)
        n_train, n_valid, n_test = 600, 200, 200
        n_total = n_train + n_valid + n_test
        
        return pd.DataFrame({
            "TransactionID": range(1, n_total + 1),
            "TransactionDT": range(1000, 1000 + n_total),
            "label": np.random.choice([0, 1], n_total, p=[0.95, 0.05]),
            "split": ["train"] * n_train + ["valid"] * n_valid + ["test"] * n_test,
        })
    
    def test_validate_split_valid(self, dataframe_with_split):
        """Test that valid split passes validation."""
        validator = DataValidator()
        is_valid, errors = validator.validate_split(dataframe_with_split)
        
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_split_missing_column(self, dataframe_with_split):
        """Test that missing split column is detected."""
        df = dataframe_with_split.drop(columns=["split"])
        validator = DataValidator()
        
        is_valid, errors = validator.validate_split(df)
        
        assert not is_valid
        assert "not found" in errors[0]
    
    def test_validate_split_invalid_values(self, dataframe_with_split):
        """Test that invalid split values are detected."""
        df = dataframe_with_split.copy()
        df.loc[10, "split"] = "invalid"
        
        validator = DataValidator()
        is_valid, errors = validator.validate_split(df)
        
        assert not is_valid
        assert any("Invalid split values" in err for err in errors)
    
    def test_validate_split_missing_split_type(self, dataframe_with_split):
        """Test that missing split type is detected."""
        df = dataframe_with_split[dataframe_with_split["split"] != "test"]
        validator = DataValidator()
        
        is_valid, errors = validator.validate_split(df)
        
        assert not is_valid
        assert any("missing" in err.lower() for err in errors)
    
    def test_validate_split_temporal_overlap(self):
        """Test that temporal overlap is detected."""
        # Create overlapping splits
        df = pd.DataFrame({
            "TransactionID": range(1, 11),
            "TransactionDT": [100, 200, 300, 400, 500, 250, 600, 700, 800, 900],
            "label": [0] * 10,
            "split": ["train", "train", "train", "train", "train",
                     "valid", "valid", "test", "test", "test"],
        })
        
        validator = DataValidator()
        is_valid, errors = validator.validate_split(df)
        
        assert not is_valid
        assert any("overlap" in err.lower() for err in errors)
