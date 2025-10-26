"""
Data validation utilities for IEEE-CIS fraud detection dataset.

This module provides validators to ensure data quality and catch issues early.
Validation checks include:
- Required columns present
- Data types correct
- Value ranges valid
- No excessive missing data
- Temporal ordering preserved
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from src.logger import get_logger

logger = get_logger(__name__)


class DataValidator:
    """
    Validator for IEEE-CIS fraud detection data.
    
    Usage:
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        if not is_valid:
            logger.error(f"Validation failed: {errors}")
    """
    
    def __init__(
        self,
        required_columns: Optional[List[str]] = None,
        max_missing_rate: float = 0.95,
        check_temporal: bool = True
    ):
        """
        Initialize data validator.
        
        Args:
            required_columns: List of columns that must be present
            max_missing_rate: Maximum allowed missing rate per column (0-1)
            check_temporal: Whether to check temporal ordering
        """
        self.required_columns = required_columns or ["TransactionID", "TransactionDT", "label"]
        self.max_missing_rate = max_missing_rate
        self.check_temporal = check_temporal
        
    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Run all validation checks on DataFrame.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []
        
        # Check 1: DataFrame not empty
        if len(df) == 0:
            errors.append("DataFrame is empty")
            return False, errors
        
        logger.info(f"Validating DataFrame with {len(df)} rows and {len(df.columns)} columns")
        
        # Check 2: Required columns present
        missing_cols = set(self.required_columns) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")
        
        # Check 3: No duplicate TransactionIDs
        if "TransactionID" in df.columns:
            duplicates = df["TransactionID"].duplicated().sum()
            if duplicates > 0:
                errors.append(f"Found {duplicates} duplicate TransactionIDs")
        
        # Check 4: Label values valid
        if "label" in df.columns:
            unique_labels = df["label"].unique()
            if not set(unique_labels).issubset({0, 1, np.nan}):
                errors.append(f"Invalid label values found: {unique_labels}")
            
            # Check class balance
            fraud_rate = df["label"].mean()
            if fraud_rate == 0:
                errors.append("No fraud cases (label=1) found in dataset")
            elif fraud_rate == 1:
                errors.append("All cases are fraud (label=1)")
            else:
                logger.info(f"Fraud rate: {fraud_rate:.4f}")
        
        # Check 5: Excessive missing values
        for col in df.columns:
            missing_rate = df[col].isna().sum() / len(df)
            if missing_rate > self.max_missing_rate:
                errors.append(f"Column '{col}' has {missing_rate:.2%} missing values (threshold: {self.max_missing_rate:.2%})")
        
        # Check 6: TransactionDT valid
        if "TransactionDT" in df.columns:
            if df["TransactionDT"].isna().all():
                errors.append("All TransactionDT values are missing")
            elif df["TransactionDT"].min() < 0:
                errors.append("TransactionDT contains negative values")
            
            # Check temporal ordering if required
            if self.check_temporal:
                if not df["TransactionDT"].is_monotonic_increasing:
                    logger.warning("TransactionDT is not sorted. Data should be sorted by time for temporal split.")
        
        # Check 7: Numeric columns have valid ranges
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col == "TransactionDT":
                continue
            
            if np.isinf(df[col]).any():
                errors.append(f"Column '{col}' contains infinite values")
        
        # Summary
        if errors:
            logger.error(f"Validation failed with {len(errors)} errors")
            for i, error in enumerate(errors, 1):
                logger.error(f"  {i}. {error}")
            return False, errors
        else:
            logger.info("✓ All validation checks passed")
            return True, []
    
    def validate_split(
        self, 
        df: pd.DataFrame, 
        split_col: str = "split"
    ) -> Tuple[bool, List[str]]:
        """
        Validate temporal split column.
        
        Args:
            df: DataFrame with split column
            split_col: Name of split column
            
        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []
        
        if split_col not in df.columns:
            errors.append(f"Split column '{split_col}' not found")
            return False, errors
        
        # Check valid split values
        valid_splits = {"train", "valid", "test"}
        unique_splits = set(df[split_col].unique())
        invalid = unique_splits - valid_splits
        
        if invalid:
            errors.append(f"Invalid split values found: {invalid}")
        
        if not unique_splits:
            errors.append("No split values found")
            return False, errors
        
        # Check split distribution
        split_counts = df[split_col].value_counts()
        logger.info(f"Split distribution:\n{split_counts}")
        
        for split_name in valid_splits:
            if split_name not in split_counts:
                errors.append(f"Split '{split_name}' is missing")
            elif split_counts[split_name] < 10:
                errors.append(f"Split '{split_name}' has too few samples: {split_counts[split_name]}")
        
        # Check temporal ordering (train < valid < test)
        if "TransactionDT" in df.columns and len(errors) == 0:
            for split_name in ["train", "valid", "test"]:
                if split_name in split_counts:
                    split_data = df[df[split_col] == split_name]["TransactionDT"]
                    logger.info(f"{split_name}: time range [{split_data.min():.0f}, {split_data.max():.0f}]")
            
            # Check no overlap
            train_max = df[df[split_col] == "train"]["TransactionDT"].max() if "train" in split_counts else 0
            valid_min = df[df[split_col] == "valid"]["TransactionDT"].min() if "valid" in split_counts else float('inf')
            valid_max = df[df[split_col] == "valid"]["TransactionDT"].max() if "valid" in split_counts else 0
            test_min = df[df[split_col] == "test"]["TransactionDT"].min() if "test" in split_counts else float('inf')
            
            if train_max > valid_min:
                errors.append(f"Temporal overlap detected: train max ({train_max}) > valid min ({valid_min})")
            if valid_max > test_min:
                errors.append(f"Temporal overlap detected: valid max ({valid_max}) > test min ({test_min})")
        
        if errors:
            logger.error(f"Split validation failed with {len(errors)} errors")
            return False, errors
        else:
            logger.info("✓ Split validation passed")
            return True, []


def validate_data_file(file_path: str) -> bool:
    """
    Convenience function to validate a data file.
    
    Args:
        file_path: Path to CSV file
        
    Returns:
        True if validation passes, False otherwise
    """
    try:
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        
        validator = DataValidator()
        is_valid, errors = validator.validate(df)
        
        return is_valid
    except Exception as e:
        logger.error(f"Failed to validate file: {e}")
        return False
