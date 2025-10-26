"""
Unit tests for utility functions.

Run with: python -m pytest tests/test_utils.py -v
"""

import pytest
import numpy as np
import random
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils import set_seed


class TestSetSeed:
    """Tests for the set_seed function."""
    
    def test_set_seed_numpy(self):
        """Test that set_seed makes numpy random reproducible."""
        set_seed(42)
        rand1 = np.random.rand(5)
        
        set_seed(42)
        rand2 = np.random.rand(5)
        
        np.testing.assert_array_equal(rand1, rand2)
    
    def test_set_seed_python_random(self):
        """Test that set_seed makes Python random reproducible."""
        set_seed(42)
        rand1 = [random.random() for _ in range(5)]
        
        set_seed(42)
        rand2 = [random.random() for _ in range(5)]
        
        assert rand1 == rand2
    
    def test_set_seed_different_seeds(self):
        """Test that different seeds produce different results."""
        set_seed(42)
        rand1 = np.random.rand(5)
        
        set_seed(123)
        rand2 = np.random.rand(5)
        
        assert not np.allclose(rand1, rand2)
    
    def test_set_seed_pythonhashseed(self):
        """Test that set_seed sets PYTHONHASHSEED."""
        set_seed(42)
        assert os.environ.get("PYTHONHASHSEED") == "42"
        
        set_seed(100)
        assert os.environ.get("PYTHONHASHSEED") == "100"
    
    def test_set_seed_default_value(self):
        """Test that set_seed works with default value."""
        set_seed()  # Should use default 42
        assert os.environ.get("PYTHONHASHSEED") == "42"
