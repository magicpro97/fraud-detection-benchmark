"""
Utility functions for the benchmark project.

This module provides common utilities like seed setting, data loading helpers, etc.
"""

import numpy as np
import random
import os
from typing import Optional
from src.logger import get_logger

logger = get_logger(__name__)


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value (default: 42)
        
    Notes:
        Sets seeds for: random, numpy, torch (if available), and PYTHONHASHSEED
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    logger.info(f"Random seed set to {seed}")
    
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.debug("PyTorch seed set successfully")
    except ImportError:
        logger.debug("PyTorch not available, skipping torch seed setting")
    except Exception as e:
        logger.warning(f"Failed to set PyTorch seed: {e}")
