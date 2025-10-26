import pandas as pd
import joblib
from pathlib import Path
import shap

from src.config import Paths, Config
from src.logger import get_logger
from src.utils import set_seed
from src.validators import DataValidator

logger = get_logger(__name__)

def load_data_splits():
    """Loads processed data and temporal splits."""
    set_seed(Config.RANDOM_SEED)
    
    if not Paths.DATA_PROCESSED.exists() or not Paths.SPLIT_INDEX.exists():
        logger.error("Processed data or split index not found. Run data preparation first.")
        raise FileNotFoundError("Data files not found.")
        
    df = pd.read_csv(Paths.DATA_PROCESSED)
    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    
    validator = DataValidator()
    is_valid, errors = validator.validate(df)
    if not is_valid:
        logger.error(f"Data validation failed: {errors}")
        raise ValueError("Data validation failed.")
        
    data = df.merge(split_idx[["TransactionID", "split"]], on="TransactionID", how="left")
    
    train_df = data[data["split"] == "train"].copy()
    valid_df = data[data["split"] == "valid"].copy()
    test_df = data[data["split"] == "test"].copy()
    
    logger.info(f"Data loaded. Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}")
    return train_df, valid_df, test_df

def load_model_pipeline(model_name: str = "xgb"):
    """Loads a pre-trained model pipeline from disk."""
    model_path = Paths.MODELS / f"{model_name}_pipeline.joblib"
    if not model_path.exists():
        logger.error(f"Model pipeline for '{model_name}' not found at {model_path}.")
        logger.error("Please run the corresponding training script first (e.g., src.train_best_xgb).")
        raise FileNotFoundError(f"Model file not found for {model_name}.")
        
    pipeline = joblib.load(model_path)
    logger.info(f"Loaded '{model_name}' model pipeline from {model_path}")
    return pipeline

def get_shap_explainer(pipeline, background_data):
    """Creates a SHAP explainer for a given model pipeline."""
    model = pipeline.named_steps['clf']
    
    # Use a sample of the background data for the explainer
    background_sample = shap.sample(background_data, 100)
    
    # For tree models, TreeExplainer is more efficient
    if hasattr(model, 'get_booster'): # XGBoost, LightGBM
        explainer = shap.TreeExplainer(model, background_sample)
    else: # For others like EBM, LR
        explainer = shap.KernelExplainer(model.predict_proba, background_sample)
        
    logger.info(f"SHAP explainer created with background data sample of size {len(background_sample)}.")
    return explainer
