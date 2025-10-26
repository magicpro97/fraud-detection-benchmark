"""
FT-Transformer Training Script

FT-Transformer (Feature Tokenizer + Transformer) for tabular data.
Reference: Gorishniy et al. (2021) - "Revisiting Deep Learning Models for Tabular Data"
"""

import pandas as pd
import numpy as np
import torch
from pytorch_tabular import TabularModel
from pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig
from pytorch_tabular.models import FTTransformerConfig
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.config import Config, Paths
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed
from src.validators import DataValidator


def main():
    setup_root_logger()
    logger = get_logger(__name__)

    set_seed(Config.RANDOM_SEED)

    # Check data files
    if not Paths.DATA_PROCESSED.exists():
        logger.error(f"Processed data not found at {Paths.DATA_PROCESSED}. Run data/make_data.py first.")
        return

    if not Paths.SPLIT_INDEX.exists():
        logger.error("Temporal split index missing. Run data/make_data.py first.")
        return

    # Load data
    df = pd.read_csv(Paths.DATA_PROCESSED)
    validator = DataValidator()
    is_valid, errors = validator.validate(df)
    if not is_valid:
        logger.error("Data validation failed: %s", errors)
        return

    # Merge with temporal splits
    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    if "split" not in split_idx.columns:
        logger.error("Temporal split index does not contain 'split' column.")
        return

    data = df.merge(split_idx[["TransactionID", "split"]], on="TransactionID", how="inner")
    missing = set(df["TransactionID"]) - set(split_idx["TransactionID"])
    if missing:
        logger.warning("%d rows missing split assignment; they will be dropped.", len(missing))

    # Create temporal splits
    train_df = data[data["split"] == "train"].copy()
    valid_df = data[data["split"] == "valid"].copy()
    test_df = data[data["split"] == "test"].copy()

    if train_df.empty or test_df.empty:
        logger.error("Temporal splits produced empty train or test sets.")
        return

    # Preprocessing - impute and scale
    num_cols = train_df.select_dtypes(include="number").columns.tolist()
    num_cols = [c for c in num_cols if c not in ["label", "split", "TransactionID"]]
    
    imputer = SimpleImputer(strategy="median")
    train_df[num_cols] = imputer.fit_transform(train_df[num_cols])
    valid_df[num_cols] = imputer.transform(valid_df[num_cols])
    test_df[num_cols] = imputer.transform(test_df[num_cols])
    
    scaler = StandardScaler()
    train_df[num_cols] = scaler.fit_transform(train_df[num_cols])
    valid_df[num_cols] = scaler.transform(valid_df[num_cols])
    test_df[num_cols] = scaler.transform(test_df[num_cols])

    # Combine train and valid for pytorch-tabular format
    # Use all data and let pytorch-tabular handle validation split
    all_train_df = pd.concat([train_df, valid_df], ignore_index=True)

    logger.info(f"Train: {len(train_df)} samples, {len(num_cols)} features")
    logger.info(f"Valid: {len(valid_df)} samples")
    logger.info(f"Test: {len(test_df)} samples")
    logger.info(f"Fraud rate - Train: {train_df['label'].mean():.4f}, Test: {test_df['label'].mean():.4f}")

    # Calculate validation split ratio
    val_ratio = len(valid_df) / len(all_train_df)
    logger.info(f"Validation split ratio: {val_ratio:.4f}")

    # Configure FT-Transformer
    data_config = DataConfig(
        target=["label"],
        continuous_cols=num_cols,
        categorical_cols=[],  # No categorical features after preprocessing
        validation_split=val_ratio,  # Use ratio for validation split
        normalize_continuous_features=False,  # Already scaled
    )

    trainer_config = TrainerConfig(
        auto_lr_find=False,
        batch_size=2048,
        max_epochs=100,
        early_stopping="valid_loss",
        early_stopping_patience=15,
        checkpoints="valid_loss",
        load_best=True,
        progress_bar="rich",
        trainer_kwargs=dict(
            enable_model_summary=True,
            enable_progress_bar=True,
        ),
        seed=Config.RANDOM_SEED,
    )

    optimizer_config = OptimizerConfig(
        optimizer="Adam",
        optimizer_params={"lr": 1e-3},
        lr_scheduler="ReduceLROnPlateau",
        lr_scheduler_params={"mode": "min", "factor": 0.5, "patience": 5},
    )

    # FT-Transformer model config (baseline hyperparameters)
    model_config = FTTransformerConfig(
        task="classification",
        learning_rate=1e-3,
        input_embed_dim=32,  # Embedding dimension for each feature
        num_heads=8,  # Multi-head attention
        num_attn_blocks=6,  # Transformer depth
        attn_dropout=0.1,
        ff_dropout=0.1,
        add_norm_dropout=0.0,
        ff_hidden_multiplier=4,
        transformer_activation="GEGLU",
    )

    logger.info("Initializing FT-Transformer model...")
    
    tabular_model = TabularModel(
        data_config=data_config,
        model_config=model_config,
        optimizer_config=optimizer_config,
        trainer_config=trainer_config,
    )

    logger.info("Starting FT-Transformer training...")
    
    # Train the model
    tabular_model.fit(train=all_train_df)

    # Evaluate on test set
    logger.info("Evaluating on test set...")
    pred_df = tabular_model.predict(test_df)
    
    # Extract probabilities (pytorch-tabular returns predictions in specific format)
    proba = pred_df["1_probability"].values  # Class 1 probability
    y_test = test_df["label"].values

    pr_auc = average_precision_score(y_test, proba)
    roc_auc = roc_auc_score(y_test, proba)

    logger.info("FT-Transformer PR-AUC: %.6f", pr_auc)
    logger.info("FT-Transformer ROC-AUC: %.6f", roc_auc)

    # Extract feature importance (attention-based)
    # FT-Transformer doesn't have direct feature importance, but we can use input gradients
    logger.info("Feature importance extraction for FT-Transformer requires gradient-based methods.")
    logger.info("Use SHAP or Integrated Gradients for interpretability (see explain_shap.py).")

    # Save results
    Paths.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    results_path = Paths.RESULTS_TABLES / "ft_transformer_metrics.csv"
    pd.DataFrame([{
        "Model": "ft_transformer",
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc
    }]).to_csv(results_path, index=False)
    logger.info("Saved metrics to %s", results_path)

    # Save model
    model_dir = Paths.ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "ft_transformer_model"
    tabular_model.save_model(str(model_path))
    logger.info("Saved model to %s", model_path)

    # Save predictions for later analysis
    pred_path = Paths.RESULTS_TABLES / "ft_transformer_predictions.csv"
    pred_df_save = pd.DataFrame({
        "y_true": y_test,
        "y_proba": proba
    })
    pred_df_save.to_csv(pred_path, index=False)
    logger.info("Saved predictions to %s", pred_path)

    logger.info("✅ FT-Transformer training complete!")


if __name__ == "__main__":
    main()
