"""
TabNet Training Script

TabNet is a deep learning model with built-in interpretability via attention mechanisms.
Reference: Arik & Pfister (2021) - "TabNet: Attentive Interpretable Tabular Learning"
"""

import pandas as pd
import numpy as np
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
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

    # Prepare features
    X_train = train_df.drop(columns=["label", "split"])
    y_train = train_df["label"].values
    X_valid = valid_df.drop(columns=["label", "split"])
    y_valid = valid_df["label"].values
    X_test = test_df.drop(columns=["label", "split"])
    y_test = test_df["label"].values

    # Preprocessing (TabNet requires numpy arrays)
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    
    # Impute missing values
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train[num_cols])
    X_valid_imp = imputer.transform(X_valid[num_cols])
    X_test_imp = imputer.transform(X_test[num_cols])
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_valid_scaled = scaler.transform(X_valid_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # Log data info
    logger.info(f"Train: {X_train_scaled.shape[0]} samples, {X_train_scaled.shape[1]} features")
    logger.info(f"Valid: {X_valid_scaled.shape[0]} samples")
    logger.info(f"Test: {X_test_scaled.shape[0]} samples")
    logger.info(f"Fraud rate - Train: {y_train.mean():.4f}, Test: {y_test.mean():.4f}")

    # Initialize TabNet
    # Using baseline hyperparameters from TabNet paper
    tabnet = TabNetClassifier(
        n_d=64,  # Width of decision prediction layer
        n_a=64,  # Width of attention embedding
        n_steps=5,  # Number of sequential attention steps
        gamma=1.5,  # Coefficient for feature reusage in attention
        n_independent=2,  # Number of independent GLU layers per step
        n_shared=2,  # Number of shared GLU layers per step
        lambda_sparse=1e-4,  # Sparsity regularization
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params=dict(step_size=50, gamma=0.9),
        mask_type="sparsemax",  # Attention mechanism
        seed=Config.RANDOM_SEED,
        verbose=1,
    )

    logger.info("Starting TabNet training...")
    
    # Train with early stopping
    tabnet.fit(
        X_train=X_train_scaled,
        y_train=y_train,
        eval_set=[(X_valid_scaled, y_valid)],
        eval_name=["valid"],
        eval_metric=["auc"],
        max_epochs=200,
        patience=20,
        batch_size=2048,
        virtual_batch_size=256,
        num_workers=0,
        drop_last=False,
    )

    # Evaluate on test set
    proba = tabnet.predict_proba(X_test_scaled)[:, 1]
    pr_auc = average_precision_score(y_test, proba)
    roc_auc = roc_auc_score(y_test, proba)

    logger.info("TabNet PR-AUC: %.6f", pr_auc)
    logger.info("TabNet ROC-AUC: %.6f", roc_auc)

    # Extract feature importance (from attention masks)
    # TabNet provides built-in feature importance via attention aggregation
    feature_importances = tabnet.feature_importances_
    feature_importance_df = pd.DataFrame({
        "feature": num_cols,
        "importance": feature_importances
    }).sort_values("importance", ascending=False)

    logger.info("\nTop 10 Most Important Features:")
    for idx, row in feature_importance_df.head(10).iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.6f}")

    # Save results
    Paths.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    results_path = Paths.RESULTS_TABLES / "tabnet_metrics.csv"
    pd.DataFrame([{
        "Model": "tabnet",
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc
    }]).to_csv(results_path, index=False)
    logger.info("Saved metrics to %s", results_path)

    # Save predictions for bootstrap analysis
    pred_path = Paths.RESULTS_TABLES / "tabnet_predictions.csv"
    pred_df = pd.DataFrame({
        "y_true": y_test,
        "y_proba": proba
    })
    pred_df.to_csv(pred_path, index=False)
    logger.info("Saved predictions to %s", pred_path)

    # Save feature importance
    importance_path = Paths.RESULTS_TABLES / "tabnet_feature_importance.csv"
    feature_importance_df.to_csv(importance_path, index=False)
    logger.info("Saved feature importance to %s", importance_path)

    # Save model (optional)
    model_dir = Paths.ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "tabnet_model.zip"
    tabnet.save_model(str(model_path))
    logger.info("Saved model to %s", model_path)

    logger.info("✅ TabNet training complete!")


if __name__ == "__main__":
    main()
