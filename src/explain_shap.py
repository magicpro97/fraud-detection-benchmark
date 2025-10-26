import pandas as pd
import shap
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.config import Paths, Config
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed
from src.validators import DataValidator

logger = get_logger(__name__)

def main():
    """Generate SHAP summary plot with temporal split."""
    setup_root_logger()
    set_seed(Config.RANDOM_SEED)
    
    # Load data with temporal splits
    df = pd.read_csv(Paths.DATA_PROCESSED)
    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    
    # Validate data
    validator = DataValidator()
    is_valid, errors = validator.validate(df)
    if not is_valid:
        logger.error(f"Data validation failed: {errors}")
        return
    
    # Merge with split index for temporal awareness
    data = df.merge(split_idx[["TransactionID", "split"]], on="TransactionID", how="left")
    
    # Use train+valid for fitting, test for SHAP analysis
    train_valid_df = data[data["split"].isin(["train", "valid"])].copy()
    test_df = data[data["split"] == "test"].copy()
    
    X_train = train_valid_df.drop(columns=["label", "split"])
    y_train = train_valid_df["label"].values
    X_test = test_df.drop(columns=["label", "split"])
    y_test = test_df["label"].values
    
    logger.info(f"Train+Valid: {len(X_train)} rows, Test: {len(X_test)} rows")
    
    # Build pipeline
    num_cols = X_train.select_dtypes(include='number').columns.tolist()
    pre = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),
                          ('scaler', StandardScaler())]), num_cols)
    ], remainder='drop')
    
    model = XGBClassifier(
        n_estimators=200, 
        max_depth=6, 
        learning_rate=0.05, 
        subsample=0.8, 
        colsample_bytree=0.8, 
        eval_metric='logloss', 
        tree_method='hist', 
        random_state=Config.RANDOM_SEED
    )
    pipe = Pipeline([('pre', pre), ('clf', model)])
    
    # Fit on train+valid
    logger.info("Training XGBoost for SHAP analysis...")
    pipe.fit(X_train, y_train)
    
    # SHAP analysis on test set
    Xt = pipe.named_steps['pre'].transform(X_test)
    logger.info("Computing SHAP values...")
    
    # Workaround for XGBoost 3.x: Use sample background data
    # High-level API with proper background dataset
    background = shap.sample(Xt[:1000], 100)
    explainer = shap.Explainer(
        pipe.named_steps['clf'].predict_proba, 
        background
    )
    shap_values = explainer(Xt[:1000])  # Analyze 1000 test samples
    
    # Generate summary plot - use values for binary classification
    logger.info("Generating SHAP summary plot...")
    # For binary classification, use only positive class SHAP values
    shap.summary_plot(shap_values[:,:,1], Xt[:1000], show=False)
    import matplotlib.pyplot as plt
    plt.tight_layout()
    
    output_path = Paths.RESULTS_FIGS / "shap_summary.png"
    plt.savefig(output_path, dpi=200)
    logger.info(f"SHAP summary saved to {output_path}")

if __name__ == "__main__":
    main()
