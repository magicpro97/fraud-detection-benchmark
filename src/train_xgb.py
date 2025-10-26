import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.config import Config, Paths
from src.logger import get_logger, setup_root_logger
from src.utils import set_seed
from src.validators import DataValidator

def main():
    setup_root_logger()
    logger = get_logger(__name__)

    set_seed(Config.RANDOM_SEED)

    if not Paths.DATA_PROCESSED.exists():
        logger.error(f"Processed data not found at {Paths.DATA_PROCESSED}. Run data/make_data.py first.")
        return

    if not Paths.SPLIT_INDEX.exists():
        logger.error(
            "Temporal split index missing. Ensure data/make_data.py has been executed to create split_index.csv."
        )
        return

    df = pd.read_csv(Paths.DATA_PROCESSED)
    validator = DataValidator()
    is_valid, errors = validator.validate(df)
    if not is_valid:
        logger.error("Data validation failed: %s", errors)
        return

    split_idx = pd.read_csv(Paths.SPLIT_INDEX)
    if "split" not in split_idx.columns:
        logger.error("Temporal split index does not contain 'split' column. Recreate split_index.csv.")
        return

    data = df.merge(split_idx[["TransactionID", "split"]], on="TransactionID", how="inner")
    missing = set(df["TransactionID"]) - set(split_idx["TransactionID"])
    if missing:
        logger.warning("%d rows missing split assignment; they will be dropped.", len(missing))

    train_df = data[data["split"] == "train"].copy()
    test_df = data[data["split"] == "test"].copy()

    if train_df.empty or test_df.empty:
        logger.error("Temporal splits produced empty train or test sets. Check split_index.csv contents.")
        return

    X_train = train_df.drop(columns=["label", "split"])
    y_train = train_df["label"].values
    X_test = test_df.drop(columns=["label", "split"])
    y_test = test_df["label"].values

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
        random_state=Config.RANDOM_SEED,
        scale_pos_weight=1.0,
    )

    pipe = Pipeline([("pre", pre), ("clf", xgb)])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]

    pr_auc = average_precision_score(y_test, proba)
    roc_auc = roc_auc_score(y_test, proba)

    logger.info("XGBoost PR-AUC: %.6f", pr_auc)
    logger.info("XGBoost ROC-AUC: %.6f", roc_auc)

    Paths.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    results_path = Paths.RESULTS_TABLES / "xgb_metrics.csv"
    pd.DataFrame([{"Model": "xgb", "PR-AUC": pr_auc, "ROC-AUC": roc_auc}]).to_csv(
        results_path, index=False
    )
    logger.info("Saved metrics to %s", results_path)

if __name__ == "__main__":
    main()
