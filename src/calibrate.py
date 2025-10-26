
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss
from sklearn.calibration import CalibrationDisplay, CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

def main():
    df = pd.read_csv("data/ieeecis_processed_sample.csv")
    y = df["label"].values
    X = df.drop(columns=["label"])

    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")

    base = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        tree_method="hist", random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # No calibration
    pipe_base = Pipeline([("pre", pre), ("clf", base)])
    pipe_base.fit(X_train, y_train)
    proba_base = pipe_base.predict_proba(X_test)[:, 1]
    brier_base = brier_score_loss(y_test, proba_base)

    # Platt (sigmoid)
    platt = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    pipe_platt = Pipeline([("pre", pre), ("clf", platt)])
    pipe_platt.fit(X_train, y_train)
    proba_platt = pipe_platt.predict_proba(X_test)[:, 1]
    brier_platt = brier_score_loss(y_test, proba_platt)

    # Isotonic
    iso = CalibratedClassifierCV(base, method="isotonic", cv=3)
    pipe_iso = Pipeline([("pre", pre), ("clf", iso)])
    pipe_iso.fit(X_train, y_train)
    proba_iso = pipe_iso.predict_proba(X_test)[:, 1]
    brier_iso = brier_score_loss(y_test, proba_iso)

    # Plot calibration curves
    plt.figure()
    disp1 = CalibrationDisplay.from_predictions(y_test, proba_base, n_bins=20)
    disp2 = CalibrationDisplay.from_predictions(y_test, proba_platt, n_bins=20)
    disp3 = CalibrationDisplay.from_predictions(y_test, proba_iso, n_bins=20)
    plt.title(f"Calibration Curves\nBrier: base={brier_base:.4f}, platt={brier_platt:.4f}, iso={brier_iso:.4f}")
    plt.tight_layout()
    plt.savefig("results/figs/calibration_curve.png", dpi=200)

if __name__ == "__main__":
    main()
