
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

def bootstrap_ap(y_true, y_score, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    aps = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        aps.append(average_precision_score(y_true[idx], y_score[idx]))
    aps = np.array(aps)
    return aps.mean(), np.percentile(aps, 2.5), np.percentile(aps, 97.5)

def main():
    df = pd.read_csv("data/ieeecis_processed_sample.csv")
    y = df["label"].values
    X = df.drop(columns=["label"])

    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")

    model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        tree_method="hist", random_state=42
    )

    pipe = Pipeline([("pre", pre), ("clf", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]

    precision, recall, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ap_mean, ap_lo, ap_hi = bootstrap_ap(y_test, proba, n_boot=1000, seed=42)

    plt.figure()
    plt.step(recall, precision, where="post")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR Curve (AP={ap:.4f}; bootstrap mean={ap_mean:.4f} [{ap_lo:.4f}, {ap_hi:.4f}])")
    plt.tight_layout()
    plt.savefig("results/figs/pr_curves.png", dpi=200)

if __name__ == "__main__":
    main()
