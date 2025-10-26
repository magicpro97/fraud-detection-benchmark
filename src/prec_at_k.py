
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from pathlib import Path

def main():
    Path("results/figs").mkdir(parents=True, exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/ieeecis_processed_sample.csv")
    y = df["label"].values
    X = df.drop(columns=["label"])

    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")

    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        tree_method="hist", random_state=42
    )
    pipe = Pipeline([("pre", pre), ("clf", model)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:,1]

    order = np.argsort(proba)[::-1]
    ks = np.unique(np.linspace(50, max(1000, int(0.2*len(y_te))), 30).astype(int))
    rows = []
    for k in ks:
        idx = order[:k]
        y_pred = np.zeros_like(y_te)
        y_pred[idx] = 1
        tp = int(((y_te==1) & (y_pred==1)).sum())
        fp = int(((y_te==0) & (y_pred==1)).sum())
        fn = int(((y_te==1) & (y_pred==0)).sum())
        precision = tp / max(tp+fp, 1)
        recall = tp / max(tp+fn, 1)
        rows.append({"K": k, "Precision@K": precision, "Recall@K": recall})
    dfk = pd.DataFrame(rows)
    dfk.to_csv("results/tables/precision_at_k.csv", index=False)

    # Plot Precision@K and Recall@K
    plt.figure()
    plt.plot(dfk["K"], dfk["Precision@K"])
    plt.xlabel("K (Top-K alerts)")
    plt.ylabel("Precision@K")
    plt.title("Precision@K vs K")
    plt.tight_layout()
    plt.savefig("results/figs/precision_at_k_curve.png", dpi=200)

    plt.figure()
    plt.plot(dfk["K"], dfk["Recall@K"])
    plt.xlabel("K (Top-K alerts)")
    plt.ylabel("Recall@K")
    plt.title("Recall@K vs K")
    plt.tight_layout()
    plt.savefig("results/figs/recall_at_k_curve.png", dpi=200)

if __name__ == "__main__":
    main()
