
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from pathlib import Path

BENEFIT = 100.0   # benefit (saved loss) per true fraud caught
COST    = 5.0     # investigation cost per alert (FP or TP)
ALPHA_FPR = 0.005 # FPR constraint (e.g., 0.5%)

def evaluate_threshold(y_true, scores, thr):
    y_pred = (scores >= thr).astype(int)
    tp = int(((y_true==1) & (y_pred==1)).sum())
    fp = int(((y_true==0) & (y_pred==1)).sum())
    tn = int(((y_true==0) & (y_pred==0)).sum())
    fn = int(((y_true==1) & (y_pred==0)).sum())
    precision = tp / max(tp+fp, 1)
    recall = tp / max(tp+fn, 1)
    fpr = fp / max(fp+tn, 1)
    alerts = tp + fp
    expected_profit = tp*BENEFIT - alerts*COST
    return dict(threshold=thr, tp=tp, fp=fp, tn=tn, fn=fn,
                precision=precision, recall=recall, fpr=fpr, alerts=alerts,
                expected_profit=expected_profit)

def evaluate_topk(y_true, scores, ks):
    order = np.argsort(scores)[::-1]
    res = []
    for k in ks:
        idx = order[:k]
        y_pred = np.zeros_like(y_true)
        y_pred[idx] = 1
        tp = int(((y_true==1) & (y_pred==1)).sum())
        fp = k - tp
        tn = int(((y_true==0) & (y_pred==0)).sum())
        fn = int(((y_true==1) & (y_pred==0)).sum())
        precision = tp / max(tp+fp, 1)
        recall = tp / max(tp+fn, 1)
        fpr = fp / max(fp+tn, 1)
        alerts = k
        expected_profit = tp*BENEFIT - alerts*COST
        res.append(dict(K=k, tp=tp, fp=fp, tn=tn, fn=fn,
                        precision=precision, recall=recall, fpr=fpr,
                        alerts=alerts, expected_profit=expected_profit))
    return pd.DataFrame(res)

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

    # Global metrics
    roc = roc_auc_score(y_te, proba)
    ap  = average_precision_score(y_te, proba)

    # Grid over thresholds
    thrs = np.linspace(0.01, 0.99, 99)
    grid = pd.DataFrame([evaluate_threshold(y_te, proba, t) for t in thrs])
    grid["roc_auc"] = roc
    grid["ap"] = ap
    grid.to_csv("results/tables/threshold_grid.csv", index=False)

    # Choose best under FPR constraint
    feasible = grid[grid["fpr"] <= ALPHA_FPR].copy()
    best_row = None
    if len(feasible) > 0:
        best_row = feasible.iloc[feasible["expected_profit"].argmax()]
        best_row.to_frame().T.to_csv("results/tables/best_threshold_under_fpr.csv", index=False)

    # Plot Expected Profit vs Threshold
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(grid["threshold"], grid["expected_profit"])
    if best_row is not None:
        plt.axvline(best_row["threshold"], linestyle="--")
        plt.title(f"Expected Profit vs Threshold (best thr={best_row['threshold']:.3f}, FPR≤{ALPHA_FPR})")
    else:
        plt.title("Expected Profit vs Threshold")
    plt.xlabel("Threshold")
    plt.ylabel("Expected Profit")
    plt.tight_layout()
    plt.savefig("results/figs/cost_curve.png", dpi=200)

    # Alerts capacity curve (top-K)
    N = len(y_te)
    ks = np.unique(np.linspace(50, max(1000, int(0.1*N)), 20).astype(int))
    dfk = evaluate_topk(y_te, proba, ks)
    dfk.to_csv("results/tables/alerts_capacity.csv", index=False)

    plt.figure()
    plt.plot(dfk["K"], dfk["expected_profit"])
    plt.xlabel("Top-K Alerts per batch")
    plt.ylabel("Expected Profit")
    plt.title("Expected Profit vs Alert Capacity (Top-K)")
    plt.tight_layout()
    plt.savefig("results/figs/alerts_profit_curve.png", dpi=200)

    print("[thresholding] ROC-AUC=", roc, " AP=", ap)
    if best_row is not None:
        print("[thresholding] Best under FPR≤", ALPHA_FPR, ":", best_row.to_dict())

if __name__ == "__main__":
    main()
