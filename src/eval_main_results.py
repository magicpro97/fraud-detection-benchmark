
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.linear_model import LogisticRegression
from pyod.models.ecod import ECOD
from sklearn.preprocessing import MinMaxScaler

ALPHA = 0.005  # FPR constraint for Recall@FPR
TOP_K_RATIO = 0.05  # for Precision@K (5% of test set size)

def recall_at_fpr(y_true, scores, alpha):
    # sweep threshold to find max recall under FPR<=alpha
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_true, scores)
    mask = fpr <= alpha
    if not mask.any():
        return 0.0
    return tpr[mask].max()

def precision_at_k(y_true, scores, k):
    idx = np.argsort(scores)[::-1][:k]
    y_pred = np.zeros_like(y_true)
    y_pred[idx] = 1
    return precision_score(y_true, y_pred, zero_division=0)

def evaluate_model(name, proba, y_test):
    pr_auc = average_precision_score(y_test, proba)
    roc = roc_auc_score(y_test, proba)
    rec = recall_at_fpr(y_test, proba, ALPHA)
    k = max(10, int(TOP_K_RATIO * len(y_test)))
    prec_k = precision_at_k(y_test, proba, k)
    return dict(Model=name, **{"PR-AUC": pr_auc, "ROC-AUC": roc, "Recall@FPR": rec, "Prec@K": prec_k})

def main():
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/ieeecis_processed_sample.csv")
    y = df["label"].values
    X = df.drop(columns=["label"])

    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    results = []

    # Logistic Regression (interpretable baseline)
    lr = Pipeline([("pre", pre),
                   ("clf", LogisticRegression(max_iter=200, class_weight="balanced"))])
    lr.fit(X_tr, y_tr)
    proba = lr.predict_proba(X_te)[:,1]
    results.append(evaluate_model("LogisticRegression", proba, y_te))

    # EBM
    try:
        ebm = Pipeline([("pre", pre),
                        ("clf", ExplainableBoostingClassifier(random_state=42))])
        ebm.fit(X_tr, y_tr)
        proba = ebm.predict_proba(X_te)[:,1]
        results.append(evaluate_model("EBM", proba, y_te))
    except Exception as e:
        pass

    # XGBoost
    xgb = Pipeline([("pre", pre),
                    ("clf", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                          tree_method="hist", random_state=42))])
    xgb.fit(X_tr, y_tr)
    proba = xgb.predict_proba(X_te)[:,1]
    results.append(evaluate_model("XGBoost", proba, y_te))

    # LightGBM
    lgbm = Pipeline([("pre", pre),
                     ("clf", LGBMClassifier(n_estimators=400, num_leaves=63, learning_rate=0.05,
                                            subsample=0.8, colsample_bytree=0.8, random_state=42))])
    lgbm.fit(X_tr, y_tr)
    proba = lgbm.predict_proba(X_te)[:,1]
    results.append(evaluate_model("LightGBM", proba, y_te))

    # CatBoost
    cb = Pipeline([("pre", pre),
                   ("clf", CatBoostClassifier(iterations=600, depth=6, learning_rate=0.05,
                                              loss_function="Logloss", verbose=False, random_state=42))])
    cb.fit(X_tr, y_tr)
    proba = cb.predict_proba(X_te)[:,1]
    results.append(evaluate_model("CatBoost", proba, y_te))

    # ECOD (unsupervised; use decision_scores_ -> normalize to [0,1] as anomaly score)
    try:
        from sklearn.pipeline import make_pipeline
        ec = make_pipeline(pre, ECOD())
        ec.fit(X_tr)  # unsupervised fit on train
        # Transform test to decision scores
        from pyod.utils.data import get_outliers_inliers
        # decision_function not in ECOD, use decision_scores_ on test via calling .decision_function
        Xt = pre.transform(X_te)
        scores = ec.named_steps['ecod'].decision_function(Xt)  # higher -> more outlier
        # Normalize
        from sklearn.preprocessing import MinMaxScaler
        scores = MinMaxScaler().fit_transform(scores.reshape(-1,1)).ravel()
        results.append(evaluate_model("ECOD", scores, y_te))
    except Exception as e:
        pass

    out = pd.DataFrame(results)
    out.to_csv("results/tables/main_results.csv", index=False)
    print(out)

if __name__ == "__main__":
    main()
