
import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import optuna

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score

from xgboost import XGBClassifier

def load_data(path):
    df = pd.read_csv(path)
    y = df["label"].values
    X = df.drop(columns=["label"])
    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")
    return X, y, pre, num_cols

def objective(trial, X, y, pre, params_cfg):
    # Train/valid split (temporal split is preferred in final paper; we use random split for demo speed)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # Sample params
    p = {}
    space = params_cfg.get("space", {})
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "int":
            p[name] = trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
        elif kind == "float":
            p[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "categorical":
            p[name] = trial.suggest_categorical(name, spec["choices"])
    # Build model
    model = XGBClassifier(
        n_estimators=p.get("n_estimators", 300),
        max_depth=p.get("max_depth", 6),
        learning_rate=p.get("learning_rate", 0.05),
        subsample=p.get("subsample", 0.8),
        colsample_bytree=p.get("colsample_bytree", 0.8),
        reg_alpha=p.get("reg_alpha", 0.0),
        reg_lambda=p.get("reg_lambda", 1.0),
        min_child_weight=p.get("min_child_weight", 1.0),
        gamma=p.get("gamma", 0.0),
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=0
    )
    pipe = Pipeline([("pre", pre), ("clf", model)])
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_val)[:,1]
    ap = average_precision_score(y_val, proba)
    return ap

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ieeecis_processed_sample.csv")
    ap.add_argument("--config", default="configs/tune_xgb.yaml")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--out", default="results/tables/optuna_xgb_results.csv")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    X, y, pre, num_cols = load_data(args.data)

    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: objective(t, X, y, pre, cfg["xgb"]), n_trials=args.trials, show_progress_bar=False)

    # Save best params and trial history
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    hist = [{"trial": t.number, "value": t.value, **t.params} for t in study.trials]
    import pandas as pd
    pd.DataFrame(hist).to_csv(args.out, index=False)
    print("[optuna] Best AP=%.6f" % study.best_value)
    print("[optuna] Best params:", study.best_params)

if __name__ == "__main__":
    main()
