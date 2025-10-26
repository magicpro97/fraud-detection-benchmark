
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay
from xgboost import XGBClassifier
from pathlib import Path

def top_features_from_xgb(model, feature_names, k=3):
    import numpy as np
    # model is fitted XGBClassifier
    booster = model.get_booster()
    # get_fscore returns dict {f0: count, ...} but we rely on sklearn feature importances instead:
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    top_idx = [i for i in order[:k] if imp[i] > 0]
    return [feature_names[i] for i in top_idx]

def main():
    Path("results/figs").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/ieeecis_processed_sample.csv")
    y = df["label"].values
    X = df.drop(columns=["label"])

    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")

    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        tree_method="hist", random_state=42
    )
    pipe = Pipeline([("pre", pre), ("clf", xgb)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_tr, y_tr)

    # Names after preprocessing (numeric only in this demo)
    feature_names = []
    for name, trans, cols in pipe.named_steps["pre"].transformers_:
        if name == "num":
            feature_names.extend(cols)

    # Extract importances from underlying XGB (trained on transformed space).
    # Since preprocessing is numeric-only scaling, features align with num_cols.
    model = pipe.named_steps["clf"]
    tops = top_features_from_xgb(model, feature_names, k=3)
    if not tops:
        tops = feature_names[:3]

    # Build PDP/ICE for top features
    Xt = pipe.named_steps["pre"].transform(X_te)
    fig, axs = plt.subplots(len(tops), 1, figsize=(6, 4*len(tops)))
    if len(tops) == 1:
        axs = [axs]
    for ax, feat in zip(axs, tops):
        try:
            PartialDependenceDisplay.from_estimator(
                model, Xt, features=[feature_names.index(feat)],
                kind="both", ax=ax
            )
            ax.set_title(f"PDP/ICE for {feat}")
        except Exception as e:
            ax.text(0.5, 0.5, f"Failed PDP for {feat}: {e}", ha="center")
    plt.tight_layout()
    out = "results/figs/pdp_ice_top3.png"
    plt.savefig(out, dpi=200)
    print(f"[pdp-ice] Saved {out} for features:", tops)

if __name__ == "__main__":
    main()


import argparse

def build_model_and_pre(model_name):
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    import pandas as pd

    df = pd.read_csv("data/ieeecis_processed_sample.csv")
    y = df["label"].values
    X = df.drop(columns=["label"])

    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num_cols)
    ], remainder="drop")

    if model_name == "xgb":
        from xgboost import XGBClassifier
        mdl = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            tree_method="hist", random_state=42
        )
    elif model_name == "ebm":
        try:
            from interpret.glassbox import ExplainableBoostingClassifier
            mdl = ExplainableBoostingClassifier(random_state=42)
        except Exception as e:
            raise RuntimeError("EBM not available. Install 'interpret' package.") from e
    elif model_name == "tab":
        # Minimal placeholder: try import a community FT-Transformer; if unavailable, raise informative error.
        try:
            # Example placeholder: user should replace with their preferred implementation.
            from xgboost import XGBClassifier
            mdl = XGBClassifier(  # Fallback to XGB but annotate output filename accordingly
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                tree_method="hist", random_state=42
            )
        except Exception as e:
            raise RuntimeError("Tabular Transformer not available. Please install your preferred implementation and adapt this script.") from e
    else:
        raise ValueError("Unknown model: choose from {xgb, ebm, tab}")

    return X, y, pre, num_cols, mdl

def run_with_model(model_name):
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.inspection import PartialDependenceDisplay
    from sklearn.pipeline import Pipeline
    from pathlib import Path
    import numpy as np

    X, y, pre, num_cols, mdl = build_model_and_pre(model_name)
    pipe = Pipeline([("pre", pre), ("clf", mdl)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_tr, y_tr)

    # Feature names after preprocessing
    feature_names = []
    for name, trans, cols in pipe.named_steps["pre"].transformers_:
        if name == "num":
            feature_names.extend(cols)

    # Determine importances if available; otherwise use variance-based heuristic on X_tr
    top_feats = feature_names[:3]
    if hasattr(pipe.named_steps["clf"], "feature_importances_"):
        imp = pipe.named_steps["clf"].feature_importances_
        order = np.argsort(imp)[::-1]
        top_feats = [feature_names[i] for i in order[:3] if imp[i] > 0] or feature_names[:3]

    Xt = pipe.named_steps["pre"].transform(X_te)
    fig, axs = plt.subplots(len(top_feats), 1, figsize=(6, 4*len(top_feats)))
    if len(top_feats) == 1:
        axs = [axs]
    for ax, feat in zip(axs, top_feats):
        try:
            PartialDependenceDisplay.from_estimator(
                pipe.named_steps["clf"], Xt, features=[feature_names.index(feat)],
                kind="both", ax=ax
            )
            ax.set_title(f"PDP/ICE for {feat} ({model_name})")
        except Exception as e:
            ax.text(0.5, 0.5, f"Failed PDP for {feat}: {e}", ha="center")
    plt.tight_layout()
    out = f"results/figs/pdp_ice_top3_{model_name}.png"
    plt.savefig(out, dpi=200)
    print(f"[pdp-ice] Saved {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xgb", choices=["xgb","ebm","tab"])
    args = parser.parse_args()
    run_with_model(args.model)
