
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

def compute_lift_gain(y_true, scores, n_bins=20):
    df = pd.DataFrame({"y": y_true, "s": scores})
    df = df.sort_values("s", ascending=False).reset_index(drop=True)
    df["bin"] = np.floor(np.linspace(0, n_bins-1, len(df))).astype(int)
    grp = df.groupby("bin").agg(
        positives=("y", "sum"),
        total=("y", "size")
    ).reset_index()

    cum_pos = grp["positives"].cumsum()
    cum_total = grp["total"].cumsum()
    total_pos = df["y"].sum()
    pct_obs = cum_total / len(df)
    gain = (cum_pos / max(total_pos, 1)).values  # cumulative gain
    baseline = pct_obs.values
    lift = np.divide(gain, baseline, out=np.ones_like(gain), where=baseline>0)

    out = pd.DataFrame({
        "decile": (pct_obs*100).round(1),
        "cum_positives": cum_pos,
        "cum_total": cum_total,
        "cumulative_gain": gain,
        "baseline": baseline,
        "lift": lift
    })
    return out

def main():
    Path("results/figs").mkdir(parents=True, exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)

    # Use same demo split as other scripts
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

    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:,1]

    lg = compute_lift_gain(y_te, proba, n_bins=20)
    lg.to_csv("results/tables/lift_gain_points.csv", index=False)

    # Plot cumulative gain
    plt.figure()
    plt.plot(lg["decile"], lg["cumulative_gain"], label="Model")
    plt.plot(lg["decile"], lg["baseline"], linestyle="--", label="Baseline")
    plt.xlabel("% of samples (sorted by score)")
    plt.ylabel("Cumulative gain (recall)")
    plt.title("Cumulative Gain Chart")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/figs/gain_curve.png", dpi=200)

    # Plot lift (gain / baseline)
    plt.figure()
    plt.plot(lg["decile"], lg["lift"])
    plt.xlabel("% of samples (sorted by score)")
    plt.ylabel("Lift")
    plt.title("Lift Chart")
    plt.tight_layout()
    plt.savefig("results/figs/lift_curve.png", dpi=200)

if __name__ == "__main__":
    main()
