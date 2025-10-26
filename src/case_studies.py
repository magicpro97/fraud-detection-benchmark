
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from pathlib import Path

def pick_cases(y_true, y_prob, n_tp=4, n_fp=3, n_fn=3):
    y_pred = (y_prob >= 0.5).astype(int)
    idx_tp = np.where((y_true==1) & (y_pred==1))[0]
    idx_fp = np.where((y_true==0) & (y_pred==1))[0]
    idx_fn = np.where((y_true==1) & (y_pred==0))[0]
    # sort by confidence
    tp_sorted = idx_tp[np.argsort(y_prob[idx_tp])[::-1]][:n_tp]
    fp_sorted = idx_fp[np.argsort(y_prob[idx_fp])[::-1]][:n_fp]
    fn_sorted = idx_fn[np.argsort(1.0 - y_prob[idx_fn])[::-1]][:n_fn]
    cases = []
    for i in tp_sorted: cases.append(("TP", i))
    for i in fp_sorted: cases.append(("FP", i))
    for i in fn_sorted: cases.append(("FN", i))
    return cases

def main():
    out_dir = Path("results/figs/cases")
    out_dir.mkdir(parents=True, exist_ok=True)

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

    # Transform features for SHAP
    Xt = pipe.named_steps["pre"].transform(X_te)
    model = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(Xt)

    # Feature names after preprocessing (numeric only in this demo)
    feature_names = []
    if hasattr(pipe.named_steps["pre"], "transformers_"):
        for name, trans, cols in pipe.named_steps["pre"].transformers_:
            if name == "num":
                feature_names.extend(cols)

    # Pick 10 cases (TP/FP/FN)
    cases = pick_cases(y_te, proba, n_tp=4, n_fp=3, n_fn=3)

    # Plot waterfall for each case
    for idx, (label, i) in enumerate(cases, start=1):
        try:
            base = explainer.expected_value
            values = shap_values[i]
            # Create a SHAP Explanation for waterfall
            exp = shap.Explanation(values=values, base_values=base, data=Xt[i], feature_names=feature_names)
            shap.plots.waterfall(exp, show=False)
            plt.title(f"Case {idx}: {label} (id={i})")
            plt.tight_layout()
            plt.savefig(out_dir / f"case_{idx:02d}_{label}.png", dpi=200)
            plt.clf()
        except Exception as e:
            # Fallback: bar plot of top features
            import numpy as np
            order = np.argsort(np.abs(values))[::-1][:10]
            plt.figure()
            plt.barh(range(len(order)), values[order][::-1])
            names = np.array(feature_names)[order][::-1] if feature_names else [f"f{j}" for j in order][::-1]
            plt.yticks(range(len(order)), names)
            plt.title(f"Case {idx}: {label} (bar fallback)")
            plt.tight_layout()
            plt.savefig(out_dir / f"case_{idx:02d}_{label}_bar.png", dpi=200)
            plt.clf()

    # Write appendix LaTeX
    tex_lines = ["% Auto-generated appendix with 10 local SHAP case studies", "\\section*{Appendix: Local Case Studies}"]
    for idx, (label, _) in enumerate(cases, start=1):
        # try waterfall first
        wf = f"case_{idx:02d}_{label}.png"
        bar = f"case_{idx:02d}_{label}_bar.png"
        img = wf if (out_dir / wf).exists() else (bar if (out_dir / bar).exists() else None)
        if img:
            tex_lines += [
                "\\begin{figure}[t]\\centering",
                f"\\includegraphics[width=\\linewidth]{{{img}}}",
                f"\\caption{{Case {idx} ({label}): Local SHAP explanation.}}",
                "\\end{figure}"
            ]
    Path('build/paper').mkdir(parents=True, exist_ok=True)
    (Path('build/paper') / "appendix_cases.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print("[case-studies] Wrote build/paper/appendix_cases.tex and saved 10+ case images to results/figs/cases/")

if __name__ == "__main__":
    main()
