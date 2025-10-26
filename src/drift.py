
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def psi(expected, actual, bins=10):
    # expected and actual are 1D arrays
    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.quantile(expected, quantiles)
    # Avoid duplicate bin edges
    cuts = np.unique(cuts)
    # If all values identical, return 0
    if len(cuts) < 3:
        return 0.0

    e_counts, _ = np.histogram(expected, bins=cuts)
    a_counts, _ = np.histogram(actual, bins=cuts)

    e_perc = e_counts / max(e_counts.sum(), 1)
    a_perc = a_counts / max(a_counts.sum(), 1)

    # Avoid zero by adding small epsilon
    e_perc = np.where(e_perc == 0, 1e-6, e_perc)
    a_perc = np.where(a_perc == 0, 1e-6, a_perc)

    return np.sum((a_perc - e_perc) * np.log(a_perc / e_perc))

def main():
    data_path = Path("data/ieeecis_processed_sample.csv")
    split_path = Path("data/split_index.csv")
    if not data_path.exists() or not split_path.exists():
        print("Missing data/ieeecis_processed_sample.csv or data/split_index.csv. Run data/make_data.py first.")
        return

    df = pd.read_csv(data_path)
    idx = pd.read_csv(split_path)
    df = df.merge(idx, on="TransactionID", how="left")

    train = df[df["split"] == "train"]
    test  = df[df["split"] == "test"]

    # numeric columns only for PSI
    num_cols = df.select_dtypes(include="number").columns.tolist()
    # remove label and TransactionDT from PSI to focus on features
    for drop_col in ["label"]:
        if drop_col in num_cols:
            num_cols.remove(drop_col)

    psi_scores = []
    for c in num_cols:
        try:
            s = psi(train[c].dropna().values, test[c].dropna().values, bins=10)
            psi_scores.append((c, s))
        except Exception:
            pass

    top = sorted(psi_scores, key=lambda x: abs(x[1]), reverse=True)[:20]
    if not top:
        print("No numeric features found for PSI.")
        return
    names = [t[0] for t in top]
    vals = [t[1] for t in top]

    plt.figure(figsize=(8, 6))
    y = np.arange(len(names))
    plt.barh(y, vals)
    plt.yticks(y, names)
    plt.xlabel("PSI")
    plt.title("Top Feature Drift (PSI) — Train vs Test")
    plt.tight_layout()
    plt.savefig("results/figs/drift_psi.png", dpi=200)

if __name__ == "__main__":
    main()
