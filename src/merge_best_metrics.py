
import pandas as pd
from pathlib import Path

MAIN = Path("results/tables/main_results.csv")
MAP = {"xgb": "XGBoost", "lgbm": "LightGBM", "catboost": "CatBoost"}

def merge_one(main_df, path, key):
    p = Path(path)
    if not p.exists(): return main_df
    df = pd.read_csv(p)
    if df.empty: return main_df
    row = df.iloc[0].to_dict()
    model_name = MAP.get(str(row.get("Model","")).lower(), MAP.get(key, key))
    for col in ["PR-AUC","ROC-AUC"]:
        if col not in main_df.columns: main_df[col] = None
    if (main_df["Model"]==model_name).any():
        main_df.loc[main_df["Model"]==model_name, ["PR-AUC","ROC-AUC"]] = [row.get("PR-AUC"), row.get("ROC-AUC")]
    else:
        main_df = pd.concat([main_df, pd.DataFrame([{"Model": model_name, "PR-AUC": row.get("PR-AUC"), "ROC-AUC": row.get("ROC-AUC"), "Recall@FPR": None, "Prec@K": None}])], ignore_index=True)
    return main_df

def main():
    if not MAIN.exists(): print("[merge-best] main_results.csv not found."); return
    main_df = pd.read_csv(MAIN)
    main_df = merge_one(main_df, "results/tables/xgb_best_metrics.csv", "xgb")
    main_df = merge_one(main_df, "results/tables/lgbm_best_metrics.csv", "lgbm")
    main_df = merge_one(main_df, "results/tables/catboost_best_metrics.csv", "catboost")
    main_df.to_csv(MAIN, index=False)
    print("[merge-best] Updated", MAIN)

if __name__ == "__main__":
    main()
