
import pandas as pd
import yaml
from pathlib import Path

INPUTS = {
    "xgb": "results/tables/optuna_xgb_results.csv",
    "lgbm": "results/tables/optuna_lgbm_results.csv",
    "catboost": "results/tables/optuna_catboost_results.csv",
}
OUTPUTS = {
    "xgb": "configs/best_xgb.yaml",
    "lgbm": "configs/best_lgbm.yaml",
    "catboost": "configs/best_catboost.yaml",
}

def pick_best(csv_path: str):
    p = Path(csv_path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "value" not in df.columns:
        # try common alternative (e.g., 'AP' column)
        if "AP" in df.columns:
            df = df.rename(columns={"AP": "value"})
        else:
            # cannot determine best without metric
            return None
    row = df.sort_values("value", ascending=False).iloc[0].to_dict()
    # remove non-param columns
    for k in ["trial", "value"]:
        row.pop(k, None)
    return row

def main():
    for model, inp in INPUTS.items():
        best = pick_best(inp)
        if best is None:
            print(f"[best] Skip {model}: no results at {inp}")
            continue
        out_path = Path(OUTPUTS[model])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            yaml.safe_dump({model: {"best_params": best}}, f, sort_keys=False)
        print(f"[best] Wrote {out_path} with {len(best)} params.")

if __name__ == "__main__":
    main()
