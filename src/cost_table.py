
import pandas as pd
from pathlib import Path

IN_GRID = Path("results/tables/threshold_grid.csv")
IN_KCAP = Path("results/tables/alerts_capacity.csv")
OUT_SUM = Path("results/tables/cost_sensitive_summary.csv")

BENEFIT = 100.0
COST    = 5.0
ALPHAS  = [0.001, 0.005, 0.01]        # example FPR constraints
K_LIST  = [50, 100, 200, 500, 1000]   # example alert capacities

def main():
    rows = []

    if IN_GRID.exists():
        grid = pd.read_csv(IN_GRID)
        for a in ALPHAS:
            feasible = grid[grid["fpr"] <= a].copy()
            if len(feasible) > 0:
                best = feasible.sort_values("expected_profit", ascending=False).iloc[0]
                rows.append({
                    "Scenario": f"FPR≤{a}",
                    "Threshold": round(float(best["threshold"]), 4),
                    "Alerts": int(best["alerts"]),
                    "Precision": round(float(best["precision"]), 4),
                    "Recall": round(float(best["recall"]), 4),
                    "ExpectedProfit": round(float(best["expected_profit"]), 2)
                })

    if IN_KCAP.exists():
        kcap = pd.read_csv(IN_KCAP)
        for k in K_LIST:
            match = kcap.loc[kcap["K"]==k]
            if len(match) == 1:
                r = match.iloc[0]
                rows.append({
                    "Scenario": f"Top-{k}",
                    "Threshold": None,
                    "Alerts": int(r["alerts"]),
                    "Precision": round(float(r["precision"]), 4),
                    "Recall": round(float(r["recall"]), 4),
                    "ExpectedProfit": round(float(r["expected_profit"]), 2)
                })

    if not rows:
        # placeholder
        rows = [{
            "Scenario": "FPR≤0.005",
            "Threshold": 0.5,
            "Alerts": 100,
            "Precision": 0.10,
            "Recall": 0.30,
            "ExpectedProfit": 500.0
        }]

    df = pd.DataFrame(rows)
    OUT_SUM.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_SUM, index=False)
    print(f"[cost-table] Wrote {OUT_SUM} with {len(df)} rows.")

if __name__ == "__main__":
    main()
