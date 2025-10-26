
from pathlib import Path
import pandas as pd
import datetime as dt

def safe_read(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None

def section(title): return f"\n## {title}\n"

def main():
    out = Path("report.md")
    lines = ["# Benchmark Report — Auto Summary",
             f"_Generated on {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n"]

    # 1) Main results
    main_results = safe_read("results/tables/main_results.csv")
    if main_results is not None:
        lines.append(section("Main Results"))
        lines.append(main_results.to_markdown(index=False))

    # 2) Cost-sensitive summary
    cost_sum = safe_read("results/tables/cost_sensitive_summary.csv")
    if cost_sum is not None:
        lines.append(section("Cost-Sensitive Summary"))
        lines.append(cost_sum.to_markdown(index=False))

    # 3) Best hyperparameters (if any)
    for name, cfg in [("XGBoost", "configs/best_xgb.yaml"),
                      ("LightGBM", "configs/best_lgbm.yaml"),
                      ("CatBoost", "configs/best_catboost.yaml")]:
        p = Path(cfg)
        if p.exists():
            lines.append(section(f"Best Hyperparameters — {name}"))
            import yaml
            y = yaml.safe_load(open(p))
            lines.append("```yaml\n" + open(p).read() + "\n```")

    # 4) Precision@K & Threshold grid overview
    pak = safe_read("results/tables/precision_at_k.csv")
    thr = safe_read("results/tables/threshold_grid.csv")
    if pak is not None:
        lines.append(section("Precision@K Overview"))
        lines.append(pak.head(10).to_markdown(index=False))
    if thr is not None:
        lines.append(section("Threshold Grid (head)"))
        lines.append(thr.head(10).to_markdown(index=False))

    # 5) Links to figures
    figs = [
        "results/figs/pr_curves.png",
        "results/figs/precision_at_k_curve.png",
        "results/figs/recall_at_k_curve.png",
        "results/figs/drift_psi.png",
        "results/figs/calibration_curve.png",
        "results/figs/pdp_ice_top3.png",
        "results/figs/pdp_ice_top3_xgb.png",
        "results/figs/pdp_ice_top3_ebm.png",
        "results/figs/pdp_ice_top3_tab.png",
        "results/figs/gain_curve.png",
        "results/figs/lift_curve.png",
        "results/figs/cost_curve.png",
        "results/figs/alerts_profit_curve.png",
        "results/figs/eda_amount_hist.png",
    ]
    exist_figs = [f for f in figs if Path(f).exists()]
    if exist_figs:
        lines.append(section("Figures"))
        lines += [f"- {f}" for f in exist_figs]

    Path("report.md").write_text("\n".join(lines), encoding="utf-8")
    print("[report] Wrote report.md with", len(lines), "lines.")

if __name__ == "__main__":
    main()
