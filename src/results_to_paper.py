
import os
from pathlib import Path
import pandas as pd

BUILD = Path("build/paper")
BUILD.mkdir(parents=True, exist_ok=True)

def maybe_copy(src, dst_dir):
    p = Path(src)
    if p.exists():
        dst = Path(dst_dir) / p.name
        dst.write_bytes(p.read_bytes())
        return dst.name
    return None

def write_includes(fig_names):
    inc = []
    inc.append("% Auto-generated include file")
    for f in fig_names:
        if f:
            inc.append("\\begin{figure}[t]\\centering")
            inc.append(f"\\includegraphics[width=\\linewidth]{{{f}}}")
            inc.append(f"\\caption{{Auto-included: {f}}}")
            inc.append("\\end{figure}")
    (BUILD / "includes.tex").write_text("\n".join(inc), encoding="utf-8")

def write_main_results_table():
    """Write main results table."""
    csv_path = Path("results/tables/main_results.csv")
    out = BUILD / "main_results_table.tex"
    if not csv_path.exists():
        # create placeholder if not present
        placeholder = pd.DataFrame({
            "Model": ["LR","EBM","XGBoost","FT-Transformer","ECOD"],
            "PR-AUC": ["","", "", "", ""],
            "ROC-AUC": ["","","","",""],
            "Recall@FPR": ["","","","",""],
            "Prec@K": ["","","","",""]
        })
        placeholder.to_csv("results/tables/main_results.csv", index=False)
        tex = placeholder.to_latex(index=False, escape=False)
    else:
        df = pd.read_csv(csv_path)
        tex = df.to_latex(index=False, escape=False)
    out.write_text(tex, encoding="utf-8")

def write_cost_sensitive_table():
    """Write cost-sensitive analysis table."""
    csv_path = Path("results/tables/cost_sensitive_summary.csv")
    out = BUILD / "cost_sensitive_table.tex"
    if not csv_path.exists():
        # no-op if not available
        return
    df = pd.read_csv(csv_path)
    tex = df.to_latex(index=False, escape=False)
    out.write_text(tex, encoding="utf-8")


def main():
    # Copy figures if they exist
    figures = [
        "results/figs/pdp_ice_top3_ebm.png",
        "results/figs/pdp_ice_top3_tab.png",
        "results/figs/pdp_ice_top3.png",
        "results/figs/precision_at_k_curve.png",
        "results/figs/recall_at_k_curve.png",
        "results/figs/pr_curves.png",
        "results/figs/shap_summary.png",
        "results/figs/drift_psi.png",
        "results/figs/calibration_curve.png",
        "results/figs/eda_amount_hist.png",
        "results/figs/cost_curve.png",
        "results/figs/alerts_profit_curve.png",
    ]
    copied = [maybe_copy(f, BUILD) for f in figures]
    write_includes([c for c in copied if c])
    write_main_results_table(); write_cost_sensitive_table()
    print("[results-to-paper] Wrote build/paper/includes.tex and main_results_table.tex")

if __name__ == "__main__":
    main()
