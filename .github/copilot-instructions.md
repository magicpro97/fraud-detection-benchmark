# AI Coding Assistant Instructions - Fraud Detection Benchmark

## Project Overview
This is a research-focused fraud detection benchmark comparing interpretable ML models (LR, EBM) vs modern approaches (XGBoost, LightGBM, CatBoost) vs anomaly detection (ECOD) on IEEE-CIS transaction data. The codebase is structured for academic reproducibility with temporal-aware evaluation and comprehensive explainability analysis.

## Core Architecture Patterns

### 1. Centralized Configuration System
**Always use `src/config.py` instead of hardcoded values:**
```python
from src.config import Config, Paths, ModelDefaults, get_model_config

# File paths - ALL paths go through Paths class
data_path = Paths.DATA_PROCESSED  # not "data/file.csv"
results_dir = Paths.RESULTS_FIGS

# Constants - never hardcode seeds, ratios, etc.
seed = Config.RANDOM_SEED  # always 42
train_split = Config.TRAIN_RATIO  # 0.6

# Model params - use defaults or get_model_config()
xgb_params = get_model_config("xgb")  # handles aliases
```

### 2. Structured Logging Framework
**Use structured logging, never print() statements:**
```python
from src.logger import get_logger, setup_root_logger

# In main functions, setup root logger first
setup_root_logger(log_dir="logs")
logger = get_logger(__name__)

# Proper logging levels
logger.info(f"Training started with {n_samples} samples")
logger.warning(f"High missing rate: {missing_rate:.2%}")
logger.error(f"Validation failed: {error_msg}")
```

### 3. Temporal-Aware Data Processing
**Critical**: This is fraud detection - temporal leakage prevention is paramount:
- Data splits are **time-based**, not random (60/20/20 by TransactionDT)
- Always sort by `TransactionDT` before splitting
- Feature engineering on train window only, transform valid/test
- Use `src/validators.py` to validate temporal ordering

### 4. Standard Pipeline Pattern
**Every model follows this sklearn Pipeline structure:**
```python
# Preprocessing pipeline (fit on train only)
num_cols = X.select_dtypes(include="number").columns.tolist()
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols)
], remainder="drop")

# Combined pipeline
pipe = Pipeline([("pre", pre), ("clf", model)])
```

## Key Workflows

### Model Training Commands
```bash
# Quick demos (use sample data)
python -m src.train_ebm
python -m src.train_xgb
python -m src.explain_shap

# Hyperparameter tuning
make tune-xgb      # Uses configs/tune_xgb.yaml, Optuna
make tune-lgbm     # 50-60 trials typical
make tune-catboost

# Train with best hyperparameters
python -m src.train_best_xgb  # After tuning
```

### Evaluation Pipeline
```bash
# Main results comparison
python -m src.eval_main_results  # Outputs to results/tables/

# Specific analysis
python -m src.prec_at_k     # Precision@K analysis
python -m src.drift         # Temporal drift analysis
python -m src.calibrate     # Calibration analysis
python -m src.eval_prcurve  # PR curve generation
```

### Explainability Analysis
```bash
# SHAP analysis (global feature importance)
python -m src.explain_shap  # Generates results/figs/shap_summary.png

# Partial Dependence and ICE plots
python -m src.pdp_ice --model xgb   # XGBoost model
python -m src.pdp_ice --model ebm   # EBM model

# Case studies (local explanations for TP/FP/FN)
python -m src.case_studies  # Outputs to results/figs/cases/

# Cost-sensitive analysis
python -m src.cost_table    # Business cost analysis
python -m src.lift_gain     # Lift and gain charts
python -m src.thresholding  # Optimal threshold selection
```

### Complete Benchmark
```bash
make benchmark  # Full pipeline: data → tune → train → evaluate → paper
```

## Project-Specific Conventions

### 1. File Organization
- **`src/train_*.py`**: Individual model training scripts
- **`src/tune_optuna_*.py`**: Hyperparameter tuning with Optuna
- **`src/eval_*.py`**: Evaluation and analysis scripts
- **`results/tables/`**: CSV outputs for paper tables
- **`results/figs/`**: PNG plots for paper figures

### 2. Evaluation Metrics
**Primary metric is PR-AUC** (imbalanced fraud detection):
```python
from sklearn.metrics import average_precision_score, roc_auc_score

# Standard evaluation pattern
proba = model.predict_proba(X_test)[:, 1]
pr_auc = average_precision_score(y_test, proba)  # Primary
roc_auc = roc_auc_score(y_test, proba)          # Secondary
```

### 3. Results Output Pattern
**Every training script outputs standardized results:**
```python
results_df = pd.DataFrame([{
    "Model": model_name,
    "PR-AUC": pr_auc,
    "ROC-AUC": roc_auc
}])
results_df.to_csv(f"results/tables/{model_name}_metrics.csv", index=False)
```

### 4. Configuration-Driven Hyperparameter Tuning
**All tuning uses YAML configs + Optuna:**
- Search spaces defined in `configs/tune_*.yaml`
- Results saved to `results/tables/optuna_*_results.csv`
- Best params extracted with `src/optuna_best_to_yaml.py`

## Integration Points

### Data Flow
1. **Raw Data**: `data/raw/train_transaction.csv` + `data/raw/train_identity.csv`
2. **Processing**: `data/make_data.py` → `data/ieeecis_processed_sample.csv`
3. **Training**: Models read processed CSV with required `label` column
4. **Results**: Standardized outputs to `results/tables/` and `results/figs/`

### Paper Generation
- LaTeX source in `paper.tex` with `references.bib`
- `src/results_to_paper.py` converts CSV tables to LaTeX format
- Figures from `results/figs/` referenced in paper

**Paper Generation Workflow:**
```bash
# Convert results to LaTeX tables
python -m src.results_to_paper

# Generate comprehensive report
python -m src.make_report  # Combines all metrics/figures

# For Overleaf integration:
# 1. Upload paper.tex and references.bib
# 2. Upload entire results/figs/ directory
# 3. Ensure \bibliographystyle{IEEEtran} in paper.tex
```

**LaTeX Table Generation Pattern:**
- CSV files in `results/tables/*.csv` are auto-converted
- Tables maintain consistent formatting for IEEE Access style
- Use `src/report_to_tex.py` for custom table formatting

## External Dependencies & Integration

### Data Source: IEEE-CIS Fraud Detection (Kaggle)
- **Requires manual download** from Kaggle competition
- Place files in `data/raw/`:
  - `train_transaction.csv` (transaction features)
  - `train_identity.csv` (identity features)
- Run `data/make_data.py` to merge and create sample dataset
- **Important**: Data is anonymized; feature names (V1-V339, C1-C14, D1-D15) lack semantic meaning

### Python Environment Requirements
- Core: scikit-learn, pandas, numpy
- GBDT: xgboost, lightgbm, catboost
- Interpretable: interpret (Microsoft's InterpretML for EBM)
- Anomaly: pyod (Python Outlier Detection)
- Tuning: optuna
- Explainability: shap
- LaTeX generation: No special dependencies (pure Python string formatting)

### Jupyter Notebook Integration
- `notebooks/01_eda.ipynb`: Exploratory data analysis
- `notebooks/99_results_to_paper.ipynb`: Interactive results review
- Notebooks use same `src/` modules for consistency

### File System Integration
- All paths use `pathlib.Path` for cross-platform compatibility
- Results auto-organized by type (tables vs figures)
- `Paths.ensure_dirs()` creates directories automatically on import
- Models can be saved to `models/` directory (not tracked in git)

## Explainability Architecture

### Global Explainability
**SHAP Summary Plots** (`src/explain_shap.py`):
- Generates global feature importance using TreeExplainer
- Creates beeswarm plots showing feature impact distribution
- Saves to `results/figs/shap_summary.png`
- Works with tree-based models (XGBoost, LightGBM, CatBoost)

**EBM Term Plots**:
- Explainable Boosting Machines provide built-in term importance
- Shape functions show feature effects automatically
- Use `interpret.show()` for interactive visualizations

**PDP/ICE Analysis** (`src/pdp_ice.py`):
- Partial Dependence Plots show average marginal effects
- Individual Conditional Expectation shows heterogeneity
- Supports top-K feature selection based on model importance
- Usage: `--model xgb|ebm|tab` to select model type

### Local Explainability
**Case Studies** (`src/case_studies.py`):
- Analyzes specific instances: True Positives, False Positives, False Negatives
- Generates SHAP force plots for individual predictions
- Outputs to `results/figs/cases/` directory
- Useful for understanding model failures and successes

### Cost-Sensitive Analysis
**Business Impact** (`src/cost_table.py`):
- Incorporates real-world cost matrices (investigation cost vs fraud loss)
- Calculates expected profit under different thresholds
- Integrates with precision@K for operational capacity constraints

**Threshold Optimization** (`src/thresholding.py`):
- Optimizes decision threshold beyond default 0.5
- Considers FPR constraints (e.g., FPR ≤ 0.5%)
- Balances precision/recall for production deployment

## Essential Development Practices

### 1. Always Use Data Validation
```python
from src.validators import DataValidator

validator = DataValidator()
is_valid, errors = validator.validate(df)
if not is_valid:
    logger.error(f"Data validation failed: {errors}")
    return
```

### 2. Reproducibility Requirements
```python
from src.utils import set_seed
from src.config import Config

# Always at start of scripts
set_seed(Config.RANDOM_SEED)  # Uses logging internally
```

### 3. Testing
```bash
python -m pytest tests/ -v                    # All tests
python -m pytest tests/ --cov=src --cov-report=html  # With coverage
```

### 4. Directory Initialization
**Paths.ensure_dirs()** is called on config import - all result directories auto-created.

## Common Gotchas
- **Never** use random splits for fraud detection - always temporal
- **Never** fit scalers/imputers on full dataset - train window only  
- **Never** hardcode file paths - use `Paths` class
- **Never** use print() - use structured logging
- Always validate data with `DataValidator` before training
- Results CSV files have standardized column names for paper generation
- SHAP explanations require tree-based models (won't work with linear models as-is)
- Optuna trials should use `direction="maximize"` for PR-AUC optimization
- When adding new models, follow the `train_*.py` naming convention
- Remember to add new tuning configs to `configs/tune_*.yaml` and update `Makefile`