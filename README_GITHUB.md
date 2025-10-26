# Fraud Detection Benchmark: ML vs Deep Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📊 Overview

A comprehensive benchmark comparing **interpretable machine learning** (EBM, LR), **gradient boosting** (XGBoost, LightGBM, CatBoost), and **deep learning** (TabNet) for fraud detection on the IEEE-CIS dataset.

**Key Findings:**
- 🥇 **LightGBM** achieves best performance (PR-AUC: 0.2359)
- 🔍 **EBM** offers competitive performance (0.1153) with built-in interpretability
- 🤖 **TabNet** underperforms GBDT significantly (no advantage over simpler models on 200K samples)
- 📈 **8 universal features** identified across all models

## 🎯 Research Questions

1. **RQ1:** How do GBDT models (XGBoost, LightGBM, CatBoost) compare?
2. **RQ2:** Can interpretable ML (EBM) compete with GBDT while maintaining transparency?
3. **RQ3:** Does deep learning (TabNet) offer advantages for tabular fraud detection?

## 🏗️ Project Structure

```
.
├── src/                          # Source code
│   ├── config.py                 # Centralized configuration
│   ├── logger.py                 # Structured logging
│   ├── train_*.py                # Model training scripts
│   ├── tune_optuna_*.py          # Hyperparameter tuning
│   └── eval_*.py                 # Evaluation scripts
├── configs/                      # YAML configurations
│   ├── tune_xgb.yaml
│   ├── tune_lgbm.yaml
│   └── tune_catboost.yaml
├── data/                         # Data directory
│   ├── make_data.py              # Data preprocessing
│   └── README.md                 # Data download instructions
├── results/                      # Results (tables & figures)
│   ├── tables/                   # CSV metrics
│   └── figs/                     # PNG plots
├── notebooks/                    # Jupyter notebooks
│   ├── 01_eda.ipynb             # Exploratory analysis
│   └── 99_results_to_paper.ipynb # Results review
├── tests/                        # Unit tests
├── paper.tex                     # LaTeX paper
├── references.bib                # Bibliography
├── requirements.txt              # Dependencies
└── Makefile                      # Automation commands
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data

Download IEEE-CIS dataset from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection):
- `train_transaction.csv`
- `train_identity.csv`

Place files in `data/raw/` and run:

```bash
python data/make_data.py
```

### 3. Train Models

```bash
# Quick demo (sample data)
python -m src.train_ebm
python -m src.train_xgb

# Hyperparameter tuning
make tune-xgb
make tune-lgbm
make tune-catboost

# Train with best hyperparameters
python -m src.train_best_xgb
python -m src.train_best_lgbm
python -m src.train_best_catboost
```

### 4. Evaluate

```bash
# Main results comparison
python -m src.eval_main_results

# Explainability analysis
python -m src.explain_shap
python -m src.pdp_ice --model xgb
python -m src.case_studies

# Statistical tests
python -m src.eval_prcurve
python -m src.calibrate
python -m src.drift
```

### 5. Generate Paper

```bash
# Comprehensive benchmark
make benchmark

# Generate LaTeX tables
python -m src.results_to_paper

# Compile paper (requires LaTeX)
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

## 📊 Results Summary

### Model Performance

| Rank | Model    | PR-AUC (95% CI)        | ROC-AUC (95% CI)       | Category          |
|------|----------|------------------------|------------------------|-------------------|
| 1    | LGBM     | 0.2359 [0.2121, 0.2619]| 0.7825 [0.7694, 0.7971]| Gradient Boosting |
| 2    | XGB      | 0.2261 [0.2031, 0.2516]| 0.7647 [0.7504, 0.7800]| Gradient Boosting |
| 3    | CATBOOST | 0.2011 [0.1783, 0.2260]| 0.7518 [0.7374, 0.7661]| Gradient Boosting |
| 4    | EBM      | 0.1153 [0.1028, 0.1310]| 0.6910 [0.6743, 0.7085]| Interpretable ML  |
| 5    | TABNET   | 0.1088 [0.0996, 0.1220]| 0.6612 [0.6436, 0.6792]| Deep Learning     |
| 6    | LR       | 0.0937 [0.0848, 0.1042]| 0.6480 [0.6312, 0.6659]| Linear Baseline   |

### Statistical Significance

- ✅ **13/15** pairwise comparisons significant (p<0.05)
- ❌ **EBM vs TabNet**: No statistical difference (p=0.833 McNemar, p=0.108 DeLong)
- ✅ All GBDT models significantly outperform TabNet (p<0.001)

### Universal Features (Top 8)

1. `card3` (card identifier)
2. `TransactionAmt` (transaction amount)
3. `card1` (card identifier)
4. `addr1` (billing address)
5. `card5` (card identifier)
6. `dist1` (distance metric)
7. `card2` (card identifier)
8. `dist2` (distance metric)

## 🔧 Configuration System

All settings centralized in `src/config.py`:

```python
from src.config import Config, Paths, ModelDefaults

# Paths - always use Paths class
data_path = Paths.DATA_PROCESSED
results_dir = Paths.RESULTS_FIGS

# Constants
seed = Config.RANDOM_SEED  # 42
train_split = Config.TRAIN_RATIO  # 0.6

# Model parameters
xgb_params = get_model_config("xgb")
```

## 📈 Makefile Commands

```bash
make help          # Show all commands
make install       # Install dependencies
make test          # Run tests with coverage
make tune-xgb      # Tune XGBoost
make tune-lgbm     # Tune LightGBM
make tune-catboost # Tune CatBoost
make benchmark     # Full pipeline
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ --cov=src --cov-report=html

# Specific test
pytest tests/test_config.py -v
```

## 📚 Key Technologies

- **GBDT**: XGBoost, LightGBM, CatBoost
- **Interpretable ML**: InterpretML (EBM)
- **Deep Learning**: PyTorch-TabNet
- **Explainability**: SHAP, PDP/ICE
- **Hyperparameter Tuning**: Optuna
- **Evaluation**: scikit-learn, scipy (bootstrap, DeLong test)

## 🎓 Academic Paper

Full methodology and results available in `paper.tex`. Key sections:

1. **Introduction**: Motivation and research questions
2. **Related Work**: Literature review
3. **Methodology**: Experimental setup
4. **Results**: Performance comparison, statistical tests
5. **Discussion**: Insights and recommendations
6. **Conclusion**: Findings and future work

## 🔍 Reproducibility

- ✅ All code available in `src/`
- ✅ Configuration-driven (no hardcoded values)
- ✅ Seed-controlled randomness
- ✅ Temporal data splits (no data leakage)
- ✅ Comprehensive logging
- ✅ Unit tests with >80% coverage

## 📝 Citation

If you use this benchmark, please cite:

```bibtex
@mastersthesis{fraud_detection_benchmark_2025,
  title={Comparing Interpretable Machine Learning and Deep Learning for Fraud Detection: A Benchmark Study},
  author={[Your Name]},
  year={2025},
  school={[Your Institution]}
}
```

## 📄 License

MIT License - see LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📧 Contact

- **Author**: [Your Name]
- **Email**: [Your Email]
- **Institution**: [Your Institution]

## 🙏 Acknowledgments

- IEEE-CIS fraud detection challenge organizers
- Open-source ML library developers (XGBoost, LightGBM, CatBoost, InterpretML, PyTorch-TabNet)
- Kaggle community

---

**Note**: Data files are excluded from this repository due to size. Download from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection) and follow instructions in `data/README.md`.
