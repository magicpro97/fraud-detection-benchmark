# Simple Makefile for the fraud benchmark scaffold

PY=python
VENV=.venv
PIP=$(VENV)/bin/pip
PYBIN=$(VENV)/bin/python

.PHONY: help venv install data train-ebm train-xgb explain all clean eval-per-model merge-metrics generate-comparison

help:
	@echo "Targets:"
	@echo "  venv                - create virtual env"
	@echo "  install             - install requirements"
	@echo "  data                - build merged sample CSV from IEEE-CIS raw files"
	@echo "  train-ebm           - train Explainable Boosting Machine (demo)"
	@echo "  train-xgb           - train XGBoost (demo)"
	@echo "  explain             - generate SHAP summary plot (demo)"
	@echo "  eval-per-model      - evaluate Prec@K and Recall@FPR for each model"
	@echo "  merge-metrics       - merge all metrics into main_results.csv"
	@echo "  generate-comparison - generate comprehensive comparison report"
	@echo "  all                 - data + train-ebm + train-xgb + explain"
	@echo "  clean               - remove cache and temporary files"

venv:
	$(PY) -m venv $(VENV)

install: venv
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt

data:
	$(PYBIN) data/make_data.py \
	  --tx data/raw/train_transaction.csv \
	  --id data/raw/train_identity.csv \
	  --out data/ieeecis_processed_sample.csv \
	  --sample_rows 200000

train-ebm:
	$(PYBIN) -m src.train_ebm

train-xgb:
	$(PYBIN) -m src.train_xgb

explain:
	$(PYBIN) -m src.explain_shap

eval-per-model:
	$(PYBIN) -m src.eval_per_model_metrics

merge-metrics:
	$(PYBIN) -m src.merge_all_metrics

generate-comparison:
	$(PYBIN) -m src.generate_comparison

all: data train-ebm train-xgb explain

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ipynb_checkpoints
	find . -name "*.pyc" -delete


pr-curves:
	$(PYBIN) -m src.eval_prcurve

drift:
	$(PYBIN) -m src.drift

calibrate:
	$(PYBIN) -m src.calibrate

paper:
	mkdir -p build/paper
	cp -f results/figs/*.png build/paper/ || true
	cp -f results/tables/* build/paper/ || true


threshold:
	$(PYBIN) -m src.thresholding

results-to-paper:
	$(PYBIN) -m src.results_to_paper


lift-gain:
	$(PYBIN) -m src.lift_gain

cost-table:
	$(PYBIN) -m src.cost_table
	$(PYBIN) -m src.results_to_paper


prec-at-k:
	$(PYBIN) -m src.prec_at_k

cases-appendix:
	$(PYBIN) -m src.case_studies
	$(PYBIN) -m src.results_to_paper


pdp-ice:
	$(PYBIN) -m src.pdp_ice

tune-xgb:
	$(PYBIN) -m src.tune_optuna --config configs/tune_xgb.yaml --trials 50 --out results/tables/optuna_xgb_results.csv


tune-lgbm:
	$(PYBIN) -m src.tune_optuna_lgbm --config configs/tune_lgbm.yaml --trials 60 --out results/tables/optuna_lgbm_results.csv

pdp-ice-ebm:
	$(PYBIN) -m src.pdp_ice --model ebm

pdp-ice-tab:
	$(PYBIN) -m src.pdp_ice --model tab


tune-catboost:
	$(PYBIN) -m src.tune_optuna_catboost --config configs/tune_catboost.yaml --trials 60 --out results/tables/optuna_catboost_results.csv

agg-results:
	$(PYBIN) -m src.eval_main_results
	$(PYBIN) -m src.results_to_paper


best-hparams:
	$(PYBIN) -m src.optuna_best_to_yaml


benchmark: data train-xgb pr-curves prec-at-k drift calibrate threshold lift-gain cost-table tune-xgb tune-lgbm tune-catboost best-hparams agg-results results-to-paper cases-appendix paper
	@echo "Benchmark pipeline completed."


train-xgb-best:
	$(PYBIN) -m src.train_best_xgb

train-lgbm-best:
	$(PYBIN) -m src.train_best_lgbm

train-catboost-best:
	$(PYBIN) -m src.train_best_catboost

train-ebm-best:
	$(PYBIN) -m src.train_ebm

train-lr-best:
	$(PYBIN) -m src.train_lr

train-all-best: train-xgb-best train-lgbm-best train-catboost-best train-ebm-best train-lr-best
	@echo "All best models trained and saved."

explain-local-xgb:
	$(PYBIN) -m src.explain_local --model xgb

explain-local-lgbm:
	$(PYBIN) -m src.explain_local --model lgbm

report:
	$(PYBIN) -m src.make_report

report-tex:
	$(PYBIN) -m src.report_to_tex

merge-best:
	$(PYBIN) -m src.merge_best_metrics
	$(PYBIN) -m src.results_to_paper
