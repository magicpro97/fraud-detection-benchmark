# data/ — IEEE-CIS Skeleton

Option 1 — Auto download via Kaggle API (requires `pip install kaggle` and credentials in `~/.kaggle/kaggle.json`):

```
python data/make_data.py --download   --out data/ieeecis_processed_sample.csv   --sample_rows 200000
```

Option 2 — Place Kaggle raw files here manually (or under `data/raw/`):

- `train_transaction.csv`
- `train_identity.csv`

Then run:
```
python data/make_data.py   --tx data/raw/train_transaction.csv   --id data/raw/train_identity.csv   --out data/ieeecis_processed_sample.csv   --sample_rows 200000
```

Outputs:
- `data/ieeecis_processed_sample.csv` — merged lightweight sample with `label` column
- `data/split_index.csv` — simple temporal split (train/valid/test) based on quantiles of `TransactionDT`

> For the paper, replace this lightweight approach with the full temporal windowing described in `plan.md`.
