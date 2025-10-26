#!/usr/bin/env python3

"""
make_data.py — IEEE-CIS data preparer with proper temporal splitting

Usage (after preparing Kaggle credentials):

    # Option 1: Auto-download via Kaggle API
    python data/make_data.py --download \
        --out data/ieeecis_processed_sample.csv \
        --sample_rows 200000

    # Option 2: Provide existing CSV paths manually
    python data/make_data.py \
        --tx data/raw/train_transaction.csv \
        --id data/raw/train_identity.csv \
        --out data/ieeecis_processed_sample.csv \
        --sample_rows 200000

What it does:
1) Reads transaction + identity (chunked if needed) and merges by TransactionID.
2) Light cleaning: keep numeric columns + a small subset of categoricals.
3) (Optional) Downsamples rows for a quick demo.
4) Saves a single CSV usable by src/train_ebm.py, src/train_xgb.py, etc.
5) Creates proper temporal split based on TransactionDT (CRITICAL for fraud detection).

Notes:
- Kaggle downloads require `pip install kaggle` plus credentials stored at `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME`/`KAGGLE_KEY`).
- Downloaded archives are unpacked automatically into `data/raw/`; rerunning with `--download` refreshes the files.
- Uses TIME-AWARE splitting to prevent temporal leakage (Train 0-60%, Valid 60-80%, Test 80-100%).
"""

import argparse
import os
import zipfile
from pathlib import Path
from typing import Optional, Tuple, cast

import pandas as pd
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import Paths
from src.logger import get_logger

logger = get_logger(__name__)

KEEP_CATEGORICALS = [
    "ProductCD","DeviceType","DeviceInfo","id_12","id_15","id_16","id_28","id_29","id_31","id_35","id_36","id_37","id_38"
]

def read_csv_smart(path: str, usecols: Optional[list] = None) -> pd.DataFrame:
    """
    Read CSV file with optimized settings.
    
    Args:
        path: Path to CSV file
        usecols: Optional list of columns to read
        
    Returns:
        DataFrame with loaded data
    """
    logger.info(f"Reading CSV from {path}")
    # Try UTF-8 first, fall back to latin1 for Kaggle datasets
    try:
        return pd.read_csv(path, low_memory=False, usecols=usecols, encoding='utf-8')
    except UnicodeDecodeError:
        logger.warning(f"UTF-8 decode failed, trying latin1 encoding for {path}")
        return pd.read_csv(path, low_memory=False, usecols=usecols, encoding='latin1')

def build_dataframe(
    tx_path: Path,
    id_path: Path,
    sample_rows: Optional[int] = None
) -> pd.DataFrame:
    """
    Build merged dataframe from transaction and identity files.
    
    Args:
        tx_path: Path to transaction CSV
        id_path: Path to identity CSV
        sample_rows: Optional number of rows to sample (for quick demos)
        
    Returns:
        Merged and cleaned DataFrame with 'label' column
        
    Notes:
        - Merges transaction and identity on TransactionID
        - Selects relevant columns (numeric + key categoricals)
        - Renames 'isFraud' to 'label' for consistency
    """
    # Read minimal sets (let pandas infer dtypes; refine as needed)
    logger.info("Reading transaction data...")
    tx = read_csv_smart(str(tx_path))
    logger.info(f"Transaction data loaded: {tx.shape}")
    
    logger.info("Reading identity data...")
    idn = read_csv_smart(str(id_path))
    logger.info(f"Identity data loaded: {idn.shape}")
    
    # Merge on TransactionID
    logger.info("Merging transaction and identity data...")
    df = tx.merge(idn, on="TransactionID", how="left")
    logger.info(f"Merged data shape: {df.shape}")

    # Select a lightweight set of columns for a runnable demo
    cols = []
    # Always keep label and time
    for c in ["isFraud","TransactionDT","TransactionAmt"]:
        if c in df.columns:
            cols.append(c)
    # Keep some frequent numeric columns if present
    num_candidates = ["card1","card2","card3","card4","card5","card6","addr1","addr2","dist1","dist2"]
    cols += [c for c in num_candidates if c in df.columns]
    # Keep a few identity/categorical columns
    cols += [c for c in KEEP_CATEGORICALS if c in df.columns]
    # Deduplicate and subset
    cols = list(dict.fromkeys(["TransactionID"] + cols))
    df = df[cols].copy()
    logger.info(f"Selected {len(cols)} columns for processing")

    # Simple NA handling example (do not leak test statistics in the real pipeline)
    # Here we just leave NA as-is; the model pipelines will impute.
    # Optional sampling for quick run
    if sample_rows is not None and sample_rows > 0 and sample_rows < len(df):
        logger.info(f"Sampling {sample_rows} rows from {len(df)} total rows")
        df = df.iloc[:sample_rows].copy()

    # Create a minimal label column named 'label' for downstream scripts
    if "isFraud" in df.columns:
        df["label"] = df["isFraud"].astype(int)
        df.drop(columns=["isFraud"], inplace=True)
        fraud_rate = df["label"].mean()
        logger.info(f"Fraud rate: {fraud_rate:.4f} ({df['label'].sum()} / {len(df)})")

    return cast(pd.DataFrame, df)


def _ensure_file_unzipped(file_path: Path) -> Path:
    """Ensure Kaggle-downloaded zip is extracted and return CSV path."""
    if file_path.exists() and file_path.suffix == ".csv":
        return file_path

    # Kaggle downloads as filename.zip (not filename.csv.zip)
    zipped = file_path.parent / (file_path.stem + ".zip")
    if zipped.exists():
        logger.info(f"Extracting {zipped.name}...")
        with zipfile.ZipFile(zipped, "r") as zf:
            zf.extractall(zipped.parent)
        zipped.unlink()
        logger.info(f"Extracted and removed {zipped.name}")

    if not file_path.exists():
        raise FileNotFoundError(f"Expected file {file_path} was not found after extraction.")

    return file_path


def download_from_kaggle(raw_dir: Path) -> Tuple[Path, Path]:
    """Download IEEE-CIS competition files via Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError(
            "kaggle package not installed. Install it with `pip install kaggle` and configure credentials."
        ) from exc

    api = KaggleApi()
    api.authenticate()

    raw_dir.mkdir(parents=True, exist_ok=True)

    downloads = {}
    for filename in ["train_transaction.csv", "train_identity.csv"]:
        logger.info(f"Downloading {filename} to {raw_dir}")
        # Kaggle API downloads as ZIP but writes to filename directly (without .zip extension)
        api.competition_download_file("ieee-fraud-detection", filename, path=str(raw_dir), force=True)
        
        # The downloaded file has .csv extension but is actually a ZIP file
        csv_path = raw_dir / filename
        
        # Check if file is actually a ZIP archive
        if csv_path.exists():
            import subprocess
            file_type = subprocess.run(['file', str(csv_path)], capture_output=True, text=True).stdout
            
            if 'Zip archive' in file_type:
                logger.info(f"Downloaded file is ZIP archive, extracting {csv_path}")
                # Rename to .zip for extraction
                zip_path = csv_path.with_suffix('.csv.zip')
                csv_path.rename(zip_path)
                
                # Extract
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    zf.extractall(raw_dir)
                
                # Remove zip
                zip_path.unlink()
                logger.info(f"Extracted and removed {zip_path.name}")
        
        # Verify CSV exists
        if not csv_path.exists():
            raise FileNotFoundError(f"Expected {csv_path} not found after extraction")
        
        downloads[filename] = csv_path

    return downloads["train_transaction.csv"], downloads["train_identity.csv"]

def write_temporal_split_index(df: pd.DataFrame, out_dir: str) -> None:
    """
    Creates TIME-AWARE temporal split for fraud detection.
    
    CRITICAL: Uses TransactionDT to create chronological splits to prevent
    temporal leakage. This is essential for fraud detection benchmarks.
    
    Args:
        df: DataFrame with TransactionID and TransactionDT columns
        out_dir: Output directory for split_index.csv
        
    Splits:
        - Train: 0-60% of time range
        - Valid: 60-80% of time range  
        - Test: 80-100% of time range
        
    Output:
        CSV file with columns: TransactionID, split, TransactionDT
    """
    if "TransactionDT" not in df.columns:
        logger.warning("TransactionDT column not found. Cannot create temporal split.")
        return
    
    # Sort by time to ensure proper temporal ordering
    df_sorted = df.sort_values("TransactionDT").reset_index(drop=True)
    
    # Calculate time-based quantiles (NOT row-based!)
    min_time = df_sorted["TransactionDT"].min()
    max_time = df_sorted["TransactionDT"].max()
    
    # Time boundaries (60/20/20 split by TIME, not rows)
    train_cutoff = min_time + (max_time - min_time) * 0.6
    valid_cutoff = min_time + (max_time - min_time) * 0.8
    
    logger.info(f"Time range: {min_time} to {max_time}")
    logger.info(f"Train cutoff: {train_cutoff}")
    logger.info(f"Valid cutoff: {valid_cutoff}")
    
    # Assign splits based on time boundaries
    split = []
    for v in df_sorted["TransactionDT"]:
        if v <= train_cutoff:
            split.append("train")
        elif v <= valid_cutoff:
            split.append("valid")
        else:
            split.append("test")
    
    # Create split index DataFrame
    idx = pd.DataFrame({
        "TransactionID": df_sorted["TransactionID"], 
        "split": split,
        "TransactionDT": df_sorted["TransactionDT"]
    })
    
    # Log split statistics
    split_counts = idx["split"].value_counts()
    logger.info(f"Split distribution:\n{split_counts}")
    
    # Check fraud rate per split
    if "label" in df_sorted.columns:
        df_with_split = df_sorted.copy()
        df_with_split["split"] = split
        for split_name in ["train", "valid", "test"]:
            split_data = df_with_split[df_with_split["split"] == split_name]
            if len(split_data) > 0:
                fraud_rate = split_data["label"].mean()
                logger.info(f"{split_name.capitalize()} fraud rate: {fraud_rate:.4f}")
    
    # Save to CSV
    output_path = os.path.join(out_dir, "split_index.csv")
    idx.to_csv(output_path, index=False)
    logger.info(f"Temporal split index saved to: {output_path}")

def main():
    ap = argparse.ArgumentParser(description="Prepare IEEE-CIS fraud detection dataset with temporal split")
    ap.add_argument("--tx", help="Path to train_transaction.csv")
    ap.add_argument("--id", help="Path to train_identity.csv")
    ap.add_argument("--out", default="data/ieeecis_processed_sample.csv", help="Output CSV path")
    ap.add_argument("--sample_rows", type=int, default=200000, help="Number of rows to keep for quick demo (set -1 for all)")
    ap.add_argument("--download", action="store_true", help="Use Kaggle API to download raw files to data/raw/")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sample_rows = None if args.sample_rows == -1 else int(args.sample_rows)

    logger.info("=" * 60)
    logger.info("IEEE-CIS Data Preparation - Temporal Split Pipeline")
    logger.info("=" * 60)
    
    if args.download:
        try:
            tx_path, id_path = download_from_kaggle(Paths.DATA_RAW)
        except Exception as exc:
            logger.error("Failed to download dataset from Kaggle: %s", exc)
            return
    else:
        if not args.tx or not args.id:
            logger.error("--tx and --id must be provided when --download is not set.")
            return
        tx_path = Path(args.tx)
        id_path = Path(args.id)

    if not tx_path.exists() or not id_path.exists():
        logger.error("Input files not found: %s, %s", tx_path, id_path)
        return

    df = build_dataframe(tx_path, id_path, sample_rows=sample_rows)

    logger.info(f"Writing merged data to: {args.out}")
    df.to_csv(args.out, index=False)
    logger.info(f"Saved {len(df)} rows with {len(df.columns)} columns")

    logger.info("Creating temporal split index...")
    write_temporal_split_index(df, os.path.dirname(args.out))

    logger.info("=" * 60)
    logger.info("Data preparation completed successfully!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
