"""Load IEEE-CIS training data, left-join identity, and perform a strict time-ordered split."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_OUT_DIR = Path("data/processed")

CARD_COLS = ["card1", "card2", "card3", "card4", "card5", "card6"]
ADDR_COLS = ["addr1", "addr2"]
EMAIL_COLS = ["P_emaildomain", "R_emaildomain"]
DEVICE_COLS = ["DeviceType", "DeviceInfo"]
REPORT_MISSING_COLS = CARD_COLS + ADDR_COLS + EMAIL_COLS + DEVICE_COLS


def load_and_merge(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Read train_transaction.csv and train_identity.csv and left-join on TransactionID."""
    tx_path = raw_dir / "train_transaction.csv"
    id_path = raw_dir / "train_identity.csv"

    tx_df = pd.read_csv(tx_path)
    id_df = pd.read_csv(id_path)

    merged = tx_df.merge(id_df, on="TransactionID", how="left", validate="one_to_one")
    return merged


def time_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort by TransactionDT (tie-broken by TransactionID) and split chronologically."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to less than 1.0")

    ordered = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(
        drop=True
    )
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()
    return train_df, val_df, test_df


def summarize_split(name: str, df: pd.DataFrame) -> dict:
    """Compute row count, fraud rate, TransactionDT range, and missing percentages."""
    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in REPORT_MISSING_COLS
        if col in df.columns
    }
    return {
        "split": name,
        "rows": int(len(df)),
        "fraud_rate": round(float(df["isFraud"].mean()), 6),
        "fraud_count": int(df["isFraud"].sum()),
        "transaction_dt_min": int(df["TransactionDT"].min()),
        "transaction_dt_max": int(df["TransactionDT"].max()),
        "missing_pct": missing_pct,
    }


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Path]:
    """Save train, val, and test DataFrames as Parquet files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / "train.parquet",
        "val": out_dir / "val.parquet",
        "test": out_dir / "test.parquet",
    }
    train_df.to_parquet(paths["train"], index=False)
    val_df.to_parquet(paths["val"], index=False)
    test_df.to_parquet(paths["test"], index=False)
    return paths


def run_split_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> list[dict]:
    """Execute load, merge, chronological split, parquet export, and return split summaries."""
    merged = load_and_merge(raw_dir)
    train_df, val_df, test_df = time_split(merged)
    save_splits(train_df, val_df, test_df, out_dir)

    summaries = [
        summarize_split("train", train_df),
        summarize_split("val", val_df),
        summarize_split("test", test_df),
    ]
    return summaries


if __name__ == "__main__":
    report = run_split_pipeline()
    print(json.dumps(report, indent=2))
