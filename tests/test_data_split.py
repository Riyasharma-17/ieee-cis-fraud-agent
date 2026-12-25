"""Tests for chronological data splitting and zero ID overlap."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_split import time_split

PROCESSED_DIR = Path("data/processed")


def test_time_split_synthetic_order_and_disjoint_ids() -> None:
    """Verify time_split sorts chronologically and produces disjoint splits."""
    df = pd.DataFrame(
        {
            "TransactionID": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            "TransactionDT": [100, 90, 80, 70, 60, 50, 40, 30, 20, 10],
            "isFraud": [0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
        }
    )
    train_df, val_df, test_df = time_split(df, train_frac=0.70, val_frac=0.15)

    assert len(train_df) == 7
    assert len(val_df) == 1
    assert len(test_df) == 2

    assert train_df["TransactionDT"].is_monotonic_increasing
    assert val_df["TransactionDT"].is_monotonic_increasing
    assert test_df["TransactionDT"].is_monotonic_increasing
    assert train_df["TransactionDT"].max() <= val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() <= test_df["TransactionDT"].min()

    train_ids = set(train_df["TransactionID"])
    val_ids = set(val_df["TransactionID"])
    test_ids = set(test_df["TransactionID"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids | val_ids | test_ids == set(df["TransactionID"])


def _load_parquet_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    test_path = PROCESSED_DIR / "test.parquet"
    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        pytest.skip("Processed parquet splits not found; run python -m src.data_split first.")
    cols = ["TransactionID", "TransactionDT"]
    return (
        pd.read_parquet(train_path, columns=cols),
        pd.read_parquet(val_path, columns=cols),
        pd.read_parquet(test_path, columns=cols),
    )


def test_parquet_splits_no_id_overlap() -> None:
    """Prove saved train, val, and test parquet splits have zero TransactionID overlap."""
    train_df, val_df, test_df = _load_parquet_splits()

    train_ids = set(train_df["TransactionID"])
    val_ids = set(val_df["TransactionID"])
    test_ids = set(test_df["TransactionID"])

    assert len(train_ids) == len(train_df)
    assert len(val_ids) == len(val_df)
    assert len(test_ids) == len(test_df)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_parquet_splits_strict_time_order() -> None:
    """Prove saved splits are monotonically ordered in TransactionDT across boundaries."""
    train_df, val_df, test_df = _load_parquet_splits()

    assert train_df["TransactionDT"].is_monotonic_increasing
    assert val_df["TransactionDT"].is_monotonic_increasing
    assert test_df["TransactionDT"].is_monotonic_increasing

    assert train_df["TransactionDT"].max() <= val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() <= test_df["TransactionDT"].min()
