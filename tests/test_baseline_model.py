"""Tests for baseline preprocessing, leakage guards, and score(transaction_id)."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.baseline_model import (
    MODEL_ARTIFACT_PATH,
    PROCESSED_DIR,
    build_lgbm_preprocessor,
    evaluate_three_way,
    get_feature_columns,
    prepare_lgbm_frame,
    score,
)


def test_excluded_columns_never_in_features() -> None:
    """Ensure TransactionID, isFraud, and TransactionDT are excluded from model features."""
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "isFraud": [0, 1],
            "TransactionDT": [100, 200],
            "TransactionAmt": [50.0, 100.0],
            "ProductCD": ["W", "C"],
        }
    )
    all_cols, num_cols, cat_cols = get_feature_columns(df)
    assert set(all_cols) == {"TransactionAmt", "ProductCD"}
    assert num_cols == ["TransactionAmt"]
    assert cat_cols == ["ProductCD"]


def test_lgbm_preprocessor_fit_on_train_only_handles_unseen_categories() -> None:
    """Unseen categories at inference time must map to -1 without fitting on val/test."""
    train_df = pd.DataFrame({"amt": [10.0, 20.0], "card4": ["visa", "mastercard"]})
    val_df = pd.DataFrame({"amt": [30.0], "card4": ["unseen_network"]})

    prep = build_lgbm_preprocessor(["amt"], ["card4"])
    prep.fit(train_df)

    val_x = prepare_lgbm_frame(prep, val_df, ["amt"], ["card4"])
    assert val_x["card4"].iloc[0] == -1


def test_evaluate_three_way_partitions_all_transactions() -> None:
    """Approve, human_review, and block counts must sum to total rows."""
    y_true = np.array([0, 0, 1, 0, 1])
    y_prob = np.array([0.05, 0.25, 0.50, 0.85, 0.95])
    metrics = evaluate_three_way(y_true, y_prob, t_low=0.20, t_high=0.80)

    counts = metrics["counts"]
    assert counts["approve"] == 1
    assert counts["human_review"] == 2
    assert counts["block"] == 2
    assert counts["approve"] + counts["human_review"] + counts["block"] == len(y_true)
    assert np.isclose(metrics["block_tier"]["false_block_rate"], 1 / 3, atol=1e-6)


def test_score_function_matches_artifact_prediction() -> None:
    """Verify score(transaction_id) returns a valid probability matching batch prediction."""
    val_path = PROCESSED_DIR / "val.parquet"
    if not MODEL_ARTIFACT_PATH.exists() or not val_path.exists():
        pytest.skip("Baseline model artifact or val.parquet not found.")

    val_sample = pd.read_parquet(val_path).head(3)
    artifact = joblib.load(MODEL_ARTIFACT_PATH)
    X = prepare_lgbm_frame(
        artifact["preprocessor"],
        val_sample[artifact["feature_cols"]],
        artifact["num_cols"],
        artifact["cat_cols"],
    )
    expected_probs = artifact["model"].predict_proba(X)[:, 1]

    for row_idx, tx_id in enumerate(val_sample["TransactionID"].tolist()):
        s = score(int(tx_id))
        assert 0.0 <= s <= 1.0
        assert np.isclose(s, float(expected_probs[row_idx]), atol=1e-6)
