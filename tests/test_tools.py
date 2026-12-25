"""Tests for Part 5 investigation tools, Pydantic outputs, and unknown ID handling."""

import pandas as pd
import pytest

from src.baseline_model import MODEL_ARTIFACT_PATH, PROCESSED_DIR
from src.tools import (
    LinkedTransactionsOutput,
    ModelScoreOutput,
    PolicySearchOutput,
    TransactionDetails,
    get_linked_transactions,
    get_model_score,
    get_transaction,
    search_policy,
)


def _sample_tx_ids() -> dict[str, int]:
    ids: dict[str, int] = {}
    for split in ("train", "val", "test"):
        p = PROCESSED_DIR / f"{split}.parquet"
        if p.exists():
            ids[split] = int(pd.read_parquet(p, columns=["TransactionID"]).iloc[0]["TransactionID"])
    return ids


def test_get_transaction_excludes_isfraud_and_handles_unknown() -> None:
    ids = _sample_tx_ids()
    if not ids:
        pytest.skip("Processed parquet splits not found.")

    tx = get_transaction(ids["val"])
    assert isinstance(tx, TransactionDetails)
    assert "isFraud" not in tx.model_dump()
    assert tx.TransactionID == ids["val"]

    with pytest.raises(KeyError):
        get_transaction(-999999999)


def test_get_model_score_works_across_splits_and_handles_unknown() -> None:
    ids = _sample_tx_ids()
    if not ids or not MODEL_ARTIFACT_PATH.exists():
        pytest.skip("Processed splits or baseline model artifact not found.")

    for split_name, tx_id in ids.items():
        res = get_model_score(tx_id)
        assert isinstance(res, ModelScoreOutput)
        assert 0.0 <= res.score <= 1.0
        assert 0.0 <= res.t_low < res.t_high <= 1.0
        assert res.baseline_band in {"approve", "human_review", "block"}
        assert res.transaction_id == tx_id, f"Mismatch on split {split_name}"

    with pytest.raises(KeyError):
        get_model_score(-999999999)


def test_get_linked_transactions_and_unknown() -> None:
    ids = _sample_tx_ids()
    if not ids:
        pytest.skip("Processed parquet splits not found.")

    res = get_linked_transactions(ids["val"])
    assert isinstance(res, LinkedTransactionsOutput)
    assert res.target_transaction_id == ids["val"]
    assert res.total_linked_count >= 0
    assert len(res.example_ids) <= 10

    with pytest.raises(KeyError):
        get_linked_transactions(-999999999)


def test_search_policy_keyword_matching() -> None:
    res = search_policy("block gray zone known_fraud_count")
    assert isinstance(res, PolicySearchOutput)
    assert len(res.matches) >= 1
    assert any("block" in m.text.lower() for m in res.matches)

    empty = search_policy("zzzz_nonexistent_keyword_xyz")
    assert empty.matches == []
