"""Tests for causal graph queries, label delay, target exclusion, and missing-value rules."""

import numpy as np
import pandas as pd

from src.graph_features import TemporalGraphIndex


def _make_synthetic_df() -> pd.DataFrame:
    # 30 days = 2_592_000 seconds
    day = 86400
    rows = [
        # Old fraud (> 30 days before target): label SHOULD be visible
        {
            "TransactionID": 1,
            "TransactionDT": 1 * day,
            "TransactionAmt": 100.0,
            "isFraud": 1,
            "card1": 1001,
            "card2": 200.0,
            "card5": 150.0,
            "addr1": 300.0,
            "DeviceInfo": "Win10",
            "id_31": "chrome",
        },
        # Recent fraud (10 days before target, inside 30-day delay): linked, but label HIDDEN
        {
            "TransactionID": 2,
            "TransactionDT": 25 * day,
            "TransactionAmt": 50.0,
            "isFraud": 1,
            "card1": 1001,
            "card2": 200.0,
            "card5": 150.0,
            "addr1": None,
            "DeviceInfo": None,
            "id_31": None,
        },
        # Same TransactionDT as target: must NOT link (strictly earlier only)
        {
            "TransactionID": 3,
            "TransactionDT": 35 * day,
            "TransactionAmt": 75.0,
            "isFraud": 1,
            "card1": 1001,
            "card2": 200.0,
            "card5": 150.0,
            "addr1": 300.0,
            "DeviceInfo": "Win10",
            "id_31": "chrome",
        },
        # Target transaction at day 35
        {
            "TransactionID": 4,
            "TransactionDT": 35 * day,
            "TransactionAmt": 200.0,
            "isFraud": 0,
            "card1": 1001,
            "card2": 200.0,
            "card5": 150.0,
            "addr1": 300.0,
            "DeviceInfo": "Win10",
            "id_31": "chrome",
        },
        # Future transaction at day 40: must NEVER appear
        {
            "TransactionID": 5,
            "TransactionDT": 40 * day,
            "TransactionAmt": 999.0,
            "isFraud": 1,
            "card1": 1001,
            "card2": 200.0,
            "card5": 150.0,
            "addr1": 300.0,
            "DeviceInfo": "Win10",
            "id_31": "chrome",
        },
        # Missing addr1/DeviceInfo/id_31 sharing card1=1001 (missing values must NOT link)
        {
            "TransactionID": 6,
            "TransactionDT": 10 * day,
            "TransactionAmt": 25.0,
            "isFraud": 1,
            "card1": 1001,
            "card2": None,
            "card5": None,
            "addr1": None,
            "DeviceInfo": None,
            "id_31": None,
        },
    ]
    return pd.DataFrame(rows)


def test_no_future_rows_target_excluded_and_label_delay() -> None:
    """Verify strictly earlier cutoff, target exclusion, and 30-day label visibility delay."""
    index = TemporalGraphIndex(_make_synthetic_df())
    res, ego = index.query(4, label_delay_seconds=30 * 86400, return_graph=True)

    # Only tx 1 (day 1) and tx 2 (day 25) should link; tx 3 (same DT), tx 5 (future), tx 6 (missing) excluded
    assert res["total_linked_count"] == 2
    assert set(res["example_ids"]) == {1, 2}
    assert 4 not in res["example_ids"]
    assert 3 not in res["example_ids"]
    assert 5 not in res["example_ids"]
    assert 6 not in res["example_ids"]

    # Only tx 1 is >= 30 days older than day 35; tx 2 is 10 days older so its fraud label is hidden
    assert res["known_fraud_count"] == 1
    assert ego.nodes[1]["visible_fraud"] == 1
    assert ego.nodes[2]["visible_fraud"] is None
    assert ego.nodes[4]["role"] == "target"

    # Amount summary & time_since_last_link
    assert res["amount_summary"] == {"min": 50.0, "mean": 75.0, "max": 100.0, "sum": 150.0}
    assert res["time_since_last_link"] == 10 * 86400
    assert res["ego_graph_nodes"] == 3
    assert res["ego_graph_edges"] == 2


def test_missing_values_never_link() -> None:
    """Transactions with missing key components must never link even if other fields match."""
    df = pd.DataFrame(
        [
            {
                "TransactionID": 10,
                "TransactionDT": 100,
                "TransactionAmt": 10.0,
                "isFraud": 1,
                "card1": 555,
                "card2": np.nan,
                "card5": 100.0,
                "addr1": np.nan,
                "DeviceInfo": "iOS",
                "id_31": np.nan,
            },
            {
                "TransactionID": 11,
                "TransactionDT": 200,
                "TransactionAmt": 20.0,
                "isFraud": 0,
                "card1": 555,
                "card2": np.nan,
                "card5": 100.0,
                "addr1": np.nan,
                "DeviceInfo": "iOS",
                "id_31": np.nan,
            },
        ]
    )
    index = TemporalGraphIndex(df)
    res = index.query(11)
    assert res["total_linked_count"] == 0
    assert res["known_fraud_count"] == 0
    assert res["example_ids"] == []


def test_max_links_per_key_cap_and_example_limit() -> None:
    """Keys exceeding max_links_per_key are ignored; example_ids is capped at 10."""
    rows = [
        {
            "TransactionID": i,
            "TransactionDT": i * 100,
            "TransactionAmt": float(i),
            "isFraud": 0,
            "card1": 777,
            "card2": 111.0,
            "card5": 222.0,
            "addr1": 333.0,
            "DeviceInfo": None,
            "id_31": None,
        }
        for i in range(1, 16)
    ]
    index = TemporalGraphIndex(pd.DataFrame(rows))

    # With cap=20, target 15 links to 1..14 (14 links), example_ids capped at 10 most recent
    res_uncapped = index.query(15, max_links_per_key=20)
    assert res_uncapped["total_linked_count"] == 14
    assert res_uncapped["example_ids"] == [14, 13, 12, 11, 10, 9, 8, 7, 6, 5]

    # With cap=5, both card_profile and card_addr have 14 > 5 matches and are ignored
    res_capped = index.query(15, max_links_per_key=5)
    assert res_capped["total_linked_count"] == 0
    assert set(res_capped["ignored_keys"]) == {"card_profile", "card_addr"}
