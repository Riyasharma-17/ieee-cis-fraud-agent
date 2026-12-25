"""Causal NetworkX ego-graph and indexed historical link features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

# 30 days in seconds (TransactionDT is measured in seconds)
DEFAULT_LABEL_DELAY_SECONDS = 30 * 86400
# Chosen from train-only ~99th percentile of key group sizes (card_profile p99=564, card_addr p99=153, device_browser p99=119)
DEFAULT_MAX_LINKS_PER_KEY = 500

LINK_KEY_SPECS: dict[str, tuple[str, ...]] = {
    "card_profile": ("card1", "card2", "card5"),
    "card_addr": ("card1", "addr1"),
    "device_browser": ("DeviceInfo", "id_31"),
}

REQUIRED_COLS = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "isFraud",
    "card1",
    "card2",
    "card5",
    "addr1",
    "DeviceInfo",
    "id_31",
]


def _normalize_value(val: Any) -> Any:
    """Normalize scalar values so missing values return None and floats/ints are hashable."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        if np.isnan(val):
            return None
        return float(val)
    return val


def extract_key_tuple(row_values: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """Return a normalized composite key tuple, or None if any component is missing."""
    normalized = []
    for v in row_values:
        nv = _normalize_value(v)
        if nv is None:
            return None
        normalized.append(nv)
    return tuple(normalized)


class TemporalGraphIndex:
    """Indexed, strictly causal lookup structure that builds per-query NetworkX ego graphs."""

    def __init__(self, df: pd.DataFrame) -> None:
        ordered = (
            df[REQUIRED_COLS]
            .sort_values(["TransactionDT", "TransactionID"], kind="mergesort")
            .reset_index(drop=True)
        )
        self.tx_ids = ordered["TransactionID"].to_numpy(dtype=np.int64)
        self.tx_dts = ordered["TransactionDT"].to_numpy(dtype=np.int64)
        self.tx_amts = ordered["TransactionAmt"].to_numpy(dtype=np.float64)
        self.tx_frauds = ordered["isFraud"].to_numpy(dtype=np.int8)

        self.id_to_pos: dict[int, int] = {
            int(tx_id): idx for idx, tx_id in enumerate(self.tx_ids)
        }

        # Precompute composite keys per row and build sorted inverted indices
        self.row_keys: dict[str, list[tuple[Any, ...] | None]] = {}
        self.key_indices: dict[str, dict[tuple[Any, ...], dict[str, np.ndarray]]] = {}

        for key_name, cols in LINK_KEY_SPECS.items():
            col_arrays = [ordered[c].tolist() for c in cols]
            keys_for_rows: list[tuple[Any, ...] | None] = []
            buckets: dict[tuple[Any, ...], list[int]] = {}

            for idx, vals in enumerate(zip(*col_arrays)):
                kt = extract_key_tuple(vals)
                keys_for_rows.append(kt)
                if kt is not None:
                    buckets.setdefault(kt, []).append(idx)

            self.row_keys[key_name] = keys_for_rows
            self.key_indices[key_name] = {
                kt: {
                    "dts": self.tx_dts[idxs],
                    "ids": self.tx_ids[idxs],
                    "amts": self.tx_amts[idxs],
                    "frauds": self.tx_frauds[idxs],
                }
                for kt, idxs in buckets.items()
            }

    @classmethod
    def from_parquet_splits(cls, processed_dir: Path = PROCESSED_DIR) -> "TemporalGraphIndex":
        """Load train, val, and test splits into one chronologically indexed store."""
        frames = [
            pd.read_parquet(processed_dir / f"{split}.parquet", columns=REQUIRED_COLS)
            for split in ("train", "val", "test")
            if (processed_dir / f"{split}.parquet").exists()
        ]
        if not frames:
            raise FileNotFoundError(f"No parquet splits found in {processed_dir}")
        combined = pd.concat(frames, ignore_index=True)
        return cls(combined)

    def query(
        self,
        transaction_id: int,
        label_delay_seconds: int = DEFAULT_LABEL_DELAY_SECONDS,
        max_links_per_key: int = DEFAULT_MAX_LINKS_PER_KEY,
        return_graph: bool = False,
    ) -> dict[str, Any] | tuple[dict[str, Any], nx.Graph]:
        """Query strictly earlier linked transactions and build a NetworkX ego graph."""
        if transaction_id not in self.id_to_pos:
            raise KeyError(f"TransactionID {transaction_id} not found in TemporalGraphIndex")

        pos = self.id_to_pos[transaction_id]
        target_dt = int(self.tx_dts[pos])
        target_amt = float(self.tx_amts[pos])
        label_cutoff_dt = target_dt - label_delay_seconds

        ego = nx.Graph()
        ego.add_node(
            int(transaction_id),
            role="target",
            TransactionDT=target_dt,
            TransactionAmt=target_amt,
        )

        linked_count_per_key: dict[str, int] = {}
        ignored_keys: list[str] = []
        # Map past_tx_id -> (dt, amt, fraud, set_of_keys)
        unique_links: dict[int, tuple[int, float, int, list[str]]] = {}

        for key_name in LINK_KEY_SPECS:
            kt = self.row_keys[key_name][pos]
            if kt is None:
                linked_count_per_key[key_name] = 0
                continue

            entry = self.key_indices[key_name].get(kt)
            if entry is None:
                linked_count_per_key[key_name] = 0
                continue

            # Strictly earlier TransactionDT (< target_dt) excludes target and future rows
            end_idx = int(np.searchsorted(entry["dts"], target_dt, side="left"))
            if end_idx > max_links_per_key:
                linked_count_per_key[key_name] = 0
                ignored_keys.append(key_name)
                continue

            linked_count_per_key[key_name] = end_idx
            if end_idx == 0:
                continue

            dts_slice = entry["dts"][:end_idx]
            ids_slice = entry["ids"][:end_idx]
            amts_slice = entry["amts"][:end_idx]
            frauds_slice = entry["frauds"][:end_idx]

            for p_id, p_dt, p_amt, p_fraud in zip(
                ids_slice.tolist(), dts_slice.tolist(), amts_slice.tolist(), frauds_slice.tolist()
            ):
                if p_id in unique_links:
                    unique_links[p_id][3].append(key_name)
                else:
                    unique_links[p_id] = (p_dt, p_amt, p_fraud, [key_name])

        known_fraud_count = 0
        amts: list[float] = []
        dts: list[int] = []
        ranked_links: list[tuple[int, int]] = []

        for p_id, (p_dt, p_amt, p_fraud, matched_keys) in unique_links.items():
            label_visible = p_dt <= label_cutoff_dt
            visible_fraud = int(p_fraud) if label_visible else None
            if label_visible and p_fraud == 1:
                known_fraud_count += 1

            amts.append(p_amt)
            dts.append(p_dt)
            ranked_links.append((p_dt, p_id))

            ego.add_node(
                p_id,
                role="linked_past",
                TransactionDT=p_dt,
                TransactionAmt=p_amt,
                visible_fraud=visible_fraud,
            )
            ego.add_edge(int(transaction_id), p_id, link_keys=matched_keys)

        if amts:
            amount_summary: dict[str, float | None] = {
                "min": round(float(min(amts)), 2),
                "mean": round(float(sum(amts) / len(amts)), 2),
                "max": round(float(max(amts)), 2),
                "sum": round(float(sum(amts)), 2),
            }
            time_since_last_link: int | None = int(target_dt - max(dts))
            ranked_links.sort(key=lambda x: (x[0], x[1]), reverse=True)
            example_ids = [p_id for _, p_id in ranked_links[:10]]
        else:
            amount_summary = {"min": None, "mean": None, "max": None, "sum": None}
            time_since_last_link = None
            example_ids = []

        result = {
            "target_transaction_id": int(transaction_id),
            "linked_count_per_key": linked_count_per_key,
            "ignored_keys": ignored_keys,
            "total_linked_count": len(unique_links),
            "known_fraud_count": known_fraud_count,
            "amount_summary": amount_summary,
            "time_since_last_link": time_since_last_link,
            "example_ids": example_ids,
            "ego_graph_nodes": ego.number_of_nodes(),
            "ego_graph_edges": ego.number_of_edges(),
        }
        if return_graph:
            return result, ego
        return result


def evaluate_validation_links(
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    label_delay_seconds: int = DEFAULT_LABEL_DELAY_SECONDS,
    max_links_per_key: int = DEFAULT_MAX_LINKS_PER_KEY,
) -> dict[str, Any]:
    """Report validation link coverage and fraud rates with vs without known-fraud links."""
    index = TemporalGraphIndex.from_parquet_splits(processed_dir)
    val_df = pd.read_parquet(processed_dir / "val.parquet", columns=["TransactionID", "isFraud"])

    has_any_link = 0
    with_known_fraud = []
    without_known_fraud = []
    with_links_no_known_fraud = []
    without_any_links = []

    for tx_id, is_fraud in zip(
        val_df["TransactionID"].tolist(), val_df["isFraud"].tolist()
    ):
        res = index.query(
            int(tx_id),
            label_delay_seconds=label_delay_seconds,
            max_links_per_key=max_links_per_key,
        )
        linked = res["total_linked_count"] > 0
        if linked:
            has_any_link += 1
        if res["known_fraud_count"] > 0:
            with_known_fraud.append(is_fraud)
        else:
            without_known_fraud.append(is_fraud)
            if linked:
                with_links_no_known_fraud.append(is_fraud)
            else:
                without_any_links.append(is_fraud)

    total_val = len(val_df)
    report = {
        "val_rows": total_val,
        "label_delay_seconds": label_delay_seconds,
        "max_links_per_key": max_links_per_key,
        "any_link_count": has_any_link,
        "any_link_pct": round(has_any_link / total_val * 100.0, 2),
        "with_known_fraud_links": {
            "count": len(with_known_fraud),
            "pct": round(len(with_known_fraud) / total_val * 100.0, 2),
            "fraud_count": int(sum(with_known_fraud)),
            "fraud_rate": round(sum(with_known_fraud) / len(with_known_fraud), 6)
            if with_known_fraud
            else 0.0,
        },
        "without_known_fraud_links": {
            "count": len(without_known_fraud),
            "pct": round(len(without_known_fraud) / total_val * 100.0, 2),
            "fraud_count": int(sum(without_known_fraud)),
            "fraud_rate": round(sum(without_known_fraud) / len(without_known_fraud), 6)
            if without_known_fraud
            else 0.0,
        },
        "with_links_but_zero_known_fraud": {
            "count": len(with_links_no_known_fraud),
            "fraud_rate": round(
                sum(with_links_no_known_fraud) / len(with_links_no_known_fraud), 6
            )
            if with_links_no_known_fraud
            else 0.0,
        },
        "without_any_links": {
            "count": len(without_any_links),
            "fraud_rate": round(sum(without_any_links) / len(without_any_links), 6)
            if without_any_links
            else 0.0,
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "graph_val_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    out = evaluate_validation_links()
    print(json.dumps(out, indent=2))
