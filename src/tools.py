"""Fraud investigation tools with Pydantic output schemas (no LLM calls)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.baseline_model import MODEL_ARTIFACT_PATH, PROCESSED_DIR, _load_artifact, score
from src.graph_features import (
    DEFAULT_LABEL_DELAY_SECONDS,
    DEFAULT_MAX_LINKS_PER_KEY,
    TemporalGraphIndex,
)

POLICY_PATH = Path("data_policy/risk_policy.md")

READABLE_TX_COLS = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "id_31",
]


class TransactionDetails(BaseModel):
    """Readable transaction fields only; isFraud is strictly excluded."""

    model_config = ConfigDict(extra="forbid")

    TransactionID: int
    TransactionDT: int
    TransactionAmt: float
    ProductCD: str | None = None
    card1: float | int | None = None
    card2: float | int | None = None
    card3: float | int | None = None
    card4: str | None = None
    card5: float | int | None = None
    card6: str | None = None
    addr1: float | int | None = None
    addr2: float | int | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    DeviceType: str | None = None
    DeviceInfo: str | None = None
    id_31: str | None = None


class ModelScoreOutput(BaseModel):
    """Baseline model probability and validation-tuned thresholds."""

    transaction_id: int
    score: float = Field(ge=0.0, le=1.0)
    t_low: float = Field(ge=0.0, le=1.0)
    t_high: float = Field(ge=0.0, le=1.0)
    baseline_band: Literal["approve", "human_review", "block"]


class AmountSummary(BaseModel):
    min: float | None = None
    mean: float | None = None
    max: float | None = None
    sum: float | None = None


class LinkedTransactionsOutput(BaseModel):
    """Causal linked-transaction summary from TemporalGraphIndex."""

    target_transaction_id: int
    linked_count_per_key: dict[str, int]
    ignored_keys: list[str]
    total_linked_count: int
    known_fraud_count: int
    amount_summary: AmountSummary
    time_since_last_link: int | None = None
    example_ids: list[int]
    ego_graph_nodes: int
    ego_graph_edges: int


class PolicySnippet(BaseModel):
    section: str
    text: str
    match_count: int


class PolicySearchOutput(BaseModel):
    query: str
    matches: list[PolicySnippet]


def _clean_val(val: Any) -> Any:
    if val is None or pd.isna(val):
        return None
    if hasattr(val, "item"):
        return val.item()
    return val


@lru_cache(maxsize=1)
def _load_readable_index(processed_dir: str = str(PROCESSED_DIR)) -> pd.DataFrame:
    base = Path(processed_dir)
    frames = [
        pd.read_parquet(base / f"{split}.parquet", columns=READABLE_TX_COLS)
        for split in ("train", "val", "test")
        if (base / f"{split}.parquet").exists()
    ]
    if not frames:
        raise FileNotFoundError(f"No parquet splits found in {processed_dir}")
    return pd.concat(frames, ignore_index=True).set_index("TransactionID", drop=False)


@lru_cache(maxsize=1)
def _load_graph_index(processed_dir: str = str(PROCESSED_DIR)) -> TemporalGraphIndex:
    return TemporalGraphIndex.from_parquet_splits(Path(processed_dir))


def get_transaction(
    transaction_id: int,
    processed_dir: Path = PROCESSED_DIR,
) -> TransactionDetails:
    """Return readable transaction fields for any split, never including isFraud."""
    idx = _load_readable_index(str(processed_dir))
    if transaction_id not in idx.index:
        raise KeyError(f"TransactionID {transaction_id} not found")
    row = idx.loc[transaction_id]
    payload = {col: _clean_val(row[col]) for col in READABLE_TX_COLS}
    return TransactionDetails(**payload)


def get_model_score(
    transaction_id: int,
    model_path: Path = MODEL_ARTIFACT_PATH,
) -> ModelScoreOutput:
    """Return baseline LightGBM score plus t_low and t_high for any split."""
    artifact = _load_artifact(str(model_path))
    t_low = float(artifact["t_low"])
    t_high = float(artifact["t_high"])
    tx_score = score(transaction_id, model_path=model_path)

    if tx_score < t_low:
        band: Literal["approve", "human_review", "block"] = "approve"
    elif tx_score >= t_high:
        band = "block"
    else:
        band = "human_review"

    return ModelScoreOutput(
        transaction_id=int(transaction_id),
        score=tx_score,
        t_low=t_low,
        t_high=t_high,
        baseline_band=band,
    )


def get_linked_transactions(
    transaction_id: int,
    label_delay_seconds: int = DEFAULT_LABEL_DELAY_SECONDS,
    max_links_per_key: int = DEFAULT_MAX_LINKS_PER_KEY,
    processed_dir: Path = PROCESSED_DIR,
) -> LinkedTransactionsOutput:
    """Return strictly earlier linked-transaction context from TemporalGraphIndex."""
    graph_idx = _load_graph_index(str(processed_dir))
    raw = graph_idx.query(
        int(transaction_id),
        label_delay_seconds=label_delay_seconds,
        max_links_per_key=max_links_per_key,
        return_graph=False,
    )
    assert isinstance(raw, dict)
    return LinkedTransactionsOutput(**raw)


def search_policy(
    query: str,
    policy_path: Path = POLICY_PATH,
    max_results: int = 5,
) -> PolicySearchOutput:
    """Simple case-insensitive keyword search over data_policy/risk_policy.md."""
    if not policy_path.exists():
        raise FileNotFoundError(f"Policy file not found: {policy_path}")

    terms = [t for t in re.findall(r"[a-zA-Z0-9_]+", query.lower()) if len(t) >= 2]
    if not terms:
        return PolicySearchOutput(query=query, matches=[])

    content = policy_path.read_text(encoding="utf-8")
    sections = re.split(r"(?=^##\s+)", content, flags=re.MULTILINE)

    scored: list[PolicySnippet] = []
    for sec in sections:
        text = sec.strip()
        if not text:
            continue
        lines = text.splitlines()
        heading = lines[0].lstrip("#").strip() if lines[0].startswith("#") else "Overview"
        lower_text = text.lower()
        hits = sum(lower_text.count(term) for term in terms)
        if hits > 0:
            scored.append(PolicySnippet(section=heading, text=text, match_count=hits))

    scored.sort(key=lambda s: s.match_count, reverse=True)
    return PolicySearchOutput(query=query, matches=scored[:max_results])
