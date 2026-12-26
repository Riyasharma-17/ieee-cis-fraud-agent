"""Post-hoc rule-only baseline (added AFTER eval-freeze; zero LLM calls).

Rule:
- block if score > t_high
- approve if t_low <= score <= low_gray AND total_linked_count >= 3 AND known_fraud_count == 0
- else human_review

low_gray is tuned strictly on the flagged validation set, then evaluated once on
evals/final_ids.json (200 test cases).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.tools import get_linked_transactions, get_model_score

OUT_PATH = Path("results/final/rule_baseline_posthoc.json")
VAL_METRICS_PATH = Path("results/baseline/val_metrics.json")
FINAL_IDS_PATH = Path("evals/final_ids.json")


def decide(score: float, t_low: float, t_high: float, low_gray: float, linked: int, known_fraud: int) -> str:
    if score > t_high:
        return "block"
    if t_low <= score <= low_gray and linked >= 3 and known_fraud == 0:
        return "approve"
    return "human_review"


def score_and_graph(tx_ids: list[int]) -> list[dict]:
    rows = []
    for tid in tx_ids:
        ms = get_model_score(int(tid))
        lg = get_linked_transactions(int(tid))
        rows.append(
            {
                "transaction_id": int(tid),
                "score": float(ms.score),
                "total_linked_count": int(lg.total_linked_count),
                "known_fraud_count": int(lg.known_fraud_count),
            }
        )
    return rows


def main() -> None:
    final_ids = [int(x) for x in json.loads(FINAL_IDS_PATH.read_text(encoding="utf-8"))["transaction_ids"]]
    sample_score = get_model_score(final_ids[0])
    t_low = float(sample_score.t_low)
    t_high = float(sample_score.t_high)


    # 1. Load flagged validation set (for tuning low_gray only)
    val_df = pd.read_parquet("data/processed/val.parquet").set_index("TransactionID")
    # If val.parquet doesn't have precomputed model scores, sample flagged val via get_model_score
    # Using a deterministic sample of up to 400 flagged rows if needed for speed
    val_ids = val_df.index.tolist()
    val_labels = val_df["isFraud"].to_dict()

    # Check if score column exists in val.parquet to avoid slow per-row calls
    if "model_score" in val_df.columns:
        flagged_val = val_df[val_df["model_score"] >= t_low]
        val_ids_flagged = flagged_val.index.tolist()
    else:
        # Fallback: evaluate on evals/dev_ids.json or a small slice only if score column missing
        dev_data = json.loads(Path("evals/dev_ids.json").read_text(encoding="utf-8"))
        val_ids_flagged = [int(x) for x in dev_data["transaction_ids"]]
        print("Note: 'model_score' column not in val.parquet; tuning low_gray on evals/dev_ids.json.")

    val_rows = score_and_graph(val_ids_flagged)
    for r in val_rows:
        r["isFraud"] = int(val_labels[r["transaction_id"]])

    # 2. Tune low_gray on validation: highest cutoff with 0 fraud approved
    grid = np.linspace(t_low, t_high, 40)
    best_low_gray = t_low
    best_val_legit_approved = 0
    for cand in grid:
        fraud_approved = 0
        legit_approved = 0
        for r in val_rows:
            d = decide(r["score"], t_low, t_high, float(cand), r["total_linked_count"], r["known_fraud_count"])
            if d == "approve":
                if r["isFraud"] == 1:
                    fraud_approved += 1
                else:
                    legit_approved += 1
        if fraud_approved == 0 and legit_approved >= best_val_legit_approved:
            best_low_gray = float(cand)
            best_val_legit_approved = legit_approved

    # 3. Evaluate on the exact 200 final test cases
    test_df = pd.read_parquet("data/processed/test.parquet").set_index("TransactionID")
    final_ids = [int(x) for x in json.loads(FINAL_IDS_PATH.read_text(encoding="utf-8"))["transaction_ids"]]
    test_rows = score_and_graph(final_ids)

    counts = {"approve": 0, "human_review": 0, "block": 0}
    fraud_approved = 0
    legit_approved = 0
    block_tp = block_fp = block_fn = 0

    for r in test_rows:
        y = int(test_df.loc[r["transaction_id"], "isFraud"])
        d = decide(r["score"], t_low, t_high, best_low_gray, r["total_linked_count"], r["known_fraud_count"])
        counts[d] += 1
        if d == "approve":
            if y == 1:
                fraud_approved += 1
            else:
                legit_approved += 1
        if d == "block":
            if y == 1:
                block_tp += 1
            else:
                block_fp += 1
        elif y == 1:
            block_fn += 1

    result = {
        "label": "post-hoc rule-only baseline (added after eval-freeze)",
        "t_low": round(t_low, 6),
        "t_high": round(t_high, 6),
        "tuned_low_gray": round(best_low_gray, 6),
        "val_tuning_rows": len(val_rows),
        "val_legit_approved_at_zero_fraud": best_val_legit_approved,
        "test_counts": counts,
        "test_legit_approved": legit_approved,
        "test_fraud_approved": fraud_approved,
        "test_block_precision_50_50": round(block_tp / (block_tp + block_fp), 4) if (block_tp + block_fp) else 0.0,
        "test_block_recall_50_50": round(block_tp / (block_tp + block_fn), 4) if (block_tp + block_fn) else 0.0,
        "test_block_fpr_50_50": round(block_fp / 100.0, 4),
        "test_br_fpr_50_50": round((100 - legit_approved) / 100.0, 4),
        "llm_calls": 0,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
