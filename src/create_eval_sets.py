"""Create fixed-seed dev (10 val flagged) and final (200 test flagged: 100 fraud / 100 legit) ID files."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.baseline_model import MODEL_ARTIFACT_PATH, PROCESSED_DIR, prepare_lgbm_frame

EVALS_DIR = Path("evals")
SEED = 42


def _score_split(df: pd.DataFrame, artifact: dict) -> np.ndarray:
    X = prepare_lgbm_frame(
        artifact["preprocessor"],
        df[artifact["feature_cols"]],
        artifact["num_cols"],
        artifact["cat_cols"],
    )
    return artifact["model"].predict_proba(X)[:, 1]


def create_eval_sets(
    processed_dir: Path = PROCESSED_DIR,
    model_path: Path = MODEL_ARTIFACT_PATH,
    evals_dir: Path = EVALS_DIR,
    seed: int = SEED,
) -> dict:
    """Sample deterministic dev and final TransactionID lists and write to evals/."""
    artifact = joblib.load(model_path)
    t_low = float(artifact["t_low"])

    # Dev set: 10 flagged (score >= t_low) validation cases
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    val_scores = _score_split(val_df, artifact)
    val_flagged = val_df.loc[val_scores >= t_low, ["TransactionID"]].reset_index(drop=True)
    dev_sample = val_flagged.sample(n=10, random_state=seed)
    dev_ids = sorted(int(x) for x in dev_sample["TransactionID"].tolist())

    # Final set: 200 flagged (score >= t_low) test cases, 100 fraud and 100 legit
    # Note: do NOT print or inspect individual final cases.
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    test_scores = _score_split(test_df, artifact)
    test_flagged = test_df.loc[test_scores >= t_low, ["TransactionID", "isFraud"]].reset_index(
        drop=True
    )
    fraud_pool = test_flagged.loc[test_flagged["isFraud"] == 1]
    legit_pool = test_flagged.loc[test_flagged["isFraud"] == 0]
    if len(fraud_pool) < 100 or len(legit_pool) < 100:
        raise ValueError(
            f"Not enough flagged test cases: fraud={len(fraud_pool)}, legit={len(legit_pool)}"
        )
    final_fraud = fraud_pool.sample(n=100, random_state=seed)
    final_legit = legit_pool.sample(n=100, random_state=seed)
    final_ids = sorted(
        int(x) for x in pd.concat([final_fraud, final_legit])["TransactionID"].tolist()
    )

    evals_dir.mkdir(parents=True, exist_ok=True)
    dev_path = evals_dir / "dev_ids.json"
    final_path = evals_dir / "final_ids.json"

    dev_path.write_text(
        json.dumps(
            {
                "split": "val",
                "seed": seed,
                "t_low": round(t_low, 6),
                "count": len(dev_ids),
                "transaction_ids": dev_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    final_path.write_text(
        json.dumps(
            {
                "split": "test",
                "seed": seed,
                "t_low": round(t_low, 6),
                "count": len(final_ids),
                "stratification": {"fraud": 100, "legit": 100},
                "transaction_ids": final_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "dev_path": str(dev_path),
        "dev_count": len(dev_ids),
        "final_path": str(final_path),
        "final_count": len(final_ids),
    }


if __name__ == "__main__":
    print(json.dumps(create_eval_sets(), indent=2))
