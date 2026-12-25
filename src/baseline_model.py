"""Baseline fraud models (Logistic Regression & LightGBM), threshold tuning, and scoring."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

PROCESSED_DIR = Path("data/processed")
ARTIFACT_DIR = Path("results/baseline")
MODEL_ARTIFACT_PATH = ARTIFACT_DIR / "lgbm_baseline.joblib"
METRICS_PATH = ARTIFACT_DIR / "val_metrics.json"

EXCLUDED_COLS = {"TransactionID", "isFraud", "TransactionDT"}


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return (all_features, numeric_features, categorical_features) excluding ID/target/time."""
    feature_cols = [c for c in df.columns if c not in EXCLUDED_COLS]
    cat_cols = [
        c
        for c in feature_cols
        if pd.api.types.is_object_dtype(df[c])
        or pd.api.types.is_string_dtype(df[c])
        or isinstance(df[c].dtype, pd.CategoricalDtype)
    ]
    num_cols = [c for c in feature_cols if c not in set(cat_cols)]
    return feature_cols, num_cols, cat_cols


def build_lr_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    """Build Logistic Regression pipeline with train-only imputation, scaling, and bounded OHE."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=50,
                    max_categories=100,
                    sparse_output=True,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(
        max_iter=300,
        solver="lbfgs",
        C=0.5,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("clf", clf)])


def build_lgbm_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build train-only preprocessor for LightGBM (numeric pass-through + ordinal cats)."""
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "ord",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_lgbm_frame(
    preprocessor: ColumnTransformer,
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    """Transform features into a DataFrame with categorical columns cast to int32/category."""
    arr = preprocessor.transform(df)
    cols = num_cols + cat_cols
    out = pd.DataFrame(arr, columns=cols, index=df.index)
    for col in num_cols:
        out[col] = out[col].astype(np.float32)
    for col in cat_cols:
        out[col] = out[col].astype(np.int32).astype("category")
    return out


def evaluate_three_way(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    t_low: float,
    t_high: float,
) -> dict[str, Any]:
    """Compute PR-AUC and decision-tier metrics for approve / human_review / block."""
    if not (0.0 <= t_low < t_high <= 1.0):
        raise ValueError("Thresholds must satisfy 0 <= t_low < t_high <= 1")

    pr_auc = float(average_precision_score(y_true, y_prob))

    approve_mask = y_prob < t_low
    block_mask = y_prob >= t_high
    review_mask = (~approve_mask) & (~block_mask)
    flagged_mask = block_mask | review_mask

    total = len(y_true)
    total_fraud = int(y_true.sum())
    total_legit = int((y_true == 0).sum())

    # Block tier metrics (automated block decisions)
    block_tp = int(((y_true == 1) & block_mask).sum())
    block_fp = int(((y_true == 0) & block_mask).sum())
    block_precision = float(block_tp / block_mask.sum()) if block_mask.sum() > 0 else 0.0
    block_recall = float(block_tp / total_fraud) if total_fraud > 0 else 0.0
    false_block_rate = float(block_fp / total_legit) if total_legit > 0 else 0.0

    # Flagged (human_review + block) recall: fraud NOT auto-approved
    flagged_tp = int(((y_true == 1) & flagged_mask).sum())
    flagged_fp = int(((y_true == 0) & flagged_mask).sum())
    flagged_precision = float(flagged_tp / flagged_mask.sum()) if flagged_mask.sum() > 0 else 0.0
    flagged_recall = float(flagged_tp / total_fraud) if total_fraud > 0 else 0.0

    approve_fraud = int(((y_true == 1) & approve_mask).sum())
    approve_fraud_rate = (
        float(approve_fraud / approve_mask.sum()) if approve_mask.sum() > 0 else 0.0
    )

    return {
        "pr_auc": round(pr_auc, 6),
        "t_low": round(float(t_low), 6),
        "t_high": round(float(t_high), 6),
        "counts": {
            "total": total,
            "approve": int(approve_mask.sum()),
            "human_review": int(review_mask.sum()),
            "block": int(block_mask.sum()),
        },
        "rates": {
            "approve_pct": round(float(approve_mask.mean() * 100.0), 2),
            "human_review_pct": round(float(review_mask.mean() * 100.0), 2),
            "block_pct": round(float(block_mask.mean() * 100.0), 2),
        },
        "block_tier": {
            "precision": round(block_precision, 4),
            "recall": round(block_recall, 4),
            "false_block_rate": round(false_block_rate, 6),
            "true_positives": block_tp,
            "false_positives": block_fp,
        },
        "flagged_tier_block_plus_review": {
            "precision": round(flagged_precision, 4),
            "recall": round(flagged_recall, 4),
            "true_positives": flagged_tp,
            "false_positives": flagged_fp,
        },
        "approve_tier": {
            "missed_fraud_count": approve_fraud,
            "missed_fraud_rate": round(approve_fraud_rate, 6),
        },
    }


def select_validation_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_false_block_rate: float = 0.003,
    target_flagged_recall: float = 0.80,
) -> tuple[float, float]:
    """Select (t_low, t_high) on validation predictions.

    - t_high: lowest threshold whose false block rate <= max_false_block_rate (0.3% of legit tx).
    - t_low: highest threshold that still catches at least target_flagged_recall (80%) of fraud
      in (human_review + block).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds) == len(precision) - 1
    legit_total = float((y_true == 0).sum())
    fraud_total = float(y_true.sum())

    # Vectorized search over candidate thresholds from precision_recall_curve
    # Note: thresholds are sorted ascending
    t_high = float(thresholds[-1])
    for t in np.quantile(y_prob, np.linspace(0.85, 0.999, 300)):
        fpr = float(((y_true == 0) & (y_prob >= t)).sum()) / legit_total
        if fpr <= max_false_block_rate:
            t_high = float(t)
            break

    # Pick highest t_low with flagged recall >= target_flagged_recall
    valid_recalls = recall[:-1] >= target_flagged_recall
    if np.any(valid_recalls):
        t_low = float(thresholds[valid_recalls][-1])
    else:
        t_low = float(np.quantile(y_prob, 0.50))

    if t_low >= t_high:
        # Ensure non-empty review band if targets collide
        t_low = min(t_low, t_high * 0.5)

    return t_low, t_high


def train_and_evaluate(
    processed_dir: Path = PROCESSED_DIR,
    artifact_dir: Path = ARTIFACT_DIR,
) -> dict[str, Any]:
    """Train LR and LightGBM on train split, tune/evaluate on val split only, and save artifact."""
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    feature_cols, num_cols, cat_cols = get_feature_columns(train_df)
    y_train = train_df["isFraud"].to_numpy()
    y_val = val_df["isFraud"].to_numpy()

    # 1. Logistic Regression baseline (all preprocessing fit on train only)
    lr_pipe = build_lr_pipeline(num_cols, cat_cols)
    lr_pipe.fit(train_df[feature_cols], y_train)
    lr_val_prob = lr_pipe.predict_proba(val_df[feature_cols])[:, 1]
    lr_pr_auc = float(average_precision_score(y_val, lr_val_prob))

    # 2. LightGBM baseline (preprocessor fit on train only; early stopping on val)
    lgbm_prep = build_lgbm_preprocessor(num_cols, cat_cols)
    lgbm_prep.fit(train_df[feature_cols])
    X_train_lgb = prepare_lgbm_frame(lgbm_prep, train_df[feature_cols], num_cols, cat_cols)
    X_val_lgb = prepare_lgbm_frame(lgbm_prep, val_df[feature_cols], num_cols, cat_cols)

    # Tune two regularization/depth candidates on validation only
    candidates = [
        {"num_leaves": 64, "learning_rate": 0.05, "min_child_samples": 50, "colsample_bytree": 0.7},
        {"num_leaves": 128, "learning_rate": 0.03, "min_child_samples": 100, "colsample_bytree": 0.6},
    ]

    best_model = None
    best_val_prob = None
    best_pr_auc = -1.0
    best_params = None

    for params in candidates:
        model = lgb.LGBMClassifier(
            n_estimators=1500,
            subsample=0.8,
            subsample_freq=1,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        model.fit(
            X_train_lgb,
            y_train,
            eval_set=[(X_val_lgb, y_val)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        val_prob = model.predict_proba(X_val_lgb)[:, 1]
        pr_auc = float(average_precision_score(y_val, val_prob))
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_model = model
            best_val_prob = val_prob
            best_params = {**params, "best_iteration": int(model.best_iteration_)}

    assert best_model is not None and best_val_prob is not None

    t_low, t_high = select_validation_thresholds(y_val, best_val_prob)
    lgb_eval = evaluate_three_way(y_val, best_val_prob, t_low=t_low, t_high=t_high)
    lr_t_low, lr_t_high = select_validation_thresholds(y_val, lr_val_prob)
    lr_eval = evaluate_three_way(y_val, lr_val_prob, t_low=lr_t_low, t_high=lr_t_high)

    # Top 20 features by gain and split
    booster = best_model.booster_
    feat_names = X_train_lgb.columns.tolist()
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    imp_df = (
        pd.DataFrame({"feature": feat_names, "gain": gains, "split": splits})
        .sort_values("gain", ascending=False)
        .head(20)
    )
    top_20 = [
        {"feature": row.feature, "gain": round(float(row.gain), 2), "split": int(row.split)}
        for row in imp_df.itertuples(index=False)
    ]

    # Save LightGBM model + train-fitted preprocessor + metadata
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": best_model,
        "preprocessor": lgbm_prep,
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "t_low": t_low,
        "t_high": t_high,
        "best_params": best_params,
    }
    joblib.dump(artifact, artifact_dir / "lgbm_baseline.joblib")

    report = {
        "feature_count": len(feature_cols),
        "excluded_cols": sorted(EXCLUDED_COLS),
        "logistic_regression_val": lr_eval,
        "lightgbm_val": lgb_eval,
        "lightgbm_best_params": best_params,
        "top_20_features_by_gain": top_20,
    }
    (artifact_dir / "val_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


@lru_cache(maxsize=1)
def _load_artifact(model_path: str = str(MODEL_ARTIFACT_PATH)) -> dict[str, Any]:
    return joblib.load(model_path)


@lru_cache(maxsize=1)
def _load_transaction_index(processed_dir: str = str(PROCESSED_DIR)) -> pd.DataFrame:
    """Load TransactionID-indexed splits for lookup by score(transaction_id)."""
    base = Path(processed_dir)
    frames = []
    for name in ("train.parquet", "val.parquet", "test.parquet"):
        p = base / name
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(f"No parquet splits found in {processed_dir}")
    combined = pd.concat(frames, ignore_index=True).set_index("TransactionID")
    return combined


def score(
    transaction_id: int,
    df_row: pd.DataFrame | None = None,
    model_path: Path = MODEL_ARTIFACT_PATH,
) -> float:
    """Return the baseline LightGBM fraud probability score for a given TransactionID."""
    artifact = _load_artifact(str(model_path))
    if df_row is None:
        tx_index = _load_transaction_index(str(PROCESSED_DIR))
        if transaction_id not in tx_index.index:
            raise KeyError(f"TransactionID {transaction_id} not found in processed splits")
        row_df = tx_index.loc[[transaction_id], artifact["feature_cols"]]
    else:
        row_df = df_row[artifact["feature_cols"]]

    X = prepare_lgbm_frame(
        artifact["preprocessor"],
        row_df,
        artifact["num_cols"],
        artifact["cat_cols"],
    )
    prob = float(artifact["model"].predict_proba(X)[:, 1][0])
    return prob


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))
