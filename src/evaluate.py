"""Part 7B: Offline evaluation comparing model_only, agent_without_graph, and agent_with_graph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.agent import InvestigationResult, _cache_file, MODEL_NAME
from src.baseline_model import MODEL_ARTIFACT_PATH, PROCESSED_DIR, prepare_lgbm_frame
from src.tools import get_linked_transactions

EVALS_DIR = Path("evals")
FINAL_CACHE_DIR = Path("results/final_cache")
OUT_DIR = Path("results/final")

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42

# Decision ordinality for "helped vs hurt" on fraud vs legit
# Higher index = stricter (block > human_review > approve)
STRICTNESS = {"approve": 0, "human_review": 1, "block": 2}


def _weighted_binary_metrics(
    y_true: np.ndarray,
    y_pred_pos: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    tp = float(np.sum(weights * ((y_true == 1) & (y_pred_pos == 1))))
    fp = float(np.sum(weights * ((y_true == 0) & (y_pred_pos == 1))))
    fn = float(np.sum(weights * ((y_true == 1) & (y_pred_pos == 0))))
    tn = float(np.sum(weights * ((y_true == 0) & (y_pred_pos == 0))))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
    }


def _make_weights(y_true: np.ndarray, target_fraud_share: float | None) -> np.ndarray:
    if target_fraud_share is None:
        return np.ones(len(y_true), dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    w = np.zeros(len(y_true), dtype=np.float64)
    if n_pos > 0:
        w[y_true == 1] = target_fraud_share / n_pos
    if n_neg > 0:
        w[y_true == 0] = (1.0 - target_fraud_share) / n_neg
    return w


def _evaluate_system(
    y_true: np.ndarray,
    decisions: list[str],
    target_fraud_share: float | None,
    results: list[InvestigationResult] | None = None,
) -> dict[str, Any]:
    dec_arr = np.array(decisions)
    weights = _make_weights(y_true, target_fraud_share)

    pos_block = (dec_arr == "block").astype(np.int8)
    pos_block_or_review = ((dec_arr == "block") | (dec_arr == "human_review")).astype(np.int8)

    m_block = _weighted_binary_metrics(y_true, pos_block, weights)
    m_br = _weighted_binary_metrics(y_true, pos_block_or_review, weights)

    counts = {
        "approve": int((dec_arr == "approve").sum()),
        "human_review": int((dec_arr == "human_review").sum()),
        "block": int((dec_arr == "block").sum()),
        "fraud_wrongly_approved": int(((y_true == 1) & (dec_arr == "approve")).sum()),
    }

    out: dict[str, Any] = {
        "counts": counts,
        "positive_block": {k: round(v, 4) for k, v in m_block.items()},
        "positive_block_or_review": {k: round(v, 4) for k, v in m_br.items()},
    }
    if results is not None:
        n = len(results) or 1
        out["guardrail_failures"] = sum(1 for r in results if not r.guardrail_passed)
        out["latency_ms"] = {
            "total": round(sum(r.latency_ms for r in results), 2),
            "avg": round(sum(r.latency_ms for r in results) / n, 2),
        }
        out["tokens"] = {
            "input": sum(r.input_tokens for r in results),
            "output": sum(r.output_tokens for r in results),
            "total": sum(r.total_tokens for r in results),
        }
    return out


def _paired_bootstrap_ci(
    y_true: np.ndarray,
    dec_a: list[str],
    dec_b: list[str],
    target_fraud_share: float | None,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute 95% bootstrap CIs for paired differences (A - B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    a_arr = np.array(dec_a)
    b_arr = np.array(dec_b)

    a_block = (a_arr == "block").astype(np.int8)
    b_block = (b_arr == "block").astype(np.int8)
    a_br = ((a_arr == "block") | (a_arr == "human_review")).astype(np.int8)
    b_br = ((b_arr == "block") | (b_arr == "human_review")).astype(np.int8)

    diffs: dict[str, list[float]] = {
        "block_precision": [],
        "block_recall": [],
        "block_fpr": [],
        "br_precision": [],
        "br_recall": [],
        "br_fpr": [],
    }

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        wb = _make_weights(yb, target_fraud_share)

        ma_bl = _weighted_binary_metrics(yb, a_block[idx], wb)
        mb_bl = _weighted_binary_metrics(yb, b_block[idx], wb)
        ma_br = _weighted_binary_metrics(yb, a_br[idx], wb)
        mb_br = _weighted_binary_metrics(yb, b_br[idx], wb)

        for k in ("precision", "recall", "fpr"):
            diffs[f"block_{k}"].append(ma_bl[k] - mb_bl[k])
            diffs[f"br_{k}"].append(ma_br[k] - mb_br[k])

    def _ci(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals)
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    return {
        "positive_block": {k: _ci(diffs[f"block_{k}"]) for k in ("precision", "recall", "fpr")},
        "positive_block_or_review": {
            k: _ci(diffs[f"br_{k}"]) for k in ("precision", "recall", "fpr")
        },
    }


def _decision_change_summary(
    y_true: np.ndarray,
    dec_no_graph: list[str],
    dec_with_graph: list[str],
) -> dict[str, Any]:
    changed = 0
    helped = 0
    hurt = 0
    transitions: dict[str, int] = {}

    for y, d0, d1 in zip(y_true.tolist(), dec_no_graph, dec_with_graph):
        if d0 == d1:
            continue
        changed += 1
        key = f"{'fraud' if y == 1 else 'legit'}:{d0}->{d1}"
        transitions[key] = transitions.get(key, 0) + 1
        s0, s1 = STRICTNESS[d0], STRICTNESS[d1]
        if y == 1:
            if s1 > s0:
                helped += 1
            else:
                hurt += 1
        else:
            if s1 < s0:
                helped += 1
            else:
                hurt += 1

    return {
        "changed_count": changed,
        "helped": helped,
        "hurt": hurt,
        "transitions": dict(sorted(transitions.items())),
    }


def _evaluate_subset(
    name: str,
    y_true: np.ndarray,
    dec_model: list[str],
    res_no_graph: list[InvestigationResult],
    res_with_graph: list[InvestigationResult],
    flagged_test_fraud_share: float,
) -> dict[str, Any]:
    dec_no_graph = [r.decision for r in res_no_graph]
    dec_with_graph = [r.decision for r in res_with_graph]

    def _run_mode(fraud_share: float | None) -> dict[str, Any]:
        return {
            "systems": {
                "model_only": _evaluate_system(y_true, dec_model, fraud_share, None),
                "agent_without_graph": _evaluate_system(
                    y_true, dec_no_graph, fraud_share, res_no_graph
                ),
                "agent_with_graph": _evaluate_system(
                    y_true, dec_with_graph, fraud_share, res_with_graph
                ),
            },
            "paired_bootstrap_diff_95ci": {
                "with_graph_minus_without_graph": _paired_bootstrap_ci(
                    y_true, dec_with_graph, dec_no_graph, fraud_share
                ),
                "with_graph_minus_model_only": _paired_bootstrap_ci(
                    y_true, dec_with_graph, dec_model, fraud_share
                ),
                "without_graph_minus_model_only": _paired_bootstrap_ci(
                    y_true, dec_no_graph, dec_model, fraud_share
                ),
            },
        }

    return {
        "subset": name,
        "n_cases": int(len(y_true)),
        "n_fraud": int((y_true == 1).sum()),
        "n_legit": int((y_true == 0).sum()),
        "sample_50_50": _run_mode(None),
        "reweighted_to_flagged_test": _run_mode(flagged_test_fraud_share),
        "graph_decision_changes": _decision_change_summary(y_true, dec_no_graph, dec_with_graph),
    }


def _format_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Part 7B Final Evaluation Report",
        "",
        f"- **Model**: `{report['model']}`",
        f"- **Total flagged TEST rows**: `{report['flagged_test_total']}`",
        f"- **Fraud share among all flagged TEST rows**: `{report['flagged_test_fraud_share']:.4f}`",
        f"- **Bootstrap**: `{BOOTSTRAP_SAMPLES}` resamples, `seed={BOOTSTRAP_SEED}`",
        "",
    ]

    for subset_key in ("all_200", "linked_subset"):
        sub = report[subset_key]
        lines.append(
            f"## Subset: `{sub['subset']}` (n={sub['n_cases']}, fraud={sub['n_fraud']}, legit={sub['n_legit']})"
        )
        lines.append("")
        ch = sub["graph_decision_changes"]
        lines.append(
            f"Graph changed decisions on **{ch['changed_count']}** cases: "
            f"**{ch['helped']} helped**, **{ch['hurt']} hurt**."
        )
        lines.append("")

        for mode_key, mode_label in (
            ("sample_50_50", "50/50 Sample (Unweighted)"),
            ("reweighted_to_flagged_test", f"Reweighted to Flagged Test ({report['flagged_test_fraud_share']:.4f} fraud)"),
        ):
            lines.append(f"### {mode_label}")
            lines.append("")
            lines.append(
                "| System | Pos=Block Prec | Pos=Block Rec | Pos=Block FPR | Pos=B+R Prec | Pos=B+R Rec | Pos=B+R FPR | Approve | Review | Block | Fraud Approved | Avg ms | Total Tok |"
            )
            lines.append(
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
            for sys_name in ("model_only", "agent_without_graph", "agent_with_graph"):
                s = sub[mode_key]["systems"][sys_name]
                pb = s["positive_block"]
                pr = s["positive_block_or_review"]
                c = s["counts"]
                avg_ms = f"{s['latency_ms']['avg']:.0f}" if "latency_ms" in s else "-"
                tot_tok = str(s["tokens"]["total"]) if "tokens" in s else "-"
                lines.append(
                    f"| `{sys_name}` | {pb['precision']:.4f} | {pb['recall']:.4f} | {pb['fpr']:.4f} "
                    f"| {pr['precision']:.4f} | {pr['recall']:.4f} | {pr['fpr']:.4f} "
                    f"| {c['approve']} | {c['human_review']} | {c['block']} | {c['fraud_wrongly_approved']} "
                    f"| {avg_ms} | {tot_tok} |"
                )
            lines.append("")

            lines.append("**95% Bootstrap Paired Differences (`with_graph - without_graph`)**:")
            d = sub[mode_key]["paired_bootstrap_diff_95ci"]["with_graph_minus_without_graph"]
            lines.append(
                f"- Pos=`block`: prec `{d['positive_block']['precision']['mean']:+.4f}` "
                f"[{d['positive_block']['precision']['ci95_low']:+.4f}, {d['positive_block']['precision']['ci95_high']:+.4f}], "
                f"rec `{d['positive_block']['recall']['mean']:+.4f}` "
                f"[{d['positive_block']['recall']['ci95_low']:+.4f}, {d['positive_block']['recall']['ci95_high']:+.4f}], "
                f"fpr `{d['positive_block']['fpr']['mean']:+.4f}` "
                f"[{d['positive_block']['fpr']['ci95_low']:+.4f}, {d['positive_block']['fpr']['ci95_high']:+.4f}]"
            )
            lines.append(
                f"- Pos=`block_or_review`: prec `{d['positive_block_or_review']['precision']['mean']:+.4f}` "
                f"[{d['positive_block_or_review']['precision']['ci95_low']:+.4f}, {d['positive_block_or_review']['precision']['ci95_high']:+.4f}], "
                f"rec `{d['positive_block_or_review']['recall']['mean']:+.4f}` "
                f"[{d['positive_block_or_review']['recall']['ci95_low']:+.4f}, {d['positive_block_or_review']['recall']['ci95_high']:+.4f}], "
                f"fpr `{d['positive_block_or_review']['fpr']['mean']:+.4f}` "
                f"[{d['positive_block_or_review']['fpr']['ci95_low']:+.4f}, {d['positive_block_or_review']['fpr']['ci95_high']:+.4f}]"
            )
            lines.append("")

    return "\n".join(lines)


def run_evaluation(
    processed_dir: Path = PROCESSED_DIR,
    model_path: Path = MODEL_ARTIFACT_PATH,
    evals_dir: Path = EVALS_DIR,
    cache_dir: Path = FINAL_CACHE_DIR,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    final_ids: list[int] = [
        int(x)
        for x in json.loads((evals_dir / "final_ids.json").read_text(encoding="utf-8"))[
            "transaction_ids"
        ]
    ]

    def _load_jsonl_map(path: Path) -> dict[int, InvestigationResult]:
        out: dict[int, InvestigationResult] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = InvestigationResult.model_validate_json(line)
            out[r.transaction_id] = r
        return out

    map_false = _load_jsonl_map(_cache_file(MODEL_NAME, False, cache_dir))
    map_true = _load_jsonl_map(_cache_file(MODEL_NAME, True, cache_dir))

    missing_f = set(final_ids) - set(map_false)
    missing_t = set(final_ids) - set(map_true)
    if missing_f or missing_t:
        raise RuntimeError(
            f"Incomplete cache: missing_without_graph={len(missing_f)}, missing_with_graph={len(missing_t)}"
        )

    res_no_graph = [map_false[tid] for tid in final_ids]
    res_with_graph = [map_true[tid] for tid in final_ids]

    # Score full test split to get true flagged-test fraud share
    artifact = joblib.load(model_path)
    t_low = float(artifact["t_low"])
    t_high = float(artifact["t_high"])
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    X_test = prepare_lgbm_frame(
        artifact["preprocessor"],
        test_df[artifact["feature_cols"]],
        artifact["num_cols"],
        artifact["cat_cols"],
    )
    test_scores = artifact["model"].predict_proba(X_test)[:, 1]
    flagged_mask = test_scores >= t_low
    flagged_test_total = int(flagged_mask.sum())
    flagged_test_fraud_share = float(test_df.loc[flagged_mask, "isFraud"].mean())

    score_map = dict(zip(test_df["TransactionID"].astype(int).tolist(), test_scores.tolist()))
    label_map = dict(
        zip(test_df["TransactionID"].astype(int).tolist(), test_df["isFraud"].astype(int).tolist())
    )

    y_true = np.array([label_map[tid] for tid in final_ids], dtype=np.int8)
    dec_model = ["block" if score_map[tid] > t_high else "human_review" for tid in final_ids]
    has_links = np.array(
        [get_linked_transactions(tid).total_linked_count > 0 for tid in final_ids],
        dtype=bool,
    )

    linked_idx = np.where(has_links)[0]
    report = {
        "model": MODEL_NAME,
        "t_low": round(t_low, 6),
        "t_high": round(t_high, 6),
        "flagged_test_total": flagged_test_total,
        "flagged_test_fraud_share": round(flagged_test_fraud_share, 6),
        "all_200": _evaluate_subset(
            "all_200",
            y_true,
            dec_model,
            res_no_graph,
            res_with_graph,
            flagged_test_fraud_share,
        ),
        "linked_subset": _evaluate_subset(
            "linked_subset",
            y_true[linked_idx],
            [dec_model[i] for i in linked_idx],
            [res_no_graph[i] for i in linked_idx],
            [res_with_graph[i] for i in linked_idx],
            flagged_test_fraud_share,
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "table.md").write_text(_format_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_evaluation()
    print((OUT_DIR / "table.md").read_text(encoding="utf-8"))
