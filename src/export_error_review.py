import json
import random
from pathlib import Path
import pandas as pd

CACHE_DIR = Path("results/final_cache")
OUT_PATH = Path("results/error_review_30.md")
MODEL = "gemini-3.5-flash-lite"


def load_cache(use_graph: bool) -> dict[int, dict]:
    path = CACHE_DIR / f"{MODEL}_graph-{use_graph}.jsonl"
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[int(row["transaction_id"])] = row
    return out


def main() -> None:
    no_graph = load_cache(False)
    with_graph = load_cache(True)
    test_df = pd.read_parquet("data/processed/test.parquet").set_index("TransactionID")

    ids = sorted(set(no_graph) & set(with_graph))
    changed = [
        tid for tid in ids
        if no_graph[tid].get("decision") != with_graph[tid].get("decision")
    ]
    unchanged = [tid for tid in ids if tid not in changed]

    rng = random.Random(42)
    rng.shuffle(changed)
    rng.shuffle(unchanged)

    picked = changed[:15]
    picked += unchanged[: 30 - len(picked)]
    rng.shuffle(picked)

    lines = [
        "# Manual Error Analysis — 30 Sampled Final Cases (`seed=42`)",
        "",
        f"Total picked: {len(picked)} ({sum(1 for t in picked if t in changed)} graph-changed).",
        "Mark each case with: `[OK]` / `[UNSUPPORTED_REASON]` / `[WRONG_LOGIC]` / `[GUARDRAIL_FAIL]` / `[BAD_GRAPH_SIGNAL]`.",
        "",
    ]

    for i, tid in enumerate(picked, 1):
        y = int(test_df.loc[tid, "isFraud"])
        ng = no_graph[tid]
        wg = with_graph[tid]
        tag = "GRAPH-CHANGED" if tid in changed else "UNCHANGED"
        lines += [
            f"## {i}. Transaction `{tid}` — True Label: `{'FRAUD (1)' if y == 1 else 'LEGIT (0)'}` — `{tag}`",
            f"- **Without graph**: `{ng.get('decision')}` (guardrail_ok={ng.get('guardrail_passed', 'n/a')})",
            f"  - Reasons: {ng.get('reasons', [])}",
            f"- **With graph**: `{wg.get('decision')}` (guardrail_ok={wg.get('guardrail_passed', 'n/a')})",
            f"  - Reasons: {wg.get('reasons', [])}",
            "- **Your mark**: `TODO`",
            "- **Notes**: ",
            "",
        ]

    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(picked)} cases to {OUT_PATH}")


if __name__ == "__main__":
    main()
