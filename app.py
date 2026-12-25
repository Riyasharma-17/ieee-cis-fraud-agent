import json
from pathlib import Path
import gradio as gr

CACHE_DIR = Path("results/final_cache")
MODEL = "gemini-3.5-flash-lite"


def load_cache(use_graph: bool) -> dict[int, dict]:
    path = CACHE_DIR / f"{MODEL}_graph-{use_graph}.jsonl"
    if not path.exists():
        return {}
    out: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[int(row["transaction_id"])] = row
    return out


NO_GRAPH = load_cache(False)
WITH_GRAPH = load_cache(True)
ALL_IDS = sorted(set(NO_GRAPH) & set(WITH_GRAPH))
CHANGED_IDS = [
    tid for tid in ALL_IDS
    if NO_GRAPH[tid].get("decision") != WITH_GRAPH[tid].get("decision")
]


def format_result(row: dict, label: str) -> str:
    if not row:
        return f"### {label}\nNo cached result found."
    decision = row.get("decision", "unknown")
    ok = row.get("guardrail_passed", "n/a")
    reasons = row.get("reasons", [])
    evidence = row.get("evidence", [])
    latency = row.get("latency_ms", "-")
    tokens = row.get("total_tokens", "-")

    lines = [
        f"### {label}",
        f"- **Decision**: `{decision}`",
        f"- **Guardrail Passed**: `{ok}`",
        f"- **Latency (ms)**: `{latency}` | **Tokens**: `{tokens}`",
        "- **Reasons**:",
    ]
    for r in reasons:
        lines.append(f"  - {r}")
    if evidence:
        lines.append("- **Evidence**:")
        for ev in evidence:
            if isinstance(ev, dict):
                lines.append(f"  - `{ev.get('tool')}` → `{ev.get('field')}` = `{ev.get('value')}`")
            else:
                lines.append(f"  - {ev}")
    return "\n".join(lines)


def inspect_case(tx_id_str: str) -> tuple[str, str, str]:
    if not ALL_IDS:
        msg = "No cached results found in `results/final_cache/`. Run locally with your cache present."
        return msg, msg, ""
    tid = int(tx_id_str)
    ng = NO_GRAPH[tid]
    wg = WITH_GRAPH[tid]
    status = (
        f"**Transaction `{tid}`** — Graph **CHANGED** decision (`{ng.get('decision')}` → `{wg.get('decision')}`)"
        if ng.get("decision") != wg.get("decision")
        else f"**Transaction `{tid}`** — Decision **UNCHANGED** (`{wg.get('decision')}`)"
    )
    return (
        status,
        format_result(ng, "Agent WITHOUT Graph"),
        format_result(wg, "Agent WITH Graph"),
    )


def filter_ids(only_changed: bool):
    choices = [str(t) for t in (CHANGED_IDS if only_changed else ALL_IDS)]
    return gr.Dropdown(choices=choices, value=choices[0] if choices else None)


with gr.Blocks(title="IEEE-CIS Fraud Investigation Agent (Cached Demo)") as demo:
    gr.Markdown(
        "# Fraud Investigation Agent — Offline Cached Demo\n"
        "Compares `agent_without_graph` vs. `agent_with_graph` on cached `eval-freeze` test cases. "
        "**No API key required** — reads strictly from local `results/final_cache/`."
    )
    with gr.Row():
        only_changed_cb = gr.Checkbox(label=f"Show only graph-changed cases ({len(CHANGED_IDS)})", value=True)
        default_choices = [str(t) for t in (CHANGED_IDS if CHANGED_IDS else ALL_IDS)]
        tx_dropdown = gr.Dropdown(
            choices=default_choices,
            value=default_choices[0] if default_choices else None,
            label="Select Transaction ID",
        )
    status_md = gr.Markdown()
    with gr.Row():
        no_graph_md = gr.Markdown()
        with_graph_md = gr.Markdown()

    only_changed_cb.change(filter_ids, inputs=only_changed_cb, outputs=tx_dropdown)
    tx_dropdown.change(inspect_case, inputs=tx_dropdown, outputs=[status_md, no_graph_md, with_graph_md])
    demo.load(inspect_case, inputs=tx_dropdown, outputs=[status_md, no_graph_md, with_graph_md])

if __name__ == "__main__":
    demo.launch()
