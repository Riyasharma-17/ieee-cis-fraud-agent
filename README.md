# IEEE-CIS Fraud Investigation Agent

An experimental fraud investigation system that takes a flagged transaction and outputs a decision (`approve`, `human_review`, or `block`) backed by structured evidence.

## Research Question

Does graph context improve the agent's fraud investigation decisions?

We will compare three setups under strict temporal/causal constraints (no future information leakage):
1. **Model score only** — LightGBM baseline decisioning
2. **Agent without graph** — LangGraph investigation agent using transaction/entity history only
3. **Agent with graph** — LangGraph investigation agent with NetworkX entity-transaction graph context

## Stack

- Python, pandas, scikit-learn, LightGBM
- NetworkX, LangGraph, Pydantic
- pytest, python-dotenv

## Repository Structure

- `data/` — Raw and processed datasets (git-ignored)
- `src/` — Source modules (data loading, baseline model, graph builder, agent, schemas)
- `tests/` — Unit and leakage/temporal-cutoff tests (`pytest`)
- `evals/` — Evaluation scripts and comparison benchmarks
- `results/` — Saved metrics, artifacts, and experiment outputs

## Setup

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
cp .env.example .env
# Add your LLM API key to .env
```

## Project Rules

1. Never invent data, metrics, or results.
2. Strict temporal/causal cutoff: nothing may use information from after the transaction being judged.
3. No API keys in code; store secrets in `.env` (git-ignored).
