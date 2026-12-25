"""Fake-LLM tests for LangGraph agent, tool ablation, and plain-Python guardrails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from src.agent import (
    MAX_STEPS,
    _cache_file,
    build_tools,
    investigate_transaction,
    run_batch,
)


class FailingAPILLM:
    """Fake LLM that raises a transient API error on every call."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0

    def bind_tools(self, tools: list[Any]) -> "FailingAPILLM":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls += 1
        raise self.exc


def test_transient_api_error_not_cached_and_leaves_pending(tmp_path: Path) -> None:
    tx_id = json.loads(Path("evals/dev_ids.json").read_text(encoding="utf-8"))["transaction_ids"][0]
    for err in (
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        TimeoutError("Request timed out"),
        RuntimeError("503 Service Unavailable"),
    ):
        fake = FailingAPILLM(err)
        results = run_batch(
            transaction_ids=[tx_id],
            use_graph=False,
            llm=fake,
            model_name="fake-api-err",
            cache_dir=tmp_path,
            backoff_seconds=(0.0, 0.0),
        )
        # Retried (1 initial + 2 backoff attempts = 3 calls), left pending, NOT cached
        assert fake.calls == 3
        assert results == []
        cpath = _cache_file("fake-api-err", False, tmp_path)
        assert not cpath.exists() or cpath.read_text(encoding="utf-8").strip() == ""


class FakeLLM:
    """Minimal fake chat model supporting bind_tools() and scripted AIMessage responses."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self.responses = list(responses)
        self.call_idx = 0
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools: list[Any]) -> "FakeLLM":
        self.bound_tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        idx = min(self.call_idx, len(self.responses) - 1)
        self.call_idx += 1
        return self.responses[idx]


def test_use_graph_flag_removes_only_linked_transactions_tool() -> None:
    tools_with = [t.name for t in build_tools(use_graph=True)]
    tools_without = [t.name for t in build_tools(use_graph=False)]

    assert set(tools_with) - set(tools_without) == {"get_linked_transactions"}
    assert set(tools_without) - set(tools_with) == set()


def test_valid_grounded_decision_passes_guardrail(tmp_path: Path) -> None:
    fake_tx = json.loads(Path("evals/dev_ids.json").read_text(encoding="utf-8"))["transaction_ids"][
        0
    ]
    from src.tools import get_model_score

    real_score = get_model_score(fake_tx)
    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_model_score",
                    "args": {"transaction_id": fake_tx},
                    "id": "call_1",
                }
            ],
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        ),
        AIMessage(
            content=json.dumps(
                {
                    "decision": real_score.baseline_band,
                    "reasons": [
                        f"Model score {real_score.score:.4f} vs threshold {real_score.t_high:.4f}"
                    ],
                    "evidence": [
                        {"tool": "get_model_score", "field": "score", "value": real_score.score},
                        {"tool": "get_model_score", "field": "t_high", "value": real_score.t_high},
                    ],
                }
            ),
            usage_metadata={"input_tokens": 150, "output_tokens": 50, "total_tokens": 200},
        ),
    ]
    res = investigate_transaction(
        transaction_id=fake_tx,
        llm=FakeLLM(responses),
        use_graph=False,
        model_name="fake-llm",
        cache_dir=tmp_path,
    )
    assert res.guardrail_passed is True
    assert res.decision == real_score.baseline_band
    assert res.failure_reason is None
    assert res.total_tokens == 320


def test_fabricated_evidence_value_forces_human_review(tmp_path: Path) -> None:
    tx_id = json.loads(Path("evals/dev_ids.json").read_text(encoding="utf-8"))["transaction_ids"][0]
    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_model_score", "args": {"transaction_id": tx_id}, "id": "call_1"}
            ],
        ),
        AIMessage(
            content=json.dumps(
                {
                    "decision": "block",
                    "reasons": ["High risk transaction"],
                    "evidence": [{"tool": "get_model_score", "field": "score", "value": 0.9999}],
                }
            )
        ),
    ]
    res = investigate_transaction(
        transaction_id=tx_id,
        llm=FakeLLM(responses),
        use_graph=False,
        model_name="fake-llm",
        cache_dir=tmp_path,
    )
    assert res.guardrail_passed is False
    assert res.decision == "human_review"
    assert res.failure_reason is not None and "does not match tool output" in res.failure_reason
    assert (tmp_path / "failures.log").exists()


def test_fabricated_number_in_reason_forces_human_review(tmp_path: Path) -> None:
    tx_id = json.loads(Path("evals/dev_ids.json").read_text(encoding="utf-8"))["transaction_ids"][0]
    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_model_score", "args": {"transaction_id": tx_id}, "id": "call_1"}
            ],
        ),
        AIMessage(
            content=json.dumps(
                {
                    "decision": "block",
                    "reasons": ["Transaction shows 42 suspicious signals"],
                    "evidence": [],
                }
            )
        ),
    ]
    res = investigate_transaction(
        transaction_id=tx_id,
        llm=FakeLLM(responses),
        use_graph=False,
        model_name="fake-llm",
        cache_dir=tmp_path,
    )
    assert res.guardrail_passed is False
    assert res.decision == "human_review"
    assert res.failure_reason is not None and "42" in res.failure_reason


def test_invalid_json_output_forces_human_review(tmp_path: Path) -> None:
    tx_id = json.loads(Path("evals/dev_ids.json").read_text(encoding="utf-8"))["transaction_ids"][0]
    responses = [AIMessage(content="not valid json at all")]
    res = investigate_transaction(
        transaction_id=tx_id,
        llm=FakeLLM(responses),
        use_graph=False,
        model_name="fake-llm",
        cache_dir=tmp_path,
    )
    assert res.guardrail_passed is False
    assert res.decision == "human_review"
    assert res.failure_reason is not None and "invalid_output" in res.failure_reason


def test_tool_error_forces_human_review(tmp_path: Path) -> None:
    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_transaction", "args": {"transaction_id": -999999}, "id": "call_1"}
            ],
        )
    ]
    res = investigate_transaction(
        transaction_id=-999999,
        llm=FakeLLM(responses),
        use_graph=False,
        model_name="fake-llm",
        cache_dir=tmp_path,
    )
    assert res.guardrail_passed is False
    assert res.decision == "human_review"
    assert res.failure_reason is not None and "tool_error" in res.failure_reason


def test_step_limit_exceeded_forces_human_review(tmp_path: Path) -> None:
    tx_id = json.loads(Path("evals/dev_ids.json").read_text(encoding="utf-8"))["transaction_ids"][0]
    responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_model_score",
                    "args": {"transaction_id": tx_id},
                    "id": f"call_loop_{i}",
                }
            ],
        )
        for i in range(MAX_STEPS + 2)
    ]
    res = investigate_transaction(
        transaction_id=tx_id,
        llm=FakeLLM(responses),
        use_graph=False,
        model_name="fake-llm",
        cache_dir=tmp_path,
    )
    assert res.guardrail_passed is False
    assert res.decision == "human_review"
    assert res.steps == MAX_STEPS
    assert res.failure_reason is not None and "step_limit_exceeded" in res.failure_reason
