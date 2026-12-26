"""LangGraph fraud investigation agent with strict plain-Python guardrails and caching."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, ValidationError

from src.tools import (
    get_linked_transactions,
    get_model_score,
    get_transaction,
    search_policy,
)

MODEL_NAME = "gemini-3.5-flash-lite"
TEMPERATURE = 0.0
MAX_STEPS = 6
CACHE_DIR = Path("results/agent_cache")
EVALS_DIR = Path("evals")

logger = logging.getLogger("fraud_agent")

SYSTEM_PROMPT = """You are a fraud investigation agent deciding between approve, human_review, and block for a flagged transaction.

Use the available tools to gather facts before deciding.
You must follow these strict rules:
1. Never invent numbers, fields, or meanings for anonymized V, C, or D columns.
2. Every evidence item must cite the exact tool name, field name, and value returned by that tool in this investigation.
3. Every number appearing in your reasons must match a number returned by a tool in this investigation.
4. Return ONLY a single valid JSON object (no markdown fences, no extra prose) matching:
{
  "decision": "approve" | "human_review" | "block",
  "reasons": ["short reason using only numbers from tool outputs"],
  "evidence": [{"tool": "tool_name", "field": "field_name", "value": <exact_value>}]
}
"""


class EvidenceItem(BaseModel):
    """Single grounded evidence citation pointing to a tool output."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    field: str
    value: Any


class AgentDecision(BaseModel):
    """Structured agent output validated by Pydantic."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "human_review", "block"]
    reasons: list[str]
    evidence: list[EvidenceItem]


class InvestigationResult(BaseModel):
    """Complete result record for one transaction investigation."""

    transaction_id: int
    use_graph: bool
    model: str
    decision: Literal["approve", "human_review", "block"]
    reasons: list[str]
    evidence: list[EvidenceItem]
    guardrail_passed: bool
    failure_reason: str | None = None
    steps: int
    tools_called: list[str]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached: bool = False


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    steps: int
    tool_outputs: dict[str, Any]
    tool_errors: list[str]
    tools_called: list[str]
    input_tokens: int
    output_tokens: int
    total_tokens: int


def build_tools(use_graph: bool) -> list[Any]:
    """Return LangChain tools; when use_graph=False, remove only get_linked_transactions."""

    @tool("get_transaction")
    def _get_transaction(transaction_id: int) -> dict[str, Any]:
        """Get readable transaction fields for a TransactionID (excludes isFraud)."""
        return get_transaction(int(transaction_id)).model_dump()

    @tool("get_model_score")
    def _get_model_score(transaction_id: int) -> dict[str, Any]:
        """Get baseline LightGBM fraud probability plus t_low and t_high thresholds."""
        return get_model_score(int(transaction_id)).model_dump()

    @tool("search_policy")
    def _search_policy(query: str) -> dict[str, Any]:
        """Search data_policy/risk_policy.md by keywords."""
        return search_policy(query).model_dump()

    tools = [_get_transaction, _get_model_score, _search_policy]

    if use_graph:

        @tool("get_linked_transactions")
        def _get_linked_transactions(transaction_id: int) -> dict[str, Any]:
            """Get strictly earlier linked-transaction graph summary (30-day label delay)."""
            return get_linked_transactions(int(transaction_id)).model_dump()

        tools.append(_get_linked_transactions)

    return tools


def _extract_numbers_from_text(text: str) -> list[float]:
    matches = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    nums: list[float] = []
    for m in matches:
        try:
            nums.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return nums


def _collect_all_numbers(obj: Any) -> list[float]:
    nums: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return nums
    if isinstance(obj, (int, float)):
        if math.isfinite(float(obj)):
            nums.append(float(obj))
    elif isinstance(obj, str):
        nums.extend(_extract_numbers_from_text(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.extend(_collect_all_numbers(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            nums.extend(_collect_all_numbers(item))
    return nums


def _lookup_field_values(obj: Any, field_path: str) -> list[Any]:
    """Look up a field path (supports dot notation or direct key match recursively)."""
    parts = field_path.split(".")
    curr = obj
    found = True
    for p in parts:
        if isinstance(curr, dict) and p in curr:
            curr = curr[p]
        else:
            found = False
            break
    if found:
        return [curr]

    # Fallback: recursive exact key search inside dict/list
    matches: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == field_path:
                matches.append(v)
            else:
                matches.extend(_lookup_field_values(v, field_path))
    elif isinstance(obj, list):
        for item in obj:
            matches.extend(_lookup_field_values(item, field_path))
    return matches


def _values_match(cited: Any, actual: Any) -> bool:
    if isinstance(cited, bool) or isinstance(actual, bool):
        return type(cited) is type(actual) and cited == actual
    if cited is None or actual is None:
        return cited is None and actual is None
    if isinstance(cited, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(cited), float(actual), rel_tol=1e-3, abs_tol=1e-4)
    if isinstance(cited, str) and isinstance(actual, str):
        return cited.strip() == actual.strip()
    return cited == actual


def _number_in_pool(num: float, pool: list[float]) -> bool:
    return any(math.isclose(num, p, rel_tol=1e-3, abs_tol=1e-4) for p in pool)


def verify_decision_against_tool_outputs(
    decision: AgentDecision,
    tool_outputs: dict[str, Any],
) -> tuple[bool, str | None]:
    """Plain-Python guardrail: verify all evidence items and numbers in reasons."""
    if not tool_outputs:
        return False, "guardrail_failed: no tool outputs recorded"

    if not decision.reasons or not any(r.strip() for r in decision.reasons):
        return False, "guardrail_failed: empty reasons"

    if not decision.evidence:
        return False, "guardrail_failed: empty evidence"

    # 1. Check every evidence item matches a tool output
    for ev in decision.evidence:
        if ev.tool not in tool_outputs:
            return False, f"guardrail_failed: evidence cites uncalled tool '{ev.tool}'"
        actual_values = _lookup_field_values(tool_outputs[ev.tool], ev.field)
        if not actual_values:
            return (
                False,
                f"guardrail_failed: field '{ev.field}' not found in output of '{ev.tool}'",
            )
        if not any(_values_match(ev.value, act) for act in actual_values):
            return (
                False,
                f"guardrail_failed: evidence value {ev.value!r} for {ev.tool}.{ev.field} "
                f"does not match tool output {actual_values!r}",
            )

    # 2. Check every number in reasons appears in some tool output
    allowed_numbers = _collect_all_numbers(tool_outputs)
    for reason in decision.reasons:
        for num in _extract_numbers_from_text(reason):
            if not _number_in_pool(num, allowed_numbers):
                return (
                    False,
                    f"guardrail_failed: number {num} in reason {reason!r} "
                    "does not match any tool output",
                )

    return True, None


def _parse_agent_decision(raw_content: Any) -> AgentDecision:
    """Parse AIMessage content into AgentDecision Pydantic model."""
    if isinstance(raw_content, list):
        # Some providers return content blocks like [{"type": "text", "text": "..."}]
        text_parts = []
        for block in raw_content:
            if isinstance(block, dict) and "text" in block:
                text_parts.append(str(block["text"]))
            else:
                text_parts.append(str(block))
        text = "\n".join(text_parts).strip()
    else:
        text = str(raw_content).strip()

    # Strip optional markdown code fences if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    data = json.loads(text)
    return AgentDecision.model_validate(data)


def _extract_usage(msg: BaseMessage) -> tuple[int, int, int]:
    meta = getattr(msg, "usage_metadata", None) or {}
    in_tok = int(meta.get("input_tokens", 0) or 0)
    out_tok = int(meta.get("output_tokens", 0) or 0)
    tot_tok = int(meta.get("total_tokens", in_tok + out_tok) or (in_tok + out_tok))
    return in_tok, out_tok, tot_tok


def build_agent_graph(llm: Any, use_graph: bool, max_steps: int = MAX_STEPS):
    """Build the LangGraph StateGraph for fraud investigation."""
    tools = build_tools(use_graph=use_graph)
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState) -> dict[str, Any]:
        response = llm_with_tools.invoke(state["messages"])
        in_tok, out_tok, tot_tok = _extract_usage(response)
        return {
            "messages": [response],
            "steps": state["steps"] + 1,
            "input_tokens": state["input_tokens"] + in_tok,
            "output_tokens": state["output_tokens"] + out_tok,
            "total_tokens": state["total_tokens"] + tot_tok,
        }

    def tool_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        tool_messages: list[ToolMessage] = []
        outputs = dict(state["tool_outputs"])
        errors = list(state["tool_errors"])
        called = list(state["tools_called"])

        for call in getattr(last, "tool_calls", []) or []:
            name = call["name"]
            args = call.get("args", {})
            call_id = call.get("id", name)
            called.append(name)

            if name not in tools_by_name:
                err = f"tool_error: disallowed or unknown tool '{name}'"
                errors.append(err)
                tool_messages.append(ToolMessage(content=err, tool_call_id=call_id))
                continue

            try:
                res = tools_by_name[name].invoke(args)
                outputs[name] = res
                tool_messages.append(
                    ToolMessage(content=json.dumps(res, default=str), tool_call_id=call_id)
                )
            except Exception as exc:
                err = f"tool_error: {name} raised {type(exc).__name__}: {exc}"
                errors.append(err)
                tool_messages.append(ToolMessage(content=err, tool_call_id=call_id))

        return {
            "messages": tool_messages,
            "tool_outputs": outputs,
            "tool_errors": errors,
            "tools_called": called,
        }

    def route_after_agent(state: AgentState) -> str:
        if state["tool_errors"]:
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            if state["steps"] >= max_steps:
                return END
            return "tools"
        return END

    def route_after_tools(state: AgentState) -> str:
        if state["tool_errors"]:
            return END
        if state["steps"] >= max_steps:
            return END
        return "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_conditional_edges("tools", route_after_tools, {"agent": "agent", END: END})
    return graph.compile()


def create_gemini_llm(model_name: str = MODEL_NAME, temperature: float = TEMPERATURE):
    """Create pinned Gemini LLM client with temperature 0 and no silent fallback."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY not found in environment/.env")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key,
        max_retries=1,
    )


class TransientAPIError(RuntimeError):
    """Raised on transient API failures (429, timeout, 5xx) so cases remain pending."""


def _is_transient_api_error(exc: Exception) -> bool:
    """Detect 429 rate-limit, timeout, and 5xx server/connection errors."""
    name = type(exc).__name__
    msg = str(exc)
    combined = f"{name}: {msg}".lower()
    markers = (
        "429",
        "resource_exhausted",
        "ratelimit",
        "rate limit",
        "timeout",
        "timed out",
        "connecterror",
        "500",
        "502",
        "503",
        "504",
        "internal server error",
        "service unavailable",
        "bad gateway",
        "gateway timeout",
        "servererror",
        "overloaded",
    )
    return any(m in combined for m in markers)


def _log_failure(tx_id: int, use_graph: bool, reason: str, cache_dir: Path = CACHE_DIR) -> None:
    logger.warning("tx=%s use_graph=%s fallback=human_review reason=%s", tx_id, use_graph, reason)
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = cache_dir / "failures.log"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} tx={tx_id} use_graph={use_graph} {reason}\n")


def investigate_transaction(
    transaction_id: int,
    llm: Any,
    use_graph: bool,
    model_name: str = MODEL_NAME,
    max_steps: int = MAX_STEPS,
    cache_dir: Path = CACHE_DIR,
) -> InvestigationResult:
    """Run one transaction through the LangGraph agent and apply strict guardrails."""
    app = build_agent_graph(llm=llm, use_graph=use_graph, max_steps=max_steps)
    initial_state: AgentState = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Investigate flagged TransactionID {int(transaction_id)}. "
                    "Use the available tools and return your final decision as JSON."
                )
            ),
        ],
        "steps": 0,
        "tool_outputs": {},
        "tool_errors": [],
        "tools_called": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }

    t0 = time.perf_counter()
    try:
        final_state = app.invoke(initial_state)
    except Exception as exc:
        if _is_transient_api_error(exc):
            reason = f"api_error: {type(exc).__name__}: {exc}"
            _log_failure(int(transaction_id), use_graph, reason, cache_dir)
            raise TransientAPIError(reason) from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reason = f"llm_error: {type(exc).__name__}: {exc}"
        _log_failure(int(transaction_id), use_graph, reason, cache_dir)
        return InvestigationResult(
            transaction_id=int(transaction_id),
            use_graph=use_graph,
            model=model_name,
            decision="human_review",
            reasons=[reason],
            evidence=[],
            guardrail_passed=False,
            failure_reason=reason,
            steps=0,
            tools_called=[],
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    last_msg = final_state["messages"][-1]
    base_kwargs = dict(
        transaction_id=int(transaction_id),
        use_graph=use_graph,
        model=model_name,
        steps=final_state["steps"],
        tools_called=final_state["tools_called"],
        latency_ms=latency_ms,
        input_tokens=final_state["input_tokens"],
        output_tokens=final_state["output_tokens"],
        total_tokens=final_state["total_tokens"],
    )

    if final_state["tool_errors"]:
        reason = "; ".join(final_state["tool_errors"])
        _log_failure(int(transaction_id), use_graph, reason, cache_dir)
        return InvestigationResult(
            decision="human_review",
            reasons=[reason],
            evidence=[],
            guardrail_passed=False,
            failure_reason=reason,
            **base_kwargs,
        )

    if getattr(last_msg, "tool_calls", None) and final_state["steps"] >= max_steps:
        reason = f"step_limit_exceeded: reached max_steps={max_steps}"
        _log_failure(int(transaction_id), use_graph, reason, cache_dir)
        return InvestigationResult(
            decision="human_review",
            reasons=[reason],
            evidence=[],
            guardrail_passed=False,
            failure_reason=reason,
            **base_kwargs,
        )

    try:
        parsed = _parse_agent_decision(last_msg.content)
    except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
        reason = f"invalid_output: {type(exc).__name__}: {exc}"
        _log_failure(int(transaction_id), use_graph, reason, cache_dir)
        return InvestigationResult(
            decision="human_review",
            reasons=[reason],
            evidence=[],
            guardrail_passed=False,
            failure_reason=reason,
            **base_kwargs,
        )

    passed, fail_reason = verify_decision_against_tool_outputs(
        parsed, final_state["tool_outputs"]
    )
    if not passed:
        assert fail_reason is not None
        _log_failure(int(transaction_id), use_graph, fail_reason, cache_dir)
        return InvestigationResult(
            decision="human_review",
            reasons=[fail_reason],
            evidence=parsed.evidence,
            guardrail_passed=False,
            failure_reason=fail_reason,
            **base_kwargs,
        )

    return InvestigationResult(
        decision=parsed.decision,
        reasons=parsed.reasons,
        evidence=parsed.evidence,
        guardrail_passed=True,
        failure_reason=None,
        **base_kwargs,
    )


def _cache_file(model_name: str, use_graph: bool, cache_dir: Path = CACHE_DIR) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)
    return cache_dir / f"{slug}_graph-{use_graph}.jsonl"


def _load_cache(cpath: Path) -> dict[int, InvestigationResult]:
    cached_results: dict[int, InvestigationResult] = {}
    if cpath.exists():
        for line in cpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = InvestigationResult.model_validate_json(line)
            item.cached = True
            cached_results[item.transaction_id] = item
    return cached_results


def _run_case_with_retry(
    transaction_id: int,
    use_graph: bool,
    llm: Any,
    model_name: str,
    cache_dir: Path,
    backoff_seconds: tuple[float, ...] = (15.0, 30.0, 60.0),
) -> tuple[InvestigationResult | None, int]:
    """Run one case with backoff on TransientAPIError. Returns (result_or_None, retry_count)."""
    retries = 0
    for attempt in range(len(backoff_seconds) + 1):
        try:
            res = investigate_transaction(
                transaction_id=transaction_id,
                llm=llm,
                use_graph=use_graph,
                model_name=model_name,
                cache_dir=cache_dir,
            )
            return res, retries
        except TransientAPIError as exc:
            if attempt >= len(backoff_seconds):
                logger.warning(
                    "tx=%s use_graph=%s left PENDING after %d retries: %s",
                    transaction_id,
                    use_graph,
                    retries,
                    exc,
                )
                return None, retries
            wait_s = backoff_seconds[attempt]
            retries += 1
            logger.warning(
                "Transient API error on tx=%s use_graph=%s (retry %d/%d); sleeping %.1fs",
                transaction_id,
                use_graph,
                retries,
                len(backoff_seconds),
                wait_s,
            )
            time.sleep(wait_s)
    return None, retries


def run_batch(
    transaction_ids: list[int],
    use_graph: bool,
    llm: Any | None = None,
    model_name: str = MODEL_NAME,
    cache_dir: Path = CACHE_DIR,
    delay_seconds: float = 0.0,
    backoff_seconds: tuple[float, ...] = (15.0, 30.0, 60.0),
) -> list[InvestigationResult]:
    """Run a resumable, cached batch of investigations.

    Transient API errors (429, timeout, 5xx) are retried with backoff; if still failing,
    the case is left pending (NOT cached and NOT turned into human_review).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = _cache_file(model_name, use_graph, cache_dir)
    cached_results = _load_cache(cpath)

    active_llm = llm
    results: list[InvestigationResult] = []
    for tx_id in transaction_ids:
        tx_int = int(tx_id)
        if tx_int in cached_results:
            results.append(cached_results[tx_int])
            continue

        if active_llm is None:
            active_llm = create_gemini_llm(model_name=model_name, temperature=TEMPERATURE)

        res, _ = _run_case_with_retry(
            transaction_id=tx_int,
            use_graph=use_graph,
            llm=active_llm,
            model_name=model_name,
            cache_dir=cache_dir,
            backoff_seconds=backoff_seconds,
        )
        if res is not None:
            with cpath.open("a", encoding="utf-8") as f:
                f.write(res.model_dump_json() + "\n")
            cached_results[tx_int] = res
            results.append(res)
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    return results


def run_final_alternating(
    final_ids_path: Path = EVALS_DIR / "final_ids.json",
    cache_dir: Path = Path("results/final_cache"),
    model_name: str = MODEL_NAME,
    delay_seconds: float = 8.5,
    backoff_seconds: tuple[float, ...] = (15.0, 30.0, 60.0),
) -> dict[str, Any]:
    """Run both agent versions on final_ids.json alternating per case.

    Reports counts of completed, pending errors, retries, and guardrail failures ONLY (no metrics).
    """
    data = json.loads(final_ids_path.read_text(encoding="utf-8"))
    tx_ids: list[int] = [int(x) for x in data["transaction_ids"]]

    cache_dir.mkdir(parents=True, exist_ok=True)
    path_false = _cache_file(model_name, False, cache_dir)
    path_true = _cache_file(model_name, True, cache_dir)
    cache_false = _load_cache(path_false)
    cache_true = _load_cache(path_true)

    llm = None
    total_retries = 0
    pending_errors = 0

    for tx_id in tx_ids:
        for use_graph, cache_map, cpath in (
            (False, cache_false, path_false),
            (True, cache_true, path_true),
        ):
            if tx_id in cache_map:
                continue
            if llm is None:
                llm = create_gemini_llm(model_name=model_name, temperature=TEMPERATURE)

            res, retries = _run_case_with_retry(
                transaction_id=tx_id,
                use_graph=use_graph,
                llm=llm,
                model_name=model_name,
                cache_dir=cache_dir,
                backoff_seconds=backoff_seconds,
            )
            total_retries += retries
            if res is None:
                pending_errors += 1
            else:
                with cpath.open("a", encoding="utf-8") as f:
                    f.write(res.model_dump_json() + "\n")
                cache_map[tx_id] = res

            if delay_seconds > 0:
                time.sleep(delay_seconds)

    gf_false = sum(1 for r in cache_false.values() if not r.guardrail_passed)
    gf_true = sum(1 for r in cache_true.values() if not r.guardrail_passed)
    return {
        "model": model_name,
        "target_cases": len(tx_ids),
        "target_total_results": len(tx_ids) * 2,
        "completed_without_graph": len(cache_false),
        "completed_with_graph": len(cache_true),
        "total_completed": len(cache_false) + len(cache_true),
        "pending_errors": pending_errors,
        "retries": total_retries,
        "guardrail_failures_without_graph": gf_false,
        "guardrail_failures_with_graph": gf_true,
    }


def summarize_results(results: list[InvestigationResult]) -> dict[str, Any]:
    counts = {"approve": 0, "human_review": 0, "block": 0}
    failures: list[dict[str, Any]] = []
    for r in results:
        counts[r.decision] += 1
        if not r.guardrail_passed:
            failures.append({"transaction_id": r.transaction_id, "reason": r.failure_reason})

    n = len(results) or 1
    return {
        "count": len(results),
        "use_graph": results[0].use_graph if results else None,
        "model": results[0].model if results else MODEL_NAME,
        "decisions": counts,
        "guardrail_pass_count": sum(1 for r in results if r.guardrail_passed),
        "failure_count": len(failures),
        "failures": failures,
        "latency_ms": {
            "total": round(sum(r.latency_ms for r in results), 2),
            "avg": round(sum(r.latency_ms for r in results) / n, 2),
        },
        "tokens": {
            "input": sum(r.input_tokens for r in results),
            "output": sum(r.output_tokens for r in results),
            "total": sum(r.total_tokens for r in results),
        },
    }


def run_dev() -> dict[str, Any]:
    """Run ONLY the dev set (10 flagged validation cases) for both use_graph=False and True."""
    dev_data = json.loads((EVALS_DIR / "dev_ids.json").read_text(encoding="utf-8"))
    dev_ids: list[int] = dev_data["transaction_ids"]

    llm = create_gemini_llm(model_name=MODEL_NAME, temperature=TEMPERATURE)
    res_no_graph = run_batch(
        dev_ids, use_graph=False, llm=llm, model_name=MODEL_NAME, delay_seconds=8.0
    )
    res_with_graph = run_batch(
        dev_ids, use_graph=True, llm=llm, model_name=MODEL_NAME, delay_seconds=8.0
    )

    report = {
        "dev_ids_count": len(dev_ids),
        "without_graph": summarize_results(res_no_graph),
        "with_graph": summarize_results(res_with_graph),
        "cases_without_graph": [r.model_dump() for r in res_no_graph],
        "cases_with_graph": [r.model_dump() for r in res_with_graph],
    }
    out_path = Path("results/dev_agent_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_dev()
    print(
        json.dumps(
            {
                "dev_ids_count": summary["dev_ids_count"],
                "without_graph": summary["without_graph"],
                "with_graph": summary["with_graph"],
            },
            indent=2,
        )
    )
