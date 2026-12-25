# Error Analysis — 30 Sampled Final Cases (`seed=42`)

Sample: 30 transactions from `evals/final_ids.json` (15 graph-changed, 15 unchanged).
Summary of manual marks:
- **`[OK]`**: 19 / 30 (63.3%)
- **`[GUARDRAIL_FAIL]`**: 9 / 30 (30.0%)
- **`[WRONG_LOGIC]`**: 1 / 30 (3.3%)
- **`[BAD_GRAPH_SIGNAL]`**: 1 / 30 (3.3%)

## 1. JSON Parsing & Format Failures (`8` cases)
- **Transactions**: `3559524`, `3517150`, `3542884`, `3516556`, `3518525`, `3516622`, `3525683`, `3507897`
- **Root cause**: `gemini-3.5-flash-lite` occasionally emitted raw unescaped control characters inside JSON strings or empty responses, triggering `JSONDecodeError`. The guardrail safely fell back to `human_review`.
- **Impact on Part 7B**: On `3559524` (0.799), `3542884` (0.978), and `3507897` (0.726), the `with_graph` agent did not intentionally overturn `block`—it crashed JSON parsing and fell back to `human_review`, adding noise to `with_graph` block recall/precision.

## 2. Numeric Regex False Positive (`1` case)
- **Transaction**: `3526851` (LEGIT, `without_graph`)
- **Root cause**: The plain-Python number extractor pulled `5.0` from the column name `card5 226` and failed to match it against tool output values.
- **Fix for v2**: Ignore digits embedded in identifier tokens (`[a-zA-Z_]+\d+`).

## 3. Incomplete Policy Reasoning (`1` case)
- **Transaction**: `3576719` (LEGIT, `with_graph`)
- **Root cause**: Agent approved using `score < t_high` and `known_fraud_count == 0`, omitting the required `total_linked_count >= 3` check. Outcome was right (legit), but reasoning skipped a policy condition.

## 4. Over-Reacting to a Single Prior Fraud Link (`1` case)
- **Transaction**: `3559967` (LEGIT, `with_graph`)
- **Root cause**: With a very low gray-zone score (`0.0299` vs `t_low = 0.0277`) and `known_fraud_count = 1`, the agent escalated straight to `block` instead of `human_review` (policy requires `human_review` on conflicting signals).

## 5. Positive Graph Highlights (`[OK]` subset)
- **Legit auto-approvals**: `3503093`, `3546508`, `3494616`, `3492317` (plus `3526851` on `with_graph`) — clean repeat histories (`23–327` linked, `0` known fraud) cleared unnecessary human reviews with `0` fraud wrongly approved across all 200 cases.
- **High-confidence fraud escalation**: `3530393` (FRAUD, score `0.241`) escalated from `human_review` to `block` using `18` known fraud links and `time_since_last_link = 24s`.
