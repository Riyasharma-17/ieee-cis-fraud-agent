# Fraud Investigation Agent (IEEE-CIS): Evaluating Time-Safe Graph Context

## Research Question

When a transaction is flagged by a fraud scoring model, should an investigator rely solely on the model score, or add an LLM investigation agent—with or without historical link (graph) context?

This project runs a controlled **3-way comparison** on the same 200 flagged test transactions (**100 fraud, 100 legitimate**) from the **IEEE-CIS Fraud Detection** dataset:

1. **`model_only`**: LightGBM baseline score with validation-tuned thresholds (`t_low = 0.027656`, `t_high = 0.380369`). Blocks if `score > t_high`; otherwise routes to `human_review`.
2. **`agent_without_graph`**: LangGraph agent (`gemini-3.5-flash-lite`) with transaction lookup, model score, and policy search tools, Pydantic output, and plain-Python guardrails. No graph tool.
3. **`agent_with_graph`**: Identical agent, prompt, risk policy, step limit (`6`), and guardrails, with one addition: `get_linked_transactions`, exposing strictly past, time-safe ego-graph history.

---

## Architecture Diagram

```text
IEEE-CIS (train_transaction.csv + train_identity.csv, left join on TransactionID)
  |
  v
Chronological 70 / 15 / 15 split on TransactionDT (no random split)
  |
  +-- Train (70%) --> LightGBM Baseline
  |
  +-- Val (15%) ----> Tune t_low / t_high & 10-case dev set
  |                   (evals/dev_ids.json)
  |
  +-- Test (15%) ---> 200-case eval set
                      (evals/final_ids.json: 100 fraud / 100 legit)
                              |
                              v
                 Frozen at git tag `eval-freeze` (999552f)
                              |
              +---------------+---------------+
              |               |               |
              v               v               v
         model_only    agent_no_graph   agent_with_graph
                              |               |
                              +-------+-------+
                                      |
                                      v
                            Plain-Python Guardrail
                            - Verifies every evidence item
                              and number against tool outputs
                            - Invalid JSON / failed check
                              -> human_review
                            - API 429 / timeout / 5xx
                              -> retry and leave pending
```

---

## Leakage Controls & 30-Day Label Delay Assumption

- **Strict chronological split:** Data is split 70% train / 15% validation / 15% test, ordered strictly by `TransactionDT`. No random splitting and no Kaggle test labels are used.
- **Time-safe graph features:** Ego-graph features are built using composite keys (`card1+card2+card5`, `card1+addr1`, `DeviceInfo+id_31`) exclusively over past transactions (`TransactionDT < target_TransactionDT`).
- **30-day label delay assumption:** Prior fraud labels (`isFraud`) are only visible if at least **30 days** have elapsed before the target transaction timestamp. This mirrors real-world chargeback and dispute reporting lag.
- **API error separation:** Transient API errors (`429`, timeout, `5xx`) are retried with backoff (`15s`, `30s`, `60s`) and left **pending** if unresolved. They are never falsified into `human_review`.
- **Frozen evaluation:** Code, prompt, policy (`data_policy/risk_policy.md`), thresholds, and model (`gemini-3.5-flash-lite`) were locked under git tag **`eval-freeze`** (`999552f`) before running the 200-case final evaluation.

---

## Results (Part 7B — 200 Flagged Test Cases)

- **Model:** `gemini-3.5-flash-lite`
- **Total flagged TEST rows:** `10,311` (fraud share: `0.2268`)
- **Bootstrap:** `2,000` paired resamples (`seed=42`)
- **JSONDecodeError rate across all 400 runs:** `10 / 200` (5.0%) without graph, `12 / 200` (6.0%) with graph, **`22 / 400` (5.5%) overall**.

### Honest Interpretation & Structural Caveat

- **Structural asymmetry (design limitation):** Every evaluated test case scores at least `t_low`, and the policy only permits `approve` when there are `3+` linked transactions with `0` known fraud. Because only `agent_with_graph` can see linked transactions, `agent_without_graph` could structurally never approve.
- **Small clearance gain (`block_or_review`):** On the 200-case set, `agent_with_graph` approved **7 of 100 legitimate cases** (`0` fraud wrongly approved), reducing false-positive human reviews by **`-0.0710` `[-0.1273, -0.0217]`** (`-0.0965` `[-0.1690, -0.0303]` on `linked_subset`) and raising reweighted `block_or_review` precision by **`+0.0133` `[+0.0039, +0.0248]`**. The remaining 93 legitimate cases still went to review or block.
- **Auto-blocking (`block`) did not improve:** `agent_with_graph` achieved 50/50 block precision `0.7885` and recall `0.4100`, compared with `0.8393` and `0.4700` for `model_only` (no paired interval computed for `agent_with_graph` vs. `model_only`). Versus `agent_without_graph`, all `block` intervals touched zero:
  - Reweighted precision: `-0.1335` `[-0.2701, +0.0000]`
  - FPR: `+0.0404` `[-0.0000, +0.0891]`
  - Recall: `-0.0406` `[-0.1031, +0.0206]`

### All 200 Cases (`all_200`: 100 fraud, 100 legitimate)

Graph context changed decisions on **23 cases: 11 helped and 12 hurt**.

#### 50/50 Sample (Unweighted)

| Metric | model_only | agent_without_graph | agent_with_graph |
|---|---:|---:|---:|
| Pos=Block Precision | 0.8393 | 0.8654 | 0.7885 |
| Pos=Block Recall | 0.4700 | 0.4500 | 0.4100 |
| Pos=Block FPR | 0.0900 | 0.0700 | 0.1100 |
| Pos=B+R Precision | 0.5000 | 0.5000 | 0.5181 |
| Pos=B+R Recall | 1.0000 | 1.0000 | 1.0000 |
| Pos=B+R FPR | 1.0000 | 1.0000 | 0.9300 |
| Approve | 0 | 0 | 7 |
| Review | 144 | 148 | 141 |
| Block | 56 | 52 | 52 |
| Fraud Approved | 0 | 0 | 0 |
| Avg Latency (ms) | — | 14,351 | 11,423 |
| Total Tokens | — | 358,566 | 418,853 |

#### Reweighted to Flagged Test Prevalence (`0.2268` fraud)

| Metric | model_only | agent_without_graph | agent_with_graph |
|---|---:|---:|---:|
| Pos=Block Precision | 0.6051 | 0.6535 | 0.5224 |
| Pos=Block Recall | 0.4700 | 0.4500 | 0.4100 |
| Pos=Block FPR | 0.0900 | 0.0700 | 0.1100 |
| Pos=B+R Precision | 0.2268 | 0.2268 | 0.2398 |
| Pos=B+R Recall | 1.0000 | 1.0000 | 1.0000 |
| Pos=B+R FPR | 1.0000 | 1.0000 | 0.9300 |
| Approve | 0 | 0 | 7 |
| Review | 144 | 148 | 141 |
| Block | 56 | 52 | 52 |
| Fraud Approved | 0 | 0 | 0 |
| Avg Latency (ms) | — | 14,351 | 11,423 |
| Total Tokens | — | 358,566 | 418,853 |

#### 95% Bootstrap Paired Differences

`with_graph - without_graph`, `all_200`

- **Pos=`block` (50/50):**
  - Precision: `-0.0777` `[-0.1624, +0.0000]`
  - Recall: `-0.0406` `[-0.1031, +0.0206]`
  - FPR: `+0.0404` `[+0.0000, +0.0891]`

- **Pos=`block` (reweighted):**
  - Precision: `-0.1335` `[-0.2701, +0.0000]`
  - Recall: `-0.0406` `[-0.1031, +0.0206]`
  - FPR: `+0.0404` `[-0.0000, +0.0891]`

- **Pos=`block_or_review` (50/50):**
  - Precision: `+0.0184` `[+0.0055, +0.0338]`
  - Recall: `+0.0000` `[+0.0000, +0.0000]`
  - FPR: **`-0.0710` `[-0.1273, -0.0217]`**

- **Pos=`block_or_review` (reweighted):**
  - Precision: **`+0.0133` `[+0.0039, +0.0248]`**
  - Recall: `+0.0000` `[+0.0000, +0.0000]`
  - FPR: **`-0.0710` `[-0.1273, -0.0217]`**

### Linked Subset (`linked_subset`: 144 cases with ≥1 linked transaction)

Graph context changed decisions on **22 cases: 11 helped and 11 hurt**.

#### 95% Bootstrap Paired Differences

`with_graph - without_graph`, `linked_subset`, reweighted:

- **Pos=`block`:**
  - Precision: `-0.1523` `[-0.3204, +0.0000]`
  - Recall: `-0.0421` `[-0.1250, +0.0411]`
  - FPR: `+0.0559` `[+0.0000, +0.1231]`

- **Pos=`block_or_review`:**
  - Precision: **`+0.0185` `[+0.0054, +0.0341]`**
  - Recall: `+0.0000` `[+0.0000, +0.0000]`
  - FPR: **`-0.0965` `[-0.1690, -0.0303]`**

### Post-Hoc Rule-Only Baseline (Added After `eval-freeze`, Zero LLM Calls)

To check whether a simple rule could match the agent's approvals without an LLM:

- **Untuned gray-zone rule:** `score <= t_high` AND `total_linked_count >= 3` AND `known_fraud_count == 0`.
- On the same 200 test cases, the rule approved **40 transactions (33 legitimate, 7 fraud)**. This was too aggressive without a tighter `low_gray` cutoff.
- In comparison, `agent_with_graph` approved **7 legitimate transactions and 0 fraud**.
- A `low_gray` cutoff sweep script is available in `src/rule_baseline.py`. It currently falls back to `evals/dev_ids.json` because `val.parquet` does not store precomputed `model_score` values.

---

## Error Analysis Summary (30 Sampled Cases)

Manual review of 30 final cases weighted toward graph-changed decisions (`results/error_analysis.md`; raw case list `results/error_review_30.md` removed from git to avoid committing Kaggle transaction IDs, labels, and amounts):

| Category | Cases | Percentage | Description |
|---|---:|---:|---|
| `[OK]` | 19 / 30 | 63.3% | Grounded decisions, including legitimate approvals and high-confidence fraud escalation. |
| `[GUARDRAIL_FAIL]` | 9 / 30 | 30.0% | 8 `JSONDecodeError` errors (raw control characters / empty output) and 1 regex false positive extracting `5.0` from column name `card5`. |
| `[WRONG_LOGIC]` | 1 / 30 | 3.3% | Approved a legitimate case without citing `total_linked_count >= 3`. |
| `[BAD_GRAPH_SIGNAL]` | 1 / 30 | 3.3% | Escalated a low gray-zone legitimate score directly to `block` based on `known_fraud_count = 1`. |

**Overall JSONDecodeError rate across 400 runs:** `22 / 400` (5.5%).

---

## Post-`eval-freeze` Changes & Next Steps (v2)

- **Guardrail fix (applied after `eval-freeze`):** `verify_decision_against_tool_outputs` in `src/agent.py` now rejects empty `reasons` or empty `evidence` lists instead of passing silently. The `eval-freeze` tag (`999552f`) remains untouched.
- **Deferred to v2:** Fixing `JSONDecodeError` control-character escaping and the `card5` identifier regex false positive, tested on a fresh evaluation sample.

---

## Limitations

- **Approximate identity:** IEEE-CIS has no true account/user ID. Composite keys (`card1+card2+card5`, `card1+addr1`, `DeviceInfo+id_31`) are noisy proxies.
- **Single dataset:** Findings apply only to IEEE-CIS e-commerce transactions.
- **Small sample:** 200 flagged test cases (100 fraud / 100 legitimate) produce wide bootstrap intervals on `block` metrics.
- **Fixed sampling defaults:** `gemini-3.5-flash-lite` ignores `temperature=0.0` and uses provider defaults.
- **Reproducibility on a fresh clone:** `data/` and `results/final_cache/` are gitignored per Kaggle rules. A fresh clone cannot run `src/evaluate.py` or populate the Gradio demo without first downloading the dataset and regenerating local cache files. Aggregate results are committed in `results/final/table.md` and `results/final/metrics.json`.

---

## Install & Run Steps

### 1. Environment Setup

```bash
uv venv
uv pip install -r requirements.txt
```

### 2. Download Kaggle Data (Required for Full Pipeline)

Download `train_transaction.csv` and `train_identity.csv` from the **IEEE-CIS Fraud Detection** competition on Kaggle and place them in `data/raw/`.

### 3. Run Unit & Guardrail Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 4. Reproduce Part 7B Metrics (Requires Local `results/final_cache/`)

```powershell
.venv\Scripts\python.exe src\evaluate.py
```

### 5. Run Offline Cached Gradio Demo (Requires Local `results/final_cache/`)

```powershell
.venv\Scripts\python.exe app.py
```

### 6. (Optional) Resume Live Final Run

Requires `GOOGLE_API_KEY` in `.env`.

```powershell
.venv\Scripts\python.exe -c "from src.agent import run_final_alternating; run_final_alternating()"
```

---

## Reproducibility

- The final evaluation is frozen under Git tag `eval-freeze` (`999552f`).
- The aggregate results are committed in `results/final/table.md` and `results/final/metrics.json`.
- Raw Kaggle data and generated cache files are excluded from Git.
- Reproducing the full evaluation requires downloading the dataset and generating the local cache.

