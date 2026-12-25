# Fraud Investigation Agent (IEEE-CIS): Evaluating Causal Graph Context

## Research Question

When a transaction is flagged by a fraud scoring model, should an investigator rely solely on the model score, or add an LLM investigation agent—with or without historical link (graph) context?

This project runs a controlled **3-way comparison** on the exact same 200 flagged test transactions (**100 fraud, 100 legitimate**) from the **IEEE-CIS Fraud Detection** dataset:

1. **`model_only`**: LightGBM baseline score with validation-tuned thresholds (`t_low = 0.027656`, `t_high = 0.380369`). Blocks if `score > t_high`; otherwise routes to `human_review`.
2. **`agent_without_graph`**: LangGraph agent (`gemini-3.5-flash-lite`) with transaction lookup and baseline band tools, Pydantic output, and plain-Python guardrails. No graph tool.
3. **`agent_with_graph`**: Identical agent, prompt, risk policy, step limit (`6`), and guardrails, with one addition: `get_linked_transactions`, exposing strictly past, causally filtered ego-graph history.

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

## Leakage Controls & 30-Day Label Delay Assumption

- **Strict chronological split:** Data is split 70% train / 15% validation / 15% test, ordered strictly by `TransactionDT`. No random splitting and no Kaggle test labels are used.
- **Strictly causal graph features:** Ego-graph features are built using composite keys (`card1+card2+card5`, `card1+addr1`, `DeviceInfo+id_31`) exclusively over past transactions (`TransactionDT < target_TransactionDT`).
- **30-day label delay assumption:** Prior fraud labels (`isFraud`) are only visible if at least **30 days** have elapsed before the target transaction timestamp. This mirrors real-world chargeback and dispute reporting lag, preventing the agent from seeing future fraud confirmations that would not exist at decision time.
- **API error separation:** Transient API errors (`429`, timeout, `5xx`) are retried with backoff (`15s`, `30s`, `60s`) and left **pending** if unresolved. They are never falsified into `human_review` or cached as model decisions.
- **Frozen evaluation:** Code, prompt, policy (`data_policy/risk_policy.md`), thresholds, and model (`gemini-3.5-flash-lite`) were locked under git tag **`eval-freeze`** (`999552f`) before running the 200-case final evaluation.

---

## Results (Part 7B — 200 Flagged Test Cases)

- **Model:** `gemini-3.5-flash-lite`
- **Total flagged TEST rows:** `10,311` (fraud share: `0.2268`)
- **Bootstrap:** `2,000` paired resamples (`seed=42`)

### Claiming Graph Benefit (Strictly Per Paired 95% Bootstrap Intervals)

**Supported benefit — `block_or_review` (reducing false-positive human reviews)**

On the full 200-case set, `agent_with_graph` statistically reduced false-positive human reviews by:

- **FPR difference:** `-0.0710` `[-0.1273, -0.0217]`
- **Linked subset FPR difference:** `-0.0965` `[-0.1690, -0.0303]`
- **Reweighted precision difference:** `+0.0133` `[+0.0039, +0.0248]`

The graph-enabled agent approved **7 additional legitimate transactions with 0 fraud wrongly approved**.

**No supported benefit — `block` (auto-blocking)**

For auto-blocking, graph context was inconclusive or worse:

- **Reweighted block precision:** `-0.1335` `[-0.2701, +0.0000]`
- **FPR:** `+0.0404` `[-0.0000, +0.0891]`
- **Recall:** `-0.0406` `[-0.1031, +0.0206]`

All three intervals touch zero. Manual review also showed that 3 high-score fraud cases fell back to `human_review` due to `JSONDecodeError` formatting errors rather than graph logic.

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

| Metric | model_only | agent_without_graph | agent_with_graph |
|---|---:|---:|---:|
| Pos=Block Precision (Reweighted) | 0.5621 | 0.6174 | 0.4681 |
| Pos=Block Recall | 0.4861 | 0.4583 | 0.4167 |
| Pos=Block FPR | 0.1111 | 0.0833 | 0.1389 |
| Pos=B+R Precision (Reweighted) | 0.2268 | 0.2268 | 0.2453 |
| Pos=B+R Recall | 1.0000 | 1.0000 | 1.0000 |
| Pos=B+R FPR | 1.0000 | 1.0000 | 0.9028 |
| Approve | 0 | 0 | 7 |
| Review | 101 | 105 | 97 |
| Block | 43 | 39 | 40 |
| Fraud Approved | 0 | 0 | 0 |
| Avg Latency (ms) | — | 17,643 | 13,989 |
| Total Tokens | — | 256,913 | 306,365 |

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

---

## Error Analysis Summary (30 Sampled Cases)

Manual review of 30 final cases (`results/error_review_30.md`, `results/error_analysis.md`):

| Category | Cases | Percentage | Description |
|---|---:|---:|---|
| `[OK]` | 19 / 30 | 63.3% | Correct decisions, including clean legitimate approvals and high-confidence fraud escalation. |
| `[GUARDRAIL_FAIL]` | 9 / 30 | 30.0% | 8 `JSONDecodeError` errors (raw unescaped control characters / empty output) and 1 regex false positive extracting `5.0` from column name `card5`. |
| `[WRONG_LOGIC]` | 1 / 30 | 3.3% | Approved a legitimate case (`3576719`) without citing `total_linked_count >= 3`. |
| `[BAD_GRAPH_SIGNAL]` | 1 / 30 | 3.3% | Escalated a very low gray-zone legitimate score (`3559967`, `0.0299`) directly to `block` based on `known_fraud_count = 1`. |

Examples of reviewed cases:

- **Clean legitimate approvals:** `3503093`, `3546508`, `3494616`, `3492317`.
- **High-confidence fraud escalation:** `3530393` — score `0.241`, 18 known fraud links, 24-second burst.

---

## Limitations

- **Approximate identity:** IEEE-CIS has no true account/user ID. Composite keys (`card1+card2+card5`, `card1+addr1`, `DeviceInfo+id_31`) are noisy proxies that can merge distinct users or split one user across devices.
- **Single dataset:** Findings apply only to IEEE-CIS e-commerce transactions and may not generalize to banking, ACH, or other fraud domains.
- **Small sample:** 200 flagged test cases (100 fraud / 100 legitimate) produce wide bootstrap intervals on `block` metrics. Subtle effects cannot be separated from noise.
- **Fixed sampling defaults:** `gemini-3.5-flash-lite` ignores `temperature=0.0` and uses fixed provider sampling defaults, introducing variance and occasional malformed JSON control characters.
- **No Kaggle data committed:** Raw CSVs and derived dataset rows are excluded per competition rules.

---

## Run Steps

### 1. Run Unit & Guardrail Tests

```bash
.venv\Scripts\python.exe -m pytest -v
```

### 2. Reproduce Part 7B Metrics (Zero API Calls)

Uses the 400 cached agent results in `results/final_cache/`.

```bash
.venv\Scripts\python.exe src\evaluate.py
```

Outputs:

- `results/final/metrics.json`
- `results/final/table.md`

### 3. Re-export the 30-Case Manual Error Review Sample

```bash
.venv\Scripts\python.exe src\export_error_review.py
```

### 4. (Optional) Resume Live Final Run

Requires `GOOGLE_API_KEY` in `.env`. The evaluation is already complete at 400/400 cached cases.

```bash
.venv\Scripts\python.exe -c "from src.agent import run_final_alternating; run_final_alternating()"
```

---

## Reproducibility

The final evaluation is frozen under Git tag `eval-freeze` (`999552f`).

The evaluation uses cached agent outputs, allowing the reported metrics to be reproduced without additional API calls.

