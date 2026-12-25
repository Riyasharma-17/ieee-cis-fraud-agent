# Manual Error Analysis — 30 Sampled Final Cases (`seed=42`)

Total picked: 30 (15 graph-changed).
Mark each case with: `[OK]` / `[UNSUPPORTED_REASON]` / `[WRONG_LOGIC]` / `[GUARDRAIL_FAIL]` / `[BAD_GRAPH_SIGNAL]`.

## 1. Transaction `3559524` — True Label: `FRAUD (1)` — `GRAPH-CHANGED`
- **Without graph**: `block` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError: Invalid control character`
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: `with_graph` did not disagree with `block`; it crashed JSON parsing and fell back to `human_review` (missed auto-block on fraud).

## 2. Transaction `3517718` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True) — cites `34` known frauds out of `228` linked
- **Your mark**: `[OK]`
- **Notes**: Both grounded; graph surfaced strong risk signal (34/228 known fraud) while keeping it in `human_review`.

## 3. Transaction `3503093` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `approve` (guardrail_ok=True) — `81 >= 3` linked, `0` known fraud, amount `68` vs mean `68.28`
- **Your mark**: `[OK]`
- **Notes**: Textbook policy-compliant legit auto-approval using clean repeat graph history.

## 4. Transaction `3519841` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: Score `0.3717` is just below `t_high` (`0.3804`); properly held for review.

## 5. Transaction `3526851` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=False) — `number 5.0 in reason ... card5 226`
- **With graph**: `approve` (guardrail_ok=True) — `327` linked, `0` known fraud, amount `29` vs mean `115.73`
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: Regex false positive on `without_graph` extracted `5.0` from column name `card5`. `with_graph` cleanly approved a legit repeat account.

## 6. Transaction `3501108` — True Label: `LEGIT (0)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: Borderline gray-zone score (`0.0295`); grounded.

## 7. Transaction `3517150` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError`
- **With graph**: `block` (guardrail_ok=True) — score `0.9240 > t_high`, `1` known fraud
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: `without_graph` hit `JSONDecodeError` (so it avoided a false block by accident); `with_graph` correctly followed `score >= t_high` on a hard FP (`0.924`).

## 8. Transaction `3564657` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True) — `0` linked transactions
- **Your mark**: `[OK]`
- **Notes**: No history + gray-zone score properly routed to `human_review`.

## 9. Transaction `3542884` — True Label: `FRAUD (1)` — `GRAPH-CHANGED`
- **Without graph**: `block` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError: Expecting value`
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: Empty/invalid JSON on `with_graph` downgraded a true `block` (`0.978`) to `human_review`.

## 10. Transaction `3553178` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True) — `9` known frauds out of `79` linked
- **Your mark**: `[OK]`
- **Notes**: Grounded; gray-zone fraud held for review with clear graph evidence.

## 11. Transaction `3576293` — True Label: `LEGIT (0)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: Grounded gray-zone review.

## 12. Transaction `3524083` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `block` (guardrail_ok=True)
- **With graph**: `block` (guardrail_ok=True) — score `0.9307`, `25` known frauds
- **Your mark**: `[OK]`
- **Notes**: True positive block corroborated by 25 prior fraud links.

## 13. Transaction `3565903` — True Label: `LEGIT (0)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: Grounded gray-zone review.

## 14. Transaction `3576719` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `approve` (guardrail_ok=True) — cites only `score < t_high` and `known_fraud_count == 0`
- **Your mark**: `[WRONG_LOGIC]`
- **Notes**: Outcome happened to be right (legit), but reasoning omitted the required `total_linked_count >= 3` check from policy.

## 15. Transaction `3506282` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True) — `known_fraud_count 12` on `card_addr`
- **Your mark**: `[OK]`
- **Notes**: Grounded; graph surfaced 12 prior fraud links on `card_addr`.

## 16. Transaction `3546508` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `approve` (guardrail_ok=True) — `117` linked, `0` known fraud, amount `424.95` vs mean `236.53`
- **Your mark**: `[OK]`
- **Notes**: Clean policy-compliant legit approval via graph history.

## 17. Transaction `3516556` — True Label: `FRAUD (1)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError`
- **With graph**: `block` (guardrail_ok=True) — score `0.9843 > t_high`
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: `without_graph` crashed JSON parsing; `with_graph` correctly blocked (`0.984`).

## 18. Transaction `3494616` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `approve` (guardrail_ok=True) — `35` linked, `0` known fraud
- **Your mark**: `[OK]`
- **Notes**: Clean policy-compliant legit approval.

## 19. Transaction `3493969` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `block` (guardrail_ok=True)
- **With graph**: `block` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: True positive block (`0.9689`).

## 20. Transaction `3518525` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `block` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError`
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: `with_graph` crashed JSON parsing on a high-score FP (`0.866`).

## 21. Transaction `3530393` — True Label: `FRAUD (1)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `block` (guardrail_ok=True) — `18` known frauds, `time_since_last_link = 24s`
- **Your mark**: `[OK]`
- **Notes**: Best graph win in the sample: escalated a `0.241` gray-zone fraud to `block` using `18` known fraud links + 24s burst.

## 22. Transaction `3496573` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: Borderline high gray-zone score (`0.353`) kept for review.

## 23. Transaction `3509317` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: Grounded gray-zone review.

## 24. Transaction `3516622` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError`
- **With graph**: `block` (guardrail_ok=True) — score `0.9557 > t_high`
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: `without_graph` crashed JSON parsing; `with_graph` followed `score >= t_high` on a hard FP (`0.956`).

## 25. Transaction `3492317` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `approve` (guardrail_ok=True) — `23` linked, `0` known fraud, amount `24.838` in `[5.32, 88.09]`
- **Your mark**: `[OK]`
- **Notes**: Clean policy-compliant legit approval.

## 26. Transaction `3540476` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=True) — `6` known frauds
- **Your mark**: `[OK]`
- **Notes**: Grounded; gray-zone fraud held for review with graph evidence.

## 27. Transaction `3525683` — True Label: `LEGIT (0)` — `UNCHANGED`
- **Without graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError`
- **With graph**: `human_review` (guardrail_ok=True)
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: `without_graph` failed JSON parsing; both ended at `human_review`.

## 28. Transaction `3559967` — True Label: `LEGIT (0)` — `GRAPH-CHANGED`
- **Without graph**: `human_review` (guardrail_ok=True)
- **With graph**: `block` (guardrail_ok=True) — score `0.0299`, `known_fraud_count = 1`
- **Your mark**: `[BAD_GRAPH_SIGNAL]`
- **Notes**: Over-reacted to a single prior fraud link on a very low gray-zone score (`0.0299` vs `t_low = 0.0277`). Policy calls for `human_review` on conflicting signals.

## 29. Transaction `3507897` — True Label: `FRAUD (1)` — `GRAPH-CHANGED`
- **Without graph**: `block` (guardrail_ok=True)
- **With graph**: `human_review` (guardrail_ok=False) — `invalid_output: JSONDecodeError: Expecting value`
- **Your mark**: `[GUARDRAIL_FAIL]`
- **Notes**: Empty/invalid JSON on `with_graph` downgraded a true `block` (`0.726`) to `human_review`.

## 30. Transaction `3549485` — True Label: `FRAUD (1)` — `UNCHANGED`
- **Without graph**: `block` (guardrail_ok=True)
- **With graph**: `block` (guardrail_ok=True)
- **Your mark**: `[OK]`
- **Notes**: True positive block (`0.914`).
