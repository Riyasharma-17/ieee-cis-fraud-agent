# Fraud Investigation Risk Policy

This policy defines how the investigation agent decides between `approve`, `human_review`, and `block` for a flagged transaction. All decisions must be grounded strictly in observable transaction fields, the baseline LightGBM model score, and causal historical graph links (strictly earlier transactions, with fraud labels visible only after a 30-day delay).

## Decision Outcomes

- **`approve`**: Low risk. Allow the transaction to proceed without delay.
- **`human_review`**: Ambiguous or conflicting signals. Hold for a fraud analyst to inspect.
- **`block`**: High risk with strong supporting evidence. Decline the transaction immediately.

## Baseline Thresholds (Validation-Tuned)

- `t_low = 0.027656`: Scores below `t_low` default to `approve`.
- `t_high = 0.380369`: Scores at or above `t_high` default to `block`.
- Scores in `[t_low, t_high)` fall in the gray zone and require investigation.

## Investigation Guidelines

1. **Block (`block`)** when:
   - Model score is at or above `t_high` and no strong exonerating history contradicts it.
   - Model score is in the gray zone **and** graph context shows known prior fraud links (`known_fraud_count >= 1` outside the 30-day delay) combined with elevated transaction risk (e.g., unusual amount relative to linked history, rapid repeat link, or high score near `t_high`).
   - Multiple composite keys (`card_profile`, `card_addr`, `device_browser`) link to prior known-fraud transactions.

2. **Approve (`approve`)** when:
   - Model score is below `t_low` and there are no known-fraud links.
   - Model score is in the lower gray zone **and** the transaction has established linked history with zero known prior fraud (`total_linked_count >= 3` and `known_fraud_count == 0`), a consistent amount relative to past linked transactions, and no suspicious burst in activity.

3. **Human Review (`human_review`)** when:
   - Signals conflict (e.g., high model score with clean established history, or low/moderate model score with known-fraud links).
   - Model score is in the gray zone and there is insufficient historical context (`total_linked_count == 0` or key fields are missing).
   - Recent links exist within the 30-day label-delay window where fraud status is not yet observable.
   - Evidence is otherwise inconclusive or borderline.

## Data & Evidence Rules

- **Never use `isFraud` of the target transaction**; it is unavailable at decision time.
- **Respect the 30-day label delay**: links younger than 30 days are unconfirmed and must not be treated as confirmed fraud or confirmed legitimate.
- **Missing values do not imply safety or guilt**; missing fields simply cannot link.
- **No speculation on anonymized columns**: Vesta-engineered `V`, `C`, and `D` columns are anonymized numeric features. Do not invent business meanings for individual `V`, `C`, or `D` features when writing evidence.
- **Always cite concrete evidence**: reference the model score, threshold band, key readable fields (`TransactionAmt`, `ProductCD`, `card1`–`card6`, `addr1`/`addr2`, `P_emaildomain`/`R_emaildomain`, `DeviceType`/`DeviceInfo`, `id_31`), and causal graph counts/amounts when justifying a decision.
