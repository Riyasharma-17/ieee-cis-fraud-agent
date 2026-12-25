# Part 7B Final Evaluation Report

- **Model**: `gemini-3.5-flash-lite`
- **Total flagged TEST rows**: `10311`
- **Fraud share among all flagged TEST rows**: `0.2268`
- **Bootstrap**: `2000` resamples, `seed=42`

## Subset: `all_200` (n=200, fraud=100, legit=100)

Graph changed decisions on **23** cases: **11 helped**, **12 hurt**.

### 50/50 Sample (Unweighted)

| System | Pos=Block Prec | Pos=Block Rec | Pos=Block FPR | Pos=B+R Prec | Pos=B+R Rec | Pos=B+R FPR | Approve | Review | Block | Fraud Approved | Avg ms | Total Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `model_only` | 0.8393 | 0.4700 | 0.0900 | 0.5000 | 1.0000 | 1.0000 | 0 | 144 | 56 | 0 | - | - |
| `agent_without_graph` | 0.8654 | 0.4500 | 0.0700 | 0.5000 | 1.0000 | 1.0000 | 0 | 148 | 52 | 0 | 14351 | 358566 |
| `agent_with_graph` | 0.7885 | 0.4100 | 0.1100 | 0.5181 | 1.0000 | 0.9300 | 7 | 141 | 52 | 0 | 11423 | 418853 |

**95% Bootstrap Paired Differences (`with_graph - without_graph`)**:
- Pos=`block`: prec `-0.0777` [-0.1624, +0.0000], rec `-0.0406` [-0.1031, +0.0206], fpr `+0.0404` [+0.0000, +0.0891]
- Pos=`block_or_review`: prec `+0.0184` [+0.0055, +0.0338], rec `+0.0000` [+0.0000, +0.0000], fpr `-0.0710` [-0.1273, -0.0217]

### Reweighted to Flagged Test (0.2268 fraud)

| System | Pos=Block Prec | Pos=Block Rec | Pos=Block FPR | Pos=B+R Prec | Pos=B+R Rec | Pos=B+R FPR | Approve | Review | Block | Fraud Approved | Avg ms | Total Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `model_only` | 0.6051 | 0.4700 | 0.0900 | 0.2268 | 1.0000 | 1.0000 | 0 | 144 | 56 | 0 | - | - |
| `agent_without_graph` | 0.6535 | 0.4500 | 0.0700 | 0.2268 | 1.0000 | 1.0000 | 0 | 148 | 52 | 0 | 14351 | 358566 |
| `agent_with_graph` | 0.5224 | 0.4100 | 0.1100 | 0.2398 | 1.0000 | 0.9300 | 7 | 141 | 52 | 0 | 11423 | 418853 |

**95% Bootstrap Paired Differences (`with_graph - without_graph`)**:
- Pos=`block`: prec `-0.1335` [-0.2701, +0.0000], rec `-0.0406` [-0.1031, +0.0206], fpr `+0.0404` [-0.0000, +0.0891]
- Pos=`block_or_review`: prec `+0.0133` [+0.0039, +0.0248], rec `+0.0000` [+0.0000, +0.0000], fpr `-0.0710` [-0.1273, -0.0217]

## Subset: `linked_subset` (n=144, fraud=72, legit=72)

Graph changed decisions on **22** cases: **11 helped**, **11 hurt**.

### 50/50 Sample (Unweighted)

| System | Pos=Block Prec | Pos=Block Rec | Pos=Block FPR | Pos=B+R Prec | Pos=B+R Rec | Pos=B+R FPR | Approve | Review | Block | Fraud Approved | Avg ms | Total Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `model_only` | 0.8140 | 0.4861 | 0.1111 | 0.5000 | 1.0000 | 1.0000 | 0 | 101 | 43 | 0 | - | - |
| `agent_without_graph` | 0.8462 | 0.4583 | 0.0833 | 0.5000 | 1.0000 | 1.0000 | 0 | 105 | 39 | 0 | 17643 | 256913 |
| `agent_with_graph` | 0.7500 | 0.4167 | 0.1389 | 0.5255 | 1.0000 | 0.9028 | 7 | 97 | 40 | 0 | 13989 | 306365 |

**95% Bootstrap Paired Differences (`with_graph - without_graph`)**:
- Pos=`block`: prec `-0.0973` [-0.2032, +0.0000], rec `-0.0421` [-0.1250, +0.0411], fpr `+0.0559` [+0.0000, +0.1231]
- Pos=`block_or_review`: prec `+0.0254` [+0.0076, +0.0461], rec `+0.0000` [+0.0000, +0.0000], fpr `-0.0965` [-0.1690, -0.0303]

### Reweighted to Flagged Test (0.2268 fraud)

| System | Pos=Block Prec | Pos=Block Rec | Pos=Block FPR | Pos=B+R Prec | Pos=B+R Rec | Pos=B+R FPR | Approve | Review | Block | Fraud Approved | Avg ms | Total Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `model_only` | 0.5621 | 0.4861 | 0.1111 | 0.2268 | 1.0000 | 1.0000 | 0 | 101 | 43 | 0 | - | - |
| `agent_without_graph` | 0.6174 | 0.4583 | 0.0833 | 0.2268 | 1.0000 | 1.0000 | 0 | 105 | 39 | 0 | 17643 | 256913 |
| `agent_with_graph` | 0.4681 | 0.4167 | 0.1389 | 0.2453 | 1.0000 | 0.9028 | 7 | 97 | 40 | 0 | 13989 | 306365 |

**95% Bootstrap Paired Differences (`with_graph - without_graph`)**:
- Pos=`block`: prec `-0.1523` [-0.3204, +0.0000], rec `-0.0421` [-0.1250, +0.0411], fpr `+0.0559` [+0.0000, +0.1231]
- Pos=`block_or_review`: prec `+0.0185` [+0.0054, +0.0341], rec `+0.0000` [+0.0000, +0.0000], fpr `-0.0965` [-0.1690, -0.0303]
