# Comparative Research of Offline, Online, and Cascading Routing Approaches as a Mechanism for the Dynamic Distillation of Knowledge between LLMs

## Overview

This project investigates how to choose between a small model (student) and a more powerful but expensive model (teacher) for each query, given that the proportion of queries directed to the teacher must be limited by a budget (10, 20, 30, 50, and 80% of queries). Three decision-making approaches are compared: pre-generation, post-student response, and a combination of the two. Quality is evaluated by an automated judge. The primary metric is the gain over random mixing: how much higher the quality is compared to the straight line between “always student” and “always teacher” for the same proportion of teacher responses. In addition to quality, response time and the number of teacher tokens are also measured.

## Models and Data

| Component | What is used |
|---|---|
| Student | Qwen3-1.7B |
| Teacher | Qwen3-32B (vLLM) |
| Teacher replacement | Qwen3.8-27b (vLLM), used for cost estimation and the online pilot |
| Judge | LLM judge, evaluates a pair of answers on a 1–5 scale in two orders; an independent judge, Qwen4-35B-A3B, was added in the pilot |
| Query embeddings | all-MiniLM-L6-v2 |
| External baseline | RouteLLM (pre-trained BERT router) |
| Data | OASST1, English queries, organized by dialogue trees |

Sample sizes (total rows, of which eligible rows are suitable for evaluation): train 19,349 (15,317), val 2,358 (1,847), test 2,492 (1,975). Eligible lines are those where the labels are reliable and at least one model provides an acceptable response. Response quality $q$ is a judge’s evaluation normalized to the range 0–1; the difference $(q_T - q_S)$ indicates how much better the teacher is than the student. On average, the teacher performs better on 83.7% of queries.

## Routing Policies

The approaches to sending a “teacher” request or providing a “student” response differ in terms of when and on what basis the decision is made.

Features (router inputs):

- B — 24 simple features of the query and dialogue history: length, text structure, and presence of history.
- E — query embedding, i.e., a numerical representation of its meaning.
- U — 11 features of the student’s uncertainty regarding the query itself: entropy, NLL, and perplexity.
- SGO — 15 features of the student’s confidence in their own response: length, token probability logarithm statistics, proportion of low-probability tokens, and features indicating a response cut-off based on length or an empty response.

Approaches:

- Direct — a decision made before generation based on query characteristics. The query is sent to the teacher if the router’s score exceeds the threshold. Variants: logistic regression (estimates the probability that the teacher is needed) and Ridge regression (predicts the teacher’s gain $(q_T - q_S)$); feature sets BE (text and embedding) and BEU (the same plus uncertainty). This results in four models: LR-BE, LR-BEU, Ridge-BE, and Ridge-BEU.
- Cascade — the student responds first, then the gate (a Ridge model based on query and SGO response features) predicts the teacher’s benefit and decides whether the teacher is needed. Cost-effective solutions reduce the number of teacher calls, but a student is always generated.
- Hybrid — a fixed pre-router (LR-BE) immediately sends a portion of the requests (about 10%) to the teacher without generating a student; the rest follow the cascade scheme.
- Options A and B for cascade and hybrid—mandatory escalation rule. In Option A, the request is forced to go to the teacher in the event of a student error, an empty response, insufficient confidence, or a response truncated due to a length limit; in Option B, the same applies, but without the length restriction.
- Controls: “always student” and “always teacher” (lower and upper bounds), as well as “cascade” as an architectural control for “hybrid.”
- External RouteLLM—a pre-trained BERT router that evaluates, based on the query text, the probability that a strong model is needed. The threshold is selected on the validation set to achieve the target proportion of “teacher” responses.

As a result, 37 frozen policies (20 direct, 8 hybrid, 9 cascade) and two controls are evaluated; thresholds are selected on the validation set before moving to the test set.

## What Each Policy Looks At

| Policy | What it considers | When it decides |
|---|---|---|
| Direct | Almost exclusively the embedding of the query; the text and uncertainty features of a student’s stable contribution do not provide any information (in Ridge-BEU, the uncertainty contribution is marginal) | Before generation |
| Cascade and hybrid (gate) | On the query embedding and on student response features: confidence, adjusted for response length; query text features do not provide input | After the student’s response |
| Variants A | Additionally on response length: exceeding the limit leads to forced escalation | After the student’s response |
| Hybrid, pre-router | Based on query embedding (like direct) | Before generation |
| RouteLLM | Based solely on query text (without dialogue history or student features) | Before generation |

## Repository Workflow

The test is run only after the policies have been frozen.

1. Data: OASST1 filtering, broken down by dialogue trees — `data/processed/`.
2. Generation of student and teacher responses — `data/generations/` (`configs/generation.yaml`, `configs/models.yaml`, `src/generation/`).
3. Request features (B, E, U) and answer features — `data/features/` (`configs/features.yaml`, `configs/answer_features.yaml`).
4. Two-level human labeling, with difficulty classes easy, medium, and hard — `data/labeled/weak_v1/` (`configs/weak_label_policy_v1.yaml`, `configs/labeling.yaml`).
5. Training routers and threshold tuning on the validation set — `artifacts/router/` (`scripts/train_router_v1.py`).
6. Canonical calculation of confidence features and verification of offline and online agreement — `artifacts/scoring_v3/`.
7. Freezing policies, thresholds, and evaluation rules — `artifacts/freeze/`.
8. One-time evaluation of frozen policies on the test set (offline replay) — `artifacts/test_replay/`.
9. Live run of the student side, measuring cost and latency (including with teacher replacement) — `artifacts/benchmark_v3/`.
10. External baselines (RouteLLM) — `scripts/baselines/`, `artifacts/baselines/`.
11. Analysis: explainability, sensitivity to truncation, evaluation without a judge, selection mechanism — `artifacts/explainability/`, `artifacts/analysis/`.

The URLs and model names for the teacher and judge are specified by environment variables (`TEACHER_URL`, `TEACHER_MODEL`, `JUDGE_URL`, `JUDGE_MODEL`). The `OPENAI_API_KEY` variable is used to import RouteLLM.

## Experiment Structure

| Experiment Group | Description | Summary of Results |
|---|---|---|
| Data and Label Preparation | Construct training sets, student and teacher responses, and quality labels from the judge | The teacher outperforms the model in 83.7% of queries (average difference 0.367); the teacher model was truncated due to a limit in 34.6% of eligible test requests |
| Training and Router Selection | Compare classifiers and regressors; select thresholds based on val-set budgets | 37 policies were selected; uncertainty features barely improve classifier quality |
| Feature Canonization and Parity | Correct the calculation of confidence features; ensure offline and online results match | After migration, the decisions of all 37 policies match exactly on 68,339 tests |
| One-Time Evaluation on the Test Set | Test frozen policies without retraining | All 37 policies outperform random mixing; maximum of about 0.037 with a teacher ratio of 0.5 |
| Router explainability | Determine which feature groups contribute to the performance gain | Direct routers work via embeddings; gate routers use embeddings and response confidence |
| Analysis of hybrid and cascade | Where and why the policies perform better, and which cases they miss | The advantage is mainly between complexity classes; hybrid and cascade are nearly equal in quality |
| Sensitivity to teacher truncation | Check how the teacher response length limit affects the results | Truncation underestimates the teacher’s advantage, but the policy order remains stable |
| Cost and latency | Measure student-side time and total latency at different teacher speeds | Direct is no slower than the mixing line; cascade and hybrid are 1.8–5 s slower |
| External baseline RouteLLM | Compare in terms of quality and latency | RouteLLM performs worse in terms of quality; its own latency is less than 0.6% |
| Evaluation without a judge | Check whether metrics with a reference answer can replace the judge | Metrics show weak agreement with the judge and cannot distinguish the router from a length-based heuristic |
| Live mode | Reproducibility and latency stability in real-world runs | Texts and solutions are 100% reproducible; speed varies by up to 1.55 times between processes |
| Online Quality Pilot | Compare the quality of live responses with replays using two judges | Quality is 0.012–0.018 lower than the replays; the order of policies is preserved |

## Key Results and Conclusions

- Trained routers outperform random mixing (maximum of about 0.037 with a teacher weight of 0.5), but this represents only 15–29% of the potential gain: the teacher significantly outperforms the student in almost all cases.
- The overall superiority of cascade and hybrid over direct has not been proven (only one out of 28 pairs was statistically significant). Hybrid and cascade differ in cost, not quality; hybrid is approximately 0.6 seconds faster.
- Direct routers rely almost entirely on the query embedding; gate additionally uses the student’s confidence in the answer. The performance gain arises mainly because difficult queries are more often assigned to the teacher.
- In terms of time, direct is no worse than the mixing line; cascade and hybrid are slower due to student generation. The reduction in teacher tokens (about 47% for direct_LR_BE at a ratio of 0.5) holds true at any teacher speed; the time gain depends on the teacher’s speed.
- RouteLLM yields a gain of no more than 0.0118; 19 out of 37 policies perform significantly better than it (11 after Bonferroni correction), and none perform worse. Differences in total latency at equal quality are determined by server load.
- Metrics without a judge do not replace the judge. Online quality on the pilot is 0.012–0.018 lower than replay, mainly due to truncated responses from the teacher replacement.
