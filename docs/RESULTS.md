# Results and interpretation

The completed run evaluates 100 fixed questions from each test dataset, three seeds per question, and four methods. These are subset results, not scores on the full benchmarks. All 2,400 main outputs were graded successfully. The [CSV table](../results/main_results.csv), [full report](../analysis_results_20261127/analysis/report.json), and [supplemental metrics](../analysis_results_20261127/analysis/supplemental_metrics.json) contain the numerical records.

## R compared with ordinary sampling

| Metric | GSM8K subset | MATH-500 subset |
|---|---:|---:|
| Accuracy difference, percentage points | -0.67 | -0.33 |
| Paired 95% interval, percentage points | [-1.67, 0.00] | [-1.33, +0.67] |
| Mean output-length change | +3.90% | +5.02% |
| Paired 95% interval for length change | [-0.34%, +8.20%] | [-0.14%, +10.95%] |
| Dense-matmul FLOPs change | +27.75% | +43.52% |
| Exploratory 95% interval for FLOPs change | [+20.07%, +35.20%] | [+34.56%, +53.54%] |
| Cumulative single-GPU queue-time change | +12.21% | +23.48% |

The point estimates do not show shorter output or lower total inference cost. Accuracy intervals include zero and do not establish equivalence or noninferiority. The length intervals also include zero, so the results do not prove that R always lengthens output. They do not support the joint expectation of preserving accuracy while reducing output and computation in this configuration.

The exploratory FLOPs intervals resample each question's already-recorded allocation of batch costs. They do not reschedule hypothetical batches and should not be interpreted as predictive intervals under a different batching policy.

## Rollout overhead and break-even interpretation

| Recorded R quantity | GSM8K | MATH-500 |
|---|---:|---:|
| Branch events | 4,335 | 17,677 |
| Rollout positions | 65,025 | 265,152 |
| Cross-scoring positions | 104,040 | 424,242 |
| Winning-tail positions | 4,335 | 17,677 |
| All processed positions, including prefill | 820,203 | 2,340,743 |
| G processed positions, including prefill | 648,470 | 1,658,133 |
| Extra positions relative to ordinary execution of R's own output | 147,390 | 601,009 |

At the observed overhead per committed output token, a simplified position-count calculation would require output reductions of approximately **18.51%** and **26.05%** to break even. These are conditional approximations, not guaranteed wall-clock or FLOPs thresholds. Changing the decoding policy can change trigger density, prefix lengths, and batch padding.

## Isolated latency is a separate experiment

The latency subset has 20 preselected questions per dataset and three seeds per method. Each GPU runs only one active request for this measurement.

| Dataset | G mean latency | R mean latency | R-G difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| GSM8K | 101.59 s | 102.95 s | +1.36 s | [-6.11, +8.81] s |
| MATH-500 | 269.53 s | 266.08 s | -3.45 s | [-43.21, +27.52] s |

Both intervals include zero. MATH's J latency subset showed a decrease, while its main-test queue time and FLOPs increased. These observations concern different subsets and execution conditions and are both retained. Neither an isolated-latency subset nor amortized concurrent time is substituted for the other.

## Implementation checks and analysis scope

An offline audit checked all **64,364** main-test branch decisions: J=21,006, C=21,346, R=22,012. Stored scores match their formulas, selected candidates match argmax, and the selected root-plus-continuation blocks match the committed output. This supports the logged selection/commit implementation; it is not a proof of task correctness or a replacement for numerical GPU diagnostics.

Main-test truncations total four, all in MATH; missing complete final boxes were scored incorrect. All completed outputs remain in the private archive. Original records were not filtered by correctness, length, or favorable outcomes.

Successful queues accumulated **157.27 GPU-hours**. Worker allocation intervals, including the saved standalone checks, accumulated **201.40 GPU-hours**. These quantities overlap and must not be added. Known dense-matmul work, including saved diagnostics and failed partial ledgers, totals approximately **350.09 PFLOPs**. Provider billing intervals are unavailable, and unsaved costs from an earlier released instance cannot be reconstructed. These are not rental-cost claims.

The analysis used Linux/Python 3.11 with CPU PyTorch and the frozen Math-Verify version and POSIX timeout. An initial environment attempt stopped before grading because PyTorch was missing; the successful grading pass did not skip or retry checker failures. Public environment/provenance summaries are included; detailed checker history is retained privately.

## What remains unresolved

- The separate 100-pair human redundancy review is exported but unannotated. Output length alone is not a semantic redundancy measurement.
- The [mechanism follow-up](MECHANISM.md) is an exploratory, single-assistant textual audit rather than independent human labels or causal evidence.
- This run covers one model, one short horizon, one candidate count, and two small test subsets. It does not settle the usefulness of every related branch-selection method.
