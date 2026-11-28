# Experimental protocol

This document describes the completed version 1.0 experiment. The public configuration records are `results/frozen_configuration.json`, `experiment/code/configs/reproduce.json`, and `experiment/outline/pending_decisions.json`. The sampled question data, individual generations, queue ledgers, and original runtime logs are retained privately. The realized threshold, concurrency, and aggregate costs are reported here and in the result summaries.

## Decoding

The prefix entropy is computed from the original full-vocabulary distribution, before temperature or sampling truncation, with natural logarithms. The trigger is strictly `entropy > threshold`. The threshold is the pooled token-position 99th percentile from 200 development G outputs, using linear interpolation. Its realized value is **1.5853319740295413 nats** over **740,413 token positions**.

At a trigger, take the three tokens with the highest original next-token probabilities. Sample one continuation of at most five tokens under each candidate. Use the same sampling settings for all methods: temperature 0.6, top-p 0.95, top-k 8, no additional min-p or repetition penalty. The candidate count is 3; it is distinct from the sampling top-k of 8.

For R, teacher-force every sampled continuation under each alternative start. `ell[j,i]` is the sum of original model log probabilities of `z_i` under `s,a_j`. Selection uses `ell[i,i] - max_{j != i} ell[j,i]`. J adds the root log probability to the diagonal; C uses the diagonal alone. G performs ordinary sampling. Exact score ties follow the candidate ordering: original probability, then token ID. There is no external judge, prior correction, positive-part truncation, or length normalization.

Commit both the winning root token and its sampled continuation, reuse that branch's cache, and discard the others. The output cap is 32,768 committed tokens. EOS and the remaining-token budget have explicit guards; the frozen decoder is the authoritative implementation. A terminal token among the top-three roots causes an ordinary sampling step instead of a branch. Sampled continuations can terminate early at EOS. Unused terminal forwards are not charged as if they had occurred.

## Model and prompts

- Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`.
- BF16, SDPA, no quantization, thinking enabled, no system prompt.
- Prompt: original problem text plus `Please reason step by step, and put your final answer within \boxed{}.`
- Each GPU loads a full model. No tensor or pipeline parallelism and no cross-GPU KV sharing.

## Data and counts

GSM8K development questions come from its training split. MATH development questions come from the original MATH training data through the EleutherAI mirror. Tests use GSM8K test and MATH-500. Exact-text overlap with the corresponding complete test source is excluded from development before sampling; no outcome-based filtering is applied.

| Stage | Questions per dataset | Methods/repeats | Generations |
|---|---:|---|---:|
| Entropy calibration | 100 development | G, once | 200 |
| Development | 100 development | J/C/R, once | 600 |
| Concurrency sweep | 20 development subset | G/J/C/R at 1/2/4/8, once | 640 |
| Main test | 100 test | G/J/C/R, three seeds | 2,400 |
| Isolated latency | 20 test subset | G/J/C/R, three seeds | 480 |
| Total | 400 distinct questions | 88 queues | 4,320 |

Sampling seeds are 42 for development, 44 for tests, 45 for the timing subset, and 46 for the latency subset. Development generation uses seed 314159; main/latency generation uses 0, 1, and 2. All methods share the fixed question IDs. RNG streams depend on question, method, seed, branch, and candidate identity, not GPU identity or completion order. BF16 shape effects can still prevent bitwise generation reproducibility.

## Concurrency and failures

Two A100 PCIe 40GB GPUs in the same instance each process complete assigned queues. The per-GPU active-request count was selected from 1/2/4/8 by minimum total single-GPU queue time across all four methods and both datasets, followed by a longest-context capacity check on both GPUs. Ties favor the smaller concurrency.

The timing sweep finished at all four settings. The longest-context checks at 8 and 4 failed with OOM. Explicitly authorized OOM-only fallback considered 4, then 2, then 1; concurrency 2 passed on both cards and was frozen for all methods. Other errors remained fatal. The longest tested prefix was 33,576 tokens, with branch/cross-score/commit operations extending the check. Isolated latency used one active request per card.

Failed diagnostics, successful diagnostics, and their known costs are retained. There is no silent sample skip, automatic failed-queue rerun, shortened cap, or decoding-method fallback. A failed queue requires an explicit retry authorization and a separate attempt record. No generation queue required such a rerun in this completed experiment.

## Correctness and statistics

Only the last complete `\boxed{}` after `</think>` is considered. GSM8K uses exact rational/numeric equality. MATH uses Math-Verify 0.8.0 with strict equivalence, float rounding 6, numeric precision 15, and a five-second POSIX timeout. Missing final answers, missing boxes, and parse failures are incorrect. Checker exceptions/timeouts stop evaluation; they are not converted into incorrect answers. No string-equality fallback is added.

Paired percentile bootstrap uses 10,000 replicates and seed 271828, resampling questions while keeping all three repetitions together. The independent units are questions, not the 300 generated outputs. There is no prespecified minus-one-percentage-point noninferiority margin. Cost and mechanism follow-ups are explicitly labeled exploratory; no multiple-testing correction was applied to those exploratory comparisons.

## Cost measurement

Queue timing synchronizes GPU boundaries and includes prompt processing, prefill, all candidate rollouts, entropy, cross-scoring, cache work, scheduling, and output recording. Model loading and startup diagnostics are recorded separately. Single-GPU throughput uses `300 / sum(three queue times)`, with per-GPU observations retained. Two-GPU calendar time is a separate quantity. Amortized queue seconds per request are not isolated latency.

Every real forward records its actual batch and padded dimensions. Dense-matmul FLOPs estimates count QKV/O projections, three SwiGLU projections, QK/AV attention products, and the LM head, with multiply-add=2. They include discarded branches and padding, but exclude normalization, softmax, RoPE, sampling, and memory-copy operations. They are not complete profiler FLOPs.

A normal nonterminal R event with K=3, L=5 uses 15 rollout positions, 24 cross-scoring positions, and one final winning-token position: 40 rather than approximately 6 ordinary positions. Actual ledgers take precedence over this illustration, especially at termination. No claim of savings is based only on committed output length.

## Numerical validation

The approved `matched_native_v1` gate requires exact KV equality before/after commit and checks matched-shape logits against native Transformers cache controls at `atol=0.05, rtol=0.01`. It includes serial and unequal-prefix batched comparisons. Nonfinite output or any matched-control failure stops execution. Cross-shape full-prefix recomputation remains a descriptive error/distribution report rather than an independent blocking gate. CPU FP32 reference tests remain strict.

The 38-forward, 106-position startup check and all native-reference work are recorded as diagnostics. The private archive preserves the capacity failures and the shape-dependent BF16 audit. The public repository includes the validation summaries; no blanket tolerance increase was used.
