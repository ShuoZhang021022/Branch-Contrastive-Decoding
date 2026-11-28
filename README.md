# Branch Contrastive Decoding

Code and aggregate results for **entropy-triggered branching with maximin pairwise likelihood-ratio selection** in language-model reasoning.

At a high-entropy token, the model branches over three candidate tokens, samples five continuation tokens for each, cross-scores each continuation under the other candidates, and commits the selected **candidate plus its entire continuation**.

**Current finding:** with Qwen3-8B, this configuration did not shorten reasoning or reduce total inference cost on the evaluated subsets. This repository reports the comparison methods and aggregate costs. It does not establish accuracy equivalence or a general claim about all branching methods.

## Method

Let `s` be the current prefix, `a_i` a candidate token, and `z_i` its sampled continuation. Define

$$\ell_{ji}=\log P(z_i\mid s,a_j).$$

The proposed score and decision are

$$r_i=\ell_{ii}-\max_{j\ne i}\ell_{ji}
=\min_{j\ne i}\log\frac{P(z_i\mid s,a_i)}{P(z_i\mid s,a_j)},
\qquad i^*=\arg\max_i r_i.$$

The decoder commits `a_i* + z_i*` and continues. This score measures how distinguishable the starting token is from the competing starts, given the continuation. It is **not** an external correctness reward, and it does not include a root-token prior or length normalization.

| Method | Branch selection |
|---|---|
| **G** | Ordinary sampling without branching |
| **J** | Maximum `log P(a_i | s) + ell[i,i]` |
| **C** | Maximum `ell[i,i]` |
| **R** | Maximum `ell[i,i] - max_{j != i} ell[j,i]` |

See [the full protocol](docs/PROTOCOL.md) for entropy calibration, sampling, termination, timing, and evaluation rules.

## Completed experiment

- Model: **Qwen/Qwen3-8B**, thinking enabled, BF16, fixed revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Hardware: **two A100 PCIe 40GB GPUs in one instance**, one full model replica per GPU; TP=1, PP=1.
- Candidates/continuations: **K=3, L=5**; sampling temperature 0.6, top-p 0.95, top-k 8.
- Main evaluation: **100 fixed test questions per dataset**, three seeds, four methods; these are subsets of GSM8K and MATH-500, not full-benchmark scores.
- **4,320 complete generations in 88 queues**, including development, concurrency measurements, 2,400 main-test outputs, and 480 isolated-latency outputs.
- Selected main concurrency: **2 requests per GPU**. Concurrency 4 and 8 completed the development timing sweep but failed the longest-context capacity checks; their known costs are included in the aggregate accounting, and original failure records are retained privately.

## Main results

Each accuracy is based on 300 outputs from 100 questions and three seeds. Cost changes include discarded rollouts and cross-scoring.

| Dataset | Method | Accuracy | Mean output tokens | Dense matmul FLOPs vs. G | Single-GPU queue time vs. G |
|---|---|---:|---:|---:|---:|
| GSM8K subset | G | 97.33% | 2,081.11 | baseline | baseline |
| GSM8K subset | J | 97.33% | 2,132.53 | +9.57% | +4.84% |
| GSM8K subset | C | 97.33% | 2,064.92 | +5.96% | +1.35% |
| GSM8K subset | R | 96.67% | 2,162.25 | +27.75% | +12.21% |
| MATH-500 subset | G | 97.33% | 5,414.76 | baseline | baseline |
| MATH-500 subset | J | 97.00% | 5,506.00 | +14.50% | +13.94% |
| MATH-500 subset | C | 97.33% | 5,626.08 | +16.65% | +15.70% |
| MATH-500 subset | R | 97.00% | 5,686.76 | +43.52% | +23.48% |

R's output length increased by 3.90% and 5.02% in the point estimates. The paired 95% intervals for these length changes include zero. Accuracy differences also include zero; this is not a noninferiority or equivalence result. FLOPs are estimates of dense matrix multiplications, not complete hardware-profiler measurements. Queue time is distinct from isolated single-question latency.

![R versus G: accuracy, length, and computation](analysis_results_20261127/analysis/R_vs_G_summary.png)

See [results and uncertainty](docs/RESULTS.md), the [machine-readable table](results/main_results.csv), and the [five-page figure report](analysis_results_20261127/output/pdf/experiment_results_figures.pdf).

## Exploratory mechanism analysis

An audit of all **22,012 R branch events** and a predeclared sample of **100 events / 200 rival comparisons** found that strong starting-token identifiability often accompanied word completion, syntax, punctuation, or phrasing differences. A routine transition can therefore score highly: `Let` + `me think` is much more compatible than `Well` + that same suffix, even though both starts can generate natural continuations of their own.

This was **one assistant's model-assisted annotation**, not independent human annotation or a causal decomposition of likelihood. See [mechanism analysis and limitations](docs/MECHANISM.md).

## Get the code

```bash
git clone https://github.com/ShuoZhang021022/Branch-Contrastive-Decoding.git
cd Branch-Contrastive-Decoding
```

The public repository contains **code, configuration, English documentation, aggregate result tables, and figures**. Raw trajectories, per-output grading records, full forward ledgers, operational logs, sampled review texts, and annotation/reveal mappings are not distributed. There is no raw-data Release attachment. See [publication scope](docs/PUBLICATION_SCOPE.md).

## Reproduce

For a new GPU run, use Linux, Python 3.11, and the fixed dependencies:

```bash
cd experiment/code
bash scripts/install_linux.sh
python -m bcd prepare --config configs/reproduce.json --output prepared/v1
python -m bcd download-model --prepared prepared/v1
python -m bcd diagnose --prepared prepared/v1 --output runs/preflight --gpus 0,1
```

Follow [the reproduction guide](docs/REPRODUCTION.md) for all stages, explicit handling of capacity failures, and CPU-only analysis of a run you generate locally. `configs/reproduce.json` pins the source revisions used in the experiment. The frozen `bcd/*.py` implementation is byte-for-byte identical to the completed run; see [source identity](results/source_identity.json). Documentation and result summaries are in English; historical configuration notes retain their original text.

## Validation and remaining work

- The server's 62 regression tests passed; numerical diagnostics compare matched computation shapes against native Transformers caches.
- All 2,400 main outputs were graded without checker failures. Four truncated MATH outputs lacked a complete final boxed answer and were counted incorrect according to the fixed rule.
- All 64,364 J/C/R branch decisions were checked against their stored scores, argmax selections, and committed blocks.
- The separate 100-pair human redundancy review has **not** been completed. Assistant mechanism labels do not replace it.
- Actual provider billing is not included; recorded worker time is not a rental bill.

Third-party model and dataset materials retain their upstream terms; see [third-party notices](THIRD_PARTY_NOTICES.md). No license for the repository's original code has been selected in this release.
