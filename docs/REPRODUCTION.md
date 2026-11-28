# Reproduction guide

The public repository contains code and aggregate results. Raw trajectories, sampled review materials, and detailed ledgers remain private; there is no data archive to download from this repository.

## 1. Prepare a new experiment

Use Linux, Python 3.11, and two complete A100 40GB GPUs in the same instance, with MIG disabled. The runner loads one full Qwen3-8B model per card. No tensor or pipeline parallelism is used.

```bash
conda create -n bcd-v1 python=3.11 -y
conda activate bcd-v1
cd experiment/code
bash scripts/install_linux.sh
export TOKENIZERS_PARALLELISM=false
python -m bcd prepare --config configs/reproduce.json --output prepared/v1
python -m bcd download-model --prepared prepared/v1
python -m bcd plan --prepared prepared/v1 --output prepared/queue-plan.json
python -m bcd diagnose --prepared prepared/v1 --output runs/preflight --gpus 0,1
```

`configs/reproduce.json` contains the original resolved model and dataset revisions. The confirmed sampling rules and seeds are in the protocol. Preparation downloads upstream datasets and writes the fixed sample IDs and hashes locally; prepared question data is not bundled with this publication. Use a new empty preparation directory rather than overwriting an existing sample. The archived configuration and expected data hash are in `results/frozen_configuration.json` at the repository root.

PyTorch is fixed to 2.9.1/cu126, Transformers to 4.57.1, and Math-Verify to 0.8.0. The installation script saves installed versions and runs the regression tests. The wheel supplies its CUDA runtime; a compatible NVIDIA driver is required. Model weights are downloaded separately before timed queues.

## 2. Generate all stages

From `experiment/code`:

```bash
python -m bcd run --prepared prepared/v1 --output runs/main --gpus 0,1 --stage calibration
python -m bcd run --prepared prepared/v1 --output runs/main --gpus 0,1 --stage development --resume
python -m bcd run --prepared prepared/v1 --output runs/main --gpus 0,1 --stage sweep --resume
python -m bcd run --prepared prepared/v1 --output runs/main --gpus 0,1 --stage main --resume
python -m bcd run --prepared prepared/v1 --output runs/main --gpus 0,1 --stage latency --resume
```

The plan contains 4,320 generations in 88 queues. Entropy calibration precedes the branch methods. The concurrency sweep tests 1, 2, 4, and 8 requests per GPU. The main stage checks the selected concurrency at the longest planned context before freezing it.

A capacity failure stops execution; concurrency is not lowered silently. In the completed run, 8 and then 4 were explicitly excluded after documented OOM, and 2 passed on both cards. For a new run, inspect its actual failure and explicitly record a justified exclusion before resuming, for example:

```bash
python -m bcd exclude-cap --run runs/main --cap 8 --reason 'Documented OOM in the longest-context check; see this run worker failure record.'
python -m bcd run --prepared prepared/v1 --output runs/main --gpus 0,1 --stage main --resume
```

Do not exclude a setting for accuracy or an unrelated error. Preserve every failure. A failed generation queue requires separate explicit retry authorization; ordinary `--resume` reuses only complete identical queues. Changing source, configuration, or hardware binding requires a separate run directory. BF16 shape effects can prevent bitwise regeneration even with the recorded random seeds.

## 3. Analyze a locally available run

Use Linux/Python 3.11, including a Linux container if working on Windows, to preserve Math-Verify 0.8.0's original five-second POSIX SIGALRM timeout. Do not disable or change the timeout for platform convenience. The analysis needs the complete main and latency outputs; aggregate tables alone are insufficient to rerun grading.

```bash
python -m bcd status --run runs/main
python -m bcd analyze --run runs/main --extra-diagnostics runs/preflight
```

Analysis is CPU-only. Include each additional standalone diagnostic directory exactly once. Do not double-count a directory already included under the main run's worker tree. Actual rental intervals, if available, are recorded separately from queue and worker time.

The original completed analysis used the dependency versions in `analysis_results_20261127/requirements-analysis.txt`, plus CPU PyTorch 2.9.1. `run_analysis.py` documents the original read-only archive layout and source-fingerprint checks. It expects privately archived inputs mounted at `/source` and an empty output directory at `/results`; those inputs are not published here. Use the CLI above for a run in the standard local layout.

## 4. Supplemental scripts and validation

`analysis_results_20261127/supplemental_analysis.py` and the `branch_mechanism` scripts operate on recorded outputs and do not generate new model trajectories. Their original workspace-relative paths and annotation-sealing logic are preserved. They require the corresponding private inputs or a matching local workspace; their aggregate outputs are included for inspection.

Sealed annotations cannot be recreated simply by rerunning an aggregation script. New textual judgments constitute a separate audit. The mechanism audit is model-assisted, not a completed independent human redundancy review.

From `experiment/code`, run the existing implementation tests with:

```bash
python -m pytest -q
```

The 62 tests passed in the server environment and in the publication check. Core `bcd/*.py` file hashes match the completed generation run. Publication changes are limited to documentation, file selection, a derived summary CSV, and a reproduction configuration copied from the originally resolved revisions.
