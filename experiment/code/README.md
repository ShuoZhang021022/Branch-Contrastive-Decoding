# Experiment implementation

This directory contains the unchanged implementation used for the completed Qwen3-8B experiment.

- [Project overview and results](../../README.md)
- [Protocol](../../docs/PROTOCOL.md)
- [Reproduction guide](../../docs/REPRODUCTION.md)

From this directory, install with `bash scripts/install_linux.sh` and run `python -m bcd --help` for the CLI. Use Linux/Python 3.11 for the original signal-based answer-checking timeout. The GPU runner expects two full A100 40GB GPUs in one instance, one replica per card.

`configs/runtime.json` is the original pre-run configuration: measured fields and unresolved revisions are intentionally null. `configs/reproduce.json` contains the resolved immutable revisions used in the experiment. Generate local prepared data with `python -m bcd prepare --config configs/reproduce.json --output prepared/v1` before model download or decoding. The original frozen configuration is archived publicly in `../../results/frozen_configuration.json`; raw prepared data and run outputs are not included. Pre-run descriptive notes are not statements about the current completion status.
