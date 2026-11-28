#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TOKENIZERS_PARALLELISM=false
python -m bcd run --prepared prepared/v1 --output runs/main --gpus 0,1 "$@"

