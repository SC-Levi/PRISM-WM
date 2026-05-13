#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

eval "$(conda shell.bash hook)"
conda activate pwm

cd "$repo_root/core"
PYTHONPATH="$repo_root/backends/pwm/src${PYTHONPATH:+:$PYTHONPATH}" \
python "$repo_root/core/train_dflex.py" "$@"
