#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

eval "$(conda shell.bash hook)"
conda activate prismatic_unified

cd "$repo_root/core"
python "$repo_root/core/train.py" "$@"
