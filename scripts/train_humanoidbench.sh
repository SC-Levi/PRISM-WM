#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

eval "$(conda shell.bash hook)"
conda activate prismatic_unified

humanoid_src="${HUMANOID_BENCH_SRC:-$HOME/Desktop/MA_bench_codabase/Humanoid-bench}"

cd "$repo_root/core"
PYTHONPATH="$humanoid_src${PYTHONPATH:+:$PYTHONPATH}" \
python "$repo_root/core/train.py" "$@"
