#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
target="$script_dir/../../scripts/run_humanoid.sh"

exec bash "$target" "$@"
