#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
target="$script_dir/../legacy/humanoidbench/prismatic/run_maniskill.sh"

exec bash "$target" "$@"
