#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -d /orcd ]]; then
    exec "${PROJECT_ROOT}/scripts/orcd_bootstrap.sh"
fi

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m optimizer_bias.cli orcd setup
