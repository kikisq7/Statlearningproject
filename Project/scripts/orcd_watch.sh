#!/usr/bin/env bash
# Poll ORCD squeue and tail the Slurm log for the latest (or given) job.
# Requires an open SSH session: ./scripts/orcd_ssh_check.sh
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${PROJECT_ROOT}/.venv/bin/python"
else
    PYTHON="python3"
fi
exec "${PYTHON}" -m optimizer_bias.cli orcd watch "$@"
