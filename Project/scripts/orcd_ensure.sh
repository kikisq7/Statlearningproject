#!/usr/bin/env bash
# Wait for the latest (or given) Slurm job, download scratch output, validate.
# Requires: ./scripts/orcd_ssh_check.sh once per session (Duo).
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
JOB_ID="${1:-}"
EXTRA=()
if [[ -n "${JOB_ID}" ]]; then
    EXTRA+=(--job-id "${JOB_ID}")
fi
exec python3 -m optimizer_bias.cli orcd ensure "${EXTRA[@]}"
