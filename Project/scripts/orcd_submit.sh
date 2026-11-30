#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# On the login node, conda base does not have this package. Create the
# project venv first, then submit with that interpreter.
if [[ -d /orcd && ! -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    "${PROJECT_ROOT}/scripts/orcd_bootstrap.sh"
fi

if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${PROJECT_ROOT}/.venv/bin/python"
else
    PYTHON="python3"
fi

MODE="${1:-pipeline}"
CONFIG="${2:-configs/default.yaml}"
OUTPUT_NAME="${3:-orcd-full}"
EXTRA=()
if [[ "${ORCD_SKIP_VERIFY:-0}" == "1" ]]; then
    EXTRA+=(--skip-verify)
fi
SUBMIT_ARGS=(
    --mode "${MODE}"
    --config "${CONFIG}"
    --output-name "${OUTPUT_NAME}"
)
if ((${#EXTRA[@]})); then
    SUBMIT_ARGS+=("${EXTRA[@]}")
fi
exec "${PYTHON}" -m optimizer_bias.cli orcd submit "${SUBMIT_ARGS[@]}"
