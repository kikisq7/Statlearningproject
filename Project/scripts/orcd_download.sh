#!/usr/bin/env bash
# Rsync scratch outputs to Project/outputs/. Optional: output folder name
# (e.g. orcd-linear-a100). Default: latest job from logs/latest_orcd_job.json.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
OUTPUT_NAME="${1:-}"
DOWNLOAD_ARGS=()
if [[ -n "${OUTPUT_NAME}" ]]; then
    SCRATCH="$(
        python3 - <<'PY'
from optimizer_bias.orcd import default_orcd_config_path, load_orcd_config
print(load_orcd_config(default_orcd_config_path()).scratch_root)
PY
    )"
    DOWNLOAD_ARGS+=(
        --remote-output "${SCRATCH}/outputs/${OUTPUT_NAME}"
        --local-output "outputs/${OUTPUT_NAME}"
    )
fi
exec python3 -m optimizer_bias.cli orcd download "${DOWNLOAD_ARGS[@]}"
