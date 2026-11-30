#!/usr/bin/env bash
#SBATCH --job-name=optimizer-bias
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Resource flags (--partition, -G, --mem, --time) are passed by submit.

set -euo pipefail

# Slurm runs a copy under /var/spool/slurmd; do not derive PROJECT_ROOT from $0.
MODE="${1:?mode required: tune|run|pipeline}"
CONFIG_REL="${2:?relative experiment config required}"
OUTPUT="${3:?output directory required}"
TUNE_STEPS="${4:-300}"
PROJECT_ROOT="${5:?absolute Project path on ORCD required}"
VENV="${ORCD_VENV:-${PROJECT_ROOT}/.venv}"
PYTHON="${VENV}/bin/python"

if [[ ! -x "${PYTHON}" ]]; then
    echo "Missing remote venv at ${VENV}. Run: ./scripts/orcd_setup.sh" >&2
    exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export ORCD_VENV="${VENV}"

cd "${PROJECT_ROOT}"

# Module commands are optional. The venv interpreter is called by path, and
# PyTorch wheels bundle the CUDA runtime, so a missing module only warns.
SETUP_COMMANDS=()
if [[ -f "${PROJECT_ROOT}/config/orcd.yaml" ]]; then
    while IFS= read -r command; do
        [[ -n "${command}" ]] && SETUP_COMMANDS+=("${command}")
    done < <(
        "${PYTHON}" - <<'PY'
from pathlib import Path
import yaml
raw = yaml.safe_load(Path("config/orcd.yaml").read_text()) or {}
for line in raw.get("setup_commands") or []:
    print(line)
PY
    )
fi
PYTHON_MODULE=""
if [[ -f "${VENV}/orcd_python_module" ]]; then
    PYTHON_MODULE="$(cat "${VENV}/orcd_python_module")"
fi
if [[ -n "${PYTHON_MODULE}" ]]; then
    SETUP_COMMANDS+=("module load ${PYTHON_MODULE}")
fi
if (( ${#SETUP_COMMANDS[@]} )); then
    set +eu
    if ! type module >/dev/null 2>&1; then
        for init in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash \
            /etc/profile.d/modules.sh; do
            # shellcheck disable=SC1090
            [[ -f "${init}" ]] && source "${init}" && break
        done
    fi
    for command in "${SETUP_COMMANDS[@]}"; do
        echo "+ ${command}"
        eval "${command}" || echo "warning: setup command failed: ${command}" >&2
    done
    set -eu
fi

# shellcheck disable=SC1090
source "${VENV}/bin/activate"

"${PYTHON}" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable on this Slurm allocation.")
print(f"PyTorch {torch.__version__}; GPU: {torch.cuda.get_device_name(0)}")
PY

run_one() {
    local config_path="$1"
    local output_path="$2"
    "${PYTHON}" -m optimizer_bias.cli run \
        --config "${config_path}" \
        --output "${output_path}"
}

case "${MODE}" in
    tune)
        "${PYTHON}" -m optimizer_bias.cli tune \
            --config "${PROJECT_ROOT}/${CONFIG_REL}" \
            --output "${OUTPUT}" \
            --steps "${TUNE_STEPS}"
        ;;
    run)
        run_one "${PROJECT_ROOT}/${CONFIG_REL}" "${OUTPUT}"
        ;;
    pipeline)
        TUNE_DIR="${OUTPUT%/}-tuning"
        "${PYTHON}" -m optimizer_bias.cli tune \
            --config "${PROJECT_ROOT}/${CONFIG_REL}" \
            --output "${TUNE_DIR}" \
            --steps "${TUNE_STEPS}"
        run_one "${TUNE_DIR}/tuned_config.yaml" "${OUTPUT}"
        ;;
    *)
        echo "unknown mode: ${MODE}" >&2
        exit 1
        ;;
esac
