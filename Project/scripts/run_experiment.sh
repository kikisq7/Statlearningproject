#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-${PROJECT_ROOT}/configs/default.yaml}"
OUTPUT="${2:-${PROJECT_ROOT}/outputs/local}"
VENV="${ORCD_VENV:-${PROJECT_ROOT}/.venv}"
if [[ -x "${VENV}/bin/python" ]]; then
    PYTHON="${VENV}/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"

if [[ "${REQUIRE_CUDA:-0}" == "1" ]]; then
    "${PYTHON}" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for this research run.")
print(f"PyTorch {torch.__version__}; GPU: {torch.cuda.get_device_name(0)}")
PY
fi

"${PYTHON}" -m optimizer_bias.cli run --config "${CONFIG}" --output "${OUTPUT}"
