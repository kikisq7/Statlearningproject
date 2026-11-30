#!/usr/bin/env bash
# Create Project/.venv on the ORCD login node with a Python >= 3.10.
# If that Python came from an environment module, its name is recorded in
# .venv/orcd_python_module so the Slurm job can load the same module.
set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${1:-${PROJECT_ROOT}/.venv}"
cd "${PROJECT_ROOT}"

new_enough() {
    "$1" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' 2>/dev/null
}

find_python() {
    local candidate path
    for candidate in python3.12 python3.11 python3.10 python3; do
        path="$(command -v "${candidate}" 2>/dev/null)" || continue
        if new_enough "${path}"; then
            echo "${path}"
            return 0
        fi
    done
    return 1
}

load_module_system() {
    type module >/dev/null 2>&1 && return 0
    local init
    for init in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash \
        /etc/profile.d/modules.sh; do
        if [[ -f "${init}" ]]; then
            # shellcheck disable=SC1090
            source "${init}"
            type module >/dev/null 2>&1 && return 0
        fi
    done
    return 1
}

MODULE=""
if [[ -x "${VENV}/bin/python" ]] && new_enough "${VENV}/bin/python"; then
    PYTHON=""
    if [[ -f "${VENV}/orcd_python_module" ]]; then
        MODULE="$(cat "${VENV}/orcd_python_module")"
    fi
else
    if [[ -e "${VENV}" ]]; then
        echo "Removing ${VENV}: its Python is missing or older than 3.10"
        rm -rf "${VENV}"
    fi
    PYTHON="$(find_python || true)"
    if [[ -z "${PYTHON}" ]] && load_module_system; then
        for name in python miniforge anaconda3; do
            if module load "${name}" >/dev/null 2>&1; then
                PYTHON="$(find_python || true)"
                if [[ -n "${PYTHON}" ]]; then
                    MODULE="${name}"
                    break
                fi
            fi
        done
    fi
    if [[ -z "${PYTHON}" ]]; then
        echo "No Python >= 3.10 on PATH or from 'module load python|miniforge|anaconda3'." >&2
        echo "Load one by hand, then rerun this script." >&2
        exit 1
    fi
    echo "Creating ${VENV} with ${PYTHON} ($("${PYTHON}" --version 2>&1))${MODULE:+ from module ${MODULE}}"
    "${PYTHON}" -m venv "${VENV}"
    printf '%s\n' "${MODULE}" > "${VENV}/orcd_python_module"
fi

"${VENV}/bin/python" -m pip install -U pip
"${VENV}/bin/python" -m pip install -e .
"${VENV}/bin/python" -c 'import sys, torch; print("python", sys.version.split()[0], "torch", torch.__version__, "built for CUDA", torch.version.cuda)'
echo "Venv: ${VENV}${MODULE:+ (needs module ${MODULE})}"
