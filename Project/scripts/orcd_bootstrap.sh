#!/usr/bin/env bash
# Run this on the ORCD login node after the laptop has rsynced the code.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -d /orcd ]]; then
    echo "This bootstrap script is for the ORCD login node." >&2
    echo "From the laptop run: ./scripts/orcd_setup.sh" >&2
    exit 1
fi

bash "${PROJECT_ROOT}/scripts/orcd_venv.sh" "${PROJECT_ROOT}/.venv"
echo "Next, still on the login node:"
echo "  ./scripts/orcd_submit.sh pipeline configs/default.yaml orcd-full"
echo "Or from the laptop: ./scripts/orcd_submit.sh"
