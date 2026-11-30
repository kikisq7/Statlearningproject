#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -d /orcd ]]; then
    echo "Already on ORCD at ${PROJECT_ROOT}"
    echo "orcd_rsync.sh copies from the laptop. On the cluster, next is:"
    echo "  ./scripts/orcd_bootstrap.sh"
    exit 0
fi

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m optimizer_bias.cli orcd rsync
