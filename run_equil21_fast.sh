#!/usr/bin/env bash
# ============================================================================
# run_equil21_fast.sh — 一键启动满血加速版 equil21_fast.py (自动配置 LD_LIBRARY_PATH)
#
# 用法示例:
#   bash run_equil21_fast.sh --input structure.xyz --outdir 21step_out --gpu 0
#   bash run_equil21_fast.sh --input structure.xyz --outdir 21step_out --gpu 0 --prod-ps 500
# ============================================================================
set -euo pipefail

PY="${PYTHON_BIN:-/home03/alywin2/software/conda/cjh01/bin/python}"
if [ ! -x "$PY" ]; then
    PY="$(command -v python3 || command -v python)"
fi

SP="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="${SP}/nvidia/cublas/lib:${SP}/cuequivariance_ops/lib:${LD_LIBRARY_PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$PY" "${SCRIPT_DIR}/equil21_fast.py" --fast-preset "$@"
