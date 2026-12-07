#!/usr/bin/env bash
# ============================================================================
# setup_accel.sh — 一键从离线内网源安装 MACE GPU 加速依赖 (CuEquivariance + nvalchemiops)
#                  并自动检测当前环境与测速。
#
# 用法:
#   bash setup_accel.sh
#   bash setup_accel.sh /home03/alywin2/software/conda/cjh01/bin/python
# ============================================================================
set -u

PY="${1:-/home03/alywin2/software/conda/cjh01/bin/python}"
if [ ! -x "$PY" ]; then
    PY="$(command -v python3 || command -v python)"
fi

INDEX_URL="${PIP_INDEX_URL:-http://10.156.196.243:8081/repository/pypi-sample/simple}"
TRUSTED_HOST="10.156.196.243"
PIP_OPTS=(--index-url "$INDEX_URL" --trusted-host "$TRUSTED_HOST" --no-cache-dir)

echo "========================================================================"
echo "[1/4] 环境检查"
echo "  Python   : $PY"
echo "  内部源   : $INDEX_URL"
"$PY" - << 'EOF'
import sys, torch
print(f"  Python 版本 : {sys.version.split()[0]}")
print(f"  PyTorch     : {torch.__version__} | CUDA={torch.version.cuda} | available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU 设备    : {torch.cuda.get_device_name(0)}")
EOF

# 自动判断 cu12 / cu11 后缀
CU_TAG="$("$PY" -c 'import torch; v=(torch.version.cuda or "12.1").split(".")[0]; print(f"cu{v}")' 2>/dev/null || echo "cu12")"
echo "  CUDA 后缀   : $CU_TAG"
echo "========================================================================"

echo "[2/4] 安装 CuEquivariance CUDA 算子 (cuequivariance-ops-torch-${CU_TAG})..."
"$PY" -m pip install "${PIP_OPTS[@]}" "cuequivariance-ops-torch-${CU_TAG}" \
    || "$PY" -m pip install "${PIP_OPTS[@]}" "cuequivariance-ops-torch-${CU_TAG}" --no-deps \
    || echo "  [警告] 内网源中未找到或安装失败: cuequivariance-ops-torch-${CU_TAG}"

echo ""
echo "[3/4] 安装 GPU 邻居表加速库 (nvalchemiops / warp-lang)..."
"$PY" -m pip install "${PIP_OPTS[@]}" nvalchemiops \
    || echo "  [提示] 内网源中未找到 nvalchemiops (若 cuequivariance-ops 已装好, 标准 MACE+CuEq 仍可显著加速)"

echo ""
echo "========================================================================"
echo "[4/4] 验证加速模块是否就绪"
"$PY" - << 'EOF'
import importlib, os, sys

def check(mod):
    try:
        m = importlib.import_module(mod)
        print(f"  [OK]   {mod} ({getattr(m, '__version__', 'installed')})")
        return True
    except Exception as e:
        print(f"  [MISS] {mod}: {type(e).__name__}: {e}")
        return False

has_ops = check("cuequivariance_ops_torch")
has_cueq = check("cuequivariance_torch")
has_nval = check("nvalchemiops")
has_fast = check("mace_gpu_calc")

print("")
if has_ops and has_nval and has_fast:
    print(">>> 状态: 满血 FastMACE (CuEq + GPU 邻居表) 已就绪!")
elif has_ops and has_cueq:
    print(">>> 状态: CuEquivariance GPU 算子已就绪 (标准 MACECalculator + enable_cueq=True 可获得 3~5x 加速)!")
else:
    print(">>> 状态: 当前环境仍缺少上述内网包。正在扫描本机其他 conda 环境是否已预装...")
    for root in ("/home03/alywin2/software/conda", "/home03/alywin/miniconda3/envs", "/home03/alywin/anaconda3/envs"):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            sp = os.path.join(root, name, "lib", "python3.10", "site-packages")
            if os.path.isdir(sp):
                found = [x for x in ("cuequivariance_ops_torch", "nvalchemiops") if os.path.exists(os.path.join(sp, x))]
                if found:
                    print(f"    发现可用环境: {os.path.join(root, name, 'bin', 'python')}  含 {found}")
EOF
echo "========================================================================"
