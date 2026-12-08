#!/usr/bin/env bash
# ============================================================================
# run_equil21_fast.sh — 满血加速版 equil21_fast.py 一键启动脚本 (支持任意工作目录 + nohup 后台)
#
# 特点:
#   1. 顶部集中暴露常用参数变量, 可直接修改文件, 也可用环境变量或命令行附加参数覆盖
#   2. 通过 WORK_DIR 指定任意任务目录 (脚本自动 cd 过去执行, 日志/输出/PID 都留在任务目录)
#   3. 自动配置 LD_LIBRARY_PATH (nvidia/cublas + cuequivariance_ops) 激活满血 FastMACE + GPUD3
#   4. 正确封装 nohup 后台启动, 自动记录 PID 与 console.log 路径
#
# 用法示例:
#   # 方式 A: 直接改下面顶部变量后运行
#   bash /path/to/MD_ANA-main/run_equil21_fast.sh
#
#   # 方式 B: 用环境变量临时指定别的任务目录与参数 (不改脚本)
#   WORK_DIR=/home03/alywin/CMC_XYZ_build/case02 \
#   INPUT_XYZ=packed_dense.xyz \
#   OUTDIR=21step_out \
#   GPU_ID=1 \
#   PROD_PS=500 \
#   bash /path/to/MD_ANA-main/run_equil21_fast.sh
#
#   # 方式 C: 续跑 / 干跑 / 追加任意 equil21_fast.py 参数
#   WORK_DIR=/home03/alywin/CMC_XYZ_build/case02 bash /path/to/MD_ANA-main/run_equil21_fast.sh --resume
#   WORK_DIR=/home03/alywin/CMC_XYZ_build/case02 BACKGROUND=0 bash /path/to/MD_ANA-main/run_equil21_fast.sh --dry-run
# ============================================================================
set -euo pipefail

# ======================== 1. 常用可配置参数区 ========================
# 任务工作目录 (默认当前所在目录 "$PWD"; 可改为绝对路径指向任意 MD 任务目录)
WORK_DIR="${WORK_DIR:-$PWD}"

# 输入结构与输出目录 (相对路径基于 WORK_DIR, 也可填绝对路径)
INPUT_XYZ="${INPUT_XYZ:-packed_dense_22A.xyz}"
OUTDIR="${OUTDIR:-21step_out}"

# 模型与硬件设置
MODEL_PATH="${MODEL_PATH:-/home03/alywin/model/mace-mh-0.model}"
HEAD="${HEAD:-omat_pbe}"
GPU_ID="${GPU_ID:-0}"
THREADS="${THREADS:-4}"
PYTHON_BIN="${PYTHON_BIN:-/home03/alywin2/software/conda/cjh01/bin/python}"

# 加速与色散开关
FAST_PRESET="${FAST_PRESET:-1}"          # 1=开启 --fast-preset (TF32 + 平衡期 HMR/dt=2fs + stress-interval=4)
D3_MODE="${D3_MODE:-auto}"               # auto | on | off (auto 对 PBE 头自动启用 GPUD3)
D3_CUTOFF="${D3_CUTOFF:-15.0}"
D3_SMOOTH="${D3_SMOOTH:-2.0}"
D3_SKIN="${D3_SKIN:-1.0}"

# 协议时长与成品采样参数
SCALE="${SCALE:-1.0}"                    # 全局时长缩放 (测试流程可设 0.01)
LAST_NPT_PS="${LAST_NPT_PS:-800}"        # 第 21 步 298K/1atm NPT 时长 (ps)
PROD_TEMPS="${PROD_TEMPS:-298}"          # 成品采样温度 (多个用空格分隔, 如 "298 333 363")
PROD_NPT_PS="${PROD_NPT_PS:-100}"        # 成品前 NPT 再平衡时长 (ps)
PROD_PS="${PROD_PS:-500}"                # 成品 NVT 采样时长 (ps; 设 0 则只做 21 步平衡)
PROD_DT="${PROD_DT:-1.0}"                # 成品步长 (fs)
PROD_SAVE_FS="${PROD_SAVE_FS:-500}"      # 成品写帧间隔 (fs; 500 fs = 0.5 ps)

# 运行方式 (1=nohup 后台运行, 0=前台直接运行)
BACKGROUND="${BACKGROUND:-1}"
# 控制台日志路径 (默认放在 WORK_DIR/OUTDIR/console.log)
CONSOLE_LOG="${CONSOLE_LOG:-}"
# =====================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# 自动配置 CuEq / cuBLAS 动态库路径
SP="$("$PYTHON_BIN" -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="${SP}/nvidia/cublas/lib:${SP}/cuequivariance_ops/lib:${LD_LIBRARY_PATH:-}"

# 切换到目标任务目录
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

# 构造输出目录与控制台日志路径
mkdir -p "$OUTDIR"
if [ -z "$CONSOLE_LOG" ]; then
    CONSOLE_LOG="${OUTDIR}/console.log"
fi
mkdir -p "$(dirname "$CONSOLE_LOG")"

# 组装命令参数 (注意: 末尾的 "$@" 会覆盖前面的同名参数, 如 --resume / --fresh / --dry-run)
CMD=(
    "$PYTHON_BIN" -u "${SCRIPT_DIR}/equil21_fast.py"
    --input "$INPUT_XYZ"
    --model "$MODEL_PATH"
    --head "$HEAD"
    --outdir "$OUTDIR"
    --gpu "$GPU_ID"
    --threads "$THREADS"
    --d3 "$D3_MODE"
    --d3-cutoff "$D3_CUTOFF"
    --d3-smooth "$D3_SMOOTH"
    --d3-skin "$D3_SKIN"
    --scale "$SCALE"
    --last-npt-ps "$LAST_NPT_PS"
    --prod-npt-ps "$PROD_NPT_PS"
    --prod-ps "$PROD_PS"
    --prod-dt "$PROD_DT"
    --prod-save-fs "$PROD_SAVE_FS"
)

# 展开多温度参数 (如 PROD_TEMPS="298 333")
# shellcheck disable=SC2206
TEMP_ARR=($PROD_TEMPS)
CMD+=(--prod-temps "${TEMP_ARR[@]}")

if [ "$FAST_PRESET" = "1" ]; then
    CMD+=(--fast-preset)
fi

if [ $# -gt 0 ]; then
    CMD+=("$@")
fi

echo "========================================================================"
echo "工作目录   : $WORK_DIR"
echo "输入结构   : $INPUT_XYZ"
echo "输出目录   : $OUTDIR"
echo "GPU / 线程 : GPU=$GPU_ID | THREADS=$THREADS | D3=$D3_MODE | FAST_PRESET=$FAST_PRESET"
echo "控制台日志 : $CONSOLE_LOG"
echo "启动命令   : ${CMD[*]}"
echo "========================================================================"

if [ "$BACKGROUND" = "1" ]; then
    nohup "${CMD[@]}" < /dev/null > "$CONSOLE_LOG" 2>&1 &
    PID=$!
    echo "$PID" > "${OUTDIR}/run.pid"
    echo "[已后台启动] PID=$PID (已保存至 ${OUTDIR}/run.pid)"
    echo "查看日志: tail -f ${WORK_DIR}/${CONSOLE_LOG}"
    echo "安全停止: kill -TERM $PID   (触发断点存档, 后续可加 --resume 续跑)"
else
    exec "${CMD[@]}"
fi
