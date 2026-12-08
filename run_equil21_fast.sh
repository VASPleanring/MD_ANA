#!/usr/bin/env bash
# ============================================================================
# run_equil21_fast.sh — 一键全流程调度脚本:
#   阶段 1: equil21_fast.py (21 步压缩/解压缩平衡, 满血 FastMACE + GPUD3)
#   阶段 2: run_prod_md.py  (从平衡末帧自动续跑长时间成品 MD, 持续写出多帧轨迹)
#   阶段 3: analyze_md.py   (成品跑完后自动生成能量/MSD/停留时间/RDF 报告与图表)
#
# 路径规则:
#   - SCRIPT_DIR 自动锁定本脚本所在代码仓库目录 (用于引入 equil21_fast.py / run_prod_md.py / analyze_md.py)
#   - WORK_DIR   指向你的 MD 任务目录 (默认当前目录 $PWD)
#   - INPUT_XYZ / OUTDIR / PROD_MD_OUTDIR / CONSOLE_LOG 填相对路径时自动基于 WORK_DIR 解析,
#     填绝对路径 (以 / 开头) 时直接使用, 不会错位。
#
# 用法示例:
#   WORK_DIR=/home03/alywin/CMC_XYZ_build/case02 \
#   INPUT_XYZ=packed_dense.xyz \
#   OUTDIR=21step_out \
#   PROD_MD_OUTDIR=prod_nvt_500ps \
#   PROD_MD_DURATION_PS=500 \
#   GPU_ID=0 \
#   bash /home03/alywin/CMC_XYZ_build/MD_ANA-main/run_equil21_fast.sh
# ============================================================================
set -euo pipefail

# ======================== 1. 常用可配置参数区 ========================
# 任务工作目录 (默认当前目录 "$PWD"; 可改为绝对路径指向任意 MD 任务目录)
WORK_DIR="${WORK_DIR:-$PWD}"

# 阶段 1 (equil21_fast.py) 输入与输出 (相对路径均基于 WORK_DIR, 也可填绝对路径)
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

# 阶段 1: 21 步平衡参数
SCALE="${SCALE:-1.0}"                    # 全局时长缩放 (测试流程可设 0.01)
LAST_NPT_PS="${LAST_NPT_PS:-800}"        # 第 21 步 298K/1atm NPT 时长 (ps)
# 若开启阶段 2 (RUN_PROD_MD=1), 默认关闭 equil21 内置成品采样 (PROD_PS=0) 以免重复采样
RUN_PROD_MD="${RUN_PROD_MD:-1}"          # 1=平衡完成后自动调度 run_prod_md.py; 0=仅运行 equil21_fast.py
PROD_PS="${PROD_PS:-0}"                  # equil21_fast.py 内置成品时长 (ps; 仅在不用 run_prod_md.py 时设 >0)
PROD_TEMPS="${PROD_TEMPS:-298}"
PROD_NPT_PS="${PROD_NPT_PS:-0}"

# 阶段 2: 平衡态长时间成品演化 (run_prod_md.py) 参数
PROD_MD_OUTDIR="${PROD_MD_OUTDIR:-prod_nvt_500ps}"   # 成品输出目录 (相对路径基于 WORK_DIR)
PROD_MD_ENSEMBLE="${PROD_MD_ENSEMBLE:-NVT}"          # NVT | NPT
PROD_MD_TEMP="${PROD_MD_TEMP:-298.0}"                # 目标温度 (K)
PROD_MD_PRESSURE="${PROD_MD_PRESSURE:-1.01325}"      # 目标压力 (bar, 仅 NPT 生效)
PROD_MD_DURATION_PS="${PROD_MD_DURATION_PS:-500}"    # 成品演化总时长 (ps)
PROD_MD_DT="${PROD_MD_DT:-1.0}"                      # 成品积分步长 (fs)
PROD_MD_DUMP_PS="${PROD_MD_DUMP_PS:-0.5}"            # 多帧轨迹写出间隔 (ps)
PROD_MD_D3="${PROD_MD_D3:-$D3_MODE}"                 # 成品阶段 D3 开关 (默认与阶段 1 一致)

# 阶段 3: 成品完成后自动后处理分析 (analyze_md.py)
RUN_ANALYZE="${RUN_ANALYZE:-1}"                      # 1=自动分析并出报告与图表; 0=跳过
ANALYZE_SPECIES="${ANALYZE_SPECIES:-Mn,Li,Na}"

# 运行方式 (1=nohup 后台运行, 0=前台直接运行)
BACKGROUND="${BACKGROUND:-1}"
CONSOLE_LOG="${CONSOLE_LOG:-}"                       # 默认放在 ${OUTDIR}/console.log
# =====================================================================

# 代码仓库绝对路径 (用于引入 equil21_fast.py / run_prod_md.py / analyze_md.py)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# 规范化绝对路径辅助函数: 以 / 开头则原样返回, 否则拼接到 WORK_DIR 下
_abs_path() {
    local p="$1"
    if [[ "$p" = /* ]]; then
        printf '%s\n' "$p"
    else
        printf '%s/%s\n' "$WORK_DIR" "$p"
    fi
}

mkdir -p "$WORK_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"

INPUT_ABS="$(_abs_path "$INPUT_XYZ")"
OUTDIR_ABS="$(_abs_path "$OUTDIR")"
PROD_OUTDIR_ABS="$(_abs_path "$PROD_MD_OUTDIR")"
ANALYZE_OUTDIR_ABS="${PROD_OUTDIR_ABS}/analysis"

mkdir -p "$OUTDIR_ABS"
if [ -z "$CONSOLE_LOG" ]; then
    CONSOLE_LOG_ABS="${OUTDIR_ABS}/console.log"
else
    CONSOLE_LOG_ABS="$(_abs_path "$CONSOLE_LOG")"
fi
mkdir -p "$(dirname "$CONSOLE_LOG_ABS")"

# 自动配置 CuEq / cuBLAS 动态库路径
SP="$("$PYTHON_BIN" -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="${SP}/nvidia/cublas/lib:${SP}/cuequivariance_ops/lib:${LD_LIBRARY_PATH:-}"

# 若附加参数包含 --dry-run 或 --bench, 自动跳过阶段 2/3
SKIP_FOLLOWUP=0
for arg in "$@"; do
    if [ "$arg" = "--dry-run" ] || [ "$arg" = "--bench" ]; then
        SKIP_FOLLOWUP=1
    fi
done

# ---- 组装阶段 1 命令 (equil21_fast.py) ----
CMD_EQUIL=(
    "$PYTHON_BIN" -u "${SCRIPT_DIR}/equil21_fast.py"
    --input "$INPUT_ABS"
    --model "$MODEL_PATH"
    --head "$HEAD"
    --outdir "$OUTDIR_ABS"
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
)
# shellcheck disable=SC2206
TEMP_ARR=($PROD_TEMPS)
CMD_EQUIL+=(--prod-temps "${TEMP_ARR[@]}")
if [ "$FAST_PRESET" = "1" ]; then
    CMD_EQUIL+=(--fast-preset)
fi
if [ $# -gt 0 ]; then
    CMD_EQUIL+=("$@")
fi

# ---- 组装阶段 2 命令 (run_prod_md.py) ----
CMD_PROD=(
    "$PYTHON_BIN" -u "${SCRIPT_DIR}/run_prod_md.py"
    --equil-dir "$OUTDIR_ABS"
    --outdir "$PROD_OUTDIR_ABS"
    --model "$MODEL_PATH"
    --head "$HEAD"
    --ensemble "$PROD_MD_ENSEMBLE"
    --temp "$PROD_MD_TEMP"
    --pressure "$PROD_MD_PRESSURE"
    --duration-ps "$PROD_MD_DURATION_PS"
    --dt "$PROD_MD_DT"
    --dump-ps "$PROD_MD_DUMP_PS"
    --d3 "$PROD_MD_D3"
    --d3-cutoff "$D3_CUTOFF"
    --d3-smooth "$D3_SMOOTH"
    --d3-skin "$D3_SKIN"
    --gpu "$GPU_ID"
    --threads "$THREADS"
)

# ---- 组装阶段 3 命令 (analyze_md.py) ----
CMD_ANA=(
    "$PYTHON_BIN" -u "${SCRIPT_DIR}/analyze_md.py"
    --traj "${PROD_OUTDIR_ABS}/prod_traj.extxyz"
    --timeseries "${PROD_OUTDIR_ABS}/prod_timeseries.csv"
    --species "$ANALYZE_SPECIES"
    --temperature "$PROD_MD_TEMP"
    --outdir "$ANALYZE_OUTDIR_ABS"
)

run_pipeline() {
    cd "$WORK_DIR"
    echo ">>> [Stage 1/3] 启动 21 步平衡: ${CMD_EQUIL[*]}"
    "${CMD_EQUIL[@]}"

    if [ "$SKIP_FOLLOWUP" = "1" ] || [ "$RUN_PROD_MD" != "1" ]; then
        echo ">>> 阶段 1 完成 (未启用阶段 2 run_prod_md.py)。"
        return 0
    fi

    echo ""
    echo ">>> [Stage 2/3] 21 步平衡完成, 自动启动长时间成品演化 (run_prod_md.py):"
    echo "    ${CMD_PROD[*]}"
    "${CMD_PROD[@]}"

    if [ "$RUN_ANALYZE" = "1" ]; then
        echo ""
        echo ">>> [Stage 3/3] 成品 MD 完成, 自动运行后处理分析 (analyze_md.py):"
        echo "    ${CMD_ANA[*]}"
        "${CMD_ANA[@]}"
    fi
    echo ">>> 全流程全部完成!"
}

echo "========================================================================"
echo "代码目录   : $SCRIPT_DIR"
echo "工作目录   : $WORK_DIR"
echo "输入结构   : $INPUT_ABS"
echo "阶段1输出  : $OUTDIR_ABS (equil21_fast.py)"
if [ "$RUN_PROD_MD" = "1" ] && [ "$SKIP_FOLLOWUP" = "0" ]; then
    echo "阶段2输出  : $PROD_OUTDIR_ABS (run_prod_md.py: ${PROD_MD_ENSEMBLE} ${PROD_MD_TEMP}K, ${PROD_MD_DURATION_PS} ps, 每 ${PROD_MD_DUMP_PS} ps 写帧)"
    if [ "$RUN_ANALYZE" = "1" ]; then
        echo "阶段3输出  : $ANALYZE_OUTDIR_ABS (analyze_md.py: ${ANALYZE_SPECIES})"
    fi
fi
echo "硬件/加速  : GPU=$GPU_ID | THREADS=$THREADS | D3=$D3_MODE | FAST_PRESET=$FAST_PRESET"
echo "控制台日志 : $CONSOLE_LOG_ABS"
echo "========================================================================"

if [ "$BACKGROUND" = "1" ]; then
    ( trap '' HUP; run_pipeline ) < /dev/null > "$CONSOLE_LOG_ABS" 2>&1 &
    PID=$!
    disown "$PID" 2>/dev/null || true
    echo "$PID" > "${OUTDIR_ABS}/run.pid"
    echo "[已后台启动] PID=$PID (已保存至 ${OUTDIR_ABS}/run.pid)"
    echo "查看日志: tail -f ${CONSOLE_LOG_ABS}"
    echo "安全停止: kill -TERM $PID"
else
    run_pipeline
fi
