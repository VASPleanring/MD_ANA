#!/usr/bin/env bash
# ============================================================================
# run_equil21_fast.sh — 一键全流程调度脚本 (支持全局 YAML 配置 + 环境变量双模式):
#   阶段 1: equil21_fast.py  (21 步压缩/解压缩平衡, 满血 FastMACE + GPUD3)
#   阶段 2: run_prod_md.py   (零场平衡态成品 MD, 持续写出多帧轨迹)
#   阶段 3: analyze_md.py    (零场成品自动后处理与图表)
#   阶段 4: run_efield_md.py (外加恒定电场 NEMD, 方案 A 自动电中性 + 电荷缩放)
#   阶段 5: analyze_md.py    (电场轨迹自动漂移/迁移率与配位分析)
#
# 最简单用法 (推荐，全局 YAML 配置):
#   bash /path/to/MD_ANA-main/run_equil21_fast.sh config.yaml
#   bash /path/to/MD_ANA-main/run_equil21_fast.sh config.yaml --only efield,analyze_efield
#
# 兼容原有环境变量用法:
#   WORK_DIR=/path/to/case INPUT_XYZ=packed.xyz RUN_EFIELD_MD=1 EFIELD_VOLTAGE_V=1.0 \
#   bash /path/to/MD_ANA-main/run_equil21_fast.sh
# ============================================================================
set -euo pipefail

# 代码仓库绝对路径 (用于引入 run_pipeline.py / equil21_fast.py / run_prod_md.py / run_efield_md.py / analyze_md.py)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home03/alywin2/software/conda/cjh01/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# ---- 模式 A: 若传入 .yaml/.yml 配置文件或设置 CONFIG_YAML，直接交由 run_pipeline.py 调度 ----
if [ $# -ge 1 ] && [[ "$1" == *.yaml || "$1" == *.yml ]]; then
    CFG_FILE="$1"
    shift
    exec "$PYTHON_BIN" -u "${SCRIPT_DIR}/run_pipeline.py" -c "$CFG_FILE" "$@"
elif [ -n "${CONFIG_YAML:-}" ]; then
    exec "$PYTHON_BIN" -u "${SCRIPT_DIR}/run_pipeline.py" -c "$CONFIG_YAML" "$@"
fi

# ======================== 模式 B: 环境变量参数区 ========================
WORK_DIR="${WORK_DIR:-$PWD}"

# 阶段 1 (equil21_fast.py) 输入与输出 (相对路径均基于 WORK_DIR, 也可填绝对路径)
INPUT_XYZ="${INPUT_XYZ:-packed_dense_22A.xyz}"
OUTDIR="${OUTDIR:-21step_out}"

# 模型与硬件设置
MODEL_PATH="${MODEL_PATH:-/home03/alywin/model/mace-mh-0.model}"
HEAD="${HEAD:-omat_pbe}"
GPU_ID="${GPU_ID:-0}"
THREADS="${THREADS:-4}"

# 加速与色散开关
FAST_PRESET="${FAST_PRESET:-1}"
D3_MODE="${D3_MODE:-auto}"
D3_CUTOFF="${D3_CUTOFF:-15.0}"
D3_SMOOTH="${D3_SMOOTH:-2.0}"
D3_SKIN="${D3_SKIN:-1.0}"

# 阶段 1: 21 步平衡参数
RUN_EQUIL="${RUN_EQUIL:-1}"
SCALE="${SCALE:-1.0}"
LAST_NPT_PS="${LAST_NPT_PS:-800}"
RUN_PROD_MD="${RUN_PROD_MD:-1}"
PROD_PS="${PROD_PS:-0}"
PROD_TEMPS="${PROD_TEMPS:-298}"
PROD_NPT_PS="${PROD_NPT_PS:-0}"

# 阶段 2: 零场成品 MD (run_prod_md.py) 参数
PROD_MD_OUTDIR="${PROD_MD_OUTDIR:-prod_nvt_500ps}"
PROD_MD_ENSEMBLE="${PROD_MD_ENSEMBLE:-NVT}"
PROD_MD_TEMP="${PROD_MD_TEMP:-298.0}"
PROD_MD_PRESSURE="${PROD_MD_PRESSURE:-1.01325}"
PROD_MD_DURATION_PS="${PROD_MD_DURATION_PS:-500}"
PROD_MD_DT="${PROD_MD_DT:-1.0}"
PROD_MD_DUMP_PS="${PROD_MD_DUMP_PS:-0.5}"
PROD_MD_D3="${PROD_MD_D3:-$D3_MODE}"

# 阶段 3 & 5: 后处理分析 (analyze_md.py)
RUN_ANALYZE="${RUN_ANALYZE:-1}"
ANALYZE_SPECIES="${ANALYZE_SPECIES:-Mn,Li,Na}"

# 阶段 4: 外加恒定电场 NEMD (run_efield_md.py) 参数
RUN_EFIELD_MD="${RUN_EFIELD_MD:-0}"                        # 1=自动运行外加电场 MD; 0=跳过
EFIELD_OUTDIR="${EFIELD_OUTDIR:-efield_1V_500ps}"          # 电场输出目录 (相对路径基于 WORK_DIR)
EFIELD_VOLTAGE_V="${EFIELD_VOLTAGE_V:-1.0}"                # 电势差 (V)
EFIELD_AXIS="${EFIELD_AXIS:--z}"                           # 电场方向 (-z 自上而下)
EFIELD_RAMP_PS="${EFIELD_RAMP_PS:-20.0}"                   # 线性爬坡时长 (ps)
EFIELD_CHARGE_MODE="${EFIELD_CHARGE_MODE:-neutral}"        # neutral(方案A) | cations_balanced(方案B)
EFIELD_CHARGES="${EFIELD_CHARGES:-Li:1,Na:1,Mn:2}"         # 阳离子形式电荷
EFIELD_CHARGE_SCALE="${EFIELD_CHARGE_SCALE:-1.0}"          # 有效电荷缩放因子 (默认 1.0, 可设 0.8)
EFIELD_ENSEMBLE="${EFIELD_ENSEMBLE:-NVT}"
EFIELD_TEMP="${EFIELD_TEMP:-298.0}"
EFIELD_DURATION_PS="${EFIELD_DURATION_PS:-500}"
EFIELD_DT="${EFIELD_DT:-1.0}"
EFIELD_DUMP_PS="${EFIELD_DUMP_PS:-0.5}"
EFIELD_FRICTION="${EFIELD_FRICTION:-0.002}"
EFIELD_D3="${EFIELD_D3:-$D3_MODE}"

# 运行方式 (1=后台运行, 0=前台运行)
BACKGROUND="${BACKGROUND:-1}"
CONSOLE_LOG="${CONSOLE_LOG:-}"
# =====================================================================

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
EFIELD_OUTDIR_ABS="$(_abs_path "$EFIELD_OUTDIR")"
EFIELD_ANALYZE_ABS="${EFIELD_OUTDIR_ABS}/analysis"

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

SKIP_FOLLOWUP=0
for arg in "$@"; do
    if [ "$arg" = "--dry-run" ] || [ "$arg" = "--bench" ]; then
        SKIP_FOLLOWUP=1
    fi
done

# ---- 阶段 1: equil21_fast.py ----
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

# ---- 阶段 2: run_prod_md.py ----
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

# ---- 阶段 3: analyze_md.py (prod) ----
CMD_ANA=(
    "$PYTHON_BIN" -u "${SCRIPT_DIR}/analyze_md.py"
    --traj "${PROD_OUTDIR_ABS}/prod_traj.extxyz"
    --timeseries "${PROD_OUTDIR_ABS}/prod_timeseries.csv"
    --species "$ANALYZE_SPECIES"
    --temperature "$PROD_MD_TEMP"
    --outdir "$ANALYZE_OUTDIR_ABS"
)

# ---- 阶段 4: run_efield_md.py ----
CMD_EFIELD=(
    "$PYTHON_BIN" -u "${SCRIPT_DIR}/run_efield_md.py"
    --equil-dir "$OUTDIR_ABS"
    --outdir "$EFIELD_OUTDIR_ABS"
    --model "$MODEL_PATH"
    --head "$HEAD"
    --voltage-V "$EFIELD_VOLTAGE_V"
    --axis="$EFIELD_AXIS"
    --ramp-ps "$EFIELD_RAMP_PS"
    --charge-mode "$EFIELD_CHARGE_MODE"
    --charges "$EFIELD_CHARGES"
    --charge-scale "$EFIELD_CHARGE_SCALE"
    --ensemble "$EFIELD_ENSEMBLE"
    --temp "$EFIELD_TEMP"
    --duration-ps "$EFIELD_DURATION_PS"
    --dt "$EFIELD_DT"
    --dump-ps "$EFIELD_DUMP_PS"
    --friction "$EFIELD_FRICTION"
    --d3 "$EFIELD_D3"
    --d3-cutoff "$D3_CUTOFF"
    --d3-smooth "$D3_SMOOTH"
    --d3-skin "$D3_SKIN"
    --gpu "$GPU_ID"
    --threads "$THREADS"
)

# ---- 阶段 5: analyze_md.py (efield) ----
CMD_ANA_EFIELD=(
    "$PYTHON_BIN" -u "${SCRIPT_DIR}/analyze_md.py"
    --traj "${EFIELD_OUTDIR_ABS}/efield_traj.extxyz"
    --timeseries "${EFIELD_OUTDIR_ABS}/efield_timeseries.csv"
    --species "$ANALYZE_SPECIES"
    --temperature "$EFIELD_TEMP"
    --outdir "$EFIELD_ANALYZE_ABS"
)

run_pipeline() {
    cd "$WORK_DIR"
    if [ "$RUN_EQUIL" = "1" ]; then
        echo ">>> [Stage 1/5] 启动 21 步平衡: ${CMD_EQUIL[*]}"
        "${CMD_EQUIL[@]}"
    fi

    if [ "$SKIP_FOLLOWUP" = "1" ]; then
        echo ">>> 干跑/测速完成，已跳过后续阶段。"
        return 0
    fi

    if [ "$RUN_PROD_MD" = "1" ]; then
        echo ""
        echo ">>> [Stage 2/5] 启动零场成品演化 (run_prod_md.py):"
        echo "    ${CMD_PROD[*]}"
        "${CMD_PROD[@]}"

        if [ "$RUN_ANALYZE" = "1" ]; then
            echo ""
            echo ">>> [Stage 3/5] 零场成品完成，自动运行后处理分析 (analyze_md.py):"
            echo "    ${CMD_ANA[*]}"
            "${CMD_ANA[@]}"
        fi
    fi

    if [ "$RUN_EFIELD_MD" = "1" ]; then
        echo ""
        echo ">>> [Stage 4/5] 启动外加电场 NEMD (run_efield_md.py):"
        echo "    ${CMD_EFIELD[*]}"
        "${CMD_EFIELD[@]}"

        if [ "$RUN_ANALYZE" = "1" ]; then
            echo ""
            echo ">>> [Stage 5/5] 电场 MD 完成，自动运行漂移/迁移率分析 (analyze_md.py):"
            echo "    ${CMD_ANA_EFIELD[*]}"
            "${CMD_ANA_EFIELD[@]}"
        fi
    fi
    echo ">>> 全流程全部完成!"
}

echo "========================================================================"
echo "代码目录   : $SCRIPT_DIR"
echo "工作目录   : $WORK_DIR"
echo "输入结构   : $INPUT_ABS"
[ "$RUN_EQUIL" = "1" ] && echo "阶段1输出  : $OUTDIR_ABS (equil21_fast.py)"
if [ "$RUN_PROD_MD" = "1" ] && [ "$SKIP_FOLLOWUP" = "0" ]; then
    echo "阶段2输出  : $PROD_OUTDIR_ABS (run_prod_md.py: ${PROD_MD_ENSEMBLE} ${PROD_MD_TEMP}K, ${PROD_MD_DURATION_PS} ps)"
    [ "$RUN_ANALYZE" = "1" ] && echo "阶段3输出  : $ANALYZE_OUTDIR_ABS (analyze_md.py)"
fi
if [ "$RUN_EFIELD_MD" = "1" ] && [ "$SKIP_FOLLOWUP" = "0" ]; then
    echo "阶段4输出  : $EFIELD_OUTDIR_ABS (run_efield_md.py: ${EFIELD_VOLTAGE_V}V ${EFIELD_AXIS}, mode=${EFIELD_CHARGE_MODE}, scale=${EFIELD_CHARGE_SCALE}, ${EFIELD_DURATION_PS} ps)"
    [ "$RUN_ANALYZE" = "1" ] && echo "阶段5输出  : $EFIELD_ANALYZE_ABS (analyze_md.py + 电场漂移/迁移率)"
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
