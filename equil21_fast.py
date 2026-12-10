#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
equil21_fast.py —— 21 步压缩/解压缩平衡 + 成品采样 (ASE + MACE [+ GPU DFT-D3]) · v2.1 (加速优化版)
==================================================================================================
协议与原 21step_equil.py 一致 (7 个 600K-NVT → 300K-NVT → 目标压力 NPT 循环,
压力路径 1000 → 30000 → 50000 → 25000 → 5000 → 500 → 1 bar, 第 21 步 298K/1atm 长程平衡)。
v2 在其后追加 "成品采样" 阶段, 用于离子扩散 / 捕获 / 停留时间分析:
  每个采样温度 T:  [NPT T/1atm 再平衡] → 晶胞设为后半段平均体积 → [NVT(Bussi) 成品, 记录未 wrap 轨迹]

v2.1 加速与兼容增强
  1. 自动预加载 site-packages/nvidia/cublas/lib/libcublas.so.12 与 cuequivariance_ops (免手动 export LD_LIBRARY_PATH)
  2. 新增 --fast-preset 一键极速预设 (自动开启 TF32 + 平衡期 HMR/dt=2fs + NPT stress-interval=4 + CuEq + GPU 邻居表,
     成品采样阶段自动恢复真实原子质量与 prod-dt=1.0 fs, 兼顾极速与动力学精度)
  3. 同时兼容新版 accel.py (load_engines + D3) 与旧版 accel.py (load_base_calculator + FastMACECalculator)
  4. 修复 ASE extxyz 写出时因历史注释行非字符串键 (如 1=T) 引发的 TypeError

用法
  python equil21_fast.py --input structure.xyz --model mace-mh-0.model --outdir run1 --fast-preset --gpu 0
  python equil21_fast.py --input structure.xyz --model mace-mh-0.model --outdir run1 --dry-run
  python equil21_fast.py ... --resume                              # 中断后续跑
  python equil21_fast.py --engine toy --scale 0.0005 --prod-ps 2 --outdir smoke --device cpu  # 无 GPU 流程自检
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
import json
import logging
import os
import re
import signal
import site
import socket
import sys
import time

import numpy as np
from ase import units
from ase.data import atomic_masses
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import FIRE, LBFGS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accel  # noqa: E402

VERSION = "2.1"
DEFAULT_MODEL = "/home03/alywin/model/mace-mh-0.model"
BOUND_CHECK_TOL = 1e-7    # Å: 观察者处键越界兜底检查的阈值 (远大于投影残余 1e-9)

# ============================================================================
# 0. 21 步协议 (idx, cycle, ensemble, T_K, P_bar, duration_ps, purpose)
# ============================================================================
PROTOCOL = [
    (1,  1, "NVT", 600,  None,     50, "高温退火，增加链段运动"),
    (2,  1, "NVT", 300,  None,    100, "降温至室温，稳定构象"),
    (3,  1, "NPT", 300,  1000,     50, "初始轻微加压"),
    (4,  2, "NVT", 600,  None,     50, "高温退火"),
    (5,  2, "NVT", 300,  None,    100, "降温"),
    (6,  2, "NPT", 300,  30000,    50, "极高压压缩，消除空隙"),
    (7,  3, "NVT", 600,  None,     50, "高温退火"),
    (8,  3, "NVT", 300,  None,    100, "降温"),
    (9,  3, "NPT", 300,  50000,    50, "最高压压缩，达到最大密度"),
    (10, 4, "NVT", 600,  None,     50, "高温退火"),
    (11, 4, "NVT", 300,  None,    100, "降温"),
    (12, 4, "NPT", 300,  25000,    50, "开始逐步解压"),
    (13, 5, "NVT", 600,  None,     50, "高温退火"),
    (14, 5, "NVT", 300,  None,    100, "降温"),
    (15, 5, "NPT", 300,  5000,     50, "进一步解压"),
    (16, 6, "NVT", 600,  None,     50, "高温退火"),
    (17, 6, "NVT", 300,  None,    100, "降温"),
    (18, 6, "NPT", 300,  500,      50, "接近常压"),
    (19, 7, "NVT", 600,  None,     50, "最后一次高温退火"),
    (20, 7, "NVT", 300,  None,    100, "降温"),
    (21, 7, "NPT", 298,  1.01325,  800, "常温常压长程平衡，稳定密度"),  # 1.01325 bar = 1 atm
]
POST_IDX = 22
PROD_BASE = 31
P_ATM = 1.01325
TS_COLS = ["step", "cycle", "ensemble", "kind", "t_ps", "dt_fs", "L_A", "V_A3", "T_K", "T_target_K",
           "rho_gcm3", "E_model_eV", "E_bias_eV", "P_bar", "P_target_bar", "bond_max_ratio"]
STEP_RE = re.compile(r"^step_(\d+)\.traj$")
RESTART_FILES = ("restart.traj", "restart.json")
OUT_FILES = ("bonds.json", "equil_log.json", "timeseries.csv", "run_meta.json",
             "final_equilibrated.traj", "final_equilibrated.xyz", "diagnostic_report.md")


class GracefulStop(Exception):
    """收到终止信号: 已在可安全的位置存档, 向上层退出。"""


class StepUnstable(Exception):
    """数值失稳 (NaN/Inf 或温度爆炸): 触发步入口的 dt 减半重试。"""


@dataclasses.dataclass
class Spec:
    idx: int
    cycle: int
    ens: str
    T: float
    P: float | None
    dur_ps: float            # 已乘 --scale
    purpose: str = ""
    t0_ps: float = 0.0       # 步起点的累计物理时间
    kind: str = "equil"      # equil / post / prod_npt / prod_nvt
    dt_fs: float = 1.0
    record: bool = False     # 是否记录成品轨迹


log = logging.getLogger("21step")


# ============================================================================
# 1. 参数 / 环境 / CUDA 加速库预加载 / 日志
# ============================================================================
def _head(a):
    return None if (a.head is None or str(a.head).lower() in ("none", "")) else a.head


def _bootstrap_cuda_libs():
    """在 import torch/cuequivariance 前自动预加载 pip 安装的 libcublas.so.12 与 libcue_ops.so,
    避免系统旧版 CUDA 12.1 libcublas 覆盖 nvidia-cublas-cu12>=12.5 导致 CuEq 加载失败。"""
    sp_dirs = []
    try:
        sp_dirs.extend(site.getsitepackages())
    except Exception:  # noqa: BLE001
        pass
    for p in sys.path:
        if p and "site-packages" in p and p not in sp_dirs:
            sp_dirs.append(p)

    extra_lib_dirs = []
    for sp in sp_dirs:
        for rel in ("nvidia/cublas/lib", "cuequivariance_ops/lib"):
            d = os.path.join(sp, rel)
            if os.path.isdir(d) and d not in extra_lib_dirs:
                extra_lib_dirs.append(d)

    if extra_lib_dirs:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [x for x in cur.split(":") if x]
        new_parts = [d for d in extra_lib_dirs if d not in parts]
        if new_parts:
            os.environ["LD_LIBRARY_PATH"] = ":".join(new_parts + parts)

    # RTLD_GLOBAL 预加载 libcublas.so.12，确保当前进程无需外部 export LD_LIBRARY_PATH 也能解析符号
    for d in extra_lib_dirs:
        for soname in ("libcublasLt.so.12", "libcublas.so.12"):
            fp = os.path.join(d, soname)
            if os.path.isfile(fp):
                try:
                    ctypes.CDLL(fp, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="21 步平衡 + 成品采样 (ASE + MACE [+D3]) · v2.1 加速版",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("输入 / 输出 / 运行环境")
    g.add_argument("--input", default="packed_dense_22A.xyz", help="初始结构 (extxyz 等 ASE 可读格式)")
    g.add_argument("--cell", type=float, nargs=3, default=None,
                   help="起始盒边长 (Å); 默认读取输入文件: Lattice=... 或第二行注释 cell=...")
    g.add_argument("--outdir", default="21step_out", help="输出目录 (检查点/日志/诊断/轨迹)")
    g.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    g.add_argument("--device", default="cuda", help="torch 设备 (cuda / cpu)")
    g.add_argument("--threads", type=int, default=4, help="CPU 线程数")
    g.add_argument("--seed", type=int, default=42, help="随机种子")
    g.add_argument("--fast-preset", action="store_true",
                   help="一键极速预设: 自动开启 --tf32, 平衡期 --hmr --dt 2.0, NPT --stress-interval 4, "
                        "--cueq on, --nl-backend auto (成品阶段自动恢复真实质量与 prod-dt=1.0 fs)")

    g = p.add_argument_group("计算器 / 模型")
    g.add_argument("--model", default=DEFAULT_MODEL, help="MACE 模型路径")
    g.add_argument("--head", default="omat_pbe", help="MACE 多头模型的头 (单头/蒸馏模型用 none)")
    g.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="模型精度")
    g.add_argument("--engine", default="fast", choices=["fast", "standard", "emt", "toy"],
                   help="fast=快速 MACE 引擎 (失败回退标准+CuEq); standard=标准 MACECalculator; "
                        "emt / toy=无 GPU 流程自检 (toy 无物理意义)")
    g.add_argument("--skin", type=float, default=0.5, help="MACE 邻居表 skin (Å)")
    g.add_argument("--nl-backend", default="auto", choices=["auto", "nvalchemi", "cpu"],
                   help="MACE 邻居表后端: auto=GPU 上优先 nvalchemi")
    g.add_argument("--cueq", default="on", choices=["on", "off"], help="cuEquivariance 内核 (失败自动回退)")
    g.add_argument("--tf32", action="store_true", help="允许 TF32 矩阵乘 (A30/A100 上更快, 精度略降)")
    g.add_argument("--npt-backend", default="auto", choices=["auto", "fast", "standard"],
                   help="NPT 后端: auto=体积应变核对通过才用快速后端")
    g.add_argument("--strain-test", type=float, default=0.005, help="启动核对的体积应变幅度")
    g.add_argument("--stress-interval", type=int, default=1,
                   help="NPT 每 N 步真正计算一次应力 (其余复用); 1=每步精确; taup=1000 fs 时 4~5 安全")

    g = p.add_argument_group("色散校正 DFT-D3(BJ)")
    g.add_argument("--d3", default="auto", choices=["auto", "on", "off"],
                   help="auto: PBE 类 head (omat_pbe/mp_pbe/...) 自动加; omol/wB97M/spice 等已含色散的不加")
    g.add_argument("--d3-cutoff", type=float, default=15.0, help="D3 二体/CN 截断 (Å)")
    g.add_argument("--d3-smooth", type=float, default=2.0, help="D3 s5 平滑宽度 (Å), skin>0 时必须 >0")
    g.add_argument("--d3-skin", type=float, default=1.0, help="D3 邻居表 skin (Å)")
    g.add_argument("--d3-params", default=None,
                   help="自定义 BJ 参数 's6,a1,s8,a2' (a2 单位 Bohr); 默认 PBE: 1.0,0.4289,0.7875,4.4407")
    g.add_argument("--d3-backend", default="auto", choices=["auto", "nvalchemi", "torch-dftd"])

    g = p.add_argument_group("MD 参数 / 加速 / 稳健性 (平衡阶段)")
    g.add_argument("--dt", type=float, default=1.0, help="平衡阶段 MD 步长 (fs); 配合 --hmr 可用 2.0")
    g.add_argument("--hmr", action="store_true", help="平衡阶段氢质量重分配 (成品阶段默认恢复真实质量)")
    g.add_argument("--hmr-mass", type=float, default=3.024, help="HMR 后氢原子质量 (amu)")
    g.add_argument("--friction", type=float, default=0.01, help="Langevin 摩擦系数 (1/fs)")
    g.add_argument("--scale", type=float, default=1.0, help="所有步骤时长缩放 (0.01=先跑 1/100 验证)")
    g.add_argument("--max-dt-retries", type=int, default=2, help="数值失稳时单步减半 dt 的最大次数")
    g.add_argument("--max-T-factor", type=float, default=4.0, help="瞬时温度超过目标的此倍数即判定失稳")
    g.add_argument("--nvt-temp", type=float, default=600.0, help="高温退火温度 (K)")
    g.add_argument("--nvt-ramp-ps", type=float, default=0.0, help="NVT 线性升温时长 (ps); 0=直接按目标温度初始化")
    g.add_argument("--taut-fs", type=float, default=100.0, help="NPT 温度耦合时间常数 (fs)")
    g.add_argument("--taup-fs", type=float, default=1000.0, help="NPT 压力耦合时间常数 (fs)")
    g.add_argument("--npt21-mode", default="berendsen", choices=["berendsen", "pr"], help="第 21 步压浴")
    g.add_argument("--pr-ttime-fs", type=float, default=100.0, help="PR 热浴时间常数 (fs)")
    g.add_argument("--pr-ptime-fs", type=float, default=500.0, help="PR 压浴特征时间 (fs)")
    g.add_argument("--pr-bulkmod", type=float, default=0.01, help="PR 压浴体模量 (eV/Å^3)")
    g.add_argument("--last-npt-ps", type=float, default=None, help="覆盖第 21 步时长 (ps), 默认 800")
    g.add_argument("--post-npt-ps", type=float, default=0.0, help="第 21 步后追加 NPT 时长 (ps); 0=不追加")

    g = p.add_argument_group("成品采样 (离子扩散 / 捕获 / 停留时间)")
    g.add_argument("--prod-temps", type=float, nargs="+", default=[298.0],
                   help="采样温度 (K), 可多个 (如 298 333 363) 用于 Arrhenius; 依次从上一个温度的末态继续")
    g.add_argument("--prod-npt-ps", type=float, default=100.0, help="每个温度采样前的 NPT 再平衡 (ps); 0=跳过")
    g.add_argument("--prod-ps", type=float, default=1000.0, help="每个温度的成品 NVT 时长 (ps); 0=不采样")
    g.add_argument("--prod-dt", type=float, default=1.0, help="成品阶段步长 (fs)")
    g.add_argument("--prod-thermostat", default="bussi", choices=["bussi", "langevin", "nve"],
                   help="成品热浴: bussi (CSVR, 对扩散扰动最小); langevin 用 --prod-friction")
    g.add_argument("--prod-taut-fs", type=float, default=100.0, help="Bussi 时间常数 (fs)")
    g.add_argument("--prod-friction", type=float, default=0.001, help="成品 Langevin 摩擦 (1/fs)")
    g.add_argument("--prod-save-fs", type=float, default=100.0, help="轨迹保存间隔 (fs), 需为 prod-dt 整数倍")
    g.add_argument("--prod-hmr", default="off", choices=["off", "keep"],
                   help="off=成品阶段恢复真实质量 (动力学可信); keep=保留 HMR")
    g.add_argument("--prod-volume", default="mean", choices=["mean", "last"],
                   help="成品 NVT 盒子: mean=前一 NPT 后半段平均体积; last=沿用末帧")
    g.add_argument("--no-auto-analyze", action="store_true", help="结束后不自动运行离子输运分析")

    g = p.add_argument_group("能量最小化")
    g.add_argument("--fmax", type=float, default=0.5, help="LBFGS 收敛判据 (eV/Å)")
    g.add_argument("--min-steps1", type=int, default=5000, help="FIRE 最大步数")
    g.add_argument("--min-steps2", type=int, default=2000, help="LBFGS 最大步数")
    g.add_argument("--min-maxstep", type=float, default=0.1, help="FIRE/LBFGS 单步最大位移上限 (Å, 默认 0.1 防爆炸)")
    g.add_argument("--min-log-interval", type=int, default=25, help="Step 0 最小化进度日志间隔 (步, 默认 25)")
    g.add_argument("--min-overlap-abort", type=float, default=0.5, help="最小化前若存在间距 < 该阈值 (Å) 的重叠原子对则立即报错中止 (0=禁用)")

    g = p.add_argument_group("键守卫 (防断键)")
    g.add_argument("--bonds", default="detect", choices=["detect", "off"],
                   help="detect=最小化后按共价半径识别键并守卫 (排除金属阳离子); off=不守卫")
    g.add_argument("--bonds-file", default=None, help="键对文件 (每行 'i j', 0-based), 覆盖自动识别")
    g.add_argument("--exclude-elements", default="auto",
                   help="不参与成键识别的元素: auto=金属阳离子 (碱/碱土/Al/过渡金属/镧锕系); "
                        "或显式列表 'Li,Na,Mn'; 空串=不排除")
    g.add_argument("--bond-tolerance", type=float, default=1.25, help="共价半径和的倍数阈值")
    g.add_argument("--bond-k", type=float, default=10.0, help="守卫弹簧常数 (eV/Å^2)")
    g.add_argument("--bond-stretch", type=float, default=0.15,
                   help="rt = d0·(1+stretch): 硬约束上限, 键长永不超过 rt")
    g.add_argument("--bond-soft-frac", type=float, default=accel.SOFT_ONSET_FRAC,
                   help="软势开始作用的位置 = d0·(1+soft_frac·stretch), 应 ≤ 1")
    g.add_argument("--bond-hard", default="on", choices=["on", "off"],
                   help="on=硬约束 BondBound (保证不断开); off=仅软势")
    g.add_argument("--release-step", type=int, default=0,
                   help="第 N 步完成后解除软势 (硬约束始终保留; 0=全程)")

    g = p.add_argument_group("运行控制 / 诊断")
    g.add_argument("--log-interval", type=int, default=200, help="日志与时序记录间隔 (步)")
    g.add_argument("--ckpt-ps", type=float, default=20.0, help="步内断点存档间隔 (ps)")
    g.add_argument("--resume", action="store_true", help="从检查点续跑")
    g.add_argument("--fresh", action="store_true", help="清除输出目录中的检查点后从头运行")
    g.add_argument("--dry-run", action="store_true", help="只打印计划, 不运行")
    g.add_argument("--bench", action="store_true", help="性能基准: 对比快速/标准后端 steps/s, 估算全程耗时")
    g.add_argument("--bench-steps", type=int, default=300, help="基准测试的测量步数")
    p.add_argument("--_test-stop-after", dest="test_stop_after", type=int, default=0,
                   help=argparse.SUPPRESS)  # 测试钩子: 第 N 次观察者回调后模拟 SIGTERM
    a = p.parse_args(argv)

    # 一键极速预设: 仅在用户未显式修改对应参数时应用安全加速值
    if a.fast_preset:
        a.tf32 = True
        a.hmr = True
        if a.dt == 1.0:
            a.dt = 2.0
        if a.stress_interval == 1:
            a.stress_interval = 4
        a.cueq = "on"
        a.nl_backend = "auto"

    if a.bond_soft_frac > 1.0:
        p.error("--bond-soft-frac 必须 ≤ 1")
    if a.prod_ps > 0 and len(a.prod_temps) > 30:
        p.error("--prod-temps 最多 30 个")
    if a.device.startswith("cuda") and a.engine in ("fast", "standard") and not str(a.gpu).isdigit():
        p.error(f"--gpu 应为 GPU 编号 (如 0 或 1), 当前为 {a.gpu!r}。"
                "常见原因: 参数顺序错位 (结构 模型 GPU 输出目录)")
    return a


def setup_env(args):
    """必须在 import torch 之前调用 (accel 中的模型加载是惰性的)。"""
    _bootstrap_cuda_libs()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(args.threads)
    os.environ.setdefault("WARP_CACHE_PATH", os.path.abspath(".warp_cache"))
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def uses_torch(a):
    return a.engine in ("fast", "standard") or (a.d3 != "off" and a.engine == "emt")


def check_torch(a):
    import torch  # noqa: E402  (环境变量已在 setup_env 中设置)
    torch.set_num_threads(int(a.threads))
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit(f"CUDA 不可用 (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}); "
                             "请用 nvidia-smi 确认该编号 GPU 存在且空闲; 无 GPU 流程自检可用 --engine toy --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32)
        torch.backends.cudnn.allow_tf32 = bool(a.tf32)


def setup_logging(outdir):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname).1s | %(message)s", "%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(outdir, "run.log"), mode="a", encoding="utf-8")
    sh = logging.StreamHandler(sys.stdout)
    for h in (fh, sh):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def get_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:  # noqa: BLE001
        return "unknown"


def fmt_dur(seconds):
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    if seconds < 86400:
        return f"{seconds / 3600:.2f}h"
    return f"{seconds / 86400:.2f}d"


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def density(atoms):
    """g/cm^3: 质量 amu / 体积 Å^3 × 1.66054 (用真实元素质量, 不受 HMR 影响)。"""
    return float(np.sum(atomic_masses[atoms.numbers]) / atoms.get_volume() * 1.66054)


def true_masses(atoms):
    return atomic_masses[atoms.numbers].copy()


def resolve_d3(a):
    """返回 (conf 或 None, 原因说明)。"""
    if a.engine == "toy":
        return None, "toy 引擎 (流程自检), 不加 D3"
    if a.d3 == "off":
        return None, "用户关闭 (--d3 off)"
    head = (_head(a) or "").lower()
    if a.d3 == "auto":
        if any(t in head for t in ("omol", "wb97", "spice", "mp2", "ccsd")):
            return None, f"head={head}: 参考泛函已含色散 (ωB97M-V 等), 不重复加 D3"
        if "r2scan" in head and not a.d3_params:
            return None, "r2SCAN head 需要 r2SCAN 专用阻尼参数 (--d3-params), auto 模式不加"
        if a.engine == "emt":
            return None, "EMT 流程自检, 不加 D3"
    params, custom = dict(s6=1.0, a1=0.4289, s8=0.7875, a2=4.4407), False
    if a.d3_params:
        v = [float(x) for x in a.d3_params.split(",")]
        if len(v) != 4:
            raise SystemExit("--d3-params 格式: s6,a1,s8,a2")
        params, custom = dict(s6=v[0], a1=v[1], s8=v[2], a2=v[3]), True
    conf = dict(cutoff=a.d3_cutoff, smooth=a.d3_smooth, skin=a.d3_skin, params=params,
                params_custom=custom, backend=a.d3_backend)
    why = (f"head={head or 'default'} 为 PBE 类 (无色散) → 叠加 D3(BJ)" if a.d3 == "auto" else "用户开启 (--d3 on)")
    return conf, why


def d3_summary(conf):
    if not conf:
        return "off"
    p = conf["params"]
    return (f"BJ s6={p['s6']} a1={p['a1']} s8={p['s8']} a2={p['a2']} rc={conf['cutoff']} "
            f"smooth={conf['smooth']}")


# ============================================================================
# 2. 调度表
# ============================================================================
def build_schedule(args):
    sched = []
    for idx, cycle, ens, T, P, dur, purpose in PROTOCOL:
        if idx == 21 and args.last_npt_ps:
            dur = args.last_npt_ps
        if ens == "NVT" and T == 600:
            T = args.nvt_temp
        sched.append(Spec(idx, cycle, ens, float(T), P, float(dur) * args.scale, purpose,
                          kind="equil", dt_fs=args.dt))
    if args.post_npt_ps > 0:
        sched.append(Spec(POST_IDX, 8, "NPT", 298.0, P_ATM, args.post_npt_ps * args.scale,
                          "追加 NPT (298K/1atm)", kind="post", dt_fs=args.dt))
    if args.prod_ps > 0:
        for i, T in enumerate(args.prod_temps):
            base = PROD_BASE + 2 * i
            if args.prod_npt_ps > 0:
                sched.append(Spec(base, 9 + i, "NPT", float(T), P_ATM, args.prod_npt_ps * args.scale,
                                  f"采样前再平衡 NPT {T:g}K/1atm", kind="prod_npt", dt_fs=args.prod_dt))
            sched.append(Spec(base + 1, 9 + i, "NVT", float(T), None, args.prod_ps * args.scale,
                              f"成品 NVT {T:g}K ({args.prod_thermostat}), 记录轨迹", kind="prod_nvt",
                              dt_fs=args.prod_dt, record=True))
    t = 0.0
    for s in sched:
        s.t0_ps = t
        t += s.dur_ps
    return sched


def t_at(sched, idx):
    for s in sched:
        if s.idx >= idx:
            return s.t0_ps
    return sched[-1].t0_ps + sched[-1].dur_ps


def spec_by_idx(sched, idx):
    for s in sched:
        if s.idx == idx:
            return s
    return None


def print_plan(args, sched, n_atoms=None):
    log.info("=" * 100)
    log.info("21 步平衡 + 成品采样计划 v%s (scale=%.3g, engine=%s, fast-preset=%s, HMR=%s, TF32=%s, 键守卫=%s)",
             VERSION, args.scale, args.engine, "开" if args.fast_preset else "关",
             "开" if args.hmr else "关", "开" if args.tf32 else "关", args.bonds)
    total_ps, total_steps, n_frames = 0.0, 0, 0
    for s in sched:
        ns = max(1, int(round(s.dur_ps * 1000.0 / s.dt_fs)))
        total_ps += s.dur_ps
        total_steps += ns
        if s.record:
            n_frames += int(s.dur_ps * 1000.0 / args.prod_save_fs) + 1
        plabel = "-" if s.P is None else f"{s.P:.6g} bar"
        log.info("  Step %2d | %-8s| %s | T=%5.0f K | P=%11s | %9.4g ps | dt=%.2g | %9d 步 | %s",
                 s.idx, s.kind, s.ens, s.T, plabel, s.dur_ps, s.dt_fs, ns, s.purpose)
    log.info("  合计: %.4g ps ≈ %.3f M 步", total_ps, total_steps / 1e6)
    if n_frames:
        size = f" ≈ {n_frames * n_atoms * 12 / 1e9:.2f} GB" if n_atoms else ""
        log.info("  成品轨迹: %d 帧 (每 %.0f fs 一帧)%s", n_frames, args.prod_save_fs, size)
    log.info("=" * 100)


# ============================================================================
# 3. 运行上下文
# ============================================================================
def _plain(atoms):
    """副本, 去掉不可序列化的约束与非字符串 info 键 (防止 ASE extxyz 写出报错)。"""
    a = atoms.copy()
    a.set_constraint()
    a.info = {k: v for k, v in a.info.items() if isinstance(k, str)}
    return a


class Ctx:
    def __init__(self, args, sched):
        self.args = args
        self.sched = sched
        self.outdir = args.outdir
        self.total_ps = sched[-1].t0_ps + sched[-1].dur_ps
        self.has_v2_accel = hasattr(accel, "load_engines")
        self.eng_main = None
        self.std_factory = None
        self.kind_nvt = None
        self.engine_info = {}
        self.d3_conf, self.d3_reason = None, ""
        self.base_nvt = None
        self.base_npt = None
        self.npt_choice = None
        self.npt_info = {}
        self.std_calc = None
        self.guard_ii = self.guard_jj = self.guard_rt = None   # 软势 (rt_soft)
        self.mon_ii = self.mon_jj = self.mon_rt = None         # 全部成键 (rt), 用于监测与硬约束
        self.hard = None                                       # BondBound 硬约束
        self.equil_rows = []
        self.n_atoms = None
        self.stop_requested = False
        self.in_md = False
        self.md_calls = 0
        self.frames = []

    # ---- 路径 ----
    def path(self, name):
        return os.path.join(self.outdir, name)

    def prod_dir(self, spec):
        return self.path(f"prod_T{spec.T:g}")

    # ---- 计算器 ----
    def std_engines(self):
        if self.std_factory is None:
            return self.eng_main
        return self.std_factory()

    def get_std(self):
        if self.std_calc is None:
            if self.has_v2_accel:
                self.std_calc = accel.ModelCalculator(self.std_engines(), "standard")
            else:
                self.std_calc = accel.load_standard_calculator(self.args.model, _head(self.args), self.args.dtype, d3_conf=self.d3_conf, device=self.args.device, stress_interval=self.args.stress_interval)
        return self.std_calc

    def set_bonds(self, rows):
        if not rows:
            self.guard_ii = self.guard_jj = self.guard_rt = None
            self.mon_ii = self.mon_jj = self.mon_rt = None
            self.hard = None
            return
        self.mon_ii, self.mon_jj, self.mon_rt = accel.bond_arrays(rows, "rt")
        self.guard_ii, self.guard_jj, self.guard_rt = accel.bond_arrays(rows, "rt_soft")
        self.hard = (accel.BondBound(self.mon_ii, self.mon_jj, self.mon_rt)
                     if self.args.bond_hard == "on" else None)

    def bind(self, atoms, ens, idx):
        atoms.calc = self.calc_for(ens, idx)
        atoms.set_constraint([self.hard] if self.hard is not None else [])
        return atoms

    def enforce(self, atoms):
        if self.hard is not None:
            atoms.set_positions(atoms.get_positions())
            atoms.set_momenta(atoms.get_momenta())
        return atoms

    def bond_ratio(self, atoms):
        if self.mon_ii is None:
            return float("nan")
        return accel.bond_max_ratio(atoms, self.mon_ii, self.mon_jj, self.mon_rt)

    def hard_row(self, atoms):
        st = self.hard.stats if self.hard is not None else {}
        return {"bond_max_ratio": round(self.bond_ratio(atoms), 9),
                "hard_calls": st.get("calls", 0), "hard_active": st.get("active_calls", 0),
                "hard_max_overshoot_A": round(st.get("max_overshoot_A", 0.0), 9),
                "hard_max_residual_A": round(st.get("max_residual_A", 0.0), 12),
                "hard_unconverged": st.get("unconverged", 0),
                "hard_iters_max": st.get("iters_max", 0),
                "hard_momentum_fixes": st.get("momentum_fixes", 0),
                "hard_observer_fixes": st.get("observer_fixes", 0)}

    def guard_active(self, idx):
        if self.guard_ii is None:
            return False
        r = self.args.release_step
        return r == 0 or idx <= r

    def calc_for(self, ens, idx):
        base = self.base_npt if ens == "NPT" else self.base_nvt
        if self.guard_active(idx):
            return accel.BondGuard(base, self.guard_ii, self.guard_jj, self.guard_rt, self.args.bond_k)
        return base

    @staticmethod
    def bias_of(atoms):
        calc = atoms.calc
        return float(getattr(calc, "last_bias_E", 0.0)) if isinstance(calc, accel.BondGuard) else 0.0

    # ---- 文件 ----
    def write_restart(self, atoms, spec, k, dt_fs):
        tmp = self.path("restart.tmp.traj")
        write(tmp, _plain(atoms))
        os.replace(tmp, self.path("restart.traj"))
        atomic_json(self.path("restart.json"), {
            "step": spec.idx, "k": int(k), "dt_fs": float(dt_fs), "ens": spec.ens, "kind": spec.kind,
            "t0_ps": spec.t0_ps, "t_ps": spec.t0_ps + k * dt_fs * 1e-3})

    def clear_restart(self):
        for n in RESTART_FILES:
            fp = self.path(n)
            if os.path.exists(fp):
                os.remove(fp)

    def save_step(self, atoms, idx):
        base = self.path(f"step_{idx:02d}")
        write(base + ".tmp.traj", _plain(atoms))
        os.replace(base + ".tmp.traj", base + ".traj")
        write(base + ".tmp.xyz", _plain(atoms), format="extxyz")
        os.replace(base + ".tmp.xyz", base + ".xyz")

    def save_log(self):
        atomic_json(self.path("equil_log.json"), self.equil_rows)

    def append_ts(self, rows):
        p = self.path("timeseries.csv")
        new = (not os.path.exists(p)) or os.path.getsize(p) == 0
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(TS_COLS)
            for r in rows:
                w.writerow([r.get(c) for c in TS_COLS])

    def truncate_ts(self, t_resume):
        p = self.path("timeseries.csv")
        if not os.path.exists(p):
            return
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) <= 1:
            return
        head, body = rows[0], rows[1:]
        if head != TS_COLS:
            log.warning("[resume] timeseries.csv 表头与当前版本不同, 已改名备份为 timeseries_old.csv")
            os.replace(p, self.path("timeseries_old.csv"))
            return
        it = head.index("t_ps")
        keep = [r for r in body if float(r[it]) <= t_resume + 1e-9]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(keep)
        if len(keep) != len(body):
            log.info("[resume] 时序记录截断至 t=%.4f ps (丢弃 %d 条未完成记录)", t_resume, len(body) - len(keep))

    def npt_stats(self, spec, frac=0.5):
        """从 timeseries.csv 统计某 NPT 步后半段的体积/密度/压力。"""
        p = self.path("timeseries.csv")
        if not os.path.exists(p):
            return None
        t_from = spec.t0_ps + (1.0 - frac) * spec.dur_ps - 1e-9
        V, R, P = [], [], []
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    if int(r["step"]) != spec.idx or float(r["t_ps"]) < t_from:
                        continue
                    V.append(float(r["V_A3"]))
                    R.append(float(r["rho_gcm3"]))
                    if r.get("P_bar") not in (None, "", "None"):
                        P.append(float(r["P_bar"]))
                except (ValueError, KeyError):
                    continue
        if len(V) < 2:
            return None
        return {"mean_V_2h_A3": round(float(np.mean(V)), 3), "std_V_2h_A3": round(float(np.std(V)), 3),
                "mean_rho_2h": round(float(np.mean(R)), 5), "std_rho_2h": round(float(np.std(R)), 5),
                "mean_P_2h_bar": round(float(np.mean(P)), 1) if P else None, "n_2h": len(V)}

    def last_npt_volume(self):
        for r in reversed(self.equil_rows):
            if r.get("ensemble") == "NPT" and r.get("mean_V_2h_A3"):
                return float(r["mean_V_2h_A3"]), int(r["step"])
        return None, None

    # ---- 成品轨迹 ----
    def record_frame(self, atoms, spec, k, dt_fs):
        t_rel = k * dt_fs * 1e-3
        self.frames.append((spec.t0_ps + t_rel, t_rel, atoms.get_positions().astype(np.float32),
                            atoms.cell.array.astype(np.float32)))

    def flush_frames(self, spec):
        if not self.frames:
            return
        d = self.prod_dir(spec)
        os.makedirs(d, exist_ok=True)
        ids = [int(m.group(1)) for f in os.listdir(d) for m in [re.match(r"^chunk_(\d+)\.npz$", f)] if m]
        n = (max(ids) + 1) if ids else 0
        tmp = os.path.join(d, f"chunk_{n:05d}.tmp.npz")
        np.savez(tmp, t_ps=np.array([f[0] for f in self.frames]), t_rel_ps=np.array([f[1] for f in self.frames]),
                 pos=np.stack([f[2] for f in self.frames]), cell=np.stack([f[3] for f in self.frames]))
        os.replace(tmp, os.path.join(d, f"chunk_{n:05d}.npz"))
        self.frames.clear()

    def write_prod_meta(self, atoms, spec, dt_fs):
        a = self.args
        d = self.prod_dir(spec)
        os.makedirs(d, exist_ok=True)
        atomic_json(os.path.join(d, "meta.json"), {
            "version": VERSION, "step": spec.idx, "T_K": spec.T, "dt_fs": dt_fs, "save_fs": a.prod_save_fs,
            "thermostat": a.prod_thermostat, "taut_fs": a.prod_taut_fs, "friction_1_fs": a.prod_friction,
            "t0_ps": spec.t0_ps, "dur_ps": spec.dur_ps, "n_atoms": len(atoms),
            "symbols": atoms.get_chemical_symbols(), "masses_md": atoms.get_masses().round(5).tolist(),
            "masses_true": true_masses(atoms).round(5).tolist(), "V_A3": float(atoms.get_volume()),
            "cell": atoms.cell.array.tolist(), "rho_gcm3": density(atoms), "d3": d3_summary(self.d3_conf),
            "model": a.model, "head": _head(a), "bonds_file": "../bonds.json",
            "positions": "未 wrap 的笛卡尔坐标 (Å), float32; 帧时间 t_rel_ps 自本步起点算起"})

    # ---- 监控 ----
    def log_row(self, atoms, spec, k, dt_fs, st):
        now = time.time()
        dk = k - st["k"]
        if dk > 0:
            sps = dk / max(now - st["t"], 1e-9)
            st["t"], st["k"] = now, k
        else:
            sps = float("nan")
        E = float(atoms.get_potential_energy())
        E_b = self.bias_of(atoms)
        T = float(atoms.get_temperature())
        rho = density(atoms)
        t_ps = spec.t0_ps + k * dt_fs * 1e-3
        P = None
        if spec.ens == "NPT":
            s = atoms.get_stress(include_ideal_gas=True)
            P = float(-np.mean(s[:3]) / units.bar)
        if np.isfinite(sps) and sps > 0:
            eta_txt = fmt_dur((self.total_ps - t_ps) * 1000.0 / dt_fs / sps)
            sps_txt = f"{sps:7.1f} st/s"
        else:
            eta_txt, sps_txt = "—", "      — st/s"
        row = {"step": spec.idx, "cycle": spec.cycle, "ensemble": spec.ens, "kind": spec.kind,
               "t_ps": round(t_ps, 6), "dt_fs": dt_fs, "L_A": round(float(atoms.cell.lengths()[0]), 4),
               "V_A3": round(float(atoms.get_volume()), 3), "T_K": round(T, 3), "T_target_K": spec.T,
               "rho_gcm3": round(rho, 5), "E_model_eV": round(E - E_b, 5), "E_bias_eV": round(E_b, 7),
               "P_bar": None if P is None else round(P, 2), "P_target_bar": spec.P,
               "bond_max_ratio": round(self.bond_ratio(atoms), 9)}
        self.append_ts([row])
        ptxt = "" if P is None else f" | P={P:8.0f} bar(目标 {spec.P:.6g})"
        n_total = max(1, int(round(spec.dur_ps * 1000.0 / dt_fs)))
        log.info("[Step %02d %s] k=%8d/%d (%5.1f%%) | t=%9.3f ps | T=%6.1f K | ρ=%.4f | "
                 "E=%.3f eV (bias %.1e) | %s | ETA(全程) %s%s",
                 spec.idx, spec.ens, k, n_total, 100.0 * k / n_total, t_ps, T, rho,
                 E - E_b, E_b, sps_txt, eta_txt, ptxt)


# ============================================================================
# 4. 后端初始化 / NPT 后端决策 (自动兼容 v1 / v2 accel.py)
# ============================================================================
def init_backends(ctx, atoms, force_standard=False):
    a = ctx.args
    ctx.d3_conf, ctx.d3_reason = resolve_d3(a)
    log.info("[D3] %s | %s", d3_summary(ctx.d3_conf), ctx.d3_reason)
    engine = "standard" if (force_standard and a.engine == "fast") else a.engine

    if ctx.has_v2_accel:
        eng, kind, factory, info = accel.load_engines(
            engine, a.model, _head(a), a.dtype, a.device, a.skin, cueq=(a.cueq == "on"),
            nl_backend=a.nl_backend, d3_conf=ctx.d3_conf, atoms_ref=atoms)
        ctx.eng_main, ctx.kind_nvt, ctx.std_factory, ctx.engine_info = eng, kind, factory, info
        ctx.base_nvt = accel.ModelCalculator(eng, kind)
        if kind == "fast":
            ok, err = accel.probe(ctx.base_nvt, atoms)
            if not ok:
                log.warning("[后端] 快速引擎试算失败 (%s), 回退标准 MACECalculator", err)
                use_standard(ctx)
    else:
        # 兼容当前仓库的 v1 accel.py (load_base_calculator + FastMACECalculator)
        if engine == "toy":
            engine = "emt"
        calc, kind = accel.load_base_calculator(
            engine, a.model, _head(a), a.dtype, a.skin, prefer_cueq=(a.cueq == "on"),
            d3_conf=ctx.d3_conf, device=a.device, stress_interval=a.stress_interval)
        ctx.eng_main, ctx.kind_nvt, ctx.base_nvt = calc, kind, calc
        ctx.engine_info = {"accel_api": "v1+gpud3", "kind": kind, "cueq": a.cueq,
                           "skin": a.skin, "d3": d3_summary(ctx.d3_conf)}
    log.info("[后端] NVT/最小化: %s | 信息: %s", ctx.kind_nvt, json.dumps(ctx.engine_info, ensure_ascii=False))


def use_standard(ctx):
    if ctx.has_v2_accel:
        ctx.eng_main = ctx.std_engines()
        ctx.kind_nvt = "standard"
        ctx.base_nvt = accel.ModelCalculator(ctx.eng_main, "standard")
    else:
        ctx.base_nvt = ctx.get_std()
        ctx.eng_main = ctx.base_nvt
        ctx.kind_nvt = "standard"


def decide_npt(a, check):
    if a.npt_backend == "standard":
        return "standard", {"reason": "用户指定 standard", "check": check}
    if a.npt_backend == "fast":
        ok = check.get("strain_error") is None
        reason = "用户指定 fast" + ("" if ok else " 但快速后端应力异常, 已回退标准后端")
        return ("fast" if ok else "standard"), {"reason": reason, "check": check}
    ok = bool(check.get("strain_ok"))
    reason = "体积应变核对" + ("通过 → NPT 使用快速后端" if ok else "未通过 → NPT 回退标准后端")
    return ("fast" if ok else "standard"), {"reason": reason, "check": check}


def set_npt_base(ctx):
    a = ctx.args
    if ctx.has_v2_accel:
        if ctx.kind_nvt == "fast" and ctx.npt_choice == "standard":
            engines, kind = ctx.std_engines(), "standard"
        else:
            engines, kind = ctx.eng_main, ctx.kind_nvt
        ctx.base_npt = accel.ModelCalculator(engines, kind, always_stress=True, stress_interval=a.stress_interval)
    else:
        if ctx.kind_nvt == "fast" and ctx.npt_choice == "standard":
            ctx.base_npt = ctx.get_std()
        else:
            ctx.base_npt = ctx.base_nvt


def log_check(c):
    log.info("[核对] 静态 (快速 vs 标准): dE=%.2e eV/atom, dF_max=%.2e eV/Å%s -> %s",
             c["dE_static"], c["dF_static"],
             f", dσ={c['dS_static']:.2e} eV/Å^3" if "dS_static" in c else "",
             "通过" if c["static_ok"] else "告警")
    if "dE_mirror" in c:
        log.info("[核对] 周期镜像 (半数原子平移一个晶格矢量): dE=%.2e, dF=%.2e -> %s",
                 c["dE_mirror"], c["dF_mirror"], "通过" if c["mirror_ok"] else "告警")
    if c.get("strain_error"):
        log.warning("[核对] 体积应变测试异常: %s", c["strain_error"])
    else:
        log.info("[核对] 体积应变 %.2g%% (邻居表复用路径): dE=%.2e, dF=%.2e, dσ=%.2e -> %s",
                 100 * c["strain"], c["dE_strain"], c["dF_strain"], c["dS_strain"],
                 "通过" if c["strain_ok"] else "不通过")


# ============================================================================
# 5. 能量最小化
# ============================================================================
def _check_input_overlaps(atoms, abort_thr):
    """最小化前快速检测 NaN 坐标与严重原子重叠 (如 0.0000 Å 重合原子)。"""
    pos = atoms.get_positions()
    if not np.all(np.isfinite(pos)):
        raise RuntimeError("[Step 0] 输入结构包含 NaN/Inf 坐标，已中止最小化。")
    if abort_thr <= 0:
        return
    from ase.neighborlist import neighbor_list
    rc = max(1.0, float(abort_thr))
    ii, jj, dd = neighbor_list("ijd", atoms, rc)
    mask = ii < jj
    ii, jj, dd = ii[mask], jj[mask], dd[mask]
    if len(dd) == 0:
        log.info("[Step 0] 输入结构自检通过: 无 < %.2f Å 原子重叠", rc)
        return
    dmin = float(dd.min())
    syms = atoms.get_chemical_symbols()
    bad_mask = dd < abort_thr
    n_bad = int(bad_mask.sum())
    if n_bad > 0:
        order = np.argsort(dd)[:8]
        samples = ", ".join(
            f"{int(ii[k])}({syms[int(ii[k])]})-{int(jj[k])}({syms[int(jj[k])]}):{dd[k]:.4f}Å"
            for k in order
        )
        raise RuntimeError(
            f"[Step 0] 检测到输入结构存在 {n_bad} 对严重原子重叠 (d_min={dmin:.4f} Å < 阈值 {abort_thr:.2f} Å): "
            f"{samples}。继续最小化会导致力发散与后续核对卡死，请先修复初始结构 (如检查 PF6- 或提高建模最小距离)！"
        )
    log.info("[Step 0] 输入结构自检通过: d_min=%.3f Å (>= %.2f Å)", dmin, abort_thr)


def _run_opt_with_progress(opt_cls, label, atoms, target_fmax, max_steps, maxstep, log_interval, **opt_kw):
    """带周期进度日志与 NaN/发散即时拦截的 ASE 优化器运行封装。"""
    t_stage = time.time()
    opt = opt_cls(atoms, logfile=None, maxstep=maxstep, **opt_kw)
    state = {"step": 0, "last_e": float("nan"), "last_fmax": float("nan")}
    interval = max(1, int(log_interval))

    def _obs():
        k = state["step"]
        e = float(atoms.get_potential_energy())
        f = atoms.get_forces()
        if (not np.isfinite(e)) or (not np.all(np.isfinite(f))) or (not np.all(np.isfinite(atoms.get_positions()))):
            raise RuntimeError(f"[Step 0 | {label}] 第 {k} 步出现 NaN/Inf (E={e})，结构已发散，立即中止！")
        fmax = float(np.sqrt((f ** 2).sum(1)).max())
        state["last_e"] = e
        state["last_fmax"] = fmax
        if k == 0 or (k % interval == 0) or fmax <= target_fmax:
            el = max(time.time() - t_stage, 1e-6)
            rate = k / el if k > 0 else 0.0
            pct = 100.0 * k / max(1, max_steps)
            log.info("[Step 0 | %-5s] step=%4d/%d (%5.1f%%) | E=%11.3f eV | fmax=%8.3f eV/Å (目标 %.2f) | %.2f st/s | %s",
                     label, k, max_steps, pct, e, fmax, target_fmax, rate, fmt_dur(el))
        state["step"] = k + 1

    opt.attach(_obs, interval=1)
    conv = bool(opt.run(fmax=target_fmax, steps=max_steps))
    total_steps = max(0, state["step"] - 1)
    el = max(time.time() - t_stage, 1e-6)
    log.info("[Step 0 | %-5s] 结束 (%s) | 步数=%d/%d | E=%.3f eV | fmax=%.3f eV/Å | 用时 %s",
             label, "已收敛" if conv else "达上限未收敛", total_steps, max_steps,
             state["last_e"], state["last_fmax"], fmt_dur(el))
    return conv, total_steps


def minimize(a, atoms):
    log.info("[Step 0] 两步能量最小化 (FIRE 快速消除重叠 → LBFGS 精修), maxstep=%.3f Å, 进度间隔=%d 步, 无守卫",
             a.min_maxstep, a.min_log_interval)
    _check_input_overlaps(atoms, a.min_overlap_abort)
    t0 = time.time()
    c1, s1 = _run_opt_with_progress(
        FIRE, "FIRE", atoms, 2.0 * a.fmax, a.min_steps1, a.min_maxstep, a.min_log_interval
    )
    if not c1:
        log.warning("[Step 0] FIRE 未收敛 (目标 fmax=%.2f eV/Å), 转入 LBFGS 继续弛豫", 2.0 * a.fmax)
    c2, s2 = _run_opt_with_progress(
        LBFGS, "LBFGS", atoms, a.fmax, a.min_steps2, a.min_maxstep, a.min_log_interval, memory=100
    )
    atoms.wrap()
    e_fin = float(atoms.get_potential_energy())
    f_fin = atoms.get_forces()
    fmax_fin = float(np.sqrt((f_fin ** 2).sum(1)).max())
    if (not np.isfinite(e_fin)) or (not np.isfinite(fmax_fin)) or (fmax_fin < 1e-9 and len(atoms) > 1):
        raise RuntimeError(
            f"[Step 0] 最小化结果异常 (E={e_fin:.3f} eV, fmax={fmax_fin:.6f} eV/Å)，"
            "疑似原子坐标发散或邻居表边数为 0，已中止后续流程以防卡死！"
        )
    info = {"fire_converged": bool(c1), "lbfgs_converged": bool(c2),
            "fire_steps": int(s1), "lbfgs_steps": int(s2),
            "E_eV": e_fin, "fmax_eV_A": fmax_fin, "wall_s": round(time.time() - t0, 1)}
    if not c2:
        log.warning("[Step 0] LBFGS 未收敛 (fmax=%.2f eV/Å); 建议增大 --min-steps2 或检查初始重叠", a.fmax)
    log.info("[Step 0] 完成 | L=%.3f Å | ρ=%.3f g/cm³ | E=%.3f eV | fmax=%.3f eV/Å | 步数(FIRE=%d, LBFGS=%d) | 用时 %s",
             atoms.cell.lengths()[0], density(atoms), info["E_eV"], info["fmax_eV_A"],
             s1, s2, fmt_dur(info["wall_s"]))
    return info


# ============================================================================
# 6. 键守卫
# ============================================================================
def build_bond_rows(a, atoms):
    syms = atoms.get_chemical_symbols()
    if a.bonds_file:
        pairs = accel.read_bond_pairs(a.bonds_file, len(atoms))
        rows = [{"a": i, "b": j, "el_a": syms[i], "el_b": syms[j],
                 "d0": round(float(atoms.get_distance(i, j, mic=True)), 4)} for i, j in pairs]
        n_skip, source = 0, f"file:{a.bonds_file}"
    else:
        excl = accel.resolve_exclude(a.exclude_elements)
        rows, n_skip = accel.detect_bonds(atoms, a.bond_tolerance, exclude=excl)
        present = sorted(set(syms) & excl)
        source = "detect(covalent, 排除体系中的: " + (",".join(present) or "无") + ")"
    return accel.finalize_bonds(rows, a.bond_stretch, a.bond_soft_frac), n_skip, source


# ============================================================================
# 7. 初始化 (全新运行) 与 续跑
# ============================================================================
CELL_RE = re.compile(r"cell\s*=\s*([0-9.eE+-]+)(?:\s*(nm|A|Å|Ang))?(?:\s+([0-9.eE+-]+)\s+([0-9.eE+-]+))?",
                     re.I)


def cell_from_comment(path):
    """从 xyz 第二行注释解析晶胞 (ASE 读取普通 xyz 时不会得到晶胞)。"""
    with open(path, encoding="utf-8", errors="replace") as f:
        f.readline()
        comment = f.readline()
    m = re.search(r'Lattice\s*=\s*"([^"]+)"', comment)
    if m:
        v = [float(x) for x in m.group(1).split()]
        if len(v) == 9:
            return np.array(v).reshape(3, 3), "注释 Lattice"
    m = CELL_RE.search(comment)
    if m:
        vals = [float(m.group(1))]
        if m.group(3):
            vals += [float(m.group(3)), float(m.group(4))]
        L = np.array(vals)
        if L.size == 1:
            L = np.repeat(L, 3)
        scale = 10.0 if (m.group(2) or "").lower() == "nm" else 1.0
        return np.diag(L * scale), f"注释 '{m.group(0).strip()}'"
    return None, None


def load_input(a):
    """读取输入结构并确定晶胞。优先级: --cell > 文件 Lattice (extxyz) > xyz 第二行注释 (cell=...)。"""
    atoms = read(a.input)
    atoms.set_constraint()
    atoms.info = {k: v for k, v in atoms.info.items() if isinstance(k, str)}
    file_cell, src = None, None
    if atoms.cell.rank == 3 and atoms.get_volume() > 1.0:
        file_cell, src = atoms.cell.array.copy(), "文件 Lattice"
    else:
        cc, desc = cell_from_comment(a.input)
        if cc is not None:
            file_cell, src = cc, desc
    if a.cell:
        if file_cell is not None:
            L = np.linalg.norm(file_cell, axis=1)
            if np.max(np.abs(np.array(a.cell) - L) / L) > 0.01:
                log.warning("[体系] --cell %s 与文件晶胞 %s 不同 (%s); 以 --cell 为准, 坐标不缩放, 请确认",
                            list(a.cell), [round(float(x), 4) for x in L], src)
        atoms.set_cell(list(a.cell))
        src = "--cell 参数"
    elif file_cell is not None:
        atoms.set_cell(file_cell)
    else:
        raise SystemExit("输入文件没有晶胞信息 (无 Lattice, 第二行注释中也没有 cell=...), 请用 --cell Lx Ly Lz 指定")
    atoms.set_pbc(True)
    log.info("[体系] 晶胞来源: %s | 边长 %s Å", src, [round(float(x), 4) for x in atoms.cell.lengths()])
    return atoms


def fresh_setup(ctx):
    a = ctx.args
    atoms = load_input(a)
    ctx.n_atoms = len(atoms)
    symbols = atoms.get_chemical_symbols()
    counts = {s: symbols.count(s) for s in sorted(set(symbols))}
    log.info("[体系] %d 原子 | 组成 %s | 盒子 %s Å | 初始 ρ=%.4f g/cm³", ctx.n_atoms, counts,
             [round(float(x), 4) for x in atoms.cell.lengths()], density(atoms))

    ctx.cell_used = [round(float(x), 4) for x in atoms.cell.lengths()]
    rho0 = density(atoms)
    if rho0 < 0.5:
        log.warning("[体系] 初始密度 %.3f g/cm³ 远低于常见液体电解质 (约 1.0–1.3 g/cm³), 盒子体积约为 1.2 g/cm³ 时的 %.1f 倍。",
                    rho0, 1.2 / max(rho0, 1e-6))
    init_backends(ctx, atoms)
    if ctx.kind_nvt != "emt":
        accel.check_model_coverage(ctx.eng_main, symbols)
    atoms.calc = ctx.base_nvt
    min_info = minimize(a, atoms)

    d3x = None
    if ctx.d3_conf and ctx.has_v2_accel and hasattr(accel, "d3_crosscheck"):
        d3e = next((e for e in ctx.eng_main if getattr(e, "kind", "") == "d3"), None)
        d3x = accel.d3_crosscheck(d3e, atoms, ctx.d3_conf, a.device)
        if d3x and "error" not in d3x:
            log.info("[D3] 与 torch-dftd 交叉校验: E_gpu=%.4f, E_ref=%.4f eV, dE=%.2e eV/atom, dF=%.2e eV/Å",
                     d3x["E_gpu_eV"], d3x["E_torchdftd_eV"], d3x["dE_atom"], d3x["dF_max"])
        elif d3x:
            log.warning("[D3] 交叉校验失败: %s", d3x["error"])

    # ---- 快速后端核对 → NVT/NPT 后端决策 ----
    if ctx.kind_nvt == "fast":
        log.info("[核对] 开始快速 vs 标准后端一致性核对 (static / strain / mirror)...")
        check = accel.consistency_report(atoms, ctx.base_nvt, ctx.get_std(), strain=a.strain_test)
        log_check(check)
        if not (check["static_ok"] and check.get("mirror_ok", True)):
            log.warning("[后端] 快速引擎静态/镜像核对未通过, NVT 与 NPT 全部改用标准后端")
            use_standard(ctx)
            atoms.calc = ctx.base_nvt
            ctx.npt_choice, ctx.npt_info = "standard", {"reason": "静态/镜像核对未通过", "check": check}
        else:
            ctx.npt_choice, ctx.npt_info = decide_npt(a, check)
    else:
        ctx.npt_choice, ctx.npt_info = ctx.kind_nvt, {"reason": "NVT/NPT 共用同一基础后端"}
    log.info("[后端] NPT: %s (%s) | stress-interval=%d", ctx.npt_choice, ctx.npt_info["reason"], a.stress_interval)
    set_npt_base(ctx)

    # ---- 键识别 (最小化之后) + HMR ----
    rows, n_skip, source, n_hmr = [], 0, "off", 0
    if a.bonds != "off" or a.hmr:
        rows, n_skip, source = build_bond_rows(a, atoms)
        log.info("[键] 识别到 %d 对共价键 (%s); 异常重叠跳过 %d 对", len(rows), source, n_skip)
        if not a.bonds_file:
            log.info("[键] 金属阳离子不参与识别, Li/Na/Mn 的配位接触不受约束, 可自由结合与解离")
    if a.hmr:
        n_hmr = accel.apply_hmr(atoms, rows, a.hmr_mass)
        log.info("[HMR] 已将 %d 个氢的质量设为 %.3f amu (总质量守恒); 建议配合 --dt 2.0", n_hmr, a.hmr_mass)
    ctx.set_bonds(rows if a.bonds != "off" else [])
    if a.bonds != "off":
        log.info("[软势] %d 对 | k=%.2g eV/Å^2 | 起作用于 d0·(1+%.3f) | 释放步=%s",
                 len(rows), a.bond_k, a.bond_stretch * a.bond_soft_frac, a.release_step or "全程保持")
        log.info("[硬约束] %s | 键长上限 rt = d0·(1+%.3f)", "开" if a.bond_hard == "on" else "关", a.bond_stretch)
    atomic_json(ctx.path("bonds.json"), {"source": source, "guard": a.bonds != "off",
                                         "exclude_elements": sorted(accel.resolve_exclude(a.exclude_elements)),
                                         "hard": a.bond_hard == "on",
                                         "tolerance": a.bond_tolerance, "k_eV_A2": a.bond_k,
                                         "stretch": a.bond_stretch, "soft_frac": a.bond_soft_frac,
                                         "n_skipped_overlap": n_skip, "rows": rows})
    ctx.save_step(atoms, 0)
    save_meta(ctx, {"minimize": min_info, "bond_count": len(rows), "n_hmr": n_hmr, "d3_crosscheck": d3x,
                    "composition": counts})
    return atoms


def save_meta(ctx, extra):
    a = ctx.args
    old = load_json(ctx.path("run_meta.json"), {}) or {}
    meta = {"version": VERSION, "created": old.get("created", time.strftime("%Y-%m-%d %H:%M:%S")),
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "input": a.input, "model": a.model, "head": _head(a), "engine": a.engine,
            "nvt_kind": ctx.kind_nvt, "npt_backend": ctx.npt_choice, "npt_info": ctx.npt_info,
            "engine_info": ctx.engine_info, "d3": d3_summary(ctx.d3_conf), "d3_reason": ctx.d3_reason,
            "scale": a.scale, "dt_fs": a.dt, "hmr": bool(a.hmr), "hmr_mass": a.hmr_mass, "bonds": a.bonds,
            "release_step": a.release_step, "cell_arg": list(a.cell) if a.cell else None,
            "cell_used": getattr(ctx, "cell_used", None),
            "n_atoms": ctx.n_atoms, "total_ps": ctx.total_ps, "post_npt_ps": a.post_npt_ps,
            "bond_stretch": a.bond_stretch, "bond_soft_frac": a.bond_soft_frac, "bond_hard": a.bond_hard,
            "exclude_elements": sorted(accel.resolve_exclude(a.exclude_elements)),
            "stress_interval": a.stress_interval,
            "prod": {"temps": a.prod_temps, "npt_ps": a.prod_npt_ps, "prod_ps": a.prod_ps, "dt_fs": a.prod_dt,
                     "thermostat": a.prod_thermostat, "save_fs": a.prod_save_fs, "hmr": a.prod_hmr,
                     "volume": a.prod_volume},
            "schedule": [dataclasses.asdict(s) for s in ctx.sched],
            "hostname": socket.gethostname()}
    for k in ("minimize", "bond_count", "n_hmr", "d3_crosscheck", "composition"):
        if k in old and k not in extra:
            meta[k] = old[k]
    meta.update(extra)
    atomic_json(ctx.path("run_meta.json"), meta)


def check_meta(a, meta):
    pairs = [("scale", a.scale), ("dt_fs", a.dt), ("hmr", bool(a.hmr)), ("hmr_mass", a.hmr_mass),
             ("bonds", a.bonds), ("release_step", a.release_step),
             ("bond_stretch", a.bond_stretch), ("bond_soft_frac", a.bond_soft_frac),
             ("bond_hard", a.bond_hard)]
    bad = [f"{k}: 上次={meta.get(k)!r}, 本次={v!r}" for k, v in pairs if k in meta and meta.get(k) != v]
    if a.cell and meta.get("cell_arg") and list(meta["cell_arg"]) != list(a.cell):
        bad.append(f"cell: 上次={meta['cell_arg']}, 本次={list(a.cell)}")
    if "exclude_elements" in meta and meta["exclude_elements"] != sorted(accel.resolve_exclude(a.exclude_elements)):
        bad.append("exclude_elements 不同")
    d3_now = d3_summary(resolve_d3(a)[0])
    if "d3" in meta and meta["d3"] != d3_now:
        bad.append(f"d3: 上次={meta['d3']!r}, 本次={d3_now!r}")
    if bad:
        raise RuntimeError("续跑参数与上次运行不一致 (" + "; ".join(bad) + ")。"
                           "断点续跑必须使用相同的物理参数; 如需更改请用 --fresh 或新的 --outdir。")
    pm = meta.get("prod") or {}
    if pm and (pm.get("prod_ps") != a.prod_ps or pm.get("temps") != a.prod_temps):
        log.warning("[resume] 成品采样设置有变化 (上次 %s, 本次 temps=%s prod_ps=%s), 按本次设置继续",
                    pm, a.prod_temps, a.prod_ps)


def inspect_outdir(outdir):
    """返回 (最近完成的步序号 or None, 有效的步内 restart dict or None)。"""
    completed, restart = None, None
    if not os.path.isdir(outdir):
        return None, None
    idxs = [int(m.group(1)) for f in os.listdir(outdir) for m in [STEP_RE.match(f)] if m]
    completed = max(idxs) if idxs else None
    rj = os.path.join(outdir, "restart.json")
    if os.path.exists(rj) and os.path.exists(os.path.join(outdir, "restart.traj")):
        restart = load_json(rj)
        if completed is not None and restart["step"] <= completed:
            restart = None
            for n in RESTART_FILES:
                fp = os.path.join(outdir, n)
                if os.path.exists(fp):
                    os.remove(fp)
    return completed, restart


def clear_outdir(outdir):
    import shutil
    for f in os.listdir(outdir):
        fp = os.path.join(outdir, f)
        if STEP_RE.match(f) or f.startswith("step_") or f in RESTART_FILES or f in OUT_FILES:
            os.remove(fp)
        elif f.startswith("prod_T") and os.path.isdir(fp):
            shutil.rmtree(fp)
    log.info("[fresh] 已清除输出目录中的检查点与成品轨迹")


def resume_setup(ctx, completed, restart):
    a = ctx.args
    mp = ctx.path("run_meta.json")
    if completed is None or not os.path.exists(mp):
        raise RuntimeError("无法续跑: 缺少 run_meta.json 或 step_00.traj (初始化未完成), 请使用 --fresh 重跑")
    meta = load_json(mp)
    check_meta(a, meta)
    ctx.n_atoms = meta["n_atoms"]
    ref = load_input(a)
    ctx.cell_used = [round(float(x), 4) for x in ref.cell.lengths()]
    init_backends(ctx, ref, force_standard=(meta.get("nvt_kind") == "standard"))
    if ctx.kind_nvt != meta.get("nvt_kind"):
        log.warning("[resume] 基础后端与上次不同: 上次=%s, 本次=%s", meta.get("nvt_kind"), ctx.kind_nvt)
    ctx.npt_choice = meta["npt_backend"]
    if ctx.kind_nvt != "fast" and ctx.npt_choice == "fast":
        ctx.npt_choice = ctx.kind_nvt
    ctx.npt_info = meta.get("npt_info", {})
    set_npt_base(ctx)
    bj = load_json(ctx.path("bonds.json"), {"rows": []})
    ctx.set_bonds(bj.get("rows", []) if a.bonds != "off" else [])
    ctx.equil_rows = load_json(ctx.path("equil_log.json"), [])

    if restart:
        atoms = read(ctx.path("restart.traj"))
        start_idx, k0, dt = int(restart["step"]), int(restart["k"]), float(restart["dt_fs"])
        t_resume = float(restart["t_ps"])
        if spec_by_idx(ctx.sched, start_idx) is None:
            raise RuntimeError(f"检查点所在的 Step {start_idx} 不在当前调度表中 (成品设置改了?)")
        log.info("[resume] 从步内检查点续跑: Step %d, 第 %d 步 (t=%.3f ps, dt=%.3g fs)",
                 start_idx, k0, t_resume, dt)
    else:
        atoms = read(ctx.path(f"step_{completed:02d}.traj"))
        nxt = [s.idx for s in ctx.sched if s.idx > completed]
        if not nxt:
            log.info("[resume] 调度表中所有步骤均已完成 (最近 step_%02d)", completed)
            start_idx = 10 ** 6
        else:
            start_idx = nxt[0]
        k0, dt = 0, None
        t_resume = t_at(ctx.sched, start_idx)
        log.info("[resume] 从 step_%02d 续跑: 下一步 Step %s", completed, start_idx if nxt else "无")
    atoms.calc = None
    atoms.set_constraint()
    ctx.equil_rows = [r for r in ctx.equil_rows if r["step"] < start_idx]
    ctx.save_log()
    ctx.truncate_ts(t_resume)
    save_meta(ctx, {})
    return atoms, start_idx, k0, dt


# ============================================================================
# 8. 动力学构造 / 单步执行
# ============================================================================
def init_velocities(a, atoms, spec, ramp=False):
    T = min(spec.T, 300.0) if ramp else spec.T
    MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=np.random.default_rng(a.seed + spec.idx))
    Stationary(atoms)


def make_dynamics(a, atoms, spec, dt_fs, k0, ramp=False):
    timestep = dt_fs * units.fs
    rng = np.random.default_rng(a.seed + 1000 * spec.idx + k0)
    if spec.kind == "prod_nvt":
        th = a.prod_thermostat
        if th == "bussi":
            try:
                from ase.md.bussi import Bussi
                try:
                    return Bussi(atoms, timestep, temperature_K=spec.T, taut=a.prod_taut_fs * units.fs, rng=rng)
                except TypeError:
                    return Bussi(atoms, timestep, temperature_K=spec.T, taut=a.prod_taut_fs * units.fs)
            except ImportError:
                log.warning("当前 ASE 无 Bussi 热浴 (需 ≥3.23), 改用低摩擦 Langevin (%.4g 1/fs)", a.prod_friction)
                th = "langevin"
        if th == "nve":
            from ase.md.verlet import VelocityVerlet
            return VelocityVerlet(atoms, timestep)
        return Langevin(atoms, timestep=timestep, temperature_K=spec.T,
                        friction=a.prod_friction / units.fs, rng=rng)
    if spec.ens == "NVT":
        T_thermo = min(spec.T, 300.0) if ramp else spec.T
        return Langevin(atoms, timestep=timestep, temperature_K=T_thermo,
                        friction=a.friction / units.fs, rng=rng)
    assert spec.P is not None, "NPT 步骤必须给定目标压力"
    if spec.idx == 21 and a.npt21_mode == "pr":
        from ase.md.npt import NPT as PRNPT
        return PRNPT(atoms, timestep=timestep, temperature_K=spec.T,
                     externalstress=spec.P * units.bar,
                     ttime=a.pr_ttime_fs * units.fs,
                     pfactor=(a.pr_ptime_fs * units.fs) ** 2 * a.pr_bulkmod,
                     mask=(1, 1, 1))
    return NPTBerendsen(atoms, timestep=timestep, temperature_K=spec.T,
                        pressure_au=spec.P * units.bar,
                        taut=a.taut_fs * units.fs, taup=a.taup_fs * units.fs,
                        compressibility_au=4.5e-5 / units.bar)


def execute_step(ctx, spec, atoms, k0, dt_fs, resumed):
    """运行一个步骤的剩余部分 (从第 k0 步开始)。返回原地更新后的 atoms。"""
    a = ctx.args
    nsteps = max(1, int(round(spec.dur_ps * 1000.0 / dt_fs)))
    ctx.bind(atoms, spec.ens, spec.idx)
    remaining = nsteps - k0
    if remaining <= 0:
        return atoms
    ctx.enforce(atoms)
    ckpt_n = max(1, int(round(a.ckpt_ps * 1000.0 / dt_fs)))
    log_n = max(1, int(a.log_interval))
    save_n = max(1, int(round(a.prod_save_fs / dt_fs)))
    ramp = spec.kind == "equil" and spec.ens == "NVT" and a.nvt_ramp_ps > 0
    dyn = make_dynamics(a, atoms, spec, dt_fs, k0, ramp=ramp)

    if ramp:
        ramp_steps = max(1, int(round(a.nvt_ramp_ps * 1000.0 / dt_fs)))
        T0, T1 = min(spec.T, 300.0), spec.T

        def do_ramp():
            k = min(k0 + dyn.nsteps, ramp_steps)
            dyn.set_temperature(temperature_K=T0 + (T1 - T0) * k / ramp_steps)
        dyn.attach(do_ramp, interval=1)

    st = {"t": time.time(), "k": k0, "last": (k0 if resumed else -1), "last_frame": -1}

    def observer():
        k = k0 + dyn.nsteps
        ctx.md_calls += 1
        if ctx.hard is not None and accel.bond_max_violation(atoms, ctx.mon_ii, ctx.mon_jj,
                                                              ctx.mon_rt) > BOUND_CHECK_TOL:
            atoms.set_positions(atoms.get_positions())
            ctx.hard.stats["observer_fixes"] += 1
        E = atoms.get_potential_energy()
        F = atoms.get_forces()
        if not (np.isfinite(E) and np.isfinite(F).all()):
            raise StepUnstable(f"第 {k} 步能量/力非有限")
        T = atoms.get_temperature()
        if T > a.max_T_factor * max(spec.T, 1.0):
            raise StepUnstable(f"第 {k} 步瞬时温度 {T:.0f} K 超过目标 {spec.T:.0f} K 的 {a.max_T_factor:g} 倍")
        if a.test_stop_after and ctx.md_calls >= a.test_stop_after:
            ctx.stop_requested = True
        stop = ctx.stop_requested
        if spec.record and k % save_n == 0 and k != st["last_frame"]:
            ctx.record_frame(atoms, spec, k, dt_fs)
            st["last_frame"] = k
        if (k % log_n == 0 or k == nsteps or stop) and k != st["last"]:
            ctx.log_row(atoms, spec, k, dt_fs, st)
            st["last"] = k
        if stop or k % ckpt_n == 0:
            if spec.record:
                ctx.flush_frames(spec)
            ctx.write_restart(atoms, spec, k, dt_fs)
        if stop:
            raise GracefulStop(k)

    dyn.attach(observer, interval=1)
    ctx.in_md = True
    try:
        dyn.run(remaining)
    finally:
        ctx.in_md = False
    if spec.record:
        ctx.flush_frames(spec)
    return atoms


def finish_step(ctx, spec, atoms, dt_fs, wall, retries):
    a = ctx.args
    atoms.wrap()
    ctx.save_step(atoms, spec.idx)
    E = float(atoms.get_potential_energy())
    E_b = ctx.bias_of(atoms)
    row = {"step": spec.idx, "cycle": spec.cycle, "ensemble": spec.ens, "kind": spec.kind, "T_K": spec.T,
           "P_bar": spec.P, "duration_ps": round(spec.dur_ps, 6), "dt_fs": dt_fs, "retries": retries,
           "final_L_A": round(float(atoms.cell.lengths()[0]), 4),
           "final_V_A3": round(float(atoms.get_volume()), 3),
           "final_T_K": round(float(atoms.get_temperature()), 3),
           "final_rho": round(density(atoms), 5), "final_E_model_eV": round(E - E_b, 5),
           "final_E_bias_eV": round(E_b, 7), "wall_s": round(wall, 1),
           "speed_steps_s": round(max(1, int(round(spec.dur_ps * 1000 / dt_fs))) / max(wall, 1e-9), 2),
           "nl": accel.nl_stats(ctx.eng_main) if hasattr(accel, "nl_stats") else {}}
    if spec.ens == "NPT":
        stats = ctx.npt_stats(spec)
        if stats:
            row.update(stats)
    row.update(ctx.hard_row(atoms))
    ctx.equil_rows.append(row)
    ctx.save_log()
    ctx.clear_restart()
    extra = ""
    if row.get("mean_rho_2h"):
        extra = f" | 后半段 ρ={row['mean_rho_2h']:.4f}±{row['std_rho_2h']:.4f}"
        if row.get("mean_P_2h_bar") is not None:
            extra += f", P={row['mean_P_2h_bar']:.0f} bar"
    log.info("[完成] Step %2d (%s %.0f K%s) | L=%.3f Å | T=%.1f K | ρ=%.4f g/cm³%s | 用时 %s | dt=%.3g fs%s",
             spec.idx, spec.ens, spec.T, "" if spec.P is None else f"/{spec.P:.6g} bar",
             row["final_L_A"], row["final_T_K"], row["final_rho"], extra, fmt_dur(wall), dt_fs,
             f" | 重试 {retries} 次" if retries else "")
    if ctx.hard is not None and row["hard_unconverged"]:
        log.warning("[硬约束] Step %d 有 %d 次投影未在 %d 次迭代内收敛, 残余 %.2e Å",
                    spec.idx, row["hard_unconverged"], ctx.hard.max_iter, row["hard_max_residual_A"])
    if ctx.hard is not None:
        log.info("[硬约束] Step %2d: 键长/rt 最大 = %.6f | 投影激活 %d/%d 次 | 最大单步修正 %.4f Å",
                 spec.idx, row["bond_max_ratio"], row["hard_active"], row["hard_calls"],
                 row["hard_max_overshoot_A"])
    if a.release_step == spec.idx and ctx.guard_ii is not None:
        log.info("[release] Step %d 完成, 解除软势; 后续步骤仅保留硬约束", spec.idx)


def prepare_production(ctx, spec, atoms):
    """成品步入口 (k0=0): 恢复真实质量 / 设定盒子体积 / 必要时重新初始化速度。"""
    a = ctx.args
    reinit = False
    if a.prod_hmr == "off":
        tm = true_masses(atoms)
        if not np.allclose(atoms.get_masses(), tm):
            atoms.set_masses(tm)
            log.info("[成品] 恢复真实原子质量 (撤销 HMR), 重新初始化速度")
            reinit = True
    prev = None
    for s in ctx.sched:
        if s.idx == spec.idx:
            break
        prev = s
    if spec.kind == "prod_npt":
        reinit = True
    elif spec.kind == "prod_nvt":
        if not (prev is not None and prev.kind == "prod_npt" and prev.T == spec.T):
            reinit = True
        if a.prod_volume == "mean":
            V, src = ctx.last_npt_volume()
            if V:
                V0 = atoms.get_volume()
                f = (V / V0) ** (1.0 / 3.0)
                atoms.set_cell(atoms.cell.array * f, scale_atoms=True)
                log.info("[成品] 盒子设为 Step %d 后半段平均体积 %.1f Å^3 (缩放 %.5f, ρ=%.4f g/cm³)",
                         src, V, f, density(atoms))
            else:
                log.info("[成品] 没有可用的 NPT 后半段平均体积 (记录点太少), 沿用当前盒子")
    if reinit:
        init_velocities(a, atoms, spec)
    return reinit


def run_spec(ctx, spec, atoms, k0=0, dt_fs=None, resumed=False):
    a = ctx.args
    dt = float(dt_fs) if dt_fs else float(spec.dt_fs)
    if k0 == 0:
        if spec.kind == "equil" and spec.ens == "NVT":
            init_velocities(a, atoms, spec, ramp=a.nvt_ramp_ps > 0)
        elif spec.kind in ("prod_npt", "prod_nvt"):
            prepare_production(ctx, spec, atoms)
    ctx.bind(atoms, spec.ens, spec.idx)
    ctx.enforce(atoms)
    if spec.record and (k0 == 0 or not os.path.exists(os.path.join(ctx.prod_dir(spec), "meta.json"))):
        ctx.write_prod_meta(atoms, spec, dt)
    entry = atoms.copy()
    entry_fs = k0 * dt
    retries = 0
    t_wall = time.time()
    log.info("-" * 100)
    log.info(">>> Step %2d (循环 %d, %s): %s %s | %.4g ps | dt=%.3g fs | %s",
             spec.idx, spec.cycle, spec.kind, spec.ens,
             f"T={spec.T:.0f} K" if spec.P is None else f"T={spec.T:.0f} K, P={spec.P:.6g} bar",
             spec.dur_ps, dt, spec.purpose)
    while True:
        if ctx.hard is not None:
            ctx.hard.reset_stats()
        ctx.write_restart(entry, spec, k0, dt)
        ctx.frames.clear()
        try:
            cur = execute_step(ctx, spec, entry.copy(), k0, dt, resumed and retries == 0)
            finish_step(ctx, spec, cur, dt, time.time() - t_wall, retries)
            return cur
        except StepUnstable as e:
            ctx.frames.clear()
            if retries >= a.max_dt_retries:
                raise RuntimeError(
                    f"Step {spec.idx} 数值失稳, 减半 dt {retries} 次后仍失败: {e}\n"
                    "建议: 降低 --dt, 降低 --nvt-temp, 或增大最小化步数; 检查点已保留, 可用 --resume 续跑。") from e
            retries += 1
            dt_new = dt / 2.0
            k0 = int(round(entry_fs / dt_new))
            log.warning("Step %d 数值失稳 (%s); 从步入口重试, dt %.3g → %.3g fs (第 %d 次)",
                        spec.idx, e, dt, dt_new, retries)
            dt = dt_new


def run_protocol(ctx, atoms, start_idx, k0, dt, resumed):
    for spec in ctx.sched:
        if spec.idx < start_idx:
            continue
        first = spec.idx == start_idx
        atoms = run_spec(ctx, spec, atoms, k0 if first else 0, dt if first else None,
                         resumed=(resumed and first))
    return atoms


# ============================================================================
# 9. 性能基准
# ============================================================================
def run_bench(ctx):
    a = ctx.args
    atoms0 = load_input(a)
    ctx.n_atoms = len(atoms0)
    init_backends(ctx, atoms0)
    atoms0.calc = ctx.base_nvt
    minimize(a, atoms0)
    backends = [(ctx.kind_nvt, ctx.eng_main)]
    if ctx.kind_nvt == "fast":
        backends.append(("standard", ctx.std_engines() if ctx.has_v2_accel else ctx.get_std()))
    warm = max(20, a.bench_steps // 10)
    sps = {}
    for name, engs in backends:
        for spec in (Spec(1, 1, "NVT", 300.0, None, 1.0, "bench", dt_fs=a.dt),
                     Spec(21, 7, "NPT", 298.0, P_ATM, 1.0, "bench", dt_fs=a.dt)):
            tag = f"{name}/{spec.ens}"
            try:
                atoms = atoms0.copy()
                if ctx.has_v2_accel:
                    atoms.calc = accel.ModelCalculator(engs, name, always_stress=(spec.ens == "NPT"),
                                                       stress_interval=a.stress_interval)
                else:
                    atoms.calc = engs
                init_velocities(a, atoms, Spec(1, 1, "NVT", 300.0, None, 1.0))
                dyn = make_dynamics(a, atoms, spec, a.dt, 0)
                dyn.run(warm)
                t = time.time()
                dyn.run(a.bench_steps)
                sps[tag] = a.bench_steps / max(time.time() - t, 1e-9)
                log.info("[bench] %-18s %8.2f steps/s  (%.3f ns/天 @dt=%.3g fs)",
                         tag, sps[tag], sps[tag] * 86400 * a.dt * 1e-6, a.dt)
            except Exception as e:  # noqa: BLE001
                log.warning("[bench] %s 失败: %s: %s", tag, type(e).__name__, e)
    for name, _ in backends:
        n_nvt, n_npt = sps.get(f"{name}/NVT"), sps.get(f"{name}/NPT")
        if not (n_nvt and n_npt):
            continue
        hours = sum(s.dur_ps * 1000.0 / s.dt_fs / (n_npt if s.ens == "NPT" else n_nvt) / 3600.0
                    for s in build_schedule(a))
        log.info("[bench] 后端 %-10s 估算全程耗时 ≈ %.1f h (= %.2f 天, 按当前参数, 不含检查点与核对)",
                 name, hours, hours / 24)
    if "fast/NVT" in sps and "standard/NVT" in sps:
        log.info("[bench] 加速比 fast/standard: NVT ×%.2f, NPT ×%.2f",
                 sps["fast/NVT"] / sps["standard/NVT"],
                 sps.get("fast/NPT", float("nan")) / sps.get("standard/NPT", float("nan")))
    if hasattr(accel, "nl_stats"):
        log.info("[bench] 邻居表统计: %s", accel.nl_stats(ctx.eng_main))


# ============================================================================
# 10. 顶层流程
# ============================================================================
def install_signal_handlers(ctx):
    def handler(signum, _frame):
        ctx.stop_requested = True
        log.warning("收到信号 %d, 将在安全点存档后退出", signum)
        if not ctx.in_md:
            raise GracefulStop(-1)
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def run(ctx):
    a = ctx.args
    completed, restart = inspect_outdir(ctx.outdir)
    if a.fresh:
        clear_outdir(ctx.outdir)
        completed, restart = None, None
    elif completed is not None or restart is not None:
        if not a.resume:
            log.error("输出目录 %s 已有检查点 (最近完成 step_%02d)。续跑请加 --resume; "
                      "彻底重跑请加 --fresh 或换 --outdir。", ctx.outdir, completed if completed is not None else -1)
            return 1
    if completed is None and restart is None:
        atoms = fresh_setup(ctx)
        start_idx, k0, dt, resumed = 1, 0, None, False
    else:
        atoms, start_idx, k0, dt = resume_setup(ctx, completed, restart)
        resumed = True
    atoms = run_protocol(ctx, atoms, start_idx, k0, dt, resumed)
    finish(ctx, atoms)
    return 0


def finish(ctx, atoms):
    a = ctx.args
    atoms.wrap()
    if atoms.calc is None:
        atoms.calc = ctx.base_nvt
    E = float(atoms.get_potential_energy())
    out = _plain(atoms)
    write(ctx.path("final_equilibrated.traj"), out)
    write(ctx.path("final_equilibrated.xyz"), out, format="extxyz")
    log.info("=" * 100)
    log.info("全流程完成! 最终结构: %s / .traj", ctx.path("final_equilibrated.xyz"))
    log.info("  盒子 %s Å | T=%.1f K | ρ=%.4f g/cm³ | E=%.3f eV",
             [round(float(x), 3) for x in out.cell.lengths()], out.get_temperature(), density(out), E)
    try:
        import diagnose_21step as dg
        rp = dg.run_diagnostics(ctx.outdir, quiet=True)
        log.info("  诊断报告: %s", rp)
    except Exception as e:  # noqa: BLE001
        log.warning("自动诊断失败 (可单独运行 diagnose_21step.py): %s: %s", type(e).__name__, e)
    if any(s.record for s in ctx.sched) and not a.no_auto_analyze:
        try:
            import analyze_ion_transport as an
            rp = an.run_all(ctx.outdir, quiet=True)
            log.info("  离子输运分析报告: %s", rp)
        except Exception as e:  # noqa: BLE001
            log.warning("自动离子输运分析失败 (可单独运行 analyze_ion_transport.py): %s: %s", type(e).__name__, e)
    log.info("=" * 100)


def main(argv=None):
    args = parse_args(argv)
    setup_env(args)
    os.makedirs(args.outdir, exist_ok=True)
    setup_logging(args.outdir)
    log.info("equil21_fast v%s | IP:%s | GPU:%s | device=%s | PID:%d | threads=%d | engine=%s | fast-preset=%s",
             VERSION, get_ip(), args.gpu, args.device, os.getpid(), args.threads, args.engine,
             "on" if args.fast_preset else "off")
    sched = build_schedule(args)
    n_atoms = None
    try:
        n_atoms = len(read(args.input))
    except Exception:  # noqa: BLE001
        pass
    print_plan(args, sched, n_atoms)
    if args.dry_run:
        conf, why = resolve_d3(args)
        log.info("[dry-run] D3: %s | %s", d3_summary(conf), why)
        log.info("[dry-run] 计划如上, 未运行任何模拟。")
        return 0
    if args.npt21_mode == "pr" and args.bond_hard == "on":
        log.warning("ASE 的 Parrinello-Rahman NPT 可能不支持自定义约束; 若第 21 步报错请改用 berendsen 或 --bond-hard off")
    if uses_torch(args):
        check_torch(args)
    ctx = Ctx(args, sched)
    install_signal_handlers(ctx)
    try:
        if args.bench:
            run_bench(ctx)
            return 0
        return run(ctx)
    except GracefulStop:
        log.info("[中断] 已在安全点存档, 退出码 3。重新提交并加 --resume 即可续跑。")
        return 3


if __name__ == "__main__":
    sys.exit(main())
