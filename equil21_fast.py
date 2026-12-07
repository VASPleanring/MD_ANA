#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
equil21_fast.py —— 聚合物 21 步压缩/解压缩平衡 (ASE + MACE) · 加速版
=====================================================================
协议与原 21step_equil.py 完全一致 (7 个 600K-NVT → 300K-NVT → 目标压力 NPT 循环,
压力路径 1000 → 30000 → 50000 → 25000 → 5000 → 500 → 1 bar, 第 21 步 298K/1atm 长程平衡)。

加速
  1. FastMACECalculator (GPU 邻居表 + skin 复用, fp32, cueq→e3nn 回退); 不可用时回退标准 MACECalculator
  2. NPT 后端自适应: 启动时做体积应变核对 (邻居表是否跟随晶胞变化), 通过才让 NPT 用快速后端
  3. 可选 HMR (--hmr) 配合更大步长; 默认 dt=1.0 fs (与 md_nvt_fast.py 一致)
  4. 热路径零冗余: 能量/力/应力全部取计算器缓存; 日志与检查点按间隔触发

稳健
  5. 步内断点: 每 --ckpt-ps 皮秒写 restart, 长步 (第 21 步 800 ps) 可中途恢复
  6. SIGTERM/SIGINT: 当前步立即存档后退出 (exit 3), 重新提交加 --resume 即可
  7. 数值失稳 (NaN / 温度爆炸) 时从步入口自动减半 dt 重试 (--max-dt-retries)
  8. 防断键两道保险:
       软势 BondGuard  (力/能量/应力自洽, 从 d0·(1+soft_frac·stretch) 起作用)
       硬约束 BondBound (每次位置/动量更新都投影, 初始成键的键长在 MD 全程 ≤ d0·(1+stretch))

修复 (相对原脚本)
  * --last-npt-ps 原先声明但未生效, 现已生效
  * 成键识别改在能量最小化之后进行 (rt 基于弛豫几何, 而非原始堆积几何)
  * 防断键由 ASE Hookean 约束改为 BondGuard 计算器 (显式最小镜像)

用法
  python equil21_fast.py --input packed_dense_22A.xyz --model <MACE.model> --outdir 21step_out
  python equil21_fast.py --scale 0.01 --outdir smoke            # 先小规模验证流程
  python equil21_fast.py --bench --input packed_dense_22A.xyz   # 性能基准 (快速 vs 标准)
  python equil21_fast.py ... --resume                           # 中断后续跑
  python equil21_fast.py --engine emt --scale 0.001 ...         # 无 GPU 的流程自检
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import os
import re
import signal
import socket
import sys
import time

import numpy as np
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import BFGS, FIRE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accel  # noqa: E402

DEFAULT_MODEL = "/home03/alywin/model/mace-mh-0.model"
BOUND_CHECK_TOL = 1e-7    # Å: 观察者处键越界兜底检查的阈值 (远大于投影残余 1e-9)

# ============================================================================
# 0. 21 步协议 (与 SKILL.md 原文一致)
#    (idx, cycle, ensemble, T_K, P_bar, duration_ps, purpose)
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
TS_COLS = ["step", "cycle", "ensemble", "t_ps", "dt_fs", "L_A", "V_A3", "T_K", "T_target_K",
           "rho_gcm3", "E_model_eV", "E_bias_eV", "P_bar", "P_target_bar", "bond_max_ratio"]
STEP_RE = re.compile(r"^step_(\d+)\.traj$")
RESTART_FILES = ("restart.traj", "restart.json")
OUT_FILES = ("bonds.json", "equil_log.json", "timeseries.csv", "run_meta.json",
             "final_equilibrated.traj", "final_equilibrated.xyz")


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


log = logging.getLogger("21step")


# ============================================================================
# 1. 参数 / 环境 / 日志
# ============================================================================
def _head(a):
    return None if (a.head is None or str(a.head).lower() in ("none", "")) else a.head


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="聚合物 21 步平衡 (ASE + MACE) · 加速版",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("输入 / 输出 / 运行环境")
    g.add_argument("--input", default="packed_dense_22A.xyz", help="初始结构 (extxyz 等 ASE 可读格式)")
    g.add_argument("--cell", type=float, nargs=3, default=[76.8865, 76.8865, 76.8865], help="起始立方盒边长 (Å)")
    g.add_argument("--outdir", default="21step_out", help="输出目录 (检查点/日志/诊断)")
    g.add_argument("--gpu", default="1", help="CUDA_VISIBLE_DEVICES")
    g.add_argument("--threads", type=int, default=4, help="CPU 线程数")
    g.add_argument("--seed", type=int, default=42, help="随机种子")

    g = p.add_argument_group("计算器 / 模型")
    g.add_argument("--model", default=DEFAULT_MODEL, help="MACE 模型路径 (--engine emt 时忽略)")
    g.add_argument("--head", default="omat_pbe", help="MACE 线性头 (蒸馏 student 模型用 none)")
    g.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="模型精度")
    g.add_argument("--engine", default="fast", choices=["fast", "standard", "emt"],
                   help="fast=FastMACECalculator (失败回退标准); standard=标准 MACECalculator; emt=流程自检")
    g.add_argument("--skin", type=float, default=0.5, help="FastMACE 邻居表 skin (Å)")
    g.add_argument("--npt-backend", default="auto", choices=["auto", "fast", "standard"],
                   help="NPT 后端: auto=体积应变核对通过才用快速后端")
    g.add_argument("--strain-test", type=float, default=0.005, help="启动核对的体积应变幅度")

    g = p.add_argument_group("MD 参数 / 加速 / 稳健性")
    g.add_argument("--dt", type=float, default=1.0, help="MD 步长 (fs); 与 md_nvt_fast.py 保持一致")
    g.add_argument("--hmr", action="store_true", help="开启氢质量重分配 (可配合更大步长, 会改变氢的动力学)")
    g.add_argument("--hmr-mass", type=float, default=3.024, help="HMR 后氢原子质量 (amu)")
    g.add_argument("--friction", type=float, default=0.01, help="Langevin 摩擦系数 (1/fs)")
    g.add_argument("--scale", type=float, default=1.0, help="所有步骤时长缩放 (0.1=先跑 1/10 验证)")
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
    g.add_argument("--post-npt-ps", type=float, default=0.0, help="第 21 步后追加成品 NPT 时长 (ps); 0=不追加")

    g = p.add_argument_group("能量最小化")
    g.add_argument("--fmax", type=float, default=0.5, help="BFGS 收敛判据 (eV/Å)")
    g.add_argument("--min-steps1", type=int, default=5000, help="FIRE 最大步数")
    g.add_argument("--min-steps2", type=int, default=2000, help="BFGS 最大步数")

    g = p.add_argument_group("键守卫 (防断键)")
    g.add_argument("--bonds", default="detect", choices=["detect", "off"],
                   help="detect=最小化后按共价半径识别键并守卫 (排除 Li/Na); off=不守卫")
    g.add_argument("--bonds-file", default=None, help="键对文件 (每行 'i j', 0-based), 覆盖自动识别")
    g.add_argument("--exclude-elements", default="auto",
                   help="不参与成键识别 (不约束) 的元素: auto=金属阳离子 (碱/碱土/Al/过渡金属/镧锕系); "
                        "逗号分隔的显式列表, 如 'Li,Na,K'; 空串=不排除")
    g.add_argument("--bond-tolerance", type=float, default=1.25, help="共价半径和的倍数阈值")
    g.add_argument("--bond-k", type=float, default=10.0, help="守卫弹簧常数 (eV/Å^2)")
    g.add_argument("--bond-stretch", type=float, default=0.15,
                   help="rt = d0·(1+stretch): 硬约束上限, 键长永不超过 rt (C-H≈1.25Å, C-C≈1.76Å)")
    g.add_argument("--bond-soft-frac", type=float, default=accel.SOFT_ONSET_FRAC,
                   help="软势开始作用的位置 = d0·(1+soft_frac·stretch), 应 ≤ 1")
    g.add_argument("--bond-hard", default="on", choices=["on", "off"],
                   help="on=硬约束 BondBound: 键长在 MD 全程不超过 rt (保证不断开); off=仅软势")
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
    return p.parse_args(argv)


def setup_env(args):
    """必须在 import torch 之前调用 (accel 中的模型加载是惰性的)。"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(args.threads)
    os.environ.setdefault("WARP_CACHE_PATH", os.path.abspath(".warp_cache"))
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def check_cuda(threads):
    import torch  # noqa: E402  (环境变量已在 setup_env 中设置)
    torch.set_num_threads(int(threads))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用 (可用 --engine emt 做流程自检)")


def setup_logging(outdir):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%m-%d %H:%M:%S")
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
    """g/cm^3: 质量 amu / 体积 Å^3 × 1.66054。"""
    return float(np.sum(atoms.get_masses()) / atoms.get_volume() * 1.66054)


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
        sched.append(Spec(idx, cycle, ens, float(T), P, float(dur) * args.scale, purpose))
    if args.post_npt_ps > 0:
        sched.append(Spec(POST_IDX, 8, "NPT", 298.0, 1.01325, args.post_npt_ps * args.scale,
                          "成品模拟 (NPT 298K/1bar)"))
    t = 0.0
    for s in sched:
        s.t0_ps = t
        t += s.dur_ps
    return sched


def t_at(sched, idx):
    for s in sched:
        if s.idx == idx:
            return s.t0_ps
    return sched[-1].t0_ps + sched[-1].dur_ps


def print_plan(args, sched):
    log.info("=" * 96)
    log.info("21 步平衡计划 (scale=%.3g, dt=%.3g fs, engine=%s, HMR=%s, 键守卫=%s)",
             args.scale, args.dt, args.engine, "开" if args.hmr else "关", args.bonds)
    total_ps, total_steps = 0.0, 0
    for s in sched:
        ns = max(1, int(round(s.dur_ps * 1000.0 / args.dt)))
        total_ps += s.dur_ps
        total_steps += ns
        plabel = "-" if s.P is None else f"{s.P:.6g} bar"
        log.info("  Step %2d | 循环%d | %s | T=%5.0f K | P=%9s | %9.4g ps | %9d 步 | %s",
                 s.idx, s.cycle, s.ens, s.T, plabel, s.dur_ps, ns, s.purpose)
    log.info("  合计: %.4g ps ≈ %.3f M 步 (dt=%.3g fs)", total_ps, total_steps / 1e6, args.dt)
    log.info("=" * 96)


# ============================================================================
# 3. 运行上下文 (计算器选择 / 检查点 / 日志)
# ============================================================================
def _plain(atoms):
    """副本, 且不带约束 (BondBound 不可被 ASE 反序列化, 写文件前必须去掉)。"""
    a = atoms.copy()
    a.set_constraint()
    return a


class Ctx:
    def __init__(self, args, sched):
        self.args = args
        self.sched = sched
        self.outdir = args.outdir
        self.total_ps = sched[-1].t0_ps + sched[-1].dur_ps
        self.base_nvt = None
        self.kind_nvt = None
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

    # ---- 路径 ----
    def path(self, name):
        return os.path.join(self.outdir, name)

    # ---- 计算器 ----
    def get_std(self):
        if self.std_calc is None:
            self.std_calc = accel.load_standard_calculator(self.args.model, _head(self.args), self.args.dtype)
        return self.std_calc

    def set_bonds(self, rows):
        """rows: 由 build_bond_rows / bonds.json 得到, 每条含 rt 与 rt_soft。"""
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
        """绑定计算器 (含软势) 与硬约束。所有 MD 入口都经过这里。"""
        atoms.calc = self.calc_for(ens, idx)
        atoms.set_constraint([self.hard] if self.hard is not None else [])
        return atoms

    def enforce(self, atoms):
        """立即对当前位置与动量施加硬约束 (步首的 Maxwell-Boltzmann 初速度可能令键外向拉开)。"""
        if self.hard is not None:
            atoms.set_positions(atoms.get_positions())
            atoms.set_momenta(atoms.get_momenta())
        return atoms

    def bond_ratio(self, atoms):
        if self.mon_ii is None:
            return float("nan")
        return accel.bond_max_ratio(atoms, self.mon_ii, self.mon_jj, self.mon_rt)

    def hard_row(self, atoms):
        """本步硬约束统计 (逐步复位, 见 run_spec)。"""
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
            "step": spec.idx, "k": int(k), "dt_fs": float(dt_fs), "ens": spec.ens,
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
        write(base + ".tmp.xyz", _plain(atoms))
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
        it = head.index("t_ps")
        keep = [r for r in body if float(r[it]) <= t_resume + 1e-9]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(keep)
        if len(keep) != len(body):
            log.info("[resume] 时序记录截断至 t=%.4f ps (丢弃 %d 条未完成记录)", t_resume, len(body) - len(keep))

    # ---- 监控 ----
    def log_row(self, atoms, spec, k, dt_fs, st):
        now = time.time()
        dk = k - st["k"]
        if dk > 0:
            sps = dk / max(now - st["t"], 1e-9)
            st["t"], st["k"] = now, k
        else:
            sps = float("nan")                  # 步首 (尚无可测速度)
        E = float(atoms.get_potential_energy())
        E_b = self.bias_of(atoms)
        T = float(atoms.get_temperature())
        rho = density(atoms)
        t_ps = spec.t0_ps + k * dt_fs * 1e-3
        P = None
        if spec.ens == "NPT":
            s = atoms.get_stress(include_ideal_gas=True)     # 已缓存, 不额外计算
            P = float(-np.mean(s[:3]) / units.bar)
        if np.isfinite(sps) and sps > 0:
            eta_txt = fmt_dur((self.total_ps - t_ps) * 1000.0 / dt_fs / sps)
            sps_txt = f"{sps:7.1f} st/s"
        else:
            eta_txt, sps_txt = "—", "      — st/s"
        row = {"step": spec.idx, "cycle": spec.cycle, "ensemble": spec.ens, "t_ps": round(t_ps, 6),
               "dt_fs": dt_fs, "L_A": round(float(atoms.cell.lengths()[0]), 4),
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
# 4. 后端初始化 / NPT 后端决策
# ============================================================================
def init_nvt_backend(ctx):
    a = ctx.args
    base, kind = accel.load_base_calculator(a.engine, a.model, _head(a), a.dtype, a.skin)
    ctx.base_nvt, ctx.kind_nvt = base, kind


def decide_npt(a, check):
    if a.npt_backend == "standard":
        return "standard", {"reason": "用户指定 standard", "check": check}
    if a.npt_backend == "fast":
        ok = check.get("strain_error") is None
        reason = "用户指定 fast" + ("" if ok else " 但快速后端不支持应力, 已回退标准后端")
        return ("fast" if ok else "standard"), {"reason": reason, "check": check}
    ok = bool(check.get("strain_ok"))
    reason = "体积应变核对" + ("通过 → NPT 使用快速后端" if ok else "未通过 → NPT 回退标准后端")
    return ("fast" if ok else "standard"), {"reason": reason, "check": check}


def set_npt_base(ctx):
    if ctx.kind_nvt == "fast" and ctx.npt_choice == "standard":
        ctx.base_npt = ctx.get_std()
    else:
        ctx.base_npt = ctx.base_nvt


def log_check(c):
    log.info("[核对] 静态 (快速 vs 标准): dE=%.2e eV/atom, dF_max=%.2e eV/Å -> %s",
             c["dE_static"], c["dF_static"], "通过" if c["static_ok"] else "告警")
    if "dE_mirror" in c:
        log.info("[核对] 周期镜像 (半数原子平移一个晶格矢量): dE=%.2e, dF=%.2e -> %s",
                 c["dE_mirror"], c["dF_mirror"], "通过" if c["mirror_ok"] else "告警")
    if c.get("strain_error"):
        log.warning("[核对] 体积应变测试异常 (快速后端可能不支持应力): %s", c["strain_error"])
    else:
        log.info("[核对] 体积应变 %.2g%%: dE=%.2e, dF=%.2e, dσ=%.2e eV/Å^3 -> %s",
                 100 * c["strain"], c["dE_strain"], c["dF_strain"], c["dS_strain"],
                 "通过" if c["strain_ok"] else "不通过")


# ============================================================================
# 5. 能量最小化 (对应 GROMACS em + em2)
# ============================================================================
def minimize(a, atoms):
    log.info("[Step 0] 两步能量最小化 (FIRE 快速消除重叠 → BFGS 精修), 无守卫")
    c1 = FIRE(atoms, logfile=None).run(fmax=2.0 * a.fmax, steps=a.min_steps1)
    c2 = BFGS(atoms, logfile=None).run(fmax=a.fmax, steps=a.min_steps2)
    atoms.wrap()
    info = {"fire_converged": bool(c1), "bfgs_converged": bool(c2),
            "E_eV": float(atoms.get_potential_energy()),
            "fmax_eV_A": float(np.abs(atoms.get_forces()).max())}
    if not c1:
        log.warning("[Step 0] FIRE 未收敛 (fmax=%.2f eV/Å), 后续 BFGS 继续弛豫", 2 * a.fmax)
    if not c2:
        log.warning("[Step 0] BFGS 未收敛 (fmax=%.2f eV/Å); 建议增大 --min-steps 或检查初始重叠", a.fmax)
    log.info("[Step 0] 完成 | L=%.3f Å | ρ=%.3f g/cm³ | E=%.3f eV | fmax=%.3f eV/Å",
             atoms.cell.lengths()[0], density(atoms), info["E_eV"], info["fmax_eV_A"])
    return info


# ============================================================================
# 6. 键守卫 / HMR 构建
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
        source = "detect(covalent, 排除: " + (",".join(sorted(excl)) or "无") + ")"
    return accel.finalize_bonds(rows, a.bond_stretch, a.bond_soft_frac), n_skip, source


# ============================================================================
# 7. 初始化 (全新运行) 与 续跑
# ============================================================================
def fresh_setup(ctx):
    a = ctx.args
    atoms = read(a.input)
    atoms.set_cell(list(a.cell))
    atoms.set_pbc(True)
    ctx.n_atoms = len(atoms)
    symbols = atoms.get_chemical_symbols()

    init_nvt_backend(ctx)
    log.info("[体系] %d 原子 | 元素 %s | 盒子 %s Å | 后端 NVT=%s",
             ctx.n_atoms, sorted(set(symbols)), [round(float(x), 3) for x in atoms.cell.lengths()], ctx.kind_nvt)
    if ctx.kind_nvt != "emt":
        accel.check_model_coverage(ctx.base_nvt, symbols)
    atoms.calc = ctx.base_nvt
    min_info = minimize(a, atoms)

    # ---- NPT 后端决策 (快速后端才需要核对) ----
    if ctx.kind_nvt == "fast":
        check = accel.consistency_report(atoms, ctx.base_nvt, ctx.get_std(), strain=a.strain_test)
        log_check(check)
        ctx.npt_choice, ctx.npt_info = decide_npt(a, check)
    else:
        ctx.npt_choice, ctx.npt_info = ctx.kind_nvt, {"reason": "NVT/NPT 共用同一基础后端"}
    log.info("[后端] NPT: %s (%s)", ctx.npt_choice, ctx.npt_info["reason"])
    set_npt_base(ctx)

    # ---- 键识别 (在最小化之后, rt 基于弛豫几何) + HMR ----
    rows, n_skip, source, n_hmr = [], 0, "off", 0
    if a.bonds != "off" or a.hmr:
        rows, n_skip, source = build_bond_rows(a, atoms)
        log.info("[键] 识别到 %d 对共价键 (%s); 异常重叠跳过 %d 对", len(rows), source, n_skip)
        if not a.bonds_file:
            log.info("[键] 金属阳离子等 不参与识别, 其离子/配位接触不受约束, 可自由结合与解离")
    if a.hmr:
        n_hmr = accel.apply_hmr(atoms, rows, a.hmr_mass)
        log.info("[HMR] 已将 %d 个氢的质量设为 %.3f amu (总质量守恒)", n_hmr, a.hmr_mass)
    ctx.set_bonds(rows if a.bonds != "off" else [])
    if a.bonds != "off":
        log.info("[软势] %d 对 | k=%.2g eV/Å^2 | 起作用于 d0·(1+%.3f) | 释放步=%s",
                 len(rows), a.bond_k, a.bond_stretch * a.bond_soft_frac, a.release_step or "全程保持")
        log.info("[硬约束] %s | 键长上限 rt = d0·(1+%.3f), 初始成键在 MD 全程不超过 rt",
                 "开" if a.bond_hard == "on" else "关", a.bond_stretch)
    atomic_json(ctx.path("bonds.json"), {"source": source, "guard": a.bonds != "off",
                                         "exclude_elements": sorted(accel.resolve_exclude(a.exclude_elements)),
                                         "hard": a.bond_hard == "on",
                                         "tolerance": a.bond_tolerance, "k_eV_A2": a.bond_k,
                                         "stretch": a.bond_stretch, "soft_frac": a.bond_soft_frac,
                                         "n_skipped_overlap": n_skip, "rows": rows})
    ctx.save_step(atoms, 0)
    save_meta(ctx, {"minimize": min_info, "bond_count": len(rows), "n_hmr": n_hmr})
    return atoms


def save_meta(ctx, extra):
    a = ctx.args
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "input": a.input, "model": a.model,
            "engine": a.engine, "nvt_kind": ctx.kind_nvt, "npt_backend": ctx.npt_choice,
            "npt_info": ctx.npt_info, "scale": a.scale, "dt_fs": a.dt, "hmr": bool(a.hmr),
            "hmr_mass": a.hmr_mass, "bonds": a.bonds, "release_step": a.release_step,
            "cell": list(a.cell), "n_atoms": ctx.n_atoms, "total_ps": ctx.total_ps,
            "post_npt_ps": a.post_npt_ps, "bond_stretch": a.bond_stretch,
            "bond_soft_frac": a.bond_soft_frac, "bond_hard": a.bond_hard,
            "exclude_elements": sorted(accel.resolve_exclude(a.exclude_elements)),
            "hostname": socket.gethostname()}
    meta.update(extra)
    atomic_json(ctx.path("run_meta.json"), meta)


def check_meta(a, meta):
    pairs = [("scale", a.scale), ("dt_fs", a.dt), ("hmr", bool(a.hmr)), ("hmr_mass", a.hmr_mass),
             ("bonds", a.bonds), ("release_step", a.release_step), ("cell", list(a.cell)),
             ("bond_stretch", a.bond_stretch), ("bond_soft_frac", a.bond_soft_frac),
             ("bond_hard", a.bond_hard)]
    if "exclude_elements" in meta and meta["exclude_elements"] != sorted(accel.resolve_exclude(a.exclude_elements)):
        raise RuntimeError("续跑参数与上次运行不一致: exclude_elements 上次=%s, 本次=%s"
                           % (meta["exclude_elements"], sorted(accel.resolve_exclude(a.exclude_elements))))
    bad = [f"{k}: 上次={meta.get(k)!r}, 本次={v!r}" for k, v in pairs if meta.get(k) != v]
    if bad:
        raise RuntimeError("续跑参数与上次运行不一致 (" + "; ".join(bad) + ")。"
                           "断点续跑必须使用与上次相同的参数; 如需更改请用 --fresh 或新的 --outdir。")


def inspect_outdir(outdir):
    """返回 (最近完成的步序号 or None, 有效的步内 restart dict or None)。"""
    completed, restart = None, None
    if not os.path.isdir(outdir):
        return None, None
    idxs = []
    for f in os.listdir(outdir):
        m = STEP_RE.match(f)
        if m:
            idxs.append(int(m.group(1)))
    completed = max(idxs) if idxs else None
    rj = os.path.join(outdir, "restart.json")
    if os.path.exists(rj) and os.path.exists(os.path.join(outdir, "restart.traj")):
        restart = load_json(rj)
        if completed is not None and restart["step"] <= completed:
            restart = None            # 过期的 restart (该步已完整结束)
            for n in RESTART_FILES:
                fp = os.path.join(outdir, n)
                if os.path.exists(fp):
                    os.remove(fp)
    return completed, restart


def clear_outdir(outdir):
    for f in os.listdir(outdir):
        if STEP_RE.match(f) or f.startswith("step_") or f in RESTART_FILES or f in OUT_FILES:
            os.remove(os.path.join(outdir, f))
    log.info("[fresh] 已清除输出目录中的检查点")


def resume_setup(ctx, completed, restart):
    a = ctx.args
    mp = ctx.path("run_meta.json")
    if completed is None or not os.path.exists(mp):
        raise RuntimeError("无法续跑: 缺少 run_meta.json 或 step_00.traj (初始化未完成), 请使用 --fresh 重跑")
    meta = load_json(mp)
    check_meta(a, meta)
    ctx.n_atoms = meta["n_atoms"]
    init_nvt_backend(ctx)
    if ctx.kind_nvt != meta.get("nvt_kind"):
        log.warning("[resume] 基础后端与上次不同: 上次=%s, 本次=%s", meta.get("nvt_kind"), ctx.kind_nvt)
    ctx.npt_choice = meta["npt_backend"]
    ctx.npt_info = meta.get("npt_info", {})
    set_npt_base(ctx)
    bj = load_json(ctx.path("bonds.json"), {"rows": []})
    ctx.set_bonds(bj.get("rows", []) if a.bonds != "off" else [])
    ctx.equil_rows = load_json(ctx.path("equil_log.json"), [])

    if restart:
        atoms = read(ctx.path("restart.traj"))
        start_idx, k0, dt = int(restart["step"]), int(restart["k"]), float(restart["dt_fs"])
        t_resume = float(restart["t_ps"])
        log.info("[resume] 从步内检查点续跑: Step %d, 第 %d 步 (t=%.3f ps, dt=%.3g fs)",
                 start_idx, k0, t_resume, dt)
    else:
        atoms = read(ctx.path(f"step_{completed:02d}.traj"))
        start_idx, k0, dt = completed + 1, 0, None
        t_resume = t_at(ctx.sched, start_idx)
        log.info("[resume] 从 step_%02d 续跑: 下一步 Step %d", completed, start_idx)
    atoms.calc = None
    ctx.equil_rows = [r for r in ctx.equil_rows if r["step"] < start_idx]
    ctx.save_log()
    ctx.truncate_ts(t_resume)
    return atoms, start_idx, k0, dt


# ============================================================================
# 8. 动力学构造 / 单步执行
# ============================================================================
def init_velocities(a, atoms, spec):
    T = min(spec.T, 300.0) if a.nvt_ramp_ps > 0 else spec.T
    MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=np.random.default_rng(a.seed + spec.idx))
    Stationary(atoms)


def make_dynamics(a, atoms, spec, dt_fs, k0):
    timestep = dt_fs * units.fs
    if spec.ens == "NVT":
        T_thermo = min(spec.T, 300.0) if a.nvt_ramp_ps > 0 else spec.T
        rng = np.random.default_rng(a.seed + 1000 * spec.idx + k0)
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
    ctx.bind(atoms, spec.ens, spec.idx)            # 绑定软势计算器 + 硬约束 (无剩余步时也能读能量)
    remaining = nsteps - k0
    if remaining <= 0:
        return atoms
    ctx.enforce(atoms)
    ckpt_n = max(1, int(round(a.ckpt_ps * 1000.0 / dt_fs)))
    log_n = max(1, int(a.log_interval))
    dyn = make_dynamics(a, atoms, spec, dt_fs, k0)

    ramp_steps = 0
    if spec.ens == "NVT" and a.nvt_ramp_ps > 0:
        ramp_steps = max(1, int(round(a.nvt_ramp_ps * 1000.0 / dt_fs)))
        T0, T1 = min(spec.T, 300.0), spec.T

        def ramp():
            k = min(k0 + dyn.nsteps, ramp_steps)
            dyn.set_temperature(temperature_K=T0 + (T1 - T0) * k / ramp_steps)
        dyn.attach(ramp, interval=1)

    st = {"t": time.time(), "k": k0, "last": (k0 if resumed else -1)}

    def observer():
        k = k0 + dyn.nsteps
        ctx.md_calls += 1
        if ctx.hard is not None and accel.bond_max_violation(atoms, ctx.mon_ii, ctx.mon_jj,
                                                              ctx.mon_rt) > BOUND_CHECK_TOL:
            # 兜底: 投影已在每次 set_positions 中完成, 理论上不会触发; 触发则再投影一次并计数
            atoms.set_positions(atoms.get_positions())
            ctx.hard.stats["observer_fixes"] += 1
        E = atoms.get_potential_energy()           # 缓存: Langevin/NPT 刚算完
        F = atoms.get_forces()
        if not (np.isfinite(E) and np.isfinite(F).all()):
            raise StepUnstable(f"第 {k} 步能量/力非有限")
        T = atoms.get_temperature()
        if T > a.max_T_factor * max(spec.T, 1.0):
            raise StepUnstable(f"第 {k} 步瞬时温度 {T:.0f} K 超过目标 {spec.T:.0f} K 的 {a.max_T_factor:g} 倍")
        if a.test_stop_after and ctx.md_calls >= a.test_stop_after:
            ctx.stop_requested = True
        stop = ctx.stop_requested
        if (k % log_n == 0 or k == nsteps or stop) and k != st["last"]:
            ctx.log_row(atoms, spec, k, dt_fs, st)
            st["last"] = k
        if stop or k % ckpt_n == 0:
            ctx.write_restart(atoms, spec, k, dt_fs)
        if stop:
            raise GracefulStop(k)

    dyn.attach(observer, interval=1)
    ctx.in_md = True
    try:
        dyn.run(remaining)
    finally:
        ctx.in_md = False
    return atoms


def finish_step(ctx, spec, atoms, dt_fs, wall, retries):
    a = ctx.args
    atoms.wrap()
    ctx.save_step(atoms, spec.idx)
    E = float(atoms.get_potential_energy())
    E_b = ctx.bias_of(atoms)
    row = {"step": spec.idx, "cycle": spec.cycle, "ensemble": spec.ens, "T_K": spec.T, "P_bar": spec.P,
           "duration_ps": round(spec.dur_ps, 6), "dt_fs": dt_fs, "retries": retries,
           "final_L_A": round(float(atoms.cell.lengths()[0]), 4),
           "final_T_K": round(float(atoms.get_temperature()), 3),
           "final_rho": round(density(atoms), 5), "final_E_model_eV": round(E - E_b, 5),
           "final_E_bias_eV": round(E_b, 7), "wall_s": round(wall, 1),
           "speed_steps_s": round(max(1, int(round(spec.dur_ps * 1000 / dt_fs))) / max(wall, 1e-9), 1)}
    row.update(ctx.hard_row(atoms))
    ctx.equil_rows.append(row)
    ctx.save_log()
    ctx.clear_restart()
    log.info("[完成] Step %2d (%s %.0f K%s) | L=%.3f Å | T=%.1f K | ρ=%.4f g/cm³ | E=%.3f eV | 用时 %s | dt=%.3g fs%s",
             spec.idx, spec.ens, spec.T, "" if spec.P is None else f"/{spec.P:.6g} bar",
             row["final_L_A"], row["final_T_K"], row["final_rho"], E, fmt_dur(wall), dt_fs,
             f" | 重试 {retries} 次" if retries else "")
    if ctx.hard is not None and row["hard_unconverged"]:
        log.warning("[硬约束] Step %d 有 %d 次投影未在 %d 次迭代内收敛, 残余 %.2e Å",
                    spec.idx, row["hard_unconverged"], ctx.hard.max_iter, row["hard_max_residual_A"])
    if ctx.hard is not None:
        log.info("[硬约束] Step %2d: 键长/rt 最大 = %.9f | 投影激活 %d/%d 次 | 最大单步修正 %.4f Å",
                 spec.idx, row["bond_max_ratio"], row["hard_active"], row["hard_calls"],
                 row["hard_max_overshoot_A"])
    if a.release_step == spec.idx and ctx.guard_ii is not None:
        log.info("[release] Step %d 完成, 解除键守卫; 后续步骤自由演化", spec.idx)


def run_spec(ctx, spec, atoms, k0=0, dt_fs=None, resumed=False):
    a = ctx.args
    dt = float(dt_fs) if dt_fs else float(a.dt)
    if k0 == 0 and spec.ens == "NVT":
        init_velocities(a, atoms, spec)          # 协议原意: 直接按目标温度初始化 (仅在步首)
    ctx.bind(atoms, spec.ens, spec.idx)
    ctx.enforce(atoms)                           # MB 初速度: 先施加硬约束, 入口状态即合规
    entry = atoms.copy()                         # 步入口状态 (含速度), 失稳重试的起点
    entry_fs = k0 * dt
    retries = 0
    t_wall = time.time()
    log.info("-" * 96)
    log.info(">>> Step %2d (循环 %d): %s %s | %.4g ps | %s",
             spec.idx, spec.cycle, spec.ens,
             f"T={spec.T:.0f} K" if spec.P is None else f"T={spec.T:.0f} K, P={spec.P:.6g} bar",
             spec.dur_ps, spec.purpose)
    while True:
        if ctx.hard is not None:
            ctx.hard.reset_stats()               # 统计按"每个尝试"复位, 日志/报告读到的是本步数值
        ctx.write_restart(entry, spec, k0, dt)  # 步入口检查点: 任何时刻中断都能回到这里
        try:
            cur = execute_step(ctx, spec, entry.copy(), k0, dt, resumed and retries == 0)
            finish_step(ctx, spec, cur, dt, time.time() - t_wall, retries)
            return cur
        except StepUnstable as e:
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
    atoms0 = read(a.input)
    atoms0.set_cell(list(a.cell))
    atoms0.set_pbc(True)
    init_nvt_backend(ctx)
    atoms0.calc = ctx.base_nvt
    minimize(a, atoms0)
    backends = [(f"{ctx.kind_nvt}", ctx.base_nvt)]
    if ctx.kind_nvt == "fast":
        backends.append(("standard", ctx.get_std()))
    warm = max(20, a.bench_steps // 10)
    sps = {}
    for name, calc in backends:
        for spec in (Spec(1, 1, "NVT", 300.0, None, 1.0, "bench"),
                     Spec(21, 7, "NPT", 298.0, 1.01325, 1.0, "bench")):
            tag = f"{name}/{spec.ens}"
            try:
                atoms = atoms0.copy()
                atoms.calc = calc
                if spec.ens == "NVT":
                    init_velocities(a, atoms, spec)
                dyn = make_dynamics(a, atoms, spec, a.dt, 0)
                dyn.run(warm)
                t = time.time()
                dyn.run(a.bench_steps)
                sps[tag] = a.bench_steps / max(time.time() - t, 1e-9)
                log.info("[bench] %-18s %8.1f steps/s  (%.3f ns/天 @dt=%.3g fs)",
                         tag, sps[tag], sps[tag] * 86400 * a.dt * 1e-6, a.dt)
            except Exception as e:  # noqa: BLE001
                log.warning("[bench] %s 失败: %s: %s", tag, type(e).__name__, e)
    for name, _ in backends:
        n_nvt, n_npt = sps.get(f"{name}/NVT"), sps.get(f"{name}/NPT")
        if not (n_nvt and n_npt):
            continue
        hours = 0.0
        for s in build_schedule(a):
            steps = s.dur_ps * 1000.0 / a.dt
            hours += steps / (n_npt if s.ens == "NPT" else n_nvt) / 3600.0
        log.info("[bench] 后端 %-10s 估算全程耗时 ≈ %.2f h (按当前参数, 不含检查点与核对)", name, hours)
    if "fast/NVT" in sps and "standard/NVT" in sps:
        log.info("[bench] 加速比 fast/standard: NVT ×%.2f, NPT ×%.2f",
                 sps["fast/NVT"] / sps["standard/NVT"],
                 sps.get("fast/NPT", float("nan")) / sps.get("standard/NPT", float("nan")))


# ============================================================================
# 10. 顶层流程
# ============================================================================
def install_signal_handlers(ctx):
    def handler(signum, _frame):
        ctx.stop_requested = True
        log.warning("收到信号 %d, 将在安全点存档后退出", signum)
        if not ctx.in_md:
            raise GracefulStop(-1)      # 非 MD 阶段 (初始化/文件写入) 立即退出, 文件均为原子写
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
    atoms.wrap()
    if atoms.calc is None:
        atoms.calc = ctx.base_nvt
    E = float(atoms.get_potential_energy())      # 必须在 copy() 之前读取 (copy 不带计算器)
    out = _plain(atoms)
    write(ctx.path("final_equilibrated.traj"), out)
    write(ctx.path("final_equilibrated.xyz"), out)
    log.info("=" * 96)
    log.info("全流程完成! 最终平衡结构: %s / .traj", ctx.path("final_equilibrated.xyz"))
    log.info("  盒子 %s Å | T=%.1f K | ρ=%.4f g/cm³ | E=%.3f eV",
             [round(float(x), 3) for x in out.cell.lengths()], out.get_temperature(), density(out), E)
    try:
        import diagnose_21step as dg
        dg.run_diagnostics(ctx.outdir, quiet=True)
        log.info("  诊断报告: %s", ctx.path("diagnostic_report.md"))
    except Exception as e:  # noqa: BLE001
        log.warning("自动诊断失败 (可单独运行 diagnose_21step.py): %s: %s", type(e).__name__, e)
    log.info("=" * 96)


def main(argv=None):
    args = parse_args(argv)
    setup_env(args)
    os.makedirs(args.outdir, exist_ok=True)
    setup_logging(args.outdir)
    log.info("IP:%s | GPU:%s | PID:%d | threads=%d | engine=%s",
             get_ip(), args.gpu, os.getpid(), args.threads, args.engine)
    sched = build_schedule(args)
    print_plan(args, sched)
    if args.dry_run:
        log.info("[dry-run] 计划如上, 未运行任何模拟。")
        return 0
    if args.engine != "emt":
        check_cuda(args.threads)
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
