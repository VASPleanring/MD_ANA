#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_efield_md.py — 外加恒定电场非平衡分子动力学 (NEMD) 脚本 (ASE + FastMACE + GPUD3).

用途:
  参考 run_prod_md.py，从平衡末帧 (final_equilibrated.traj/.xyz 或任意结构文件) 启动
  外加匀强电场 NVT/NPT 模拟，用于评估电场驱动下 Li+ / Na+ / Mn2+ 的定向迁移、
  迁移率 μ 及螯合剂对 Mn2+ 的抗电场锁定能力。

核心物理设计:
  1. 电荷分配 (默认方案 A: --charge-mode neutral):
     - 阳离子按形式电荷赋电 (默认 Li:+1, Na:+1, Mn:+2, 可通过 --charges 自定义)。
     - 自动基于共价半径拓扑识别体系中的阴离子与去质子化基团:
       * 常见游离阴离子: PF6-, BF4-, FSI-, TFSI-, ClO4-, NO3-, CF3SO3-, Cl-, Br-, I-
       * 聚合物/螯合剂去质子化基团: 羧酸根 -COO-, 膦酸/磷酸根 -PO3^n- / -PO2-
     - 严格校验体系总电荷 Σq_i = 0 (若存在微小计量偏差，按比例微调阴离子电荷并在日志中显式汇报)。
     - 支持 --charge-scale (默认 1.0，如设 0.8 近似电子极化屏蔽效应)。
     - 另支持方案 B (--charge-mode cations_balanced): 仅给阳离子赋电并按质量加权扣除净外力。
  2. 周期性边界条件 (PBC) 安全的电场施加方式:
     - 仅施加匀强静电力 F_i^ext = q_i * E (单位: eV/Å)，不向势能叠加会跨周期跳变的 -q_i E·r_i。
     - 每步对总外力做质量加权零化兜底 (Σ F_i^ext = 0)，杜绝整个盒子质心加速漂移。
     - 支持通过电势差 --voltage-V (默认 1.0 V，自动换算 E = V / L_axis) 或直接 --efield (V/Å) 指定场强。
     - 默认电场方向 --axis -z (自上而下，正离子沿 -z 方向迁移)；支持 --ramp-ps 线性爬坡加载。
  3. 输出完全兼容 analyze_md.py:
     - efield_traj.extxyz    多帧轨迹 (含 t_ps, energy, T_K, E_x, E_y, E_z)
     - efield_timeseries.csv 热力学 + 电场强度 + 外力做功 + 实时物种 z 漂移日志
     - efield_meta.json      电场与电荷分配元数据 (analyze_md.py 自动识别并绘制漂移/迁移率图)

示例:
  python run_efield_md.py \
    --equil-dir /home03/alywin/CMC_XYZ_build/21step_fast_base_ADD01/21step_out \
    --outdir efield_1V_500ps \
    --voltage-V 1.0 --axis -z --charge-mode neutral --charge-scale 1.0 \
    --temp 298 --duration-ps 500 --dump-ps 0.5 --gpu 0
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import logging
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MODEL = "/home03/alywin/model/mace-mh-0.model"
log = logging.getLogger("efield_md")

# ============================================================================
# 1. 纯 NumPy 拓扑识别、电荷分配与外力零化 (独立于 ASE，便于单元测试)
# ============================================================================
_RCOV_A: Dict[str, float] = {
    "H": 0.37, "B": 0.82, "C": 0.77, "N": 0.75, "O": 0.73, "F": 0.71,
    "Si": 1.11, "P": 1.10, "S": 1.02, "Cl": 0.99, "Br": 1.14, "I": 1.33,
}

_METAL_ELEMENTS = frozenset({
    "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba",
    "Al", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
})

# 常见游离阴离子分子式 -> 形式电荷
_KNOWN_ANION_FORMULAS: Dict[str, float] = {
    "F6P1": -1.0,         # PF6-
    "B1F4": -1.0,         # BF4-
    "F2N1O4S2": -1.0,     # FSI-
    "C2F6N1O4S2": -1.0,   # TFSI-
    "Cl1O4": -1.0,        # ClO4-
    "N1O3": -1.0,         # NO3-
    "C1F3O3S1": -1.0,     # CF3SO3- (OTf-)
    "B1C4O8": -1.0,       # BOB-
    "B1C2F2O4": -1.0,     # DFOB-
    "Cl1": -1.0,
    "Br1": -1.0,
    "I1": -1.0,
    "F1": -1.0,
}

_AXIS_MAP: Dict[str, Tuple[int, float]] = {
    "+x": (0, 1.0), "-x": (0, -1.0),
    "+y": (1, 1.0), "-y": (1, -1.0),
    "+z": (2, 1.0), "-z": (2, -1.0),
}


def parse_charges_spec(spec: str) -> Dict[str, float]:
    """解析 '--charges Li:1,Na:1,Mn:2' 为字典。"""
    out: Dict[str, float] = {}
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"--charges 格式应为 'Elem:q,Elem2:q2'，无法解析: {item!r}")
        el, q_str = item.split(":", 1)
        out[el.strip()] = float(q_str.strip())
    return out


def compute_efield_vector(
    cell: np.ndarray,
    axis: str = "-z",
    voltage_V: Optional[float] = 1.0,
    efield_V_per_A: Optional[float] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """根据电势差 (V) 或场强 (V/Å) 与方向，返回 (E_vec[3], E_mag[V/Å], V_eff[V], L_axis[Å])。"""
    if axis not in _AXIS_MAP:
        raise ValueError(f"不支持的电场方向 {axis!r}，可选: {sorted(_AXIS_MAP)}")
    ax_idx, sign = _AXIS_MAP[axis]
    cell_arr = np.asarray(cell, dtype=np.float64)
    L_axis = float(np.linalg.norm(cell_arr[ax_idx]))
    if L_axis <= 1e-6:
        raise ValueError(f"晶胞沿 {axis} 方向长度异常: {L_axis} Å")

    if efield_V_per_A is not None:
        e_mag = float(efield_V_per_A)
        v_eff = e_mag * L_axis
    else:
        v_eff = float(voltage_V if voltage_V is not None else 1.0)
        e_mag = v_eff / L_axis

    e_vec = np.zeros(3, dtype=np.float64)
    e_vec[ax_idx] = sign * e_mag
    return e_vec, abs(e_mag), v_eff, L_axis


def _mic_distance_matrix(pos: np.ndarray, cell: np.ndarray, pbc: Sequence[bool]) -> np.ndarray:
    """计算周期性最小镜像距离矩阵 (N, N)。"""
    diff = pos[:, None, :] - pos[None, :, :]
    pbc_arr = np.asarray(pbc, dtype=bool)
    if np.any(pbc_arr):
        inv_cell = np.linalg.inv(cell)
        frac = np.einsum("ijk,kl->ijl", diff, inv_cell)
        for ax in range(3):
            if pbc_arr[ax]:
                frac[..., ax] -= np.round(frac[..., ax])
        diff = np.einsum("ijk,kl->ijl", frac, cell)
    return np.linalg.norm(diff, axis=-1)


def _build_nonmetal_topology(
    symbols: Sequence[str],
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: Sequence[bool] = (True, True, True),
    tol: float = 1.22,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[int, str]]:
    """构建非金属共价成键图与分子连通分量。"""
    n = len(symbols)
    non_metal = [i for i in range(n) if symbols[i] not in _METAL_ELEMENTS]
    adj: Dict[int, List[int]] = defaultdict(list)

    if len(non_metal) > 1:
        pos_nm = np.asarray(positions, dtype=np.float64)[non_metal]
        d_nm = _mic_distance_matrix(pos_nm, np.asarray(cell, dtype=np.float64), pbc)
        rc = np.array([_RCOV_A.get(symbols[i], 0.80) for i in non_metal], dtype=np.float64)
        rc_mat = (rc[:, None] + rc[None, :]) * tol
        ii, jj = np.where((d_nm > 0.4) & (d_nm <= rc_mat))
        for a_i, b_i in zip(ii, jj):
            if a_i < b_i:
                u, v = non_metal[a_i], non_metal[b_i]
                adj[u].append(v)
                adj[v].append(u)

    mol_atoms: Dict[int, List[int]] = {}
    mol_formulas: Dict[int, str] = {}
    visited = set()
    mid = 0
    for i in non_metal:
        if i in visited:
            continue
        comp = []
        stack = [i]
        visited.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        counts = Counter(symbols[x] for x in comp)
        formula = "".join(f"{el}{counts[el]}" for el in sorted(counts))
        mol_atoms[mid] = sorted(comp)
        mol_formulas[mid] = formula
        mid += 1

    return adj, mol_atoms, mol_formulas


def assign_charges_from_topology(
    symbols: Sequence[str],
    positions: np.ndarray,
    cell: np.ndarray,
    masses: np.ndarray,
    pbc: Sequence[bool] = (True, True, True),
    cation_charges: Optional[Dict[str, float]] = None,
    charge_mode: str = "neutral",
    charge_scale: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """为体系分配原子电荷，返回 (charges[N], summary_dict)。

    charge_mode:
      - 'neutral' (方案 A，默认): 阳离子赋正电荷 + 自动识别阴离子 (PF6-, -COO-, -PO3- 等)
        赋负电荷，严格满足 Σq_i = 0。阴离子内部按质量加权分配电荷以避免施加虚假内应力。
      - 'cations_balanced' (方案 B): 仅阳离子赋正电荷，外力计算时按质量加权扣除净外力。
    """
    n = len(symbols)
    masses_arr = np.asarray(masses, dtype=np.float64)
    cat_map = dict(cation_charges or {"Li": 1.0, "Na": 1.0, "Mn": 2.0})
    q_raw = np.zeros(n, dtype=np.float64)

    cation_counts: Dict[str, int] = {}
    cation_mask = np.zeros(n, dtype=bool)
    for i, s in enumerate(symbols):
        if s in cat_map:
            q_raw[i] = float(cat_map[s])
            cation_counts[s] = cation_counts.get(s, 0) + 1
            cation_mask[i] = True

    q_cat_total = float(np.sum(q_raw[cation_mask]))
    anion_breakdown: Dict[str, Dict[str, float]] = {}
    rescale_factor = 1.0
    fallback_note = ""

    if charge_mode == "neutral":
        adj, mol_atoms, mol_formulas = _build_nonmetal_topology(symbols, positions, cell, pbc)
        q_anion_raw = np.zeros(n, dtype=np.float64)

        def _add_group_charge(atom_ids: List[int], total_q: float, label: str):
            m_sub = masses_arr[atom_ids]
            w = m_sub / np.sum(m_sub) if np.sum(m_sub) > 0 else np.full(len(atom_ids), 1.0 / len(atom_ids))
            for idx, wi in zip(atom_ids, w):
                q_anion_raw[idx] += total_q * wi
            rec = anion_breakdown.setdefault(label, {"count": 0, "formal_q_total": 0.0})
            rec["count"] += 1
            rec["formal_q_total"] += float(total_q)

        for mid, atom_ids in mol_atoms.items():
            formula = mol_formulas[mid]
            # 1) 已知游离阴离子分子 (如 PF6-, BF4-, FSI-, TFSI- 等)
            if formula in _KNOWN_ANION_FORMULAS:
                _add_group_charge(atom_ids, _KNOWN_ANION_FORMULAS[formula], f"anion:{formula}")
                continue

            # 2) 大分子/螯合剂中的去质子化阴离子官能团
            # 2a) 羧酸根 -COO-: C 连有恰好 2 个端基 O (均只连此 C，无 H)
            for idx in atom_ids:
                if symbols[idx] == "C":
                    nbrs = adj[idx]
                    o_nbrs = [j for j in nbrs if symbols[j] == "O"]
                    if len(o_nbrs) == 2:
                        term_o = [j for j in o_nbrs if len(adj[j]) == 1]
                        if len(term_o) == 2:
                            _add_group_charge([idx] + term_o, -1.0, "group:COO-")

                # 2b) 膦酸/磷酸根 -PO3^n- / -PO2-: P 连有 k 个端基 O (只连此 P，无 H/C)
                #     其中 1 个为 P=O 双键氧，其余 (k - 1) 个为带负电的 -O-
                elif symbols[idx] == "P":
                    nbrs = adj[idx]
                    term_o = [j for j in nbrs if symbols[j] == "O" and len(adj[j]) == 1]
                    n_neg = len(term_o) - 1
                    if n_neg > 0:
                        _add_group_charge([idx] + term_o, -float(n_neg), "group:POx-")

                # 2c) 磺酸根 -SO3-: S 连有 3 个端基 O (无 H/C)
                elif symbols[idx] == "S":
                    nbrs = adj[idx]
                    term_o = [j for j in nbrs if symbols[j] == "O" and len(adj[j]) == 1]
                    if len(term_o) >= 3:
                        n_neg = len(term_o) - 2
                        _add_group_charge([idx] + term_o, -float(n_neg), "group:SOx-")

        q_an_sum = float(np.sum(q_anion_raw))
        if q_cat_total > 0.0:
            if q_an_sum < -1e-6:
                rescale_factor = q_cat_total / (-q_an_sum)
                q_anion_scaled = q_anion_raw * rescale_factor
                q_raw += q_anion_scaled
                if abs(rescale_factor - 1.0) > 1e-3:
                    fallback_note = (
                        f"自动识别阴离子形式总电荷 {q_an_sum:.2f} e 与阳离子总电荷 +{q_cat_total:.2f} e "
                        f"存在差异，已按系数 {rescale_factor:.4f} 等比例归一化以严格保持电中性。"
                    )
            else:
                # 兜底: 未识别出阴离子基团时，将 -Q_cat 按质量加权均摊到所有非阳离子原子
                non_cat = np.where(~cation_mask)[0]
                if len(non_cat) > 0:
                    w = masses_arr[non_cat] / np.sum(masses_arr[non_cat])
                    q_raw[non_cat] -= q_cat_total * w
                    fallback_note = "未检测到已知阴离子或 -COO-/-POx- 基团，已将中和负电荷按质量均摊到非阳离子背景原子。"
        # 消除浮点舍入误差
        residual = float(np.sum(q_raw))
        if abs(residual) > 1e-12:
            non_cat = np.where(~cation_mask)[0]
            if len(non_cat) > 0:
                q_raw[non_cat] -= residual / len(non_cat)

    elif charge_mode != "cations_balanced":
        raise ValueError(f"不支持的 --charge-mode: {charge_mode!r} (可选 neutral, cations_balanced)")

    charges = q_raw * float(charge_scale)

    summary = {
        "charge_mode": charge_mode,
        "charge_scale": float(charge_scale),
        "cation_charges_formal": cat_map,
        "cation_counts": cation_counts,
        "q_cation_formal_total": round(q_cat_total, 6),
        "q_cation_effective_total": round(float(np.sum(charges[cation_mask])), 6),
        "q_anion_effective_total": round(float(np.sum(charges[~cation_mask])), 6),
        "q_net_total": round(float(np.sum(charges)), 10),
        "anion_rescale_factor": round(float(rescale_factor), 6),
        "anion_breakdown": anion_breakdown,
        "note": fallback_note,
    }
    return charges, summary


def compute_external_efield_forces(
    charges: np.ndarray,
    masses: np.ndarray,
    efield_vec_V_per_A: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算 PBC 安全的电场外力 F_i = q_i * E - (m_i / M_tot) * Σ(q_j * E)。

    返回 (F_ext[N, 3] in eV/Å, F_net_raw[3] in eV/Å)。
    说明: 1 e * 1 V/Å = 1 eV/Å (精确等价，无需额外换算因子)。
    """
    q = np.asarray(charges, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    E = np.asarray(efield_vec_V_per_A, dtype=np.float64).reshape(1, 3)
    f_raw = q[:, None] * E
    f_net = np.sum(f_raw, axis=0)
    m_tot = float(np.sum(m))
    if m_tot > 0.0 and np.linalg.norm(f_net) > 0.0:
        f_ext = f_raw - (m[:, None] / m_tot) * f_net[None, :]
    else:
        f_ext = f_raw
    return f_ext, f_net


# ============================================================================
# 2. ASE 计算器封装与 NEMD 主流程
# ============================================================================
def _make_efield_calculator_class():
    from ase.calculators.calculator import Calculator, all_changes

    class ElectricFieldCalculator(Calculator):
        """在任意基础计算器 (如 FastMACE / BondGuard) 之上叠加 PBC 安全的匀强电场力。

        - 不修改势能 E_model (避免 -q E·r 在周期边界处产生跳变);
        - 仅向 forces 叠加净力严格为零的静电力 F_ext = q_i E - (m_i/M) Σ q_j E;
        - 支持时间线性爬坡 (set_scale)。
        """

        def __init__(self, base_calc, charges: np.ndarray, efield_vec_V_per_A: np.ndarray):
            super().__init__()
            self.base = base_calc
            self.charges = np.asarray(charges, dtype=np.float64)
            self.efield_target = np.asarray(efield_vec_V_per_A, dtype=np.float64)
            self.scale = 1.0
            props = ["energy", "free_energy", "forces"]
            base_props = getattr(base_calc, "implemented_properties", None) or []
            if "stress" in base_props:
                props.append("stress")
            self.implemented_properties = props
            self.last_bias_E = 0.0
            self.last_model_E = 0.0
            self.last_efield_vec = self.efield_target.copy()
            self.last_f_ext = np.zeros((len(self.charges), 3), dtype=np.float64)

        def set_scale(self, scale: float):
            new_s = float(np.clip(scale, 0.0, 1.0))
            if abs(new_s - self.scale) > 1e-12:
                self.scale = new_s
                self.reset()

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e_base = float(self.base.get_potential_energy(atoms))
            f_base = np.array(self.base.get_forces(atoms), dtype=np.float64)
            e_bias = float(getattr(self.base, "last_bias_E", 0.0))
            self.last_bias_E = e_bias
            self.last_model_E = e_base - e_bias

            e_cur = self.efield_target * self.scale
            self.last_efield_vec = e_cur
            f_ext, _ = compute_external_efield_forces(self.charges, atoms.get_masses(), e_cur)
            self.last_f_ext = f_ext

            res = {
                "energy": e_base,
                "free_energy": e_base,
                "forces": f_base + f_ext,
            }
            if "stress" in self.implemented_properties and "stress" in properties:
                res["stress"] = np.array(self.base.get_stress(atoms), dtype=np.float64)
            self.results = res

    return ElectricFieldCalculator


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="外加恒定电场非平衡分子动力学脚本 (ASE + FastMACE + GPUD3)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 输入/输出
    p.add_argument("--equil-dir", default=None, help="equil21_fast.py 输出目录 (自动读取 final_equilibrated.traj 与 bonds.json)")
    p.add_argument("--input", default=None, help="手动指定初始结构 (.traj/.xyz/.extxyz), 覆盖 --equil-dir")
    p.add_argument("--bonds-json", default=None, help="手动指定 bonds.json (可选, 默认从 --equil-dir 读取)")
    p.add_argument("--outdir", default="efield_out", help="输出目录")

    # 电场与电荷参数
    p.add_argument("--voltage-V", type=float, default=1.0, help="施加在模拟盒轴向上的电势差 (V), 自动换算 E = V / L_axis")
    p.add_argument("--efield", type=float, default=None, help="直接指定匀强电场强度 (V/Å); 若指定则覆盖 --voltage-V")
    p.add_argument("--axis", default="-z", choices=["-z", "+z", "-x", "+x", "-y", "+y"], help="电场方向 (默认 -z 自上而下)")
    p.add_argument("--ramp-ps", type=float, default=0.0, help="电场从 0 线性爬坡到目标场强的时长 (ps, 0 表示阶跃加载)")
    p.add_argument("--charge-mode", default="neutral", choices=["neutral", "cations_balanced"],
                   help="电荷分配方案: neutral=阳离子+阴离子自动电中性(推荐); cations_balanced=仅阳离子赋电+质量加权净力零化")
    p.add_argument("--charges", default="Li:1,Na:1,Mn:2", help="阳离子形式电荷 (逗号分隔, 如 'Li:1,Na:1,Mn:2')")
    p.add_argument("--charge-scale", type=float, default=1.0, help="有效电荷缩放因子 (默认 1.0; 可设 0.8 近似电子极化屏蔽)")

    # 系综与积分参数
    p.add_argument("--ensemble", default="NVT", choices=["NVT", "NPT"], help="模拟系综 (外电场迁移率统计推荐 NVT)")
    p.add_argument("--temp", type=float, default=298.0, help="目标温度 (K)")
    p.add_argument("--pressure", type=float, default=1.01325, help="目标压力 (bar, 仅 NPT 生效)")
    p.add_argument("--duration-ps", type=float, default=500.0, help="模拟总时长 (ps)")
    p.add_argument("--dt", type=float, default=1.0, help="积分步长 (fs)")
    p.add_argument("--dump-ps", type=float, default=0.5, help="轨迹写出间隔 (ps)")
    p.add_argument("--log-interval", type=int, default=200, help="热力学与漂移日志写出间隔 (步)")
    p.add_argument("--friction", type=float, default=0.002, help="Langevin 摩擦系数 (1/fs; 电场 MD 推荐 0.001~0.005 以免过阻尼)")
    p.add_argument("--taut-fs", type=float, default=100.0, help="NPT 温度耦合时间 (fs)")
    p.add_argument("--taup-fs", type=float, default=1000.0, help="NPT 压力耦合时间 (fs)")

    # 模型与计算器参数 (与 run_prod_md.py 保持一致)
    p.add_argument("--model", default=DEFAULT_MODEL, help="MACE 模型路径")
    p.add_argument("--head", default="omat_pbe", help="MACE 线性头 (none 表示无头)")
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--engine", default="fast", choices=["fast", "standard", "emt"])
    p.add_argument("--skin", type=float, default=0.5)
    p.add_argument("--d3", default="auto", choices=["auto", "on", "off"], help="GPU DFT-D3(BJ)")
    p.add_argument("--d3-cutoff", type=float, default=15.0)
    p.add_argument("--d3-smooth", type=float, default=2.0)
    p.add_argument("--d3-skin", type=float, default=1.0)
    p.add_argument("--no-bonds", action="store_true", help="关闭 bonds.json 键守卫")
    p.add_argument("--reinit-vel", action="store_true", help="重新按 Maxwell-Boltzmann 分布初始化速度")
    p.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=1234)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    fixed_argv = []
    i = 0
    while i < len(raw_argv):
        if raw_argv[i] == "--axis" and i + 1 < len(raw_argv) and raw_argv[i + 1] in _AXIS_MAP:
            fixed_argv.append(f"--axis={raw_argv[i + 1]}")
            i += 2
        else:
            fixed_argv.append(raw_argv[i])
            i += 1
    return p.parse_args(fixed_argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # Preload CUDA cuBLAS shared libraries (same as run_prod_md.py)
    import ctypes
    import site
    for _sp in site.getsitepackages():
        for _rel in ("nvidia/cublas/lib", "cuequivariance_ops/lib"):
            _d = os.path.join(_sp, _rel)
            if os.path.isdir(_d):
                for _so in ("libcublasLt.so.12", "libcublas.so.12"):
                    _fp = os.path.join(_d, _so)
                    if os.path.isfile(_fp):
                        try:
                            ctypes.CDLL(_fp, mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            pass

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(args.threads)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from ase import units
    from ase.io import read, write
    from ase.md.langevin import Langevin
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import accel  # noqa: E402

    os.makedirs(args.outdir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(args.outdir, "efield.log"), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    # 1. 定位输入结构与 bonds.json
    in_path = args.input
    if not in_path and args.equil_dir:
        for cand in ("final_equilibrated.traj", "final_equilibrated.xyz", "prod_traj.extxyz"):
            p = os.path.join(args.equil_dir, cand)
            if os.path.isfile(p):
                in_path = p
                break
    if not in_path or not os.path.isfile(in_path):
        raise SystemExit("未找到输入结构，请通过 --equil-dir 或 --input 指定。")

    bonds_path = args.bonds_json
    if not bonds_path and args.equil_dir and not args.no_bonds:
        cand = os.path.join(args.equil_dir, "bonds.json")
        if os.path.isfile(cand):
            bonds_path = cand

    atoms = read(in_path, index=-1)
    atoms.set_pbc(True)
    cell_lengths = [round(float(x), 3) for x in atoms.cell.lengths()]
    log.info("[efield] 输入结构: %s (%d 原子, cell=%s Å)", in_path, len(atoms), cell_lengths)

    # 2. 计算电场矢量与原子电荷
    e_vec, e_mag, v_eff, l_axis = compute_efield_vector(
        atoms.cell.array, axis=args.axis, voltage_V=args.voltage_V, efield_V_per_A=args.efield
    )
    cat_charges = parse_charges_spec(args.charges)
    charges, q_summary = assign_charges_from_topology(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        cell=atoms.cell.array,
        masses=atoms.get_masses(),
        pbc=atoms.pbc,
        cation_charges=cat_charges,
        charge_mode=args.charge_mode,
        charge_scale=args.charge_scale,
    )
    atoms.set_initial_charges(charges)

    log.info(
        "[efield] 电场设置: 方向=%s | 有效电势差=%.4f V (L=%.3f Å) | 场强 |E|=%.5f V/Å (%.2f MV/cm) | 爬坡=%.1f ps",
        args.axis, v_eff, l_axis, e_mag, e_mag * 100.0, args.ramp_ps,
    )
    log.info(
        "[efield] 电荷分配: 模式=%s | 缩放=%.2f | 阳离子=%s (有效总电荷 %+.3f e) | 阴离子有效总电荷 %+.3f e | 净电荷=%+.2e e",
        q_summary["charge_mode"], q_summary["charge_scale"],
        q_summary["cation_counts"], q_summary["q_cation_effective_total"],
        q_summary["q_anion_effective_total"], q_summary["q_net_total"],
    )
    if q_summary["anion_breakdown"]:
        log.info("[efield] 自动识别阴离子基团: %s (归一化系数=%.4f)",
                 q_summary["anion_breakdown"], q_summary["anion_rescale_factor"])
    if q_summary["note"]:
        log.warning("[efield] 电荷分配提示: %s", q_summary["note"])

    # 3. 加载 MACE + GPUD3 基础计算器，并叠加 BondGuard + ElectricFieldCalculator
    head = None if (args.head is None or str(args.head).lower() in ("none", "")) else args.head
    d3_conf = None
    h_low = (head or "").lower()
    if args.d3 == "on" or (args.d3 == "auto" and args.engine != "emt"
                           and not any(t in h_low for t in ("omol", "wb97", "spice", "mp2", "ccsd", "r2scan"))):
        d3_conf = dict(cutoff=args.d3_cutoff, smooth=args.d3_smooth, skin=args.d3_skin,
                       params=dict(s6=1.0, a1=0.4289, s8=0.7875, a2=4.4407), backend="auto")

    base_calc, kind = accel.load_base_calculator(
        args.engine, args.model, head, args.dtype, args.skin, d3_conf=d3_conf, device="cuda"
    )
    inner_calc = base_calc
    if bonds_path and not args.no_bonds:
        with open(bonds_path, encoding="utf-8") as fh:
            bj = json.load(fh)
        rows = bj.get("rows", [])
        if rows:
            mon_ii, mon_jj, mon_rt = accel.bond_arrays(rows, "rt")
            g_ii, g_jj, g_rt = accel.bond_arrays(rows, "rt_soft")
            k_val = float(bj.get("k_eV_A2", 10.0))
            inner_calc = accel.BondGuard(base_calc, g_ii, g_jj, g_rt, k_val)
            if bj.get("hard", True):
                atoms.set_constraint([accel.BondBound(mon_ii, mon_jj, mon_rt)])
            log.info("[efield] 已加载键守卫 (%d 对共价键, 来源 %s)", len(rows), bonds_path)

    ElectricFieldCalculator = _make_efield_calculator_class()
    ef_calc = ElectricFieldCalculator(inner_calc, charges=charges, efield_vec_V_per_A=e_vec)
    if args.ramp_ps > 0.0:
        ef_calc.set_scale(0.0)
    atoms.calc = ef_calc

    if args.reinit_vel or np.allclose(atoms.get_momenta(), 0.0):
        MaxwellBoltzmannDistribution(atoms, temperature_K=args.temp, rng=np.random.default_rng(args.seed))
        Stationary(atoms)

    log.info(
        "[efield] 后端=%s | 系综=%s | T=%.1f K | friction=%.4f /fs | 时长=%.1f ps | 写帧=%.3f ps",
        kind, args.ensemble, args.temp, args.friction, args.duration_ps, args.dump_ps,
    )

    dt_ase = args.dt * units.fs
    if args.ensemble == "NVT":
        dyn = Langevin(
            atoms, timestep=dt_ase, temperature_K=args.temp,
            friction=args.friction / units.fs, rng=np.random.default_rng(args.seed),
        )
    else:
        dyn = NPTBerendsen(
            atoms, timestep=dt_ase, temperature_K=args.temp,
            pressure_au=args.pressure * units.bar,
            taut=args.taut_fs * units.fs, taup=args.taup_fs * units.fs,
            compressibility_au=4.5e-5 / units.bar,
        )

    nsteps = max(1, int(round(args.duration_ps * 1000.0 / args.dt)))
    dump_n = max(1, int(round(args.dump_ps * 1000.0 / args.dt)))
    log_n = max(1, int(args.log_interval))

    traj_path = os.path.join(args.outdir, "efield_traj.extxyz")
    csv_path = os.path.join(args.outdir, "efield_timeseries.csv")
    meta_path = os.path.join(args.outdir, "efield_meta.json")
    if os.path.exists(traj_path):
        os.remove(traj_path)

    # 保存电场与电荷元数据，供 analyze_md.py 自动读取
    meta_payload = {
        "input_structure": os.path.abspath(in_path),
        "axis": args.axis,
        "axis_index": _AXIS_MAP[args.axis][0],
        "axis_sign": _AXIS_MAP[args.axis][1],
        "efield_vec_V_per_A": [float(x) for x in e_vec],
        "efield_mag_V_per_A": float(e_mag),
        "voltage_V": float(v_eff),
        "L_axis_A": float(l_axis),
        "ramp_ps": float(args.ramp_ps),
        "ensemble": args.ensemble,
        "temperature_K": float(args.temp),
        "friction_per_fs": float(args.friction),
        "duration_ps": float(args.duration_ps),
        "dt_fs": float(args.dt),
        "dump_ps": float(args.dump_ps),
        "charge_summary": q_summary,
        "charges_e": [round(float(x), 6) for x in charges],
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta_payload, fh, ensure_ascii=False, indent=2)

    # 追踪在线展开位移 (用于实时监控漂移与外力做功)
    syms = np.array(atoms.get_chemical_symbols())
    masses_arr = atoms.get_masses()
    m_tot = float(np.sum(masses_arr))
    sp_indices = {sp: np.where(syms == sp)[0] for sp in ("Mn", "Li", "Na")}
    ax_idx, ax_sign = _AXIS_MAP[args.axis]

    prev_pos = atoms.get_positions().copy()
    unwrapped = prev_pos.copy()
    unwrapped_0 = prev_pos.copy()
    w_ext_cum = [0.0]

    def _update_unwrapped_and_work():
        nonlocal prev_pos, unwrapped
        cur_pos = atoms.get_positions()
        cell = atoms.cell.array
        inv_cell = np.linalg.inv(cell)
        dpos = cur_pos - prev_pos
        frac = dpos @ inv_cell
        frac -= np.round(frac)
        dpos_mic = frac @ cell
        unwrapped = unwrapped + dpos_mic
        # 外力做功增量 dW = Σ F_ext · dr
        w_ext_cum[0] += float(np.sum(ef_calc.last_f_ext * dpos_mic))
        prev_pos = cur_pos.copy()

    ts_cols = [
        "step", "cycle", "ensemble", "t_ps", "dt_fs", "L_A", "V_A3", "T_K", "T_target_K",
        "rho_gcm3", "E_model_eV", "E_bias_eV", "P_bar", "P_target_bar",
        "E_field_V_per_A", "W_ext_eV", "drift_Mn_A", "drift_Li_A", "drift_Na_A",
    ]
    csv_fh = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_fh)
    csv_writer.writerow(ts_cols)

    t_wall0 = time.time()
    n_dumped = [0]

    def _dump_frame(k: int):
        t_ps = k * args.dt * 1e-3
        E = float(atoms.get_potential_energy())
        E_b = float(ef_calc.last_bias_E)
        T = float(atoms.get_temperature())
        e_cur = ef_calc.last_efield_vec
        snap = atoms.copy()
        snap.set_constraint()
        snap.info = {
            "t_ps": round(t_ps, 6),
            "energy": round(E - E_b, 6),
            "T_K": round(T, 3),
            "E_x": round(float(e_cur[0]), 6),
            "E_y": round(float(e_cur[1]), 6),
            "E_z": round(float(e_cur[2]), 6),
        }
        write(traj_path, snap, format="extxyz", append=(n_dumped[0] > 0))
        n_dumped[0] += 1

    def observer():
        k = dyn.nsteps
        t_ps = k * args.dt * 1e-3
        if k > 0:
            _update_unwrapped_and_work()

        # 更新线性爬坡电场强度
        if args.ramp_ps > 0.0:
            ef_calc.set_scale(min(1.0, t_ps / args.ramp_ps))

        if k > 0 and (k % dump_n == 0 or k == nsteps):
            _dump_frame(k)

        if k % log_n == 0 or k == nsteps:
            E = float(atoms.get_potential_energy())
            E_b = float(ef_calc.last_bias_E)
            T = float(atoms.get_temperature())
            V = float(atoms.get_volume())
            rho = float(m_tot / V * 1.66054)
            P = None
            if args.ensemble == "NPT":
                s = atoms.get_stress(include_ideal_gas=True)
                P = float(-np.mean(s[:3]) / units.bar)

            # 扣除体系质心位移后的沿电场方向平均漂移 (正值表示顺电场方向移动)
            dr = unwrapped - unwrapped_0
            com_dr = np.sum(dr * masses_arr[:, None], axis=0) / m_tot
            dr_rel = dr - com_dr[None, :]
            drifts = {}
            for sp, idx in sp_indices.items():
                drifts[sp] = float(np.mean(dr_rel[idx, ax_idx]) * ax_sign) if len(idx) > 0 else float("nan")

            e_cur_mag = float(np.linalg.norm(ef_calc.last_efield_vec))
            csv_writer.writerow([
                23, 9, args.ensemble, round(t_ps, 6), args.dt,
                round(float(atoms.cell.lengths()[0]), 4), round(V, 3),
                round(T, 3), args.temp, round(rho, 5),
                round(E - E_b, 5), round(E_b, 7),
                None if P is None else round(P, 2),
                None if args.ensemble == "NVT" else args.pressure,
                round(e_cur_mag, 6), round(w_ext_cum[0], 5),
                None if not np.isfinite(drifts["Mn"]) else round(drifts["Mn"], 4),
                None if not np.isfinite(drifts["Li"]) else round(drifts["Li"], 4),
                None if not np.isfinite(drifts["Na"]) else round(drifts["Na"], 4),
            ])
            csv_fh.flush()
            sps = k / max(time.time() - t_wall0, 1e-9)
            log.info(
                "[efield] k=%d/%d (%.1f%%) | t=%.2f ps | T=%.1f K | E=%.2f eV | |E|=%.4f V/Å | "
                "Δr∥(Mn/Li/Na)=%.2f/%.2f/%.2f Å | W=%.2f eV | %.1f st/s",
                k, nsteps, 100.0 * k / nsteps, t_ps, T, E - E_b, e_cur_mag,
                drifts["Mn"], drifts["Li"], drifts["Na"], w_ext_cum[0], sps,
            )

    _dump_frame(0)
    dyn.attach(observer, interval=1)
    try:
        dyn.run(nsteps)
    finally:
        csv_fh.close()

    log.info("[efield] 完成! 轨迹: %s (%d 帧) | 日志: %s | 元数据: %s",
             traj_path, n_dumped[0], csv_path, meta_path)
    log.info("[efield] 下一步直接运行: python analyze_md.py --traj %s --outdir %s/analysis",
             traj_path, args.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
