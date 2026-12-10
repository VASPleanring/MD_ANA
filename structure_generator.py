#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""/home03/alywin2/software/conda/cjh01/bin/python  structure_generator.py > strust.info

StructureGenerator —— 锂电池"浆料-电解液"混合体系初始结构生成器
=================================================================
功能
----
1. 聚合物构建  : 任意含 2 个连接点 (*) 的单体 SMILES + 聚合度 N + 端基
                  -> 线性聚合物（拓扑 + 3D 构象）
2. 小分子 3D   : RDKit ETKDG 嵌入 + MMFF94/UFF 优化（或 Open Babel + AX6 模板）
3. 组分计量    : 按质量分数 (wt%) 计算各组分分子数；
                 电解液支持 体积比 / 摩尔比 溶剂配比 + 任意浓度盐 (mol/L)
4. 周期盒构建  : 按目标密度自动定盒，分子随机旋转/平移插入 + 原子碰撞检测
5. 多格式输出  : GROMACS(.gro/.top) / LAMMPS(.data) / XYZ / VASP-POSCAR / CIF
                 兼容 ASE、OpenMM、LAMMPS、GROMACS、VASP、xtb/ORCA 等下游工具

依赖
----
    rdkit, numpy    （必需，均已验证可用）
    ase             （可选，安装后额外导出 structure.traj）

用法
----
    python structure_generator.py                  # 内置默认配置（即你的输入规格）
    python structure_generator.py --json cfg.json  # 用 JSON 覆盖默认配置
    python structure_generator.py --prefix my      # 覆盖输出文件前缀
    python structure_generator.py --outdir ./out   # 指定输出目录

输入规格（默认配置，即你的需求）
--------------------------------
  CMC 基体    : 单体 *CH2CH2*，聚合度 N=10，端基 [*]H
  浆料添加剂  : SMILES（见 cfg.additive.smiles，请替换为真实值），2 wt%
  电解液      : EC:EMC:DMC = 1:1:1（体积比，可改摩尔比），LiPF6 1 M，整包占体系 5 wt%
  杂质        : MnPF6（锰为 +2 价，实际为 Mn(PF6)2），1 wt%
  wt% 基准    : 默认相对总体系质量（CMC 为余量，四项合计 100%），可改 wt_base="polymer"

设计说明
--------
- 若某组分按比例取整后不足 1 个分子（体系太小），脚本会自动放大聚合物链数，
  使每个启用组分至少 min_molecules 个分子，并如实报告调整后的链数与实际 wt%。
- 输出结构为未加力场参数的初始骨架；电荷/力场参数需用 ACPYPE / parmed-charge /
  GAFF/OPLS 等工具继续处理（.top 与 .data 中已含连接表，可直接作为输入）。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import rdchem

VERSION = "1.1.0"

# ============================================================
# 1. 默认配置 —— 即用户给出的输入规格
# ============================================================
DEFAULT_CONFIG = {
    "seed": 42,                      # 随机种子（可复现）
    "wt_base": "total",              # wt% 计算基准: "total"=相对总体系(CMC为余量), "polymer"=相对聚合物质量
    "min_molecules_per_component": 1,  # 每个启用组分至少保留的分子数（体系太小时自动放大）
    "gen3d_backend": "auto",         # 小分子 3D 构象后端: "auto"(有obabel则用) / "obabel" / "rdkit"

    "polymer": {                     # 1) CMC 基体
        "name": "CMC",
        # CMC = 羧甲基纤维素，单体为 β-D-吡喃葡萄糖（1→4 糖苷键）。
        # 默认取 DS=1（C6 位羧甲基，-COOH 中性形式，建力场最简）。
        # 可选替代写法（已用 RDKit 验证）：
        #   纯纤维素 DS=0 : "OC[C@H]1O[C@@H](O*)[C@H](O)[C@@H](O)[C@@H]1*"
        #   CMC-Na  DS=1  : "[Na+]OC(=O)COC[C@H]1O[C@@H](O*)[C@H](O)[C@@H](O)[C@@H]1*"
        #   CMC 酸 DS=2   : "OC(=O)COC[C@H]1O[C@@H](O*)[C@H](OCC(=O)O)[C@@H](O)[C@@H]1*"
        # 连接方式：右端 * 连 C1(β) 桥氧（C1-O-*），左端 * 连 C4（*-C4），聚合即得 1→4 糖苷键。
        "monomer_smiles": "[Na+]OC(=O)COC[C@H]1O[C@@H](O*)[C@H](O)[C@@H](O)[C@@H]1*",
        "repeat": 10,                   # 聚合度 N（每单元 1 个葡萄糖）
        "endcap_smiles": "[*]H",        # 端基 SMILES（也可写 "H*"）
        "n_chains": 8,                  # 初始链数（不足时自动放大）
    },

    "additive": {                    # 2) 浆料添加剂
        "enabled": True,
        "name": "ADDITIVE",
        ##########TODO: 请替换为真实浆料添加剂的 SMILES（当前为示例占位 CCO）
        "smiles": "N(CP(O)([O-])=O)(CP(O)([O-])=O)CP(O)([O-])=O.[Li+].[Li+].[Li+]",
        "wt_percent": 20.0,
    },
#        "smiles": "N(CP(=O)([O-])O)(CP(=O)(O)[O-])C(C(CN(CP(=O)([O-])O)CP(=O)(O)[O-])N(CP(=O)(O)[O-])CP(=O)(O)[O-])CN(CP(=O)(O)[O-])CP(=O)(O)[O-].[Li+].[Li+].[Li+].[Li+].[Li+].[Li+].[Li+].[Li+]",
#        "smiles": "N(CCC([O-])=O)(CC(=O)[O-])CC(=O)[O-].[Li+].[Li+].[Li+]",
        # "smiles": "N(CP(O)([O-])=O)(CP(O)([O-])=O)CP(O)([O-])=O.[Li+].[Li+].[Li+]",

    "electrolyte": {                 # 3) 电解液
        "enabled": True,
        "name": "ELECTROLYTE",
        "wt_percent": 10.0,           # 整包电解液（含盐）占体系质量 %
        "solvents": [                # 溶剂列表（可增删，ratio 为配比）
            {"name": "EC",  "smiles": "C1COC(=O)O1", "ratio": 1.0, "density": 1.321},  # 碳酸乙烯酯
            {"name": "EMC", "smiles": "CCOC(=O)OC",  "ratio": 2.0, "density": 1.006},  # 碳酸甲乙酯
            {"name": "DMC", "smiles": "COC(=O)OC",   "ratio": 2.0, "density": 1.069},  # 碳酸二甲酯
        ],
        "ratio_type": "vol",         # "vol"=体积比, "mol"=摩尔比
        "salt": {
            "name": "LiPF6",
            "smiles": "[Li+].F[P-](F)(F)(F)(F)F",
            "concentration_M": 2.0,  # 盐浓度 mol/L（相对电解液体积）
        },
    },

    "impurity": {                    # 4) 杂质
        "enabled": True,
        "name": "MnPF6",
        ###########锰常见 +2 价，故实际为 Mn(PF6)2；如你的杂质定义不同，改这里即可
        "smiles": "[Mn+2].F[P-](F)(F)(F)(F)F.F[P-](F)(F)(F)(F)F",
        "wt_percent": 10.0,
    },

    "box": {
        "density_g_cm3": 0.9,        # 目标密度 g/cm3（估算初始盒尺寸）
        "min_atom_dist_ang": 2.2,    # 不同分子原子间最小距离（Å）
        "min_intra_dist_ang": 0.70,  # 同一分子内任意两原子最小合法距离（Å，低于此值判定为异常重叠）
        "max_attempts": 30000,       # 单分子放置最大尝试次数
    },

    "output": {
        "prefix": "battery_initial",
        "formats": ["gro", "top", "data", "xyz", "poscar", "cif"],
        # 可选: + "traj"（需安装 ase）
    },
}

# 周期性表中常见元素的原子量（用于 LAMMPS/GROMACS 质量，占位用）
ELEMENT_MASS = {
    "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
    "P": 30.974, "S": 32.06, "Cl": 35.45, "Li": 6.941, "Na": 22.990,
    "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546,
    "Al": 26.982, "Si": 28.086, "B": 10.811, "K": 39.098, "Ca": 40.078,
    "Mg": 24.305, "Zn": 65.38, "Br": 79.904, "I": 126.904,
}

# ============================================================
# 2. 基础工具
# ============================================================

def find_dummies(mol):
    """返回 mol 中所有 dummy 原子(*)的索引列表"""
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]


def clone_atom_to_rw(rw, src_atom):
    """把 src_atom 复制进 RWMol，返回新原子索引（保留电荷/芳香性等关键属性）"""
    na = rdchem.Atom(src_atom)
    na.SetIsAromatic(src_atom.GetIsAromatic())
    na.SetNoImplicit(src_atom.GetNoImplicit())
    na.SetFormalCharge(src_atom.GetFormalCharge())
    return rw.AddAtom(na)


def deep_update(base, override):
    """递归合并两个 dict（override 覆盖 base），返回新 dict"""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def element_mass(symbol):
    """元素质量（找不到时返回同位素质量兜底）"""
    return ELEMENT_MASS.get(symbol, 0.0)


def resname_ok(name):
    """GROMACS .gro 残基名最多 5 字符，超长截断"""
    return name[:5] if len(name) > 5 else name


# ---- SMILES 兼容层 -------------------------------------------------
_H_COUNT_RE = re.compile(r"(?<=[A-Za-z])H[0-4]?")           # 氢计数
_BARE_H_RE = re.compile(r"(?<![A-Za-z0-9\[])H(?![0-9a-z\]])")  # 裸氢原子（排除 [H]/[C@H] 等合法上下文）


def parse_smiles_robust(smiles, name="?"):
    """
    解析 SMILES，自动兼容 CHn/裸H 等写法（先规范化为标准写法，避免解析报错噪音）。
    返回 RDKit Mol。
    """
    fixed = _BARE_H_RE.sub("[H]", _H_COUNT_RE.sub("", smiles))
    m = Chem.MolFromSmiles(fixed)
    if m is None:
        raise ValueError(
            f"SMILES 无法解析 [{name}]: {smiles!r}"
            + (f"（尝试规范化为 {fixed!r} 仍失败）" if fixed != smiles else "")
            + "。请检查写法，例如把 CH2 写为 C，氢原子写为 [H]。")
    return m


# ============================================================
# 3. 聚合物构建（通用：任意双连接点单体 + 聚合度 + 端基）
# ============================================================

def build_polymer(monomer_smiles, repeat, endcap_smiles="[*]H"):
    """
    构建线性聚合物拓扑结构（无 3D 坐标）。

    单体必须恰好含 2 个 dummy 原子(*)作为连接点，例如:
        *CH2CH2*   -> -(CH2-CH2)- 链
        *c1ccccc1* -> 聚苯撑（芳香单体同样支持）
    端基如 [*]H（或 H*）、[*]C、[*]C(=O)O 等，含恰好 1 个 dummy。

    返回: 已 sanitize 的 RDKit Mol（拓扑）
    """
    if repeat < 1:
        raise ValueError(f"聚合度 repeat 必须 >= 1，收到 {repeat}")

    mono = parse_smiles_robust(monomer_smiles, name="聚合物单体")
    d = find_dummies(mono)
    if len(d) != 2:
        raise ValueError(f"单体必须恰好含 2 个连接点(*)，实际 {len(d)} 个: {monomer_smiles!r}")
    d_left, d_right = d

    def _single_neighbor(idx):
        nbrs = mono.GetAtomWithIdx(idx).GetNeighbors()
        if len(nbrs) != 1:
            raise ValueError(f"连接点(*)必须恰好与 1 个原子相连，dummy#{idx} 连了 {len(nbrs)} 个")
        return nbrs[0].GetIdx()

    a_left = _single_neighbor(d_left)
    a_right = _single_neighbor(d_right)
    b_left = mono.GetBondBetweenAtoms(d_left, a_left).GetBondType()
    b_right = mono.GetBondBetweenAtoms(d_right, a_right).GetBondType()

    n_atoms_unit = mono.GetNumAtoms()

    rw = rdchem.RWMol(Chem.Mol())
    for i in range(repeat):
        base = i * n_atoms_unit
        for at in mono.GetAtoms():
            clone_atom_to_rw(rw, at)
        for bd in mono.GetBonds():
            rw.AddBond(base + bd.GetBeginAtomIdx(), base + bd.GetEndAtomIdx(), bd.GetBondType())

    to_remove = []
    pairs = []
    for i in range(repeat - 1):
        base_i, base_j = i * n_atoms_unit, (i + 1) * n_atoms_unit
        dr = base_i + d_right
        dl = base_j + d_left
        ar = rw.GetAtomWithIdx(dr).GetNeighbors()[0].GetIdx()
        al = rw.GetAtomWithIdx(dl).GetNeighbors()[0].GetIdx()
        pairs.append((ar, al))
        to_remove.extend([dr, dl])
    to_remove.append(0 * n_atoms_unit + d_left)
    to_remove.append((repeat - 1) * n_atoms_unit + d_right)

    cap = parse_smiles_robust(endcap_smiles, name="端基")
    cd = find_dummies(cap)
    if len(cd) != 1:
        raise ValueError(f"端基必须恰好含 1 个连接点(*)，实际 {len(cd)} 个: {endcap_smiles!r}")
    cd = cd[0]
    cap_nbrs = cap.GetAtomWithIdx(cd).GetNeighbors()
    if len(cap_nbrs) != 1:
        raise ValueError(f"端基连接点(*)必须恰好与 1 个原子相连: {endcap_smiles!r}")
    ca = cap_nbrs[0].GetIdx()
    cb = cap.GetBondBetweenAtoms(cd, ca).GetBondType()
    cap_non_dummy = [a.GetIdx() for a in cap.GetAtoms() if a.GetAtomicNum() != 0]

    left_terminal = a_left
    right_terminal = (repeat - 1) * n_atoms_unit + a_right

    for idx in sorted(to_remove, reverse=True):
        rw.RemoveAtom(idx)
    removed_set = set(to_remove)

    def remap(idx):
        return idx - sum(1 for r in removed_set if r < idx)

    for ar, al in pairs:
        rw.AddBond(remap(ar), remap(al), b_left)

    for side, terminal in (("left", left_terminal), ("right", right_terminal)):
        added = {}
        for ci in cap_non_dummy:
            added[ci] = clone_atom_to_rw(rw, cap.GetAtomWithIdx(ci))
        for bd in cap.GetBonds():
            b, e = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
            if b in added and e in added:
                rw.AddBond(added[b], added[e], bd.GetBondType())
        rw.AddBond(remap(terminal), added[ca], cb)

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        raise ValueError("聚合物 Sanitize 失败，请检查单体/端基 SMILES 的成键方式")

    return mol


# ============================================================
# 4. 3D 构象生成与分子内碰撞检验
# ============================================================

def _check_intramolecular_min_dist(mol, min_dist=0.70):
    """检查单个分子内部任意两原子的最小距离，返回 (dmin, (i, j), ok)。"""
    n = mol.GetNumAtoms()
    if n < 2:
        return float("inf"), None, True
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(n)], dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    np.fill_diagonal(d2, np.inf)
    flat = int(np.argmin(d2))
    ia, ib = divmod(flat, n)
    dmin = float(np.sqrt(d2[ia, ib]))
    return dmin, (ia, ib), bool(np.isfinite(dmin) and dmin >= min_dist)


def _apply_octahedral_templates_inplace(mol, seed=42):
    """
    对分子中所有 AX6 八面体片段（如 PF6-）强制应用理想八面体模板坐标，
    防止 RDKit 或 Open Babel 生成两个 F 原子完全重合（d ≈ 0.0000 Å）的畸变构型。
    """
    frags = list(Chem.GetMolFrags(mol))
    if not frags:
        return mol
    conf = mol.GetConformer()
    for fidx, ats in enumerate(frags):
        if len(ats) != 7:
            continue
        sub = Chem.PathToSubmol(mol, [b.GetIdx() for b in mol.GetBonds()
                                      if b.GetBeginAtomIdx() in ats and b.GetEndAtomIdx() in ats])
        if sub.GetNumAtoms() != 7:
            continue
        # 检查是否中心 6 配位单键同类配体
        ats_set = set(ats)
        deg_map = {idx: sum(1 for nb in mol.GetAtomWithIdx(idx).GetNeighbors() if nb.GetIdx() in ats_set)
                   for idx in ats}
        centers = [idx for idx, deg in deg_map.items() if deg == 6]
        if len(centers) != 1:
            continue
        ci = centers[0]
        lig = [idx for idx in ats if idx != ci]
        if any(mol.GetAtomWithIdx(idx).GetSymbol() == "H" for idx in lig):
            continue
        if len({mol.GetAtomWithIdx(idx).GetSymbol() for idx in lig}) != 1:
            continue
        if any(mol.GetBondBetweenAtoms(ci, idx) is None or
               mol.GetBondBetweenAtoms(ci, idx).GetBondTypeAsDouble() != 1.0 for idx in lig):
            continue
        r = 1.60  # P-F 键长 (Å)
        axes = [np.array([1, 0, 0]), np.array([-1, 0, 0]), np.array([0, 1, 0]),
                np.array([0, -1, 0]), np.array([0, 0, 1]), np.array([0, 0, -1])]
        R = random_rotation(np.random.default_rng(seed + fidx))
        center_pos = np.array(list(conf.GetAtomPosition(ci)), dtype=float)
        conf.SetAtomPosition(ci, center_pos)
        for k, idx in enumerate(lig):
            conf.SetAtomPosition(idx, center_pos + (axes[k] * r) @ R.T)
    return mol


def separate_overlapping_fragments(mol, target_sep=2.2, max_iter=200, seed=42):
    """
    修复 RDKit 多片段分子（如离子对 [Mn+2].PF6-.PF6- 或多 Li+ 添加剂）嵌入时
    片段坐标重合的问题：把无键连接的片段沿质心方向推开（含微扰避免多离子共线叠压）。
    仅在片段间最近原子距离 < target_sep 时平移（不破坏分子内键几何）。
    """
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    if n < 2:
        return mol
    frag_ids = [-1] * n
    fid = 0
    for i in range(n):
        if frag_ids[i] != -1:
            continue
        stack = [i]
        frag_ids[i] = fid
        while stack:
            a = stack.pop()
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                j = nb.GetIdx()
                if frag_ids[j] == -1:
                    frag_ids[j] = fid
                    stack.append(j)
        fid += 1
    if fid <= 1:
        return mol
    frag_ids = np.asarray(frag_ids)
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(n)], dtype=float)
    rng = np.random.default_rng(seed)

    for _ in range(max_iter):
        moved = False
        for f1 in range(fid):
            i1 = np.where(frag_ids == f1)[0]
            for f2 in range(f1 + 1, fid):
                i2 = np.where(frag_ids == f2)[0]
                d = coords[i1, None, :] - coords[None, i2, :]
                d2 = np.einsum("ijk,ijk->ij", d, d)
                flat = np.argmin(d2)
                a, b = divmod(int(flat), len(i2))
                dist = np.sqrt(d2[a, b])
                if dist < target_sep:
                    vec = coords[i2[b]] - coords[i1[a]]
                    nrm = np.linalg.norm(vec)
                    if nrm < 1e-4:
                        vec = rng.normal(size=3)
                        nrm = np.linalg.norm(vec) + 1e-12
                    shift = vec / nrm * (target_sep - dist + 0.05)
                    coords[i2] += 0.5 * shift
                    coords[i1] -= 0.5 * shift
                    moved = True
        if not moved:
            break
    for i in range(n):
        conf.SetAtomPosition(i, coords[i])
    return mol


def generate_3d(mol, seed=42, max_iters=2000, min_intra_dist=0.70):
    """
    为分子生成 3D 构象：ETKDG 嵌入 + MMFF94（不支持时 UFF）优化，
    对 AX6 八面体离子强制应用理想模板，并分离重叠的无键片段（多片段离子分子）。
    返回带显式 H 的 3D RDKit Mol。
    """
    m = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ret = AllChem.EmbedMolecule(m, params)
    if ret != 0:
        params.useRandomCoords = True
        ret = AllChem.EmbedMolecule(m, params)
    if ret != 0:
        raise RuntimeError(f"3D 嵌入失败: {Chem.MolToSmiles(m)}")

    if AllChem.MMFFHasAllMoleculeParams(m):
        try:
            AllChem.MMFFOptimizeMolecule(m, maxIters=max_iters)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(m, maxIters=max_iters)
            except Exception:
                pass
    else:
        try:
            AllChem.UFFOptimizeMolecule(m, maxIters=max_iters)
        except Exception:
            pass
    _apply_octahedral_templates_inplace(m, seed=seed)
    separate_overlapping_fragments(m, seed=seed)

    dmin, pair, ok = _check_intramolecular_min_dist(m, min_dist=min_intra_dist)
    if not ok:
        raise RuntimeError(
            f"分子内存在异常重叠 (dmin={dmin:.4f} Å < {min_intra_dist} Å, 原子对 {pair}): "
            f"{Chem.MolToSmiles(m)}"
        )
    return m


# ============================================================
# 4b. obabel 3D 后端（小分子构象）
# ============================================================

_OBABEL_CACHE = None


def obabel_available():
    """检查系统 obabel 是否可用（缓存结果）"""
    global _OBABEL_CACHE
    if _OBABEL_CACHE is None:
        _OBABEL_CACHE = shutil.which("obabel") is not None
    return _OBABEL_CACHE


def _obabel_gen3d_from_smiles(smiles, name="?"):
    """调用 obabel 生成 3D 构象，返回带 3D 坐标的 RDKit Mol（含显式 H）。
    失败时返回 None（由调用方回退到 RDKit）。"""
    with tempfile.NamedTemporaryFile(suffix=".sdf", delete=False) as tf:
        out = tf.name
    try:
        r = subprocess.run(["obabel", f"-:{smiles}", "-O", out, "--gen3d"],
                           capture_output=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
            return None
        m = Chem.MolFromMolFile(out, removeHs=False, sanitize=True)
        if m is None or m.GetNumConformers() == 0:
            return None
        return m
    except Exception:
        return None
    finally:
        if os.path.exists(out):
            os.unlink(out)


def _closest_pair(a, b):
    """两个坐标数组的最近原子对，返回 (距离, (ia, ib))"""
    d = a[:, None, :] - b[None, :, :]
    d2 = (d * d).sum(axis=-1)
    flat = int(np.argmin(d2))
    ia, ib = divmod(flat, len(b))
    return float(np.sqrt(d2[ia, ib])), (ia, ib)


def _assemble_ionic_fragments(global_mol, frag_idxs, frag_coords,
                              target_contact=2.5, min_sep=2.2, max_iter=120):
    """
    多片段离子分子组装（obabel 会把金属阳离子乱放，需按化学合理距离重组）：
    - 阳离子片段吸附到最近阴离子表面（最近原子对距离 -> target_contact）
    - 其余片段对（阴-阴 / 阴-中 / 中-中）拉开到 >= min_sep
    返回组装后的片段坐标列表（顺序同 frag_idxs）。
    """
    n_frag = len(frag_idxs)
    charges = [sum(global_mol.GetAtomWithIdx(i).GetFormalCharge() for i in ats)
               for ats in frag_idxs]
    coords = [np.asarray(c, dtype=float) for c in frag_coords]

    for _ in range(max_iter):
        moved = False
        for i in range(n_frag):
            if charges[i] <= 0:
                continue
            ci = coords[i].mean(axis=0)
            best_j, best_d = None, np.inf
            for j in range(n_frag):
                if charges[j] < 0:
                    d = float(np.linalg.norm(coords[j].mean(axis=0) - ci))
                    if d < best_d:
                        best_d, best_j = d, j
            if best_j is None:
                continue
            dmin, (a, b) = _closest_pair(coords[i], coords[best_j])
            if abs(dmin - target_contact) > 0.05:
                vec = coords[best_j][b] - coords[i][a]
                nrm = float(np.linalg.norm(vec))
                if nrm < 1e-8:
                    vec = np.array([1.0, 0.0, 0.0]); nrm = 1.0
                coords[i] = coords[i] + vec / nrm * (dmin - target_contact)
                moved = True
        for i in range(n_frag):
            for j in range(i + 1, n_frag):
                if charges[i] > 0 and charges[j] > 0:
                    continue
                dmin, (a, b) = _closest_pair(coords[i], coords[j])
                if dmin < min_sep:
                    vec = coords[i][a] - coords[j][b]
                    nrm = float(np.linalg.norm(vec))
                    if nrm < 1e-8:
                        vec = np.array([1.0, 0.0, 0.0]); nrm = 1.0
                    push = (min_sep - dmin) * 0.5
                    coords[i] = coords[i] + vec / nrm * push
                    coords[j] = coords[j] - vec / nrm * push
                    moved = True
        if not moved:
            break
    return coords


def _octahedral_template(fm, seed=0):
    """
    八面体 AX6 片段模板（如 PF6-）：中心原子 + 6 个相同配体、无 H、单键。
    返回 (7,3) 坐标数组（索引与 fm 原子一致）或 None。
    """
    atoms = list(fm.GetAtoms())
    if len(atoms) != 7:
        return None
    centers = [a for a in atoms if a.GetDegree() == 6]
    if len(centers) != 1:
        return None
    ci = centers[0].GetIdx()
    lig = [i for i in range(7) if i != ci]
    if any(fm.GetAtomWithIdx(i).GetSymbol() == "H" for i in lig):
        return None
    if len({fm.GetAtomWithIdx(i).GetSymbol() for i in lig}) != 1:
        return None
    if any(fm.GetBondBetweenAtoms(ci, i) is None or
           fm.GetBondBetweenAtoms(ci, i).GetBondTypeAsDouble() != 1.0 for i in lig):
        return None
    r = 1.60  # P-F 键长 (Å)
    axes = [np.array([1, 0, 0]), np.array([-1, 0, 0]), np.array([0, 1, 0]),
            np.array([0, -1, 0]), np.array([0, 0, 1]), np.array([0, 0, -1])]
    tmpl = np.vstack([np.zeros(3)] + [a * r for a in axes])
    R = random_rotation(np.random.default_rng(seed))
    tmpl = (tmpl - tmpl.mean(axis=0)) @ R.T
    coords = np.zeros((7, 3))
    coords[ci] = tmpl[0]
    for k, i in enumerate(lig):
        coords[i] = tmpl[k + 1]
    return coords


def _obabel_gen3d_fragmented(mol, name="?"):
    """
    多片段分子（离子对/配合物）：RDKit 拓扑 + 每片段 obabel 3D (AX6 用理想模板) + 离子组装。
    仅支持无 H 片段（LiPF6 / MnPF6 等）；含 H 的片段回退到 RDKit。
    """
    if any(a.GetSymbol() == "H" for a in mol.GetAtoms()):
        return None
    frags = list(Chem.GetMolFrags(mol))
    m2 = Chem.Mol(mol)
    for i in range(mol.GetNumAtoms()):
        m2.GetAtomWithIdx(i).SetIsotope(1000 + i)
    frag_mols = Chem.GetMolFrags(m2, asMols=True)
    frag_coords = []
    for fidx, fm in enumerate(frag_mols):
        coords_map = {}
        tmpl = _octahedral_template(fm, seed=42 + fidx)
        if tmpl is not None:
            for j, a in enumerate(fm.GetAtoms()):
                iso = a.GetIsotope()
                coords_map[int(iso) - 1000] = tmpl[j]
        else:
            fm_plain = Chem.Mol(fm)
            for a in fm_plain.GetAtoms():
                a.SetIsotope(0)
            obmol = _obabel_gen3d_from_smiles(Chem.MolToSmiles(fm_plain), name)
            if obmol is None:
                return None
            conf = obmol.GetConformer()
            match = fm.GetSubstructMatch(obmol)
            if not match:
                return None
            for j, ob_idx in enumerate(match):
                iso = fm.GetAtomWithIdx(j).GetIsotope()
                p = conf.GetAtomPosition(ob_idx)
                coords_map[int(iso) - 1000] = np.array([p.x, p.y, p.z])
        frag_coords.append(np.array([coords_map[g] for g in frags[fidx]]))
    frag_coords = _assemble_ionic_fragments(mol, frags, frag_coords)
    out = Chem.Mol(mol)
    conf = Chem.Conformer(out.GetNumAtoms())
    for fidx, ats in enumerate(frags):
        for j, g in enumerate(ats):
            conf.SetAtomPosition(g, frag_coords[fidx][j])
    out.AddConformer(conf, assignId=True)
    return out


def generate_3d_backend(smiles, name="?", seed=42, backend="auto", min_intra_dist=0.70):
    """
    小分子 3D 构象生成总入口。
    backend:
      "rdkit"  -> 一律 RDKit ETKDG + MMFF/UFF (+ AX6 模板)
      "obabel" -> 一律 obabel gen3d（多片段走分段组装 + AX6 模板）
      "auto"   -> obabel 可用时用 obabel，否则 RDKit
    生成后强制校验分子内最小距离 >= min_intra_dist，若 obabel 产物异常则自动回退 RDKit。
    """
    mol = parse_smiles_robust(smiles, name=name)
    use_ob = (backend == "obabel") or (backend == "auto" and obabel_available())
    if not use_ob:
        return generate_3d(mol, seed=seed, min_intra_dist=min_intra_dist)
    frags = Chem.GetMolFrags(mol)
    if len(frags) > 1:
        m3 = _obabel_gen3d_fragmented(mol, name)
        if m3 is not None:
            dmin, pair, ok = _check_intramolecular_min_dist(m3, min_dist=min_intra_dist)
            if ok:
                print(f"    [obabel] {name}: 多片段离子由 Open Babel 分段生成 + 组装 (d_intra_min={dmin:.3f} Å)")
                return m3
            print(f"    [警告] {name}: obabel 分段产物存在分子内重叠 ({dmin:.4f} Å, {pair})，回退 RDKit")
        return generate_3d(mol, seed=seed, min_intra_dist=min_intra_dist)
    m3 = _obabel_gen3d_from_smiles(Chem.MolToSmiles(mol), name)
    if m3 is not None:
        _apply_octahedral_templates_inplace(m3, seed=seed)
        dmin, pair, ok = _check_intramolecular_min_dist(m3, min_dist=min_intra_dist)
        if ok:
            print(f"    [obabel] {name}: 3D 构象由 Open Babel 生成 (d_intra_min={dmin:.3f} Å)")
            return m3
        print(f"    [警告] {name}: obabel 产物存在分子内重叠 ({dmin:.4f} Å, {pair})，回退 RDKit")
    return generate_3d(mol, seed=seed, min_intra_dist=min_intra_dist)


# ============================================================
# 5. 组分计量：wt% -> 分子数
# ============================================================

class Component:
    """一个组分：分子、质量、目标/实际数量与 wt%"""
    def __init__(self, name, mol3d, mol_wt, n=0, wt_target=0.0):
        self.name = name
        self.mol3d = mol3d
        self.mol_wt = mol_wt
        self.n = n
        self.wt_target = wt_target
        self.wt_actual = 0.0

    def symbols(self):
        return [a.GetSymbol() for a in self.mol3d.GetAtoms()]

    def coords(self):
        conf = self.mol3d.GetConformer()
        return np.array([list(conf.GetAtomPosition(i)) for i in range(self.mol3d.GetNumAtoms())], dtype=float)

    def bonds(self):
        return [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in self.mol3d.GetBonds()]


def parse_component_molecules(cfg, seed):
    """
    解析配置中的所有分子（聚合物 + 添加剂 + 溶剂 + 盐 + 杂质），
    返回 {resname: Component}（n 暂为 0，由计量阶段填充）。
    """
    comps = {}
    min_intra = float(cfg.get("box", {}).get("min_intra_dist_ang", 0.70))

    pcfg = cfg["polymer"]
    if pcfg["repeat"] > 500:
        print(f"  [提示] 聚合度 N={pcfg['repeat']} 较大，ETKDG 可能较慢；"
              f"建议先用本脚本验证小 N 再放大，或改用 GROMACS 高分子构建工具。")
    poly_topo = build_polymer(pcfg["monomer_smiles"], pcfg["repeat"], pcfg["endcap_smiles"])
    poly3d = generate_3d(poly_topo, seed=seed, min_intra_dist=min_intra)
    M_chain = Descriptors.MolWt(Chem.AddHs(poly_topo))
    c = Component(resname_ok(pcfg["name"]), poly3d, M_chain)
    c.n_chains_initial = pcfg["n_chains"]
    comps[c.name] = c
    print(f"  [聚合物] {pcfg['name']}: 单体 {pcfg['monomer_smiles']!r} x{pcfg['repeat']} + 端基 "
          f"{pcfg['endcap_smiles']!r}，单链 {c.mol3d.GetNumAtoms()} 原子，M={M_chain:.3f} g/mol")

    backend = cfg.get("gen3d_backend", "auto")

    def _add_small(name, smiles, wt):
        m3 = generate_3d_backend(smiles, name=name, seed=seed, backend=backend, min_intra_dist=min_intra)
        c = Component(resname_ok(name), m3, Descriptors.MolWt(m3), wt_target=wt)
        comps[c.name] = c
        print(f"  [小分子] {name}: {smiles}，{c.mol3d.GetNumAtoms()} 原子，M={c.mol_wt:.3f} g/mol")
        return c

    if cfg["additive"].get("enabled", True):
        _add_small(cfg["additive"]["name"], cfg["additive"]["smiles"], cfg["additive"]["wt_percent"])
    if cfg["impurity"].get("enabled", True):
        _add_small(cfg["impurity"]["name"], cfg["impurity"]["smiles"], cfg["impurity"]["wt_percent"])
    if cfg["electrolyte"].get("enabled", True):
        for s in cfg["electrolyte"]["solvents"]:
            _add_small(s["name"], s["smiles"], 0.0)
        _add_small(cfg["electrolyte"]["salt"]["name"], cfg["electrolyte"]["salt"]["smiles"], 0.0)

    return comps


def compute_composition(cfg, comps):
    """
    按 wt% 计算各组分分子数。
    - wt_base="total": 添加剂/电解液/杂质的 wt% 相对总体系，CMC 为余量；
    - wt_base="polymer": 各 wt% 相对聚合物质量。
    若某组分不足 min_molecules 个分子，自动放大聚合物链数。
    """
    pcfg = cfg["polymer"]
    min_mol = max(1, int(cfg.get("min_molecules_per_component", 1)))
    wt_base = cfg.get("wt_base", "total")

    poly = comps[resname_ok(pcfg["name"])]
    M_chain = poly.mol_wt

    ecfg = cfg["electrolyte"]
    solvents = [comps[resname_ok(s["name"])] for s in ecfg["solvents"]]
    salt_c = comps[resname_ok(ecfg["salt"]["name"])]

    add = comps.get(resname_ok(cfg["additive"]["name"])) if cfg["additive"].get("enabled", True) else None
    imp = comps.get(resname_ok(cfg["impurity"]["name"])) if cfg["impurity"].get("enabled", True) else None

    wt_add = cfg["additive"]["wt_percent"] if add else 0.0
    wt_elec = ecfg["wt_percent"] if ecfg.get("enabled", True) else 0.0
    wt_imp = cfg["impurity"]["wt_percent"] if imp else 0.0

    def calc(k):
        n_chain = pcfg["n_chains"] * k
        m_poly = M_chain * n_chain
        if wt_base == "total":
            w_sum = wt_add + wt_elec + wt_imp
            m_total = m_poly / (1.0 - w_sum / 100.0)
            m_add = m_total * wt_add / 100.0
            m_elec = m_total * wt_elec / 100.0
            m_imp = m_total * wt_imp / 100.0
        else:
            m_add = m_poly * wt_add / 100.0
            m_elec = m_poly * wt_elec / 100.0
            m_imp = m_poly * wt_imp / 100.0
            m_total = m_poly + m_add + m_elec + m_imp

        counts = {}
        if add:
            counts[add.name] = max(0, round(m_add / add.mol_wt))
        if imp:
            counts[imp.name] = max(0, round(m_imp / imp.mol_wt))

        if ecfg.get("enabled", True):
            M_salt = salt_c.mol_wt
            C = ecfg["salt"]["concentration_M"]
            ratio_type = ecfg.get("ratio_type", "vol")
            solv_cfgs = ecfg["solvents"]
            if ratio_type == "vol":
                s_rho = sum(r["ratio"] * r["density"] for r in solv_cfgs)
                s_vol = sum(r["ratio"] for r in solv_cfgs)
                V_unit = m_elec / (s_rho + s_vol * C * M_salt / 1000.0)
                for r, s in zip(solv_cfgs, solvents):
                    counts[s.name] = max(0, round(V_unit * r["ratio"] * r["density"] / s.mol_wt))
                counts[salt_c.name] = max(0, round(V_unit * s_vol * C / 1000.0))
            else:
                s_m = sum(r["ratio"] * comps[resname_ok(r["name"])].mol_wt for r in solv_cfgs)
                s_v = sum(r["ratio"] * comps[resname_ok(r["name"])].mol_wt / r["density"] for r in solv_cfgs)
                n_unit = m_elec / (s_m + s_v * C * M_salt / 1000.0)
                for r, s in zip(solv_cfgs, solvents):
                    counts[s.name] = max(0, round(n_unit * r["ratio"]))
                counts[salt_c.name] = max(0, round(n_unit * s_v * C / 1000.0))

        counts[poly.name] = n_chain
        return counts, m_total

    k = 1
    while True:
        counts, m_total = calc(k)
        if all(counts[c] >= min_mol for c in counts):
            break
        k += 1
        if k > 100000:
            raise RuntimeError("体系放大失败：请检查 wt% 或分子量设置")

    if k > 1:
        print(f"  [提示] 初始体系过小，自动放大链数 x{k}（当前 {pcfg['n_chains'] * k} 条链），"
              f"使每个组分至少 {min_mol} 个分子")

    n_chain = pcfg["n_chains"] * k
    m_poly = M_chain * n_chain
    m_add = counts[add.name] * add.mol_wt if add else 0.0
    m_imp = counts[imp.name] * imp.mol_wt if imp else 0.0
    m_solv = sum(counts[s.name] * s.mol_wt for s in solvents) if ecfg.get("enabled", True) else 0.0
    m_salt = counts[salt_c.name] * salt_c.mol_wt if ecfg.get("enabled", True) else 0.0
    m_elec = m_solv + m_salt
    m_total_actual = m_poly + m_add + m_imp + m_elec

    for name in counts:
        comps[name].n = counts[name]
    poly.wt_actual = m_poly / m_total_actual * 100.0
    if add:
        add.wt_actual = m_add / m_total_actual * 100.0
    if imp:
        imp.wt_actual = m_imp / m_total_actual * 100.0
    for s in solvents:
        s.wt_actual = (counts[s.name] * s.mol_wt) / m_total_actual * 100.0
    salt_c.wt_actual = m_salt / m_total_actual * 100.0

    rho = cfg["box"]["density_g_cm3"]
    V_ang3 = m_total_actual / rho * 1.66054
    L = V_ang3 ** (1.0 / 3.0)

    summary = {
        "counts": dict(counts),
        "n_chains": n_chain,
        "m_total_g": m_total_actual,
        "density_g_cm3": rho,
        "box_volume_A3": V_ang3,
        "box_length_A": L,
        "wt_actual": {name: comps[name].wt_actual for name in counts},
        "wt_target": {"additive": wt_add, "electrolyte": wt_elec, "impurity": wt_imp},
    }
    return summary


# ============================================================
# 6. 周期盒构建与分子放置
# ============================================================

def random_rotation(rng):
    """随机 3x3 旋转矩阵（单位四元数法）"""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


class CellList:
    """周期立方盒的 cell list，用于快速原子近邻查询"""
    def __init__(self, coords, cell, r):
        self.cell = float(cell)
        self.r = float(r)
        self.nx = max(1, int(self.cell / self.r))
        self._pts = np.asarray(coords, dtype=float) if len(coords) else np.empty((0, 3))
        self.grid = defaultdict(list)
        for i, c in enumerate(self._pts):
            self.grid[self._key(c)].append(i)

    def _key(self, c):
        return tuple(int(np.clip(c[j] // self.r, 0, self.nx - 1)) for j in range(3))

    def query_min_dist(self, new_coords):
        dmin = np.inf
        for c in new_coords:
            k = self._key(c)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nk = ((k[0] + dx) % self.nx, (k[1] + dy) % self.nx, (k[2] + dz) % self.nx)
                        for i in self.grid.get(nk, ()):
                            d = np.linalg.norm(self._pts[i] - c)
                            if d < dmin:
                                dmin = d
        return dmin

    def add(self, coords):
        start = len(self._pts)
        self._pts = np.vstack([self._pts, coords])
        for j, c in enumerate(coords):
            self.grid[self._key(c)].append(start + j)


def _place_once(comps, counts, cfg, seed, density):
    """
    在给定密度(决定盒长)下，把各组分分子放入周期立方盒。
    放置失败时抛 RuntimeError（由外层自动降密度重试）。
    """
    rng = np.random.default_rng(seed)
    box_cfg = cfg["box"]
    min_dist = box_cfg["min_atom_dist_ang"]
    max_attempts = box_cfg["max_attempts"]

    total_mass = sum(counts[c.name] * c.mol_wt for c in comps.values() if c.name in counts)
    V_ang3 = total_mass / density * 1.66054
    L = V_ang3 ** (1.0 / 3.0)

    symbols_all, positions_all, residues, resids, mol_ids_global = [], [], [], [], []
    atom_names, bonds_global = [], []
    n_atom_global = 0
    global_mol_idx = 0

    poly_name = resname_ok(cfg["polymer"]["name"])
    order = [c for c in comps.values() if c.name in counts and counts[c.name] > 0]
    order.sort(key=lambda c: (c.name == poly_name), reverse=True)

    vol_sphere = 0.0
    for comp in order:
        if counts[comp.name] > 0:
            c = comp.coords()
            r = np.linalg.norm(c - c.mean(axis=0), axis=1).max()
            vol_sphere += counts[comp.name] * (4.0 / 3.0) * np.pi * r ** 3
    if vol_sphere * 0.45 > V_ang3:
        raise RuntimeError(
            f"分子占位体积 {vol_sphere * 0.45:.0f} Å3 超过盒体积 {V_ang3:.0f} Å3，"
            f"密度 {density:.4f} g/cm3 不可行（自动降低密度重试）")

    placed_mols = []

    def _aabb_overlap(t0, t1, p0, p1, pad):
        return bool(np.all(t0 - pad <= p1) and np.all(t1 + pad >= p0))

    def _overlapping_mols(trial):
        t0 = trial.min(axis=0)
        t1 = trial.max(axis=0)
        out = []
        for p0, p1, pc in placed_mols:
            if _aabb_overlap(t0, t1, p0, p1, min_dist):
                out.append((p0, p1, pc, 0.0))
            if np.any(t1 > L - min_dist) and _aabb_overlap(t0 - L, t1 - L, p0, p1, min_dist):
                out.append((p0, p1, pc, -L))
            if np.any(t0 < min_dist) and _aabb_overlap(t0 + L, t1 + L, p0, p1, min_dist):
                out.append((p0, p1, pc, L))
        return out

    def _atom_min_dist(trial, ov):
        dmin = np.inf
        for _, _, pc, sh in ov:
            d = trial[:, None, :] - pc[None, :, :] + sh
            d -= np.rint(d / L) * L
            dd = np.sqrt((d * d).sum(axis=-1)).min()
            if dd < dmin:
                dmin = dd
        return dmin

    def _accept(trial):
        ov = _overlapping_mols(trial)
        if not ov:
            return True
        return _atom_min_dist(trial, ov) >= min_dist

    for comp in order:
        n_mol = counts[comp.name]
        coords = comp.coords()
        n_at = len(coords)
        com = coords.mean(axis=0)
        radius = np.linalg.norm(coords - com, axis=1).max()
        margin = radius + min_dist / 2.0 + 1.0

        if comp.name == poly_name:
            if radius > L / 2.0 - 2.0:
                raise RuntimeError(
                    f"聚合物 {comp.name} 半径 {radius:.2f} Å 超出盒子半长 {L / 2:.2f} Å，"
                    f"请降低 box.density_g_cm3 或减小聚合度/链数")

        placed_here = 0
        for m_idx in range(n_mol):
            if comp.name == poly_name and m_idx == 0:
                R = random_rotation(rng)
                moved = (coords - com) @ R.T
                new_pos = moved - moved.mean(axis=0) + np.array([L / 2.0] * 3)
                if not _accept(new_pos):
                    raise RuntimeError(
                        f"聚合物 {comp.name} 首链与已有分子碰撞，盒子过小")
            elif comp.name == poly_name:
                g = int(math.ceil(n_mol ** (1.0 / 3.0)))
                cell_w = L / g
                i, j, k = m_idx // (g * g), (m_idx // g) % g, m_idx % g
                center0 = np.array([(i + 0.5) * cell_w, (j + 0.5) * cell_w, (k + 0.5) * cell_w])
                center0 = np.clip(center0, margin, L - margin)
                accepted = False
                for _ in range(max_attempts):
                    R = random_rotation(rng)
                    moved = (coords - com) @ R.T
                    center = np.clip(center0 + rng.uniform(-0.4, 0.4, 3) * cell_w,
                                     margin, L - margin)
                    trial = moved + center
                    if _accept(trial):
                        new_pos = trial
                        accepted = True
                        break
                if not accepted:
                    raise RuntimeError(
                        f"聚合物链 {comp.name}#{m_idx + 1} 在密度 {density:.3f} g/cm3、"
                        f"盒长 {L:.2f} Å 下放置失败（尝试 {max_attempts} 次）")
            else:
                R = random_rotation(rng)
                moved = (coords - com) @ R.T
                accepted = False
                for _ in range(max_attempts):
                    center = rng.uniform(margin, L - margin, size=3)
                    trial = moved + center
                    if _accept(trial):
                        new_pos = trial
                        accepted = True
                        break
                if not accepted:
                    raise RuntimeError(
                        f"分子 {comp.name} 在密度 {density:.3f} g/cm3、盒长 {L:.2f} Å 下放置失败"
                        f"（尝试 {max_attempts} 次）")

            global_mol_idx += 1
            start = n_atom_global
            symbols_all.extend(comp.symbols())
            positions_all.extend(new_pos.tolist())
            residues.extend([comp.name] * n_at)
            resids.extend([m_idx + 1] * n_at)
            mol_ids_global.extend([global_mol_idx] * n_at)
            for k in range(n_at):
                atom_names.append(f"{comp.symbols()[k]}{k + 1}")
            for (b, e) in comp.bonds():
                bonds_global.append((start + b + 1, start + e + 1))
            n_atom_global += n_at
            placed_mols.append((new_pos.min(axis=0), new_pos.max(axis=0), new_pos))
            placed_here += 1
        if placed_here:
            print(f"    [放置] {comp.name} x{placed_here} 完成（盒长 {L:.2f} Å）")

    return {
        "symbols": symbols_all,
        "positions": np.asarray(positions_all, dtype=float),
        "cell": L,
        "density_used": density,
        "residues": residues,
        "residue_ids": resids,
        "mol_ids": mol_ids_global,
        "atom_names": atom_names,
        "bonds": bonds_global,
    }


def estimate_feasible_density(comps, counts):
    total_mass = sum(counts[c.name] * c.mol_wt for c in comps.values() if c.name in counts)
    vol_occ = 0.0
    for c in comps.values():
        if c.name in counts and counts[c.name] > 0:
            coords = c.coords()
            com = coords.mean(axis=0)
            r = np.linalg.norm(coords - com, axis=1).max()
            vol_occ += counts[c.name] * (2.0 * r) ** 3
    L_need = (vol_occ ** (1.0 / 3.0)) * 1.2
    return (total_mass * 1.66054 / (L_need ** 3)) if L_need > 0 else 0.0


def build_box(comps, counts, cfg, seed):
    density = cfg["box"]["density_g_cm3"]
    rho_feas = estimate_feasible_density(comps, counts)
    min_density = 0.005
    for attempt in range(50):
        try:
            box = _place_once(comps, counts, cfg, seed, density)
            if density < cfg["box"]["density_g_cm3"] - 1e-9:
                print(f"  [提示] 目标密度 {cfg['box']['density_g_cm3']} g/cm3 无法容纳全部分子，"
                      f"自动降低至 {density:.4f} g/cm3（盒长 {box['cell']:.2f} Å）")
            return box
        except RuntimeError as e:
            target = max(rho_feas, min_density)
            if density <= target * 1.001:
                target = max(density * 0.7, min_density)
            density = target
            print(f"  [重试] 放置失败，自动调整密度至 {density:.4f} g/cm3 重试 ...")
            if density <= min_density:
                raise RuntimeError(
                    f"密度已降至 {density:.4f} g/cm3 仍无法放置，请检查配置：{e}")
    raise RuntimeError("放置失败：自动扩盒次数超限")


# ============================================================
# 7. 多格式输出
# ============================================================

def write_xyz(path, box):
    with open(path, "w") as f:
        f.write(f"{len(box['symbols'])}\n")
        f.write(f"StructureGenerator cell={box['cell']:.4f} A pbc=1 1 1\n")
        for sym, pos in zip(box["symbols"], box["positions"]):
            f.write(f"{sym:2s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}\n")


def write_gro(path, box):
    L_nm = box["cell"] / 10.0
    with open(path, "w") as f:
        f.write("Generated by StructureGenerator\n")
        f.write(f"{len(box['symbols'])}\n")
        for i, (sym, pos, res, rid, name) in enumerate(
                zip(box["symbols"], box["positions"], box["residues"], box["residue_ids"], box["atom_names"]), 1):
            f.write(f"{rid:5d}{res:<5s}{name:>5s}{i:5d}"
                    f"{pos[0] / 10:8.3f}{pos[1] / 10:8.3f}{pos[2] / 10:8.3f}\n")
        f.write(f"{L_nm:10.5f}{L_nm:10.5f}{L_nm:10.5f}\n")


def write_poscar(path, box):
    from collections import OrderedDict
    elems = list(OrderedDict.fromkeys(box["symbols"]))
    counts = [box["symbols"].count(e) for e in elems]
    L = box["cell"]
    with open(path, "w") as f:
        f.write("Generated by StructureGenerator\n")
        f.write("1.0\n")
        f.write(f"{L:.8f} 0.00000000 0.00000000\n0.00000000 {L:.8f} 0.00000000\n0.00000000 0.00000000 {L:.8f}\n")
        f.write(" ".join(elems) + "\n")
        f.write(" ".join(str(c) for c in counts) + "\n")
        f.write("Cartesian\n")
        for pos in box["positions"]:
            f.write(f"{pos[0]:16.8f} {pos[1]:16.8f} {pos[2]:16.8f}\n")


def write_cif(path, box):
    L = box["cell"]
    with open(path, "w") as f:
        f.write("data_StructureGenerator\n")
        f.write(f"_cell_length_a {L:.6f}\n_cell_length_b {L:.6f}\n_cell_length_c {L:.6f}\n")
        f.write("_cell_angle_alpha 90.000000\n_cell_angle_beta 90.000000\n_cell_angle_gamma 90.000000\n")
        f.write("_symmetry_space_group_name_H-M 'P 1'\n_symmetry_Int_Tables_number 1\n")
        f.write("loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\n")
        f.write("loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
                "_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n")
        for i, (sym, pos) in enumerate(zip(box["symbols"], box["positions"]), 1):
            fx, fy, fz = pos[0] / L, pos[1] / L, pos[2] / L
            f.write(f"{sym}{i} {sym} {fx:.8f} {fy:.8f} {fz:.8f} 1.000000\n")


def write_lammps_data(path, box):
    natoms = len(box["symbols"])
    nbonds = len(box["bonds"])
    L = box["cell"]
    type_map, type_id = {}, 0
    types, masses = [], []
    for sym, res in zip(box["symbols"], box["residues"]):
        key = (res, sym)
        if key not in type_map:
            type_id += 1
            type_map[key] = type_id
            masses.append((type_id, sym, element_mass(sym)))
        types.append(type_map[key])

    with open(path, "w") as f:
        f.write("LAMMPS data file via StructureGenerator\n\n")
        f.write(f"{natoms} atoms\n{nbonds} bonds\n\n")
        f.write(f"{type_id} atom types\n1 bond types\n\n")
        f.write(f"0.0 {L:.8f} xlo xhi\n0.0 {L:.8f} ylo yhi\n0.0 {L:.8f} zlo zhi\n\n")
        f.write("Masses\n\n")
        for tid, sym, m in masses:
            f.write(f"{tid} {m:.6f} # {sym}\n")
        f.write("\nAtoms # full\n\n")
        for i, (tid, mol, pos) in enumerate(zip(types, box["mol_ids"], box["positions"]), 1):
            f.write(f"{i} {mol} {tid} 0.0 {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}  # {box['residues'][i-1]}\n")
        f.write("\nBonds\n\n")
        for i, (b, e) in enumerate(box["bonds"], 1):
            f.write(f"{i} 1 {b} {e}\n")


def write_gromacs_top(path, box, comps, counts):
    with open(path, "w") as f:
        f.write("; GROMACS topology skeleton generated by StructureGenerator\n")
        f.write("; 注意: atomtype/charge/力场参数为占位，请用 ACPYPE (acpype -i xyz) 或\n")
        f.write(";       parmed/antechamber (GAFF/OPLS) 生成正式拓扑后替换本文件\n")
        f.write("[ defaults ]\n; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ\n1 2 no 1.0 1.0\n\n")

        res_order = list(counts.keys())
        for res in res_order:
            n_mol = counts[res]
            if n_mol <= 0:
                continue
            c = comps[res]
            atoms = [(i + 1, a.GetSymbol()) for i, a in enumerate(c.mol3d.GetAtoms())]
            bonds = [(b + 1, e + 1) for b, e in c.bonds()]
            f.write(f"[ moleculetype ]\n; name nrexcl\n{res} 3\n\n")
            f.write("[ atoms ]\n; nr type resnr residue atom cgnr charge mass\n")
            for i, sym in atoms:
                f.write(f"{i:4d} {sym:2s} {1:5d} {res:>5s} {sym}{i:4d} {1:5d} 0.0 {element_mass(sym):10.4f}\n")
            f.write("\n[ bonds ]\n; ai aj funct c0 c1\n")
            for b, e in bonds:
                f.write(f"{b:4d} {e:4d} 1\n")
            f.write("\n")

        f.write("[ system ]\nBattery slurry-electrolyte initial structure\n\n")
        f.write("[ molecules ]\n; name count\n")
        for res in res_order:
            if counts[res] > 0:
                f.write(f"{res} {counts[res]}\n")


def write_ase_traj(path, box):
    from ase import Atoms
    at = Atoms(symbols=box["symbols"], positions=box["positions"],
               cell=[box["cell"]] * 3, pbc=True)
    at.set_array("residuenames", np.array(box["residues"]))
    at.set_array("residueids", np.array(box["residue_ids"]))
    at.write(path)
    return at


# ============================================================
# 8. 验证与报告（同时检查分子间与分子内最小距离）
# ============================================================

def verify_structure(box, min_dist, min_intra_dist=0.70):
    """
    验证：
      1. 不同分子原子间最小距离 >= min_dist（使用全局唯一 mol_ids，修复跨组分 resid=1 冲突）
      2. 同一分子内任意两原子最小距离 >= min_intra_dist（防止 PF6- 等出现重叠原子）
    返回: (dmin_inter, ok_inter, pair_inter, dmin_intra, ok_intra, pair_intra)
    """
    n = len(box["symbols"])
    pos = box["positions"]
    mol_ids = np.asarray(box.get("mol_ids", box["residue_ids"]))
    L = box["cell"]
    r = max(float(min_dist), 2.5)
    nx = max(1, int(L / r))
    grid = defaultdict(list)

    dmin_inter = np.inf
    pair_inter = None
    dmin_intra = np.inf
    pair_intra = None

    for i in range(n):
        c = pos[i]
        k = tuple(int(np.clip(c[j] // r, 0, nx - 1)) for j in range(3))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nk = ((k[0] + dx) % nx, (k[1] + dy) % nx, (k[2] + dz) % nx)
                    for j in grid.get(nk, ()):
                        dvec = c - pos[j]
                        dvec -= np.round(dvec / L) * L
                        d = float(np.linalg.norm(dvec))
                        if mol_ids[i] == mol_ids[j]:
                            if d < dmin_intra:
                                dmin_intra = d
                                pair_intra = (j, i)
                        else:
                            if d < dmin_inter:
                                dmin_inter = d
                                pair_inter = (j, i)
        grid[k].append(i)

    ok_inter = bool(dmin_inter >= min_dist - 1e-6)
    ok_intra = bool(dmin_intra >= min_intra_dist - 1e-6)
    return dmin_inter, ok_inter, pair_inter, dmin_intra, ok_intra, pair_intra


def main():
    ap = argparse.ArgumentParser(description="锂电池浆料-电解液体系初始结构生成器")
    ap.add_argument("--json", help="JSON 配置文件（覆盖内置默认配置）")
    ap.add_argument("--prefix", help="输出文件前缀")
    ap.add_argument("--outdir", default=".", help="输出目录（默认当前目录）")
    ap.add_argument("--seed", type=int, help="随机种子")
    args = ap.parse_args()

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.json:
        with open(args.json, "r", encoding="utf-8") as f:
            cfg = deep_update(cfg, json.load(f))
    if args.prefix:
        cfg["output"]["prefix"] = args.prefix
    if args.seed is not None:
        cfg["seed"] = args.seed

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    prefix = os.path.join(outdir, cfg["output"]["prefix"])

    print("=" * 72)
    print("StructureGenerator v" + VERSION + "  锂电池浆料-电解液体系初始结构生成")
    print("=" * 72)

    # 1) 解析分子 + 3D
    print("\n[1/4] 解析分子并生成 3D 构象 ...")
    comps = parse_component_molecules(cfg, cfg["seed"])

    # 2) 组分计量
    print("\n[2/4] 组分计量 (wt% -> 分子数) ...")
    summary = compute_composition(cfg, comps)
    counts = summary["counts"]
    print("  各组分分子数:")
    for name, n in counts.items():
        c = comps[name]
        print(f"    {name:<10s} n={n:<6d}  M={c.mol_wt:9.3f} g/mol  "
              f"质量={n * c.mol_wt:10.2f} g  wt%: {c.wt_actual:6.3f}")

    # 3) 盒子构建
    print("\n[3/4] 周期盒构建与分子放置 ...")
    box = build_box(comps, counts, cfg, cfg["seed"])
    L = box["cell"]
    print(f"  盒子边长 L = {L:.3f} Å  ({L / 10:.3f} nm)，体积 {L ** 3:.1f} Å^3")
    print(f"  总原子数 = {len(box['symbols'])}，总分子数 = {sum(counts.values())}")

    # 4) 输出
    print("\n[4/4] 输出结构文件 ...")
    fmt_map = {
        "xyz": ("xyz", write_xyz), "gro": ("gro", write_gro),
        "poscar": ("poscar", write_poscar), "cif": ("cif", write_cif),
        "data": ("data", write_lammps_data), "top": ("top", write_gromacs_top),
        "traj": ("traj", lambda p, b: write_ase_traj(p, b)),
    }
    written = []
    for fmt in cfg["output"]["formats"]:
        if fmt not in fmt_map:
            print(f"  [跳过] 未知格式 {fmt}")
            continue
        ext, writer = fmt_map[fmt]
        path = prefix + "." + ext
        if ext == "top":
            writer(path, box, comps, counts)
        else:
            writer(path, box)
        written.append(path)
        print(f"  已生成 {path}")

    # 验证（分子间 + 分子内）
    min_inter_thr = float(cfg["box"]["min_atom_dist_ang"])
    min_intra_thr = float(cfg["box"].get("min_intra_dist_ang", 0.70))
    dmin_inter, ok_inter, pair_inter, dmin_intra, ok_intra, pair_intra = verify_structure(
        box, min_inter_thr, min_intra_thr
    )
    syms = box["symbols"]
    ress = box["residues"]
    if pair_inter is not None:
        i, j = pair_inter
        print(f"\n[验证-分子间] 最小距离 = {dmin_inter:.3f} Å "
              f"(阈值 {min_inter_thr} Å, 最近原子对 {i+1}[{ress[i]}:{syms[i]}]-{j+1}[{ress[j]}:{syms[j]}]) -> "
              f"{'通过' if ok_inter else '未通过!'}")
    else:
        print(f"\n[验证-分子间] 体系中分子间原子对少于 2 组，跳过距离检查")

    if pair_intra is not None:
        i, j = pair_intra
        print(f"[验证-分子内] 最小距离 = {dmin_intra:.4f} Å "
              f"(阈值 {min_intra_thr} Å, 最近原子对 {i+1}[{ress[i]}:{syms[i]}]-{j+1}[{ress[j]}:{syms[j]}]) -> "
              f"{'通过' if ok_intra else '未通过! 存在严重原子重叠!'}")

    report = {
        "version": VERSION,
        "config": cfg,
        "counts": counts,
        "n_chains": summary["n_chains"],
        "total_mass_g": summary["m_total_g"],
        "density_g_cm3": summary["density_g_cm3"],
        "box_length_A": L,
        "n_atoms": len(box["symbols"]),
        "min_intermolecular_dist_A": (round(dmin_inter, 4) if np.isfinite(dmin_inter) else None),
        "min_intramolecular_dist_A": (round(dmin_intra, 4) if np.isfinite(dmin_intra) else None),
        "files": written,
    }
    with open(prefix + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  已生成 {prefix}_summary.json")

    if not (ok_inter and ok_intra):
        raise RuntimeError(
            f"结构验证未通过: d_inter={dmin_inter:.4f} Å (阈值 {min_inter_thr}), "
            f"d_intra={dmin_intra:.4f} Å (阈值 {min_intra_thr})，请检查初始分子 3D 构象！"
        )

    print("\n" + "=" * 72)
    print("完成。下一步建议：")
    print("  * 力场参数：用 acpype/antechamber(GAFF) 或 parmed 生成正式 .top / .data")
    print("  * 平衡：先能量最小化再做 NVT/NPT 平衡；检查盒内密度与溶剂分布")
    print("  * 若需更大体系：增大 config.polymer.n_chains 或降低 box.density_g_cm3")
    print("=" * 72)


if __name__ == "__main__":
    main()
