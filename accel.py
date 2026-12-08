# -*- coding: utf-8 -*-
"""
accel.py —— MD 加速与安全层 (供 equil21_fast.py 调用; 也可单独导入做单元测试)

  load_base_calculator   计算器工厂: FastMACECalculator (GPU 邻居表 + skin 复用, fp32, cueq->e3nn 回退)
                         / 标准 MACECalculator / EMT (仅用于流程自检)
  BondGuard              防断键势。以"计算器"形式叠加在任一基础计算器之上,
                         能量 / 力 / 应力保持一致, MD 中始终生效 (不依赖 Constraint 的 md 过滤逻辑)
  detect_bonds           基于共价半径的成键识别 (周期性邻居表; 默认排除 Li/Na, 不约束离子配位)
  apply_hmr              氢质量重分配 (HMR), 总质量守恒, 幂等
  check_model_coverage   启动时检查 MACE 模型元素覆盖 (缺元素时给出清晰报错)
  consistency_report     快速后端 vs 标准后端核对: 静态 / 周期镜像 / 体积应变 (决定 NPT 能否用快速后端)
"""
from __future__ import annotations

import copy
import logging
import os

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list

log = logging.getLogger("21step")

# 一致性核对阈值 (float32 舍入量级约 1e-5 ~ 1e-4; 邻居表失效通常 >1e-2)
TOL_E_ATOM = 2e-3    # eV/atom
TOL_F = 2e-2         # eV/Å
TOL_S = 5e-4         # eV/Å^3  (~80 MPa)

# 硬约束 (BondBound) 参数
BOUND_TOL = 1e-9     # Å: 位置投影后允许的残余超阈量 (远小于任何物理量)
SOFT_ONSET_FRAC = 0.5  # 软势开始作用的位置: rt_soft = d0·(1 + SOFT_ONSET_FRAC·stretch)


# ============================================================================
# 1. 计算器工厂
# ============================================================================
def build_gpu_d3(d3_conf, device="cuda"):
    """根据 d3_conf 构建 GPU DFT-D3(BJ) 引擎 (d3_gpu.GPUD3, 应变感知 Verlet skin)。"""
    if not d3_conf:
        return None
    backend = d3_conf.get("backend", "auto")
    if backend in ("auto", "nvalchemi"):
        try:
            from d3_gpu import GPUD3
            d3 = GPUD3(
                cutoff=float(d3_conf.get("cutoff", 15.0)),
                smooth_width=float(d3_conf.get("smooth", 2.0)),
                skin=float(d3_conf.get("skin", 1.0)),
                xc_params=d3_conf.get("params"),
                device=device,
                profile=False,
            )
            log.info("[D3] 已启用 GPUD3 (Warp GPU 内核, rc=%.1f Å, smooth=%.1f Å, skin=%.1f Å)",
                     d3.rc, d3.width, d3.skin)
            return d3
        except Exception as e:  # noqa: BLE001
            log.warning("[D3] GPUD3 初始化失败 (%s: %s), 尝试回退 torch-dftd", type(e).__name__, e)
            if backend == "nvalchemi":
                raise
    # 回退 torch-dftd
    try:
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        calc = TorchDFTD3Calculator(
            atoms=None, device=device, damping="bj", xc="pbe",
            cutoff=float(d3_conf.get("cutoff", 15.0)),
        )
        log.info("[D3] 已回退 TorchDFTD3Calculator (rc=%.1f Å)", float(d3_conf.get("cutoff", 15.0)))
        return calc
    except Exception as e:  # noqa: BLE001
        log.warning("[D3] torch-dftd 回退也失败 (%s: %s), 将不叠加 D3", type(e).__name__, e)
        return None


class MaceD3Calculator(Calculator):
    """将任意基础 MACE 计算器与 GPUD3 / D3Calculator 合并为单一 ASE 计算器 (支持 stress_interval)。"""

    def __init__(self, mace_calc, d3_obj, stress_interval=1):
        super().__init__()
        self.mace_calc = mace_calc
        self.d3_obj = d3_obj
        self.stress_interval = max(1, int(stress_interval))
        self._step_cnt = 0
        self._last_stress = None
        props = ["energy", "free_energy", "forces"]
        if supports_stress(mace_calc):
            props.append("stress")
        self.implemented_properties = props

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        need_s = ("stress" in properties) and ("stress" in self.implemented_properties) and any(atoms.pbc)
        eval_s = need_s and (self._last_stress is None or (self._step_cnt % self.stress_interval == 0))
        self._step_cnt += 1

        e_m = float(self.mace_calc.get_potential_energy(atoms))
        f_m = np.array(self.mace_calc.get_forces(atoms), dtype=float)
        s_m = np.array(self.mace_calc.get_stress(atoms), dtype=float) if eval_s else None

        if hasattr(self.d3_obj, "compute_torch"):
            e_d, f_d, s_d_mat = self.d3_obj(
                atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc, compute_stress=eval_s
            )
            s_d = (np.array([s_d_mat[0, 0], s_d_mat[1, 1], s_d_mat[2, 2],
                             s_d_mat[1, 2], s_d_mat[0, 2], s_d_mat[0, 1]], dtype=float)
                   if s_d_mat is not None else None)
        else:
            e_d = float(self.d3_obj.get_potential_energy(atoms))
            f_d = np.array(self.d3_obj.get_forces(atoms), dtype=float)
            s_d = np.array(self.d3_obj.get_stress(atoms), dtype=float) if eval_s else None

        res = {"energy": e_m + float(e_d), "free_energy": e_m + float(e_d), "forces": f_m + f_d}
        if need_s:
            if eval_s and s_m is not None:
                self._last_stress = s_m + (s_d if s_d is not None else 0.0)
            if self._last_stress is not None:
                res["stress"] = self._last_stress.copy()
        self.results = res


def load_base_calculator(engine, model, head=None, dtype="float32", skin=0.5,
                         prefer_cueq=True, d3_conf=None, device="cuda", stress_interval=1):
    """返回 (calc, kind), kind ∈ {"fast", "standard", "emt"}。

    engine="fast"     优先 mace_gpu_calc.FastMACECalculator (cueq -> e3nn 逐级回退);
                      当提供 d3_conf 时自动叠加 d3_gpu.GPUD3 (优先内嵌进 FastMACECalculator,
                      不兼容时自动用 MaceD3Calculator 合并)。
    """
    if engine == "emt":
        log.info("[后端] EMT (仅流程自检, 不能用于生产)")
        return EMT(), "emt"
    if not os.path.isfile(model):
        raise FileNotFoundError(f"MACE 模型不存在: {model} (请检查 --model; 或用 --engine emt 做流程自检)")
    d3_obj = build_gpu_d3(d3_conf, device=device) if d3_conf else None
    if engine == "fast":
        calc = _try_fast(model, head, dtype, skin, prefer_cueq, d3_obj=d3_obj, stress_interval=stress_interval)
        if calc is not None:
            return calc, "fast"
        log.warning("FastMACECalculator 不可用, 回退到标准 MACECalculator (速度会下降)")
    return load_standard_calculator(model, head, dtype, d3_obj=d3_obj, device=device, stress_interval=stress_interval), "standard"


def _try_fast(model, head, dtype, skin, prefer_cueq, d3_obj=None, stress_interval=1):
    try:
        from mace_gpu_calc import FastMACECalculator
    except Exception as e:  # noqa: BLE001
        log.warning("无法导入 mace_gpu_calc: %s: %s", type(e).__name__, e)
        return None
    backends = ["cueq", "e3nn"] if prefer_cueq else ["e3nn"]
    for be in backends:
        # 优先尝试直接把 GPUD3 传给 FastMACECalculator (单次 GPU 前向内完成 MACE + D3)
        if d3_obj is not None and hasattr(d3_obj, "compute_torch"):
            try:
                calc = FastMACECalculator(model, dtype=dtype, enable_cueq=(be == "cueq"),
                                          head=head, skin=skin, d3=d3_obj, profile=False)
                log.info("[后端] FastMACECalculator (%s + 内嵌 GPUD3, %s, skin=%.2f Å)", be, dtype, skin)
                return calc
            except Exception as e:  # noqa: BLE001
                log.debug("FastMACECalculator 直接内嵌 GPUD3 失败 (%s), 改用 MaceD3Calculator 组合", e)
        try:
            calc = FastMACECalculator(model, dtype=dtype, enable_cueq=(be == "cueq"),
                                      head=head, skin=skin, d3=None, profile=False)
            if d3_obj is not None:
                calc = MaceD3Calculator(calc, d3_obj, stress_interval=stress_interval)
                log.info("[后端] FastMACECalculator (%s + GPUD3 组合, %s, skin=%.2f Å)", be, dtype, skin)
            else:
                log.info("[后端] FastMACECalculator (%s, %s, skin=%.2f Å)", be, dtype, skin)
            return calc
        except Exception as e:  # noqa: BLE001
            log.warning("FastMACE 后端 %s 初始化失败: %s: %s", be, type(e).__name__, e)
    return None


def load_standard_calculator(model, head=None, dtype="float32", d3_conf=None, d3_obj=None,
                             device="cuda", stress_interval=1):
    from mace.calculators import MACECalculator  # 延迟导入: 需先设置 CUDA_VISIBLE_DEVICES
    kw = dict(model_paths=model, device=device, default_dtype=dtype)
    if head:
        kw["head"] = head
    if d3_obj is None and d3_conf is not None:
        d3_obj = build_gpu_d3(d3_conf, device=device)
    calc = None
    # 若已安装 cuequivariance_ops_torch，即使缺少 nvalchemiops 也可开启 CuEq GPU 加速
    try:
        import cuequivariance_ops_torch  # noqa: F401
        calc = MACECalculator(**kw, enable_cueq=True)
        log.info("[后端] MACECalculator (标准 + CuEq 加速%s, %s)", " + GPUD3" if d3_obj else "", dtype)
    except Exception as e:  # noqa: BLE001
        log.debug("标准 MACECalculator 未启用 CuEq: %s: %s", type(e).__name__, e)
    if calc is None:
        log.info("[后端] MACECalculator (标准%s, %s)", " + GPUD3" if d3_obj else "", dtype)
        calc = MACECalculator(**kw)
    if d3_obj is not None:
        calc = MaceD3Calculator(calc, d3_obj, stress_interval=stress_interval)
    return calc


def supports_stress(calc):
    return "stress" in (getattr(calc, "implemented_properties", None) or [])


def _model_zs(calc):
    """尽力读取 MACE 模型支持的原子序数表 (兼容多种内部结构); 失败返回 None。"""
    inner = getattr(calc, "mace_calc", calc)
    cands = [calc, inner, getattr(inner, "model", None), getattr(getattr(inner, "model", None), "model", None)]
    models = getattr(calc, "models", None)
    if models:
        cands.append(models[0])
    for obj in cands:
        if obj is None:
            continue
        for attr in ("zs", "z_table", "atomic_numbers"):
            v = getattr(obj, attr, None)
            if v is None:
                continue
            try:
                zs = [int(z) for z in (v.zs if hasattr(v, "zs") else v)]
                if zs:
                    return zs
            except Exception:  # noqa: BLE001
                pass
    return None


def check_model_coverage(calc, symbols):
    """启动时校验模型元素覆盖。缺元素时直接报清晰错误, 而不是跑到最小化才崩。"""
    needed = sorted(set(symbols))
    zs = _model_zs(calc)
    if zs is not None:
        missing = [s for s in needed if atomic_numbers[s] not in zs]
        if missing:
            raise RuntimeError(
                f"MACE 模型元素覆盖不足! 体系缺少: {', '.join(missing)}; 模型仅支持原子序数 {sorted(zs)}。\n"
                "处理路线: ① 换用覆盖全部元素的 MACE 模型 (--model); "
                "② 可接受近似时把缺失元素替换为模型已支持的元素; ③ 用含该元素的构型重新蒸馏/训练。")
        log.info("[模型] 元素覆盖检查通过 (模型支持 %d 种元素)", len(zs))
        return
    # 兜底: 单原子探针试算
    probe = Atoms(symbols=needed, positions=[[i * 6.0, 0.0, 0.0] for i in range(len(needed))],
                  cell=[50.0, 50.0, 50.0], pbc=True)
    probe.calc = calc
    try:
        probe.get_potential_energy()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"MACE 模型对体系元素试算失败 (疑似缺元素): {e}") from e
    log.warning("[模型] 无法读取模型元素表, 但单原子探针试算通过 (元素覆盖检查以探针代替)")


# ============================================================================
# 2. 防断键势 BondGuard
# ============================================================================
class BondGuard(Calculator):
    """防断键势 (拓扑安全带)。

    对每个成键对 (i, j), 以最小镜像距离 r_ij 计算:
        r_ij > rt_ij 时  E_b = ½·k·(r_ij − rt_ij)²
    只阻止"拉开"成键原子, 不限制压缩、成角、扭转, 也不阻止阴阳离子解离。

    与 ASE Hookean 约束相比:
      * 显式最小镜像, wrap() 把跨周期边界的键两端分到盒子两侧时不会产生伪力;
      * 作为计算器的一部分, 能量/力/应力自洽, 不受 Constraint 的 md 过滤逻辑影响。
    """

    def __init__(self, base, idx_i, idx_j, rt, k):
        super().__init__()
        self.base = base
        self.ii = np.asarray(idx_i, dtype=int)
        self.jj = np.asarray(idx_j, dtype=int)
        self.rt = np.asarray(rt, dtype=float)
        self.k = float(k)
        props = ["energy", "forces"]
        if supports_stress(base):
            props.append("stress")
        self.implemented_properties = props
        self.last_bias_E = 0.0
        self.last_model_E = 0.0

    def bias(self, atoms):
        """返回 (E_bias[eV], F_bias[N,3][eV/Å], 应力偏置 Voigt[6][eV/Å^3])。"""
        F = np.zeros((len(atoms), 3))
        if self.ii.size == 0:
            return 0.0, F, np.zeros(6)
        d, r = find_mic(atoms.positions[self.jj] - atoms.positions[self.ii], atoms.cell, atoms.pbc)
        exc = r - self.rt
        m = exc > 0.0
        E = 0.0
        W = np.zeros((3, 3))
        if np.any(m):
            dm, rm, em = d[m], r[m], exc[m]
            unit = dm / rm[:, None]
            f = self.k * em[:, None] * unit          # 沿键方向的恢复力幅值 k·Δr
            np.add.at(F, self.jj[m], -f)             # j 受力指向 i
            np.add.at(F, self.ii[m], f)              # i 受力指向 j
            E = 0.5 * self.k * float(np.sum(em ** 2))
            # 应力 (ASE 约定 σ = (1/V)·∂E/∂ε): ∂E/∂ε_ab = Σ (dE/dr)·d_a·d_b / r
            W = np.einsum("p,pa,pb->ab", self.k * em / rm, dm, dm) / atoms.get_volume()
        voigt = np.array([W[0, 0], W[1, 1], W[2, 2], W[1, 2], W[0, 2], W[0, 1]])
        return E, F, voigt

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        E_m = float(self.base.get_potential_energy(atoms))
        F_m = np.array(self.base.get_forces(atoms), dtype=float)
        E_b, F_b, S_b = self.bias(atoms)
        self.last_model_E = E_m
        self.last_bias_E = float(E_b)
        res = {"energy": E_m + float(E_b), "forces": F_m + F_b}
        if "stress" in self.implemented_properties and "stress" in properties:
            res["stress"] = np.array(self.base.get_stress(atoms), dtype=float) + S_b
        self.results = res


def finalize_bonds(rows, stretch, soft_frac=SOFT_ONSET_FRAC):
    """为每条键补上两个阈值:
        rt      = d0·(1+stretch)               硬约束上限 (键长永不超过此值)
        rt_soft = d0·(1+soft_frac·stretch)     软势开始作用的位置 (<= rt)
    """
    out = []
    for r in rows:
        rr = dict(r)
        d0 = float(r["d0"])
        rr["rt"] = round(d0 * (1.0 + float(stretch)), 6)
        rr["rt_soft"] = round(d0 * (1.0 + float(soft_frac) * float(stretch)), 6)
        out.append(rr)
    return out


def bond_arrays(rows, key="rt_soft"):
    ii = np.array([r["a"] for r in rows], dtype=int)
    jj = np.array([r["b"] for r in rows], dtype=int)
    rt = np.array([r[key] for r in rows], dtype=float)
    return ii, jj, rt


def bond_max_ratio(atoms, ii, jj, rt):
    """所有键的 max(r/rt) (最小镜像距离); 无键返回 nan。"""
    if ii.size == 0:
        return float("nan")
    _, r = find_mic(atoms.positions[jj] - atoms.positions[ii], atoms.cell, atoms.pbc)
    return float(np.max(r / rt))


def bond_max_violation(atoms, ii, jj, rt):
    """max(r - rt) [Å]; <= 0 表示所有键都在阈值之内。无键返回 -inf。"""
    if ii.size == 0:
        return float("-inf")
    _, r = find_mic(atoms.positions[jj] - atoms.positions[ii], atoms.cell, atoms.pbc)
    return float(np.max(r - rt))


# ============================================================================
# 2b. 硬约束 BondBound: 初始成键原子对的距离永不超过 rt
# ============================================================================
try:  # ASE 各版本均在 ase.constraints.constraint 中定义 FixConstraint
    from ase.constraints.constraint import FixConstraint as _ConstraintBase
except Exception:  # noqa: BLE001
    _ConstraintBase = object


class BondBound(_ConstraintBase):
    """硬约束 (单侧): 每一对初始成键原子的最小镜像距离 r_ij 永不超过 rt_ij。

    以 ASE 约束接口实现, 因此 Langevin / NPTBerendsen 的每一次位置更新 (set_positions)
    与动量更新 (set_momenta) 都会经过这里:
      * 位置 adjust_positions: 对试探坐标做质量加权的迭代投影 (SHAKE 型), 把超阈的键沿
        键方向收缩回 rt, 迭代到所有键 r_ij ≤ rt + BOUND_TOL。力在投影之后才计算,
        因此每一步结束时键长都不超过 rt。
      * 动量 adjust_momenta: 对贴住阈值 (r ≥ rt·(1-band)) 且仍在拉开的键, 去除相对速度的
        外向分量 (RATTLE 型), 使动量与约束一致。
      * 力 adjust_forces: 不修改 (约束力隐式体现在位置投影中)。
      * 自由度 get_removed_dof: 返回 0 (单侧约束大多数时间不激活)。
    局限: 投影所产生的约束力不计入 NPT 的维里 (压力读数); 激活率统计给出其影响程度。
    注意: 写入轨迹前必须去掉约束 (见 equil21_fast._plain), 本类不支持 ASE 的 dict2constraint 反序列化。
    """

    def __init__(self, idx_i, idx_j, rt, tol=BOUND_TOL, max_iter=200, band=1e-3):
        self.ii = np.asarray(idx_i, dtype=int)
        self.jj = np.asarray(idx_j, dtype=int)
        self.rt = np.asarray(rt, dtype=float)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.band = float(band)
        self.reset_stats()

    def reset_stats(self):
        # max_residual_A: 激活调用中投影后的最大残余超阈量 (<= tol 即表示已收敛; 0.0 表示无残余)
        self.stats = {"calls": 0, "active_calls": 0, "max_overshoot_A": 0.0, "max_residual_A": 0.0,
                      "unconverged": 0, "iters_max": 0, "momentum_fixes": 0, "observer_fixes": 0}
        return self.stats

    def _mic(self, atoms, x):
        return find_mic(x[self.jj] - x[self.ii], atoms.cell, atoms.pbc)

    # ---- 位置: SHAKE 型单侧投影 ----
    def adjust_positions(self, atoms, newpositions):
        if self.ii.size == 0:
            return
        st = self.stats
        st["calls"] += 1
        d, r = self._mic(atoms, newpositions)
        over = r - self.rt
        worst0 = float(over.max())
        if worst0 <= self.tol:          # 未激活: 不影响任何统计
            return
        st["active_calls"] += 1
        st["max_overshoot_A"] = max(st["max_overshoot_A"], worst0)
        m = atoms.get_masses()
        it = 0
        for it in range(1, self.max_iter + 1):
            act = over > self.tol
            if not act.any():
                break
            ia, ja = self.ii[act], self.jj[act]
            u = d[act] / np.maximum(r[act], 1e-12)[:, None]          # 由 i 指向 j 的单位向量
            s = over[act] / (1.0 / m[ia] + 1.0 / m[ja])              # 质量加权修正量, 使 δr = -over
            np.add.at(newpositions, ja, -(s / m[ja])[:, None] * u)   # j 朝 i 收缩
            np.add.at(newpositions, ia, (s / m[ia])[:, None] * u)    # i 朝 j 收缩 (动量守恒)
            d, r = self._mic(atoms, newpositions)
            over = r - self.rt
        st["iters_max"] = max(st["iters_max"], it)
        worst = float(over.max())
        if worst > self.tol:
            st["unconverged"] += 1
        st["max_residual_A"] = max(st["max_residual_A"], worst)

    # ---- 动量: RATTLE 型去除外向相对速度 ----
    def adjust_momenta(self, atoms, momenta):
        if self.ii.size == 0:
            return
        d, r = self._mic(atoms, atoms.get_positions())
        near = r >= self.rt * (1.0 - self.band)
        if not near.any():
            return
        m = atoms.get_masses()
        ia, ja = self.ii[near], self.jj[near]
        u = d[near] / np.maximum(r[near], 1e-12)[:, None]
        vr = np.einsum("pa,pa->p", momenta[ja] / m[ja][:, None] - momenta[ia] / m[ia][:, None], u)
        out = vr > 0.0
        if not out.any():
            return
        J = vr[out] / (1.0 / m[ja[out]] + 1.0 / m[ia[out]])
        np.add.at(momenta, ja[out], -J[:, None] * u[out])
        np.add.at(momenta, ia[out], J[:, None] * u[out])
        self.stats["momentum_fixes"] += int(out.sum())

    def adjust_forces(self, atoms, forces):
        return None

    def get_removed_dof(self, atoms):
        return 0

    def todict(self):
        return {"name": "BondBound", "kwargs": {"tol": self.tol, "max_iter": self.max_iter,
                                                "band": self.band}}

    def copy(self):
        return copy.deepcopy(self)


# ============================================================================
# 3. 拓扑工具
# ============================================================================
# 金属阳离子 (离子/配位型成键): 默认不参与成键识别, 因此其与配体之间的离子/配位接触
# 不受硬约束与软势作用, 可自由结合与解离。
# 注: 这是按元素的规则。对于金属-碳的共价键 (有机金属), 请用 --exclude-elements 或 --bonds-file 覆盖。
METAL_ELEMENTS = frozenset({
    # 碱金属 / 碱土金属
    "Li", "Na", "K", "Rb", "Cs", "Fr", "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
    # 铝 及 过渡金属 (3d/4d/5d) 与 镧系 / 锕系
    "Al", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
})


def resolve_exclude(spec):
    """解析 --exclude-elements:
      'auto' (默认) -> METAL_ELEMENTS
      ''            -> 不排除任何元素
      'K,Mg,Zn'     -> 显式列表 (逗号分隔)
    未知元素符号直接报错, 避免拼写错误导致静默失效。
    """
    if spec is None or str(spec).strip().lower() == "auto":
        return frozenset(METAL_ELEMENTS)
    text = str(spec).strip()
    if not text:
        return frozenset()
    syms = {x.strip() for x in text.split(",") if x.strip()}
    bad = sorted(x for x in syms if x not in atomic_numbers)
    if bad:
        raise ValueError(f"--exclude-elements 含未知元素符号: {bad}")
    return frozenset(syms)


def detect_bonds(atoms, tolerance=1.25, exclude=None, min_ratio=0.6):
    """共价半径判据识别成键对 (周期性邻居表)。

    d_ij < tolerance·(r_i + r_j) 视为键;
    d_ij < min_ratio·(r_i + r_j) 视为异常重叠 (计数并跳过, 返回 n_skipped)。
    exclude: 不参与识别的元素集合 (None -> METAL_ELEMENTS)。这些元素的配位/离子接触不受约束。
    返回: (rows, n_skipped), rows = [{"a","b","el_a","el_b","d0"}, ...]
    """
    nums = atoms.get_atomic_numbers()
    syms = atoms.get_chemical_symbols()
    ex = set(METAL_ELEMENTS if exclude is None else exclude)
    rad = {int(z): float(covalent_radii[z]) for z in set(int(z) for z in nums)}
    use = [i for i, s in enumerate(syms) if s not in ex]
    if len(use) < 2:
        return [], 0
    rmax = max(rad[int(nums[i])] for i in use)
    ii, jj, dd = neighbor_list("ijd", atoms, 2.0 * rmax * tolerance)
    rows, n_skip = [], 0
    for a, b, dist in zip(ii, jj, dd):
        if a >= b or syms[a] in ex or syms[b] in ex:
            continue
        rsum = rad[int(nums[a])] + rad[int(nums[b])]
        if dist >= tolerance * rsum:
            continue
        if dist < min_ratio * rsum:
            n_skip += 1
            continue
        rows.append({"a": int(a), "b": int(b), "el_a": syms[a], "el_b": syms[b],
                     "d0": round(float(dist), 4)})
    rows.sort(key=lambda x: (x["a"], x["b"]))
    return rows, n_skip


def read_bond_pairs(path, n_atoms):
    """读取键对文件: 每行 'i j' (0-based), '#' 为注释。"""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.split("#")[0].strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) < 2:
                raise ValueError(f"--bonds-file 每行需为 'i j' (0-based), 出错行: {ln}")
            a, b = int(parts[0]), int(parts[1])
            if not (0 <= a < n_atoms and 0 <= b < n_atoms) or a == b:
                raise ValueError(f"键对索引非法: {a} {b} (原子数 {n_atoms})")
            pairs.append((min(a, b), max(a, b)))
    return pairs


def apply_hmr(atoms, rows, h_mass=3.024):
    """氢质量重分配: 每个成键 H 的质量提高到 h_mass, 质量差从其重原子上扣除 (总质量守恒)。
    幂等: 已是 h_mass 的 H 不再变化。返回本次修改的 H 数量。"""
    syms = atoms.get_chemical_symbols()
    m = atoms.get_masses().astype(float)
    delta = np.zeros(len(atoms))
    done, n = set(), 0
    for r in rows:
        for h, x in ((r["a"], r["b"]), (r["b"], r["a"])):
            if syms[h] != "H" or syms[x] == "H" or h in done:
                continue
            dm = h_mass - m[h]
            if dm <= 1e-8:
                continue
            done.add(h)
            m[h] += dm
            delta[x] -= dm
            n += 1
    atoms.set_masses(m + delta)
    return n


# ============================================================================
# 4. 一致性核对
# ============================================================================
def evaluate(atoms, calc, stress=False):
    """在副本上求值 (不改动调用者的 atoms.calc)。"""
    a = atoms.copy()
    a.calc = calc
    e = float(a.get_potential_energy())
    f = np.array(a.get_forces(), dtype=float)
    s = np.array(a.get_stress(), dtype=float) if stress else None
    return e, f, s


def _mirror_shift(atoms):
    shift = np.zeros(3)
    for i in (0, 1):
        if atoms.pbc[i]:
            shift += (1.0 if i == 0 else -1.0) * atoms.cell.array[i]
    return shift


def consistency_report(atoms, fast, std, strain=0.005):
    """快速后端 vs 标准后端核对, 三项测试:
      static : 原始构型的能量/力
      strain : 整体拉伸 strain (默认 0.5%) 后的能量/力/应力 —— 检测邻居表是否跟随晶胞变化
      mirror : 半数原子平移一个晶格矢量 (物理等价) 后快速后端能量/力不变 —— 检测 wrap/镜像问题
    注意: strain 测试在 static 之后紧接着进行 (保证邻居表已由原构型建立, 测试才有意义)。
    """
    n = len(atoms)
    rep = {"strain": strain, "static_ok": False, "strain_ok": False, "mirror_ok": None,
           "strain_error": None}
    e1, f1, _ = evaluate(atoms, fast)
    e2, f2, _ = evaluate(atoms, std)
    rep["dE_static"] = abs(e1 - e2) / n
    rep["dF_static"] = float(np.abs(f1 - f2).max())
    rep["static_ok"] = bool(rep["dE_static"] < TOL_E_ATOM and rep["dF_static"] < TOL_F)

    b = atoms.copy()
    b.set_cell(atoms.cell.array * (1.0 + strain), scale_atoms=True)
    try:
        e3, f3, s3 = evaluate(b, fast, stress=True)
        e4, f4, s4 = evaluate(b, std, stress=True)
        rep["dE_strain"] = abs(e3 - e4) / n
        rep["dF_strain"] = float(np.abs(f3 - f4).max())
        rep["dS_strain"] = float(np.abs(s3 - s4).max())
        rep["strain_ok"] = bool(rep["dE_strain"] < TOL_E_ATOM and rep["dF_strain"] < TOL_F
                                and rep["dS_strain"] < TOL_S)
    except Exception as e:  # noqa: BLE001
        rep["strain_error"] = f"{type(e).__name__}: {e}"

    shift = _mirror_shift(atoms)
    if np.any(shift):
        a2 = atoms.copy()
        a2.positions[::2] += shift
        e5, f5, _ = evaluate(a2, fast)
        rep["dE_mirror"] = abs(e5 - e1) / n
        rep["dF_mirror"] = float(np.abs(f5 - f1).max())
        rep["mirror_ok"] = bool(rep["dE_mirror"] < TOL_E_ATOM and rep["dF_mirror"] < TOL_F)
    return rep


def stress_probe(atoms, calc):
    """快速后端是否能给出应力 (NPT 必需)。"""
    try:
        evaluate(atoms, calc, stress=True)
        return True, None
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
