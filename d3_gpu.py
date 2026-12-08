#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
d3_gpu.py — GPU 上的 DFT-D3(BJ),基于 nvalchemi-toolkit-ops(NVIDIA Warp 内核)。(v2)

要点
- 参考参数表(C6 网格、CN 参考值、rcov、r2r4)直接取自已安装的 torch-dftd,
    保证与 torch-dftd 用的是同一套 Grimme 数据(集群离线,不必再下载 dftd3.tgz)。
- 邻居表与 D3 都在 GPU 上;单位换算常数与 torch-dftd 相同(0.52917726 Å/Bohr,27.21138505 eV/Ha)。
- nvalchemi 的 CN 与色散共用一张邻居表,即 CN 截断 = 二体截断(torch-dftd 两者可分开设)。
- 可选平滑截断(s5 开关函数,rc-width → rc 平滑降到 0)与 Verlet skin(邻居表跨步复用)。
    注意:skin > 0 时必须同时开平滑截断,否则 (rc, rc+skin) 之间的原子对也会被算进去。
- 内核输出为 float32(能量、力、维里)。

v2 改动(用于 MD/NPT)
- 应变感知 skin:晶胞变化时按形变梯度 F 判断是否需要重建(Berendsen 每步缩放晶胞也能复用,
    原实现只要晶胞改变就重建)。判据 2·max|u| + ‖F−I‖_F·(rc+skin) < skin,u 为非仿射位移。
- 支持未 wrap 的坐标(MD 中原子会跑出盒子):建表前内部 wrap,再把镜像平移修正回输入坐标,
    不依赖 nvalchemi 内部是否 wrap。
- 建表后检查邻居对数与均匀密度估计是否一致(截断大于半盒长时提示)。

用法
    from d3_gpu import GPUD3, D3Calculator
    d3 = GPUD3(cutoff=15.0)                                  # 与 torch-dftd(cutoff=15, cnthr=15) 同定义
    e, f, s = d3(atoms.positions, atoms.numbers, atoms.cell.array, atoms.pbc, compute_stress=True)
    # e: eV(python float);f: (N,3) eV/Å(numpy);s: (3,3) eV/Å³,ASE 符号约定(或 None)
    atoms.calc = D3Calculator(d3)                            # ASE 接口,可与 MACE 用 SumCalculator 叠加
"""
import math
import os
import time
import warnings

import numpy as np
import torch

AU2ANG = 0.52917726          # 与 torch-dftd 的 d3_autoang 相同
AU2EV = 27.21138505          # 与 torch-dftd 的 d3_autoev 相同
ANG2AU = 1.0 / AU2ANG

# PBE + D3(BJ)(Grimme 原始参数,与 VASP IVDW=12、torch-dftd xc="pbe" damping="bj" 相同);a2 单位 Bohr
PBE_BJ = dict(s6=1.0, a1=0.4289, s8=0.7875, a2=4.4407)


def _import_nvalchemi():
    """兼容不同版本的导入路径。"""
    errors = []
    dftd3 = neighbor_list = None
    for mod in ("nvalchemiops.torch.interactions.dispersion", "nvalchemiops.interactions.dispersion"):
        try:
            m = __import__(mod, fromlist=["dftd3"])
            dftd3 = getattr(m, "dftd3")
            break
        except Exception as e:  # noqa: BLE001
            errors.append(f"{mod}: {e}")
    for mod in ("nvalchemiops.torch.neighbors", "nvalchemiops.neighbors", "nvalchemiops.neighborlist"):
        try:
            m = __import__(mod, fromlist=["neighbor_list"])
            neighbor_list = getattr(m, "neighbor_list")
            break
        except Exception as e:  # noqa: BLE001
            errors.append(f"{mod}: {e}")
    if dftd3 is None or neighbor_list is None:
        raise ImportError("无法导入 nvalchemiops 的 dftd3 / neighbor_list:\n  " + "\n  ".join(errors))
    return dftd3, neighbor_list


def torch_dftd_params_path():
    import torch_dftd
    return os.path.join(os.path.dirname(torch_dftd.__file__), "nn", "params", "dftd3_params.npz")


def params_from_torch_dftd(npz_path=None):
    """把 torch-dftd 的 dftd3_params.npz 转成 nvalchemi 的格式(numpy,float32)。

    torch-dftd: c6ab[zi, zj, a, b, 0..2] = (C6, CN_ref(zi, a), CN_ref(zj, b)),无效项为 -1
    nvalchemi:  c6ab[zi, zj, a, b] = C6(无效项为 0);cn_ref[zi, zj, a, b] = CN_ref(zi, a)(无效项 -1)
    rcov(已乘 k2=4/3,单位 Bohr)与 r2r4 两边定义相同。
    """
    p = np.load(npz_path or torch_dftd_params_path())
    c = p["c6ab"]
    valid = c[..., 0] > 0.0
    return dict(
        rcov=p["rcov"].astype(np.float32),
        r4r2=p["r2r4"].astype(np.float32),
        c6ab=np.where(valid, c[..., 0], 0.0).astype(np.float32),
        cn_ref=np.where(valid, c[..., 1], -1.0).astype(np.float32),
    )


class VerletList:
    """GPU 邻居表(nvalchemi cell list,全对称)+ 应变感知 Verlet skin 复用。

    约定(与 MACE 相同):对 matrix[i, k] = j、shift S,位移向量 = r_j − r_i + S·cell(cell 行为晶格矢),
    r 为调用者传入的坐标(可以不在盒内)。计数在容量溢出时仍是真实值,溢出时自动扩容重建。
    """

    def __init__(self, cutoff, skin=0.0, method="cell_list"):
        _, self._neighbor_list = _import_nvalchemi()
        self.cutoff = float(cutoff)
        self.skin = float(skin)
        self.method = method
        self.name = "D3-NL"
        self.matrix = None          # (neighbor_matrix, num_neighbors, shifts 或 None)
        self._coo = None
        self._ref_pos = None
        self._ref_cell = None
        self._cap = 64
        self.n_builds = 0
        self.n_calls = 0
        self.last_pair_ratio = None
        self._warned = False

    def _need_rebuild(self, pos, cell):
        if self.matrix is None or self._ref_pos is None or pos.shape != self._ref_pos.shape:
            return True
        if self.skin <= 0:
            return not (torch.equal(pos, self._ref_pos) and torch.equal(cell, self._ref_cell))
        if torch.equal(cell, self._ref_cell):
            u = pos - self._ref_pos
            eps = 0.0
        else:
            F = torch.linalg.solve(self._ref_cell, cell)
            u = pos - self._ref_pos @ F
            eps = float(torch.linalg.norm(F - torch.eye(3, dtype=F.dtype, device=F.device)))
        crit = 2.0 * float(u.norm(dim=1).max()) + eps * (self.cutoff + self.skin)
        return crit >= self.skin

    def update(self, pos, cell, pbc):
        """必要时重建;返回是否重建。pos/cell 为 GPU 张量(Å),pbc 为 bool 张量。"""
        self.n_calls += 1
        if not self._need_rebuild(pos, cell):
            return False
        rlist = self.cutoff + self.skin
        periodic = bool(pbc.any())
        n = pos.shape[0]
        if periodic:
            inv = torch.linalg.inv(cell)
            nimg = torch.floor(pos @ inv)
            nimg[:, ~pbc] = 0.0
            pw = pos - nimg @ cell
        else:
            nimg, pw = None, pos
        cap = self._cap
        for _ in range(6):
            if periodic:
                out = self._neighbor_list(pw, cutoff=rlist, cell=cell.unsqueeze(0), pbc=pbc.unsqueeze(0),
                                          method=self.method, max_neighbors=cap)
                nm, num, shifts = out[0], out[1], out[2]
            else:
                out = self._neighbor_list(pw, cutoff=rlist, method=self.method, max_neighbors=cap)
                nm, num, shifts = out[0], out[1], None
            mx = int(num.max().item()) if num.numel() else 0
            if mx <= nm.shape[1]:
                break
            cap = int(mx * 1.15) + 16
        else:
            raise RuntimeError("neighbor_list 容量多次溢出")
        if periodic and shifts is not None:
            idx = nm.long().clamp(0, n - 1)
            corr = shifts.to(torch.float64) + nimg[:, None, :].to(torch.float64) - nimg[idx].to(torch.float64)
            shifts = torch.round(corr).to(shifts.dtype)
        self._cap = max(self._cap, nm.shape[1])
        self.matrix = (nm, num, shifts)
        self._coo = None
        self._ref_pos = pos.clone()
        self._ref_cell = cell.clone()
        self.n_builds += 1
        if periodic:
            vol = float(torch.linalg.det(cell.to(torch.float64)).abs())
            npairs = int(num.sum().item())
            expected = n * (n - 1) / max(vol, 1e-9) * 4.0 / 3.0 * math.pi * rlist ** 3
            self.last_pair_ratio = npairs / max(expected, 1e-9)
            if not self._warned and not (0.6 < self.last_pair_ratio < 1.6):
                self._warned = True
                warnings.warn(f"D3 邻居对数 {npairs} 与均匀密度估计 {expected:.0f} 相差较大 "
                              f"(比值 {self.last_pair_ratio:.2f}); 截断 > 半盒长时请确认 nvalchemi 支持多重镜像")
        return True

    def coo(self):
        """(sender, receiver, unit_shifts):int64、int64、int32,按当前邻居表缓存。"""
        if self._coo is None:
            nm, num, shifts = self.matrix
            n, width = nm.shape
            mask = torch.arange(width, device=nm.device)[None, :] < num[:, None]
            send = torch.arange(n, device=nm.device)[:, None].expand(n, width)[mask]
            recv = nm[mask].to(torch.int64)
            s = shifts[mask] if shifts is not None else torch.zeros((recv.numel(), 3), dtype=torch.int32,
                                                                     device=nm.device)
            self._coo = (send, recv, s)
        return self._coo

    @property
    def pairs(self):
        return int(self.matrix[1].sum().item()) if self.matrix is not None else 0


class GPUD3:
    """单个体系的 GPU D3(BJ)。输入/输出单位:Å、eV。"""

    def __init__(self, cutoff=15.0, smooth_width=0.0, skin=0.0, xc_params=None, device="cuda",
                 nl_method="cell_list", pos_dtype=torch.float64, params=None, k1=16.0, k3=-4.0,
                 profile=False):
        if skin > 0 and smooth_width <= 0:
            warnings.warn("skin > 0 但未开平滑截断:(rc, rc+skin) 内的原子对也会参与计算,"
                          "等效截断会随邻居表重建而跳变。建议同时设 smooth_width > 0。")
        if smooth_width >= cutoff:
            raise ValueError("smooth_width 必须小于 cutoff")
        self._dftd3, _ = _import_nvalchemi()
        self.device = torch.device(device)
        self.rc = float(cutoff)
        self.width = float(smooth_width)
        self.skin = float(skin)
        self.xc = dict(PBE_BJ if xc_params is None else xc_params)
        self.nl_method = nl_method
        self.dtype = pos_dtype
        self.k1, self.k3 = float(k1), float(k3)
        self.profile = profile
        p = params if params is not None else params_from_torch_dftd()
        self._p = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device) for k, v in p.items()}
        if self.width > 0:
            self._s5 = ((self.rc - self.width) * ANG2AU, self.rc * ANG2AU)
        else:
            self._s5 = (1e10, 1e10)
        self.vl = VerletList(self.rc, self.skin, nl_method)
        self.n_calls = 0
        self.last = {}

    # ------------------------------------------------------------------
    def _sync(self):
        if self.profile and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def n_builds(self):
        return self.vl.n_builds

    @property
    def pairs(self):
        return self.vl.pairs

    # ------------------------------------------------------------------
    def compute_torch(self, pos, numbers, cell, pbc, compute_stress=False):
        """全部是 GPU 张量的接口(Å)。返回 energy(0 维 float64,eV)、forces(N,3,eV/Å)、stress(3,3 或 None)。"""
        t0 = time.perf_counter()
        rebuilt = self.vl.update(pos, cell, pbc)
        self._sync()
        t1 = time.perf_counter()
        nm, num, shifts = self.vl.matrix
        periodic = shifts is not None
        on, off = self._s5
        out = self._dftd3(
            positions=pos * ANG2AU, numbers=numbers,
            a1=self.xc["a1"], a2=self.xc["a2"], s8=self.xc["s8"], s6=self.xc["s6"],
            k1=self.k1, k3=self.k3, s5_smoothing_on=on, s5_smoothing_off=off,
            covalent_radii=self._p["rcov"], r4r2=self._p["r4r2"],
            c6_reference=self._p["c6ab"], coord_num_ref=self._p["cn_ref"],
            cell=(cell * ANG2AU).unsqueeze(0) if periodic else None,
            neighbor_matrix=nm, neighbor_matrix_shifts=shifts,
            compute_virial=bool(compute_stress and periodic),
        )
        energy = out[0].to(torch.float64).sum() * AU2EV
        forces = out[1].to(torch.float64) * (AU2EV / AU2ANG)
        stress = None
        if compute_stress and periodic:
            vir = out[3][0].to(torch.float64) * AU2EV            # W = -dE/dε(eV)
            vol = torch.linalg.det(cell.to(torch.float64)).abs()
            stress = -vir / vol                                    # ASE 约定:σ = (1/V) dE/dε
        self._sync()
        t2 = time.perf_counter()
        self.n_calls += 1
        self.last = dict(rebuilt=rebuilt, t_nl=t1 - t0, t_kernel=t2 - t1)
        return energy, forces, stress

    def __call__(self, positions, numbers, cell, pbc, compute_stress=False):
        """numpy 接口(ASE 风格)。"""
        t0 = time.perf_counter()
        pos = torch.as_tensor(np.asarray(positions), dtype=self.dtype, device=self.device)
        z = torch.as_tensor(np.asarray(numbers), dtype=torch.int32, device=self.device)
        c = torch.as_tensor(np.asarray(cell), dtype=self.dtype, device=self.device)
        pb = torch.as_tensor(np.asarray(pbc, dtype=bool), device=self.device)
        e, f, s = self.compute_torch(pos, z, c, pb, compute_stress)
        res = (float(e.item()), f.cpu().numpy(), None if s is None else s.cpu().numpy())
        self.last["t_total"] = time.perf_counter() - t0
        return res


try:
    from ase.calculators.calculator import Calculator, all_changes

    class D3Calculator(Calculator):
        """ASE 计算器外壳。MACE + D3:ase.calculators.mixing.SumCalculator([mace_calc, D3Calculator(d3)])"""

        implemented_properties = ["energy", "free_energy", "forces", "stress"]

        def __init__(self, d3: GPUD3, **kwargs):
            super().__init__(**kwargs)
            self.d3 = d3

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            need_s = "stress" in properties and any(self.atoms.pbc)
            e, f, s = self.d3(self.atoms.positions, self.atoms.numbers, self.atoms.cell.array,
                              self.atoms.pbc, compute_stress=need_s)
            self.results["energy"] = e
            self.results["free_energy"] = e
            self.results["forces"] = f
            if s is not None:
                self.results["stress"] = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
except ImportError:  # 没有 ASE 时只提供 GPUD3
    pass
