#!/usr/bin/env python3
"""
mace_gpu_calc.py — 轻量 MACE(+GPU D3)计算器:建图、组装输入、D3 全在 GPU 上。

与 mace.calculators.MACECalculator 的区别
- 邻居表:nvalchemi GPU cell list,截断 r_max + skin,跨步复用(Verlet);每步按 r_max 精确筛边,
    所以送进模型的图与 MACECalculator 完全相同。
- 输入:直接在 GPU 上组装张量字典(positions / node_attrs / edge_index / shifts / unit_shifts / cell /
    batch / ptr / head),绕过 AtomicData 与 torch_geometric collate。
- 只在 ASE 请求 stress 时才算应力(MD 的 NVT/NVE 不请求)。
- 可叠加 d3_gpu.GPUD3(MACE + D3 = 训练标签的定义)。
模型本身(权重、cueq 转换、head 选择)仍由 MACECalculator 加载,保证一致。

用法
    from mace_gpu_calc import FastMACECalculator
    from d3_gpu import GPUD3
    calc = FastMACECalculator("mh2.model", dtype="float32", enable_cueq=True, skin=0.5,
                              d3=GPUD3(cutoff=15.0, smooth_width=1.0, skin=1.0))
    atoms.calc = calc
    # calc.timings 记录各段耗时(profile=True 时逐段同步计时)
"""
import os
import time

import numpy as np
import torch

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from d3_gpu import VerletList  # noqa: E402

try:
    from ase.calculators.calculator import Calculator, all_changes
except ImportError:  # pragma: no cover
    Calculator = object
    all_changes = None


class FastMACE:
    def __init__(self, model_path, device="cuda", dtype="float32", enable_cueq=True, head=None,
                 skin=0.5, d3=None, filter_edges=True, nl_method="cell_list", profile=False):
        from mace.calculators import MACECalculator

        kw = dict(model_paths=model_path, device=device, default_dtype=dtype, enable_cueq=enable_cueq)
        if head is not None:
            kw["head"] = head
        base = MACECalculator(**kw)
        self.model = base.models[0]
        self.model_dtype = next(self.model.parameters()).dtype
        self.device = torch.device(device)
        self.r_max = float(base.r_max)
        self.heads = list(base.available_heads)
        self.head = base.head
        self.head_idx = self.heads.index(self.head)
        zs = [int(z) for z in base.z_table.zs]
        self.lut = torch.full((119,), -1, dtype=torch.long, device=self.device)
        self.lut[torch.tensor(zs, device=self.device)] = torch.arange(len(zs), device=self.device)
        self.n_elem = len(zs)
        self.vl = VerletList(self.r_max, skin, nl_method)
        self.filter_edges = filter_edges
        self.d3 = d3
        self.profile = profile
        self._static = None
        self.timings = []
        del base

    def _sync(self):
        if self.profile:
            torch.cuda.synchronize(self.device)

    def _static_inputs(self, numbers):
        key = numbers.tobytes()
        if self._static is None or self._static[0] != key:
            z = torch.as_tensor(numbers, dtype=torch.long, device=self.device)
            idx = self.lut[z]
            if bool((idx < 0).any()):
                raise ValueError(f"模型不支持的元素: {sorted(set(numbers[(idx < 0).cpu().numpy()]))}")
            n = len(numbers)
            node_attrs = torch.nn.functional.one_hot(idx, self.n_elem).to(self.model_dtype)
            self._static = (key, dict(
                node_attrs=node_attrs,
                batch=torch.zeros(n, dtype=torch.long, device=self.device),
                ptr=torch.tensor([0, n], dtype=torch.long, device=self.device),
                head=torch.tensor([self.head_idx], dtype=torch.long, device=self.device),
            ), z.to(torch.int32))
        return self._static[1], self._static[2]

    def compute(self, positions, numbers, cell, pbc, compute_stress=False):
        t = {}
        t0 = time.perf_counter()
        numbers = np.asarray(numbers)
        static, z32 = self._static_inputs(numbers)
        pos64 = torch.as_tensor(np.asarray(positions), dtype=torch.float64, device=self.device)
        cell64 = torch.as_tensor(np.asarray(cell), dtype=torch.float64, device=self.device)
        pbc_t = torch.as_tensor(np.asarray(pbc, dtype=bool), device=self.device)
        if not bool(pbc_t.any()):
            cell64 = torch.eye(3, dtype=torch.float64, device=self.device) * 1e3
        self._sync()
        t1 = time.perf_counter()
        t["rebuilt"] = self.vl.update(pos64, cell64, pbc_t)
        send, recv, us = self.vl.coo()
        self._sync()
        t2 = time.perf_counter()
        us64 = us.to(torch.float64)
        if self.filter_edges:
            vec = pos64[recv] - pos64[send] + us64 @ cell64
            keep = (vec * vec).sum(dim=1) < self.r_max ** 2
            send, recv, us64 = send[keep], recv[keep], us64[keep]
        dt = self.model_dtype
        cell_m = cell64.to(dt)
        unit_shifts = us64.to(dt)
        data = dict(static)
        data.update(
            positions=pos64.to(dt),
            edge_index=torch.stack([send, recv], dim=0),
            unit_shifts=unit_shifts,
            shifts=unit_shifts @ cell_m,
            cell=cell_m,
        )
        self._sync()
        t3 = time.perf_counter()
        out = self.model(data, training=False, compute_force=True, compute_stress=compute_stress)
        energy = out["energy"].to(torch.float64).sum()
        forces = out["forces"].to(torch.float64)
        stress = out["stress"][0].to(torch.float64) if (compute_stress and out.get("stress") is not None) else None
        self._sync()
        t4 = time.perf_counter()
        if self.d3 is not None:
            e3, f3, s3 = self.d3.compute_torch(pos64, z32, cell64, pbc_t, compute_stress=compute_stress)
            energy = energy + e3
            forces = forces + f3
            if stress is not None and s3 is not None:
                stress = stress + s3
            t["d3_rebuilt"] = self.d3.last.get("rebuilt")
        self._sync()
        t5 = time.perf_counter()
        res = (float(energy.item()), forces.detach().cpu().numpy(),
               None if stress is None else stress.detach().cpu().numpy())
        t6 = time.perf_counter()
        t.update(h2d=t1 - t0, nl=t2 - t1, graph=t3 - t2, model=t4 - t3, d3=t5 - t4, d2h=t6 - t5,
                 total=t6 - t0, n_edges=int(send.numel()))
        self.timings.append(t)
        return res


class FastMACECalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model_path, **kwargs):
        calc_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in ("label", "atoms", "directory")}
        Calculator.__init__(self, **calc_kw)
        self.engine = FastMACE(model_path, **kwargs)

    @property
    def timings(self):
        return self.engine.timings

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        need_s = "stress" in properties and any(self.atoms.pbc)
        e, f, s = self.engine.compute(self.atoms.positions, self.atoms.numbers, self.atoms.cell.array,
                                      self.atoms.pbc, compute_stress=need_s)
        self.results = dict(energy=e, free_energy=e, forces=f)
        if s is not None:
            self.results["stress"] = np.array([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
