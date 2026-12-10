#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_prod_md.py — 从 equil21_fast.py 平衡末帧续跑成品 MD 并按固定间隔导出多帧轨迹。

用途:
  equil21_fast.py 的 final_equilibrated.traj 仅保存最终 1 帧结构, 无法直接计算
  MSD 扩散系数与停留时间 C(t)。本脚本直接从 final_equilibrated.traj (+ bonds.json)
  启动恒温/恒压成品模拟, 持续写出多帧 `prod_traj.extxyz` 与 `prod_timeseries.csv`,
  运行结束后可直接用 `analyze_md.py` 完成全套动力学与时间演化分析。

示例:
  python run_prod_md.py \
    --equil-dir /home03/alywin/CMC_XYZ_build/21step_fast_base_ADD01/21step_out \
    --outdir prod_nvt_500ps \
    --ensemble NVT --temp 298 --duration-ps 500 --dump-ps 0.5 --gpu 0
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time

import numpy as np
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accel  # noqa: E402

DEFAULT_MODEL = "/home03/alywin/model/mace-mh-0.model"
log = logging.getLogger("prod_md")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="从 21 步平衡末帧启动成品 MD 并导出多帧轨迹 (ASE + FastMACE)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--equil-dir", default=None, help="equil21_fast.py 输出目录 (自动读取 final_equilibrated.traj 与 bonds.json)")
    p.add_argument("--input", default=None, help="手动指定初始结构 (.traj/.xyz), 覆盖 --equil-dir")
    p.add_argument("--bonds-json", default=None, help="手动指定 bonds.json (可选, 默认从 --equil-dir 读取)")
    p.add_argument("--outdir", default="prod_out", help="成品输出目录")
    p.add_argument("--ensemble", default="NVT", choices=["NVT", "NPT"], help="成品系综 (计算 MSD 推荐 NVT 或常温常压 NPT)")
    p.add_argument("--temp", type=float, default=298.0, help="目标温度 (K)")
    p.add_argument("--pressure", type=float, default=1.01325, help="目标压力 (bar, 仅 NPT 生效)")
    p.add_argument("--duration-ps", type=float, default=500.0, help="成品模拟总时长 (ps)")
    p.add_argument("--dt", type=float, default=1.0, help="积分步长 (fs)")
    p.add_argument("--dump-ps", type=float, default=0.5, help="轨迹写出间隔 (ps)")
    p.add_argument("--log-interval", type=int, default=200, help="热力学日志写出间隔 (步)")
    p.add_argument("--friction", type=float, default=0.01, help="Langevin 摩擦系数 (1/fs)")
    p.add_argument("--taut-fs", type=float, default=100.0, help="NPT 温度耦合时间 (fs)")
    p.add_argument("--taup-fs", type=float, default=1000.0, help="NPT 压力耦合时间 (fs)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="MACE 模型路径")
    p.add_argument("--head", default="omat_pbe", help="MACE 线性头 (none 表示无头)")
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--engine", default="fast", choices=["fast", "standard", "emt"])
    p.add_argument("--skin", type=float, default=0.5)
    p.add_argument("--d3", default="auto", choices=["auto", "on", "off"], help="GPU DFT-D3(BJ): auto=PBE 类 head 自动叠加 GPUD3; off=关闭")
    p.add_argument("--d3-cutoff", type=float, default=15.0, help="GPUD3 截断半径 (Å)")
    p.add_argument("--d3-smooth", type=float, default=2.0, help="GPUD3 平滑宽度 (Å)")
    p.add_argument("--d3-skin", type=float, default=1.0, help="GPUD3 Verlet skin (Å)")
    p.add_argument("--no-tf32", action="store_true", help="关闭 Ampere/Ada GPU 的 TF32 矩阵乘加速 (默认开启)")
    p.add_argument("--no-bonds", action="store_true", help="关闭键守卫 (默认自动读取或按共价半径生成 bonds.json)")
    p.add_argument("--reinit-vel", action="store_true", help="重新按 Maxwell-Boltzmann 分布初始化速度")
    p.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import ctypes, site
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
    import torch
    if not args.no_tf32 and args.dtype == "float32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.outdir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(args.outdir, "prod.log"), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    # Locate input structure & bonds.json
    in_path = args.input
    if not in_path and args.equil_dir:
        for cand in ("final_equilibrated.traj", "final_equilibrated.xyz"):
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
    log.info("[prod] 输入结构: %s (%d 原子, cell=%s Å)", in_path, len(atoms), [round(float(x), 3) for x in atoms.cell.lengths()])

    head = None if (args.head is None or str(args.head).lower() in ("none", "")) else args.head
    # 自动解析 D3 配置 (与 equil21_fast.py 一致)
    d3_conf = None
    h_low = (head or "").lower()
    if args.d3 == "on" or (args.d3 == "auto" and args.engine != "emt"
                           and not any(t in h_low for t in ("omol", "wb97", "spice", "mp2", "ccsd", "r2scan"))):
        d3_conf = dict(cutoff=args.d3_cutoff, smooth=args.d3_smooth, skin=args.d3_skin,
                       params=dict(s6=1.0, a1=0.4289, s8=0.7875, a2=4.4407), backend="auto")
    base_calc, kind = accel.load_base_calculator(
        args.engine, args.model, head, args.dtype, args.skin, d3_conf=d3_conf, device="cuda")
    log.info("[prod] 后端: %s | 系综: %s | T=%.1f K | 时长: %.1f ps | 写帧间隔: %.3f ps",
             kind, args.ensemble, args.temp, args.duration_ps, args.dump_ps)

    # Bond guard: load existing bonds.json or auto-detect from input structure
    calc = base_calc
    if not args.no_bonds:
        if bonds_path and os.path.isfile(bonds_path):
            with open(bonds_path, encoding="utf-8") as fh:
                bj = json.load(fh)
            rows = bj.get("rows", [])
            k_val = float(bj.get("k_eV_A2", 10.0))
            use_hard = bool(bj.get("hard", True))
            bond_src = bonds_path
        else:
            raw_rows, n_skip = accel.detect_bonds(atoms, tolerance=1.25, exclude=None)
            rows = accel.finalize_bonds(raw_rows, stretch=0.35)
            k_val = 10.0
            use_hard = True
            bond_src = os.path.join(args.outdir, "bonds.json")
            with open(bond_src, "w", encoding="utf-8") as fh:
                json.dump({"rows": rows, "k_eV_A2": k_val, "hard": use_hard,
                           "n_skipped_overlap": n_skip, "source": os.path.abspath(in_path)},
                          fh, ensure_ascii=False, indent=2)
            log.info("[prod] 已自动识别共价键并生成 %s (%d 对键, 跳过重叠 %d)", bond_src, len(rows), n_skip)
        if rows:
            mon_ii, mon_jj, mon_rt = accel.bond_arrays(rows, "rt")
            g_ii, g_jj, g_rt = accel.bond_arrays(rows, "rt_soft")
            calc = accel.BondGuard(base_calc, g_ii, g_jj, g_rt, k_val)
            if use_hard:
                atoms.set_constraint([accel.BondBound(mon_ii, mon_jj, mon_rt)])
            log.info("[prod] 已加载键守卫 (%d 对共价键, 来源 %s)", len(rows), bond_src)

    atoms.calc = calc
    if args.reinit_vel or np.allclose(atoms.get_momenta(), 0.0):
        MaxwellBoltzmannDistribution(atoms, temperature_K=args.temp, rng=np.random.default_rng(args.seed))
        Stationary(atoms)

    dt_ase = args.dt * units.fs
    if args.ensemble == "NVT":
        dyn = Langevin(atoms, timestep=dt_ase, temperature_K=args.temp,
                       friction=args.friction / units.fs, rng=np.random.default_rng(args.seed))
    else:
        dyn = NPTBerendsen(atoms, timestep=dt_ase, temperature_K=args.temp,
                           pressure_au=args.pressure * units.bar,
                           taut=args.taut_fs * units.fs, taup=args.taup_fs * units.fs,
                           compressibility_au=4.5e-5 / units.bar)

    nsteps = max(1, int(round(args.duration_ps * 1000.0 / args.dt)))
    dump_n = max(1, int(round(args.dump_ps * 1000.0 / args.dt)))
    log_n = max(1, int(args.log_interval))

    traj_path = os.path.join(args.outdir, "prod_traj.extxyz")
    csv_path = os.path.join(args.outdir, "prod_timeseries.csv")
    if os.path.exists(traj_path):
        os.remove(traj_path)

    ts_cols = ["step", "cycle", "ensemble", "t_ps", "dt_fs", "L_A", "V_A3", "T_K", "T_target_K",
               "rho_gcm3", "E_model_eV", "E_bias_eV", "P_bar", "P_target_bar"]
    csv_fh = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_fh)
    csv_writer.writerow(ts_cols)

    t_wall0 = time.time()
    n_dumped = [0]

    def _dump_frame(k: int):
        t_ps = k * args.dt * 1e-3
        E = float(atoms.get_potential_energy())
        E_b = float(getattr(atoms.calc, "last_bias_E", 0.0)) if isinstance(atoms.calc, accel.BondGuard) else 0.0
        T = float(atoms.get_temperature())
        snap = atoms.copy()
        snap.set_constraint()
        # Reset info dict to clean string keys only (avoids ASE extxyz crash on legacy int keys like `1=T`)
        snap.info = {
            "t_ps": round(t_ps, 6),
            "energy": round(E - E_b, 6),
            "T_K": round(T, 3),
        }
        write(traj_path, snap, format="extxyz", append=(n_dumped[0] > 0))
        n_dumped[0] += 1

    def observer():
        k = dyn.nsteps
        if k > 0 and (k % dump_n == 0 or k == nsteps):
            _dump_frame(k)
        if k % log_n == 0 or k == nsteps:
            t_ps = k * args.dt * 1e-3
            E = float(atoms.get_potential_energy())
            E_b = float(getattr(atoms.calc, "last_bias_E", 0.0)) if isinstance(atoms.calc, accel.BondGuard) else 0.0
            T = float(atoms.get_temperature())
            V = float(atoms.get_volume())
            rho = float(np.sum(atoms.get_masses()) / V * 1.66054)
            P = None
            if args.ensemble == "NPT":
                s = atoms.get_stress(include_ideal_gas=True)
                P = float(-np.mean(s[:3]) / units.bar)
            csv_writer.writerow([
                22, 8, args.ensemble, round(t_ps, 6), args.dt,
                round(float(atoms.cell.lengths()[0]), 4), round(V, 3),
                round(T, 3), args.temp, round(rho, 5),
                round(E - E_b, 5), round(E_b, 7),
                None if P is None else round(P, 2),
                None if args.ensemble == "NVT" else args.pressure,
            ])
            csv_fh.flush()
            sps = k / max(time.time() - t_wall0, 1e-9)
            log.info("[prod] k=%d/%d (%.1f%%) | t=%.2f ps | T=%.1f K | ρ=%.4f | E=%.2f eV | frames=%d | %.1f st/s",
                     k, nsteps, 100.0 * k / nsteps, t_ps, T, rho, E - E_b, n_dumped[0], sps)

    obs_interval = max(1, math.gcd(dump_n, log_n))
    _dump_frame(0)
    dyn.attach(observer, interval=obs_interval)
    try:
        dyn.run(nsteps)
    finally:
        csv_fh.close()

    # 写出最后一帧独立快照 .xyz 文件
    final_xyz_path = os.path.join(args.outdir, "final_prod.xyz")
    E_f = float(atoms.get_potential_energy())
    E_bf = float(getattr(atoms.calc, "last_bias_E", 0.0)) if isinstance(atoms.calc, accel.BondGuard) else 0.0
    T_f = float(atoms.get_temperature())
    final_snap = atoms.copy()
    final_snap.set_constraint()
    final_snap.info = {
        "t_ps": round(dyn.nsteps * args.dt * 1e-3, 6),
        "energy": round(E_f - E_bf, 6),
        "T_K": round(T_f, 3),
    }
    write(final_xyz_path, final_snap, format="extxyz")

    log.info("[prod] 完成! 轨迹: %s (%d 帧) | 末帧快照: %s | 热力学日志: %s",
             traj_path, n_dumped[0], final_xyz_path, csv_path)
    log.info("[prod] 下一步直接运行: python analyze_md.py --traj %s --timeseries %s --outdir %s/analysis",
             traj_path, csv_path, args.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
