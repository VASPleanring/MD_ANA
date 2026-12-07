#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end verification & demo using PSfinal_equilibrated.xyz.

Generates a synthetic multi-frame trajectory (with realistic Mn/Li diffusion & ligand
exchange) and a mock equil21_fast.py timeseries.csv in a temporary directory, then
runs the full `analyze_md.py` pipeline to verify every analysis module and plot.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from md_ana.io import load_extxyz  # noqa: E402


def write_synthetic_extxyz(base_traj, out_path: str, n_frames: int = 80, dt_ps: float = 1.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    species = base_traj.species
    pos = base_traj.positions[0].copy()
    cell0 = base_traj.cells[0].copy()
    L = float(cell0[0, 0])

    idx_li = np.where(species == "Li")[0]
    idx_mn = np.where(species == "Mn")[0]
    idx_na = np.where(species == "Na")[0]

    with open(out_path, "w", encoding="utf-8") as f:
        for t in range(n_frames):
            # Mild NPT box fluctuation (~0.2%)
            scale = 1.0 + 0.002 * np.sin(2.0 * np.pi * t / max(1, n_frames))
            cell = cell0 * scale
            lat_str = " ".join(f"{x:.8f}" for x in cell.ravel())
            energy = -8420.0 - 15.0 * (1.0 - np.exp(-t / 15.0)) + rng.normal(0.0, 1.2)
            f.write(f"{len(species)}\n")
            f.write(
                f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3 '
                f'time_ps={t * dt_ps:.3f} energy={energy:.5f} pbc="T T T"\n'
            )
            wrapped = np.mod(pos, L * scale)
            for sp, xyz in zip(species, wrapped):
                f.write(f"{sp:2s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}\n")

            # Advance positions: Li diffuses faster than Mn; polymer/anions rattle locally
            pos += rng.normal(0.0, 0.08, size=pos.shape)
            pos[idx_li] += rng.normal(0.0, 0.35, size=(len(idx_li), 3))
            pos[idx_mn] += rng.normal(0.0, 0.14, size=(len(idx_mn), 3))
            pos[idx_na] += rng.normal(0.0, 0.22, size=(len(idx_na), 3))


def write_synthetic_timeseries(out_path: str, n_points: int = 120, seed: int = 7):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 120.0, n_points)
    step = np.where(t < 40.0, 20, 21)
    ens = np.where(step == 20, "NVT", "NPT")
    T_target = np.where(step == 20, 300.0, 298.0)
    T = T_target + rng.normal(0.0, 4.5, size=n_points)
    rho = 1.32 + 0.04 * (1.0 - np.exp(-t / 25.0)) + rng.normal(0.0, 0.005, size=n_points)
    E = -8420.0 - 18.0 * (1.0 - np.exp(-t / 20.0)) + rng.normal(0.0, 1.5, size=n_points)
    P = np.where(step == 21, 1.01325 + rng.normal(0.0, 120.0, size=n_points), np.nan)
    df = pd.DataFrame({
        "step": step,
        "cycle": 7,
        "ensemble": ens,
        "t_ps": t,
        "dt_fs": 1.0,
        "L_A": 26.2357 + rng.normal(0.0, 0.04, size=n_points),
        "V_A3": (26.2357 ** 3) + rng.normal(0.0, 80.0, size=n_points),
        "T_K": T,
        "T_target_K": T_target,
        "rho_gcm3": rho,
        "E_model_eV": E,
        "E_bias_eV": np.abs(rng.normal(0.0, 1e-4, size=n_points)),
        "P_bar": P,
        "P_target_bar": np.where(step == 21, 1.01325, np.nan),
        "bond_max_ratio": 0.92 + rng.normal(0.0, 0.01, size=n_points),
    })
    df.to_csv(out_path, index=False)


def main():
    xyz_in = os.path.join(REPO_ROOT, "PSfinal_equilibrated.xyz")
    base = load_extxyz(xyz_in)
    with tempfile.TemporaryDirectory(prefix="md_ana_demo_") as tmp:
        # 1. Single-frame check on PSfinal_equilibrated.xyz
        out_single = os.path.join(tmp, "out_single")
        cmd1 = [sys.executable, os.path.join(REPO_ROOT, "analyze_md.py"), "--traj", xyz_in, "--outdir", out_single]
        subprocess.run(cmd1, check=True)
        assert os.path.isfile(os.path.join(out_single, "analysis_report.md"))
        assert os.path.isfile(os.path.join(out_single, "figures", "03_rdf_cn.png"))

        # 2. Multi-frame synthetic trajectory + timeseries.csv check
        syn_xyz = os.path.join(tmp, "synthetic_prod.xyz")
        syn_csv = os.path.join(tmp, "timeseries.csv")
        out_multi = os.path.join(tmp, "out_multi")
        write_synthetic_extxyz(base, syn_xyz, n_frames=80, dt_ps=1.0)
        write_synthetic_timeseries(syn_csv, n_points=120)
        cmd2 = [
            sys.executable,
            os.path.join(REPO_ROOT, "analyze_md.py"),
            "--traj", syn_xyz,
            "--timeseries", syn_csv,
            "--outdir", out_multi,
            "--dt-frame-ps", "1.0",
        ]
        subprocess.run(cmd2, check=True)
        for expected in (
            "analysis_report.md",
            "summary.json",
            os.path.join("figures", "01_energy_evolution.png"),
            os.path.join("figures", "02_msd_diffusion.png"),
            os.path.join("figures", "03_rdf_cn.png"),
            os.path.join("figures", "03b_rdf_time_evolution.png"),
            os.path.join("figures", "04_residence_solvation.png"),
            os.path.join("tables", "msd_curves.csv"),
            os.path.join("tables", "rdf_curves.csv"),
            os.path.join("tables", "residence_acf.csv"),
        ):
            p = os.path.join(out_multi, expected)
            assert os.path.isfile(p), f"Missing expected output: {p}"

        print("\n=== Synthetic Multi-Frame Report Preview ===")
        with open(os.path.join(out_multi, "analysis_report.md"), encoding="utf-8") as fh:
            print(fh.read())
        print("[OK] All end-to-end checks passed!")


if __name__ == "__main__":
    main()
