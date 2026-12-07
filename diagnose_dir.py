#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""diagnose_dir.py — 导出轨迹目录与输出文件的诊断文本 (diagnostic_feedback.txt) 便于排查与反馈。

用法:
  python diagnose_dir.py /home03/alywin/CMC_XYZ_build/21step_fast_base_ADD01/21step_out
  python diagnose_dir.py /path/to/21step_out --out diagnostic_feedback.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def _count_extxyz_frames(path: str) -> int:
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            hdr = f.readline()
            if not hdr:
                break
            hdr = hdr.strip()
            if not hdr:
                continue
            try:
                nat = int(hdr)
            except ValueError:
                break
            f.readline()  # comment
            for _ in range(nat):
                f.readline()
            n += 1
    return n


def _count_ase_frames(path: str) -> str:
    try:
        from ase.io.trajectory import Trajectory as ASETraj
        tr = ASETraj(path, mode="r")
        n = len(tr)
        tr.close()
        return str(n)
    except Exception as e:
        return f"err({type(e).__name__})"


def diagnose(target_dir: str) -> str:
    lines = [
        "=== MD_ANA Directory Diagnostic Report ===",
        f"Target: {os.path.abspath(target_dir)}",
        f"Exists: {os.path.exists(target_dir)} | IsDir: {os.path.isdir(target_dir)}",
        "",
    ]
    if not os.path.isdir(target_dir):
        return "\n".join(lines)

    entries = sorted(os.listdir(target_dir))
    lines.append(f"Total files/dirs: {len(entries)}")
    lines.append("")
    lines.append("--- Trajectory & Log Files ---")
    for name in entries:
        p = os.path.join(target_dir, name)
        if not os.path.isfile(p):
            continue
        size_kb = os.path.getsize(p) / 1024.0
        ext = os.path.splitext(name)[1].lower()
        extra = ""
        if ext in (".xyz", ".extxyz"):
            extra = f" | frames={_count_extxyz_frames(p)}"
        elif ext == ".traj":
            extra = f" | frames={_count_ase_frames(p)}"
        elif ext == ".csv":
            try:
                df = pd.read_csv(p)
                t_col = "t_ps" if "t_ps" in df.columns else None
                t_info = f", t={df[t_col].min():.2f}..{df[t_col].max():.2f} ps" if t_col and len(df) else ""
                extra = f" | rows={len(df)}, cols={list(df.columns)}{t_info}"
            except Exception as e:
                extra = f" | csv_err={e}"
        elif name == "run_meta.json":
            try:
                with open(p, encoding="utf-8") as fh:
                    meta = json.load(fh)
                extra = f" | n_atoms={meta.get('n_atoms')}, dt_fs={meta.get('dt_fs')}, total_ps={meta.get('total_ps')}, post_npt_ps={meta.get('post_npt_ps')}"
            except Exception as e:
                extra = f" | json_err={e}"
        lines.append(f"  {name:32s} {size_kb:10.1f} KB{extra}")

    lines.append("")
    lines.append("--- Recommendations ---")
    traj_files = [f for f in entries if f.endswith((".xyz", ".extxyz", ".traj"))]
    has_prod = any("prod" in f.lower() for f in traj_files)
    has_steps = any(f.startswith("step_") for f in traj_files)
    if not has_prod:
        lines.append("  * No multi-frame production trajectory (*prod*.xyz/.traj) detected.")
        lines.append("  * final_equilibrated.traj/xyz only contains 1 snapshot, so MSD & residence C(t) cannot be computed from it.")
        if has_steps:
            lines.append("  * Passing the directory itself (`--traj <this_dir>`) loads step_00..step_21 (22 frames across equilibration stages).")
        lines.append("  * For true equilibrium MSD & residence time at 298 K / 1 atm, run `run_prod_md.py` starting from final_equilibrated.traj.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="检查 MD 输出目录并导出诊断文本文件")
    p.add_argument("target_dir", help="21step_out 或成品 MD 输出目录")
    p.add_argument("--out", default="diagnostic_feedback.txt", help="导出的诊断文本路径")
    args = p.parse_args(argv)
    txt = diagnose(args.target_dir)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(txt)
    print(f"[diagnose_dir] Saved to: {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
