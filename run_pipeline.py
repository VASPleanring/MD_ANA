#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_pipeline.py — 基于全局 config.yaml 的一键全流程调度器。

支持顺序执行或按需单步执行以下 5 个阶段:
  1. equil          : equil21_fast.py (21 步压缩/解压缩平衡)
  2. prod           : run_prod_md.py  (零场平衡态成品 MD)
  3. analyze_prod   : analyze_md.py   (零场成品后处理与绘图)
  4. efield         : run_efield_md.py (外加恒定电场 NEMD)
  5. analyze_efield : analyze_md.py   (电场漂移/迁移率与配位后处理)

最常用用法:
  python run_pipeline.py -c config.yaml
  python run_pipeline.py -c config.yaml --only efield,analyze_efield
  python run_pipeline.py -c config.yaml --dry-run
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError as exc:
    raise SystemExit("缺少 PyYAML，请先安装: pip install pyyaml") from exc

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ALL_STAGES = ("equil", "prod", "analyze_prod", "efield", "analyze_efield")


def _abs_path(work_dir: str, p: str) -> str:
    if os.path.isabs(p):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(work_dir, p))


def _resolve_python(cfg_python: Optional[str]) -> str:
    if cfg_python and os.path.isfile(cfg_python) and os.access(cfg_python, os.X_OK):
        return cfg_python
    return sys.executable or shutil.which("python3") or shutil.which("python") or "python3"


def _build_env(python_bin: str) -> Dict[str, str]:
    env = os.environ.copy()
    try:
        sp = subprocess.check_output(
            [python_bin, "-c", "import site; print(site.getsitepackages()[0])"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        if sp:
            extra = f"{sp}/nvidia/cublas/lib:{sp}/cuequivariance_ops/lib"
            old = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{extra}:{old}" if old else extra
    except Exception:
        pass
    return env


def _build_analyze_cmd(
    python_bin: str,
    traj_path: str,
    ts_path: Optional[str],
    outdir: str,
    temp_K: float,
    ana: Dict[str, Any],
    clusters_cfg: Optional[Dict[str, Any]] = None,
) -> List[str]:
    cmd = [
        python_bin, "-u", os.path.join(SCRIPT_DIR, "analyze_md.py"),
        "--traj", traj_path,
        "--outdir", outdir,
        "--species", str(ana.get("species", "Mn,Li,Na")),
        "--coord-centers", str(ana.get("coord_centers", "Mn,Li")),
        "--chelator-element", str(ana.get("chelator_element", "N")),
        "--chelator-cutoff", str(ana.get("chelator_cutoff", 2.80)),
        "--residence-pairs", str(ana.get("residence_pairs", "Mn-O,Mn-F,Mn-N,Li-O,Li-F,Li-N")),
        "--r-max", str(ana.get("r_max", 10.0)),
        "--dr", str(ana.get("dr", 0.05)),
        "--equil-skip-frac", str(ana.get("equil_skip_frac", 0.0)),
        "--fit-min-lag-frac", str(ana.get("fit_min_lag_frac", 0.10)),
        "--fit-max-lag-frac", str(ana.get("fit_max_lag_frac", 0.50)),
        "--plot-max-lag-frac", str(ana.get("plot_max_lag_frac", 0.50)),
        "--max-lag-frac", str(ana.get("max_lag_frac", 0.50)),
        "--efield-skip-frac", str(ana.get("efield_skip_frac", 0.10)),
        "--temperature", str(temp_K),
        "--grace-frames", str(ana.get("grace_frames", 1)),
        "--time-blocks", str(ana.get("time_blocks", 4)),
        "--msd-windows", str(ana.get("msd_windows", 5)),
    ]
    if ts_path:
        cmd += ["--timeseries", ts_path]
    if ana.get("rdf_pairs"):
        cmd += ["--rdf-pairs", str(ana["rdf_pairs"])]
    if ana.get("cutoffs"):
        cmd += ["--cutoffs", str(ana["cutoffs"])]
    if ana.get("remove_com", True) is False:
        cmd.append("--no-remove-com")
    cc = clusters_cfg or {}
    if cc.get("enabled", True):
        elems = cc.get("elements", {"Mn": 5.0, "Li": 5.0}) or {}
        if isinstance(elems, dict) and elems:
            spec = ",".join(f"{k}:{v}" for k, v in elems.items())
        elif isinstance(elems, str):
            spec = elems
        else:
            spec = "none"
        cmd += [
            "--extract-clusters", spec,
            "--cluster-frames", str(cc.get("frames", "last")),
            "--cluster-whole-mol-max", str(cc.get("whole_small_mol_max_atoms", 30)),
        ]
    else:
        cmd += ["--extract-clusters", "none"]
    return cmd


def build_stage_commands(cfg: Dict[str, Any], gpu_override: Optional[str] = None) -> Dict[str, Any]:
    """根据配置字典构建各阶段命令行与关键路径，便于执行与单元测试。"""
    paths = cfg.get("paths", {})
    rt = cfg.get("runtime", {})
    d3 = rt.get("d3", {})
    stages_cfg = cfg.get("stages", {})
    eq = cfg.get("equil", {})
    pr = cfg.get("prod", {})
    ef = cfg.get("efield", {})
    ana = cfg.get("analyze", {})
    clusters_cfg = cfg.get("local_clusters", {})

    work_dir_raw = str(paths.get("work_dir", "."))
    work_dir = os.path.abspath(work_dir_raw)

    input_abs = _abs_path(work_dir, str(paths.get("input_xyz", "packed_dense_22A.xyz")))
    equil_dir = _abs_path(work_dir, str(paths.get("equil_outdir", "21step_out")))
    prod_dir = _abs_path(work_dir, str(paths.get("prod_outdir", "prod_nvt_500ps")))
    efield_dir = _abs_path(work_dir, str(paths.get("efield_outdir", "efield_1V_500ps")))

    console_raw = str(paths.get("console_log", "") or "").strip()
    default_log = os.path.join(equil_dir, "console.log") if bool(stages_cfg.get("equil", True)) else os.path.join(work_dir, "pipeline.log")
    console_log = _abs_path(work_dir, console_raw) if console_raw else default_log

    python_bin = _resolve_python(rt.get("python_bin"))
    gpu = str(gpu_override if gpu_override is not None else rt.get("gpu", "0"))
    threads = str(rt.get("threads", 4))
    model = str(rt.get("model", "/home03/alywin/model/mace-mh-0.model"))
    head = str(rt.get("head", "omat_pbe"))
    dtype = str(rt.get("dtype", "float32"))
    engine = str(rt.get("engine", "fast"))
    skin = str(rt.get("skin", 0.5))
    d3_mode = str(d3.get("mode", "auto"))
    d3_cut = str(d3.get("cutoff", 15.0))
    d3_smooth = str(d3.get("smooth", 2.0))
    d3_skin = str(d3.get("skin", 1.0))

    # Stage 1: equil21_fast.py
    cmd_equil = [
        python_bin, "-u", os.path.join(SCRIPT_DIR, "equil21_fast.py"),
        "--input", input_abs,
        "--model", model,
        "--head", head,
        "--outdir", equil_dir,
        "--gpu", gpu,
        "--threads", threads,
        "--d3", d3_mode,
        "--d3-cutoff", d3_cut,
        "--d3-smooth", d3_smooth,
        "--d3-skin", d3_skin,
        "--scale", str(eq.get("scale", 1.0)),
        "--last-npt-ps", str(eq.get("last_npt_ps", 800)),
        "--prod-npt-ps", str(eq.get("prod_npt_ps", 0)),
        "--prod-ps", str(eq.get("prod_ps", 0)),
    ]
    prod_temps = eq.get("prod_temps", [298])
    if isinstance(prod_temps, (int, float, str)):
        prod_temps = [prod_temps]
    cmd_equil += ["--prod-temps"] + [str(t) for t in prod_temps]
    if rt.get("fast_preset", True):
        cmd_equil.append("--fast-preset")

    # Stage 2: run_prod_md.py
    pr_d3 = str(pr.get("d3") or d3_mode)
    prod_in_cfg = str(pr.get("input_from", "auto")).strip()
    cmd_prod = [
        python_bin, "-u", os.path.join(SCRIPT_DIR, "run_prod_md.py"),
        "--outdir", prod_dir,
        "--model", model,
        "--head", head,
        "--dtype", dtype,
        "--engine", engine,
        "--skin", skin,
        "--ensemble", str(pr.get("ensemble", "NVT")),
        "--temp", str(pr.get("temp", 298.0)),
        "--pressure", str(pr.get("pressure", 1.01325)),
        "--duration-ps", str(pr.get("duration_ps", 500.0)),
        "--dt", str(pr.get("dt", 1.0)),
        "--dump-ps", str(pr.get("dump_ps", 0.5)),
        "--log-interval", str(pr.get("log_interval", 200)),
        "--friction", str(pr.get("friction", 0.01)),
        "--d3", pr_d3,
        "--d3-cutoff", d3_cut,
        "--d3-smooth", d3_smooth,
        "--d3-skin", d3_skin,
        "--gpu", gpu,
        "--threads", threads,
        "--seed", str(pr.get("seed", 1234)),
    ]
    if pr.get("no_bonds", False):
        cmd_prod.append("--no-bonds")
    if prod_in_cfg == "auto":
        if bool(stages_cfg.get("equil", True)):
            cmd_prod += ["--equil-dir", equil_dir]
        else:
            cmd_prod += ["--input", input_abs]
    elif prod_in_cfg == "equil":
        cmd_prod += ["--equil-dir", equil_dir]
    else:
        cmd_prod += ["--input", _abs_path(work_dir, prod_in_cfg)]
    if pr.get("reinit_vel", False):
        cmd_prod.append("--reinit-vel")

    # Stage 3: analyze_md.py (prod)
    cmd_analyze_prod = _build_analyze_cmd(
        python_bin=python_bin,
        traj_path=os.path.join(prod_dir, "prod_traj.extxyz"),
        ts_path=os.path.join(prod_dir, "prod_timeseries.csv"),
        outdir=os.path.join(prod_dir, "analysis"),
        temp_K=float(pr.get("temp", 298.0)),
        ana=ana,
        clusters_cfg=clusters_cfg,
    )

    # Stage 4: run_efield_md.py
    ef_d3 = str(ef.get("d3") or d3_mode)
    ef_in = str(ef.get("input_from", "auto")).strip()
    cmd_efield = [
        python_bin, "-u", os.path.join(SCRIPT_DIR, "run_efield_md.py"),
        "--outdir", efield_dir,
        "--model", model,
        "--head", head,
        "--dtype", dtype,
        "--engine", engine,
        "--skin", skin,
        f"--axis={ef.get('axis', '-z')}",
        "--ramp-ps", str(ef.get("ramp_ps", 20.0)),
        "--charge-mode", str(ef.get("charge_mode", "neutral")),
        "--charges", str(ef.get("charges", "Li:1,Na:1,Mn:2")),
        "--charge-scale", str(ef.get("charge_scale", 1.0)),
        "--ensemble", str(ef.get("ensemble", "NVT")),
        "--temp", str(ef.get("temp", 298.0)),
        "--pressure", str(ef.get("pressure", 1.01325)),
        "--duration-ps", str(ef.get("duration_ps", 500.0)),
        "--dt", str(ef.get("dt", 1.0)),
        "--dump-ps", str(ef.get("dump_ps", 0.5)),
        "--log-interval", str(ef.get("log_interval", 200)),
        "--friction", str(ef.get("friction", 0.002)),
        "--d3", ef_d3,
        "--d3-cutoff", d3_cut,
        "--d3-smooth", d3_smooth,
        "--d3-skin", d3_skin,
        "--gpu", gpu,
        "--threads", threads,
        "--seed", str(ef.get("seed", 1234)),
    ]
    if ef_in == "auto":
        if bool(stages_cfg.get("equil", True)):
            cmd_efield += ["--equil-dir", equil_dir]
        else:
            cmd_efield += ["--input", input_abs]
    elif ef_in == "equil":
        cmd_efield += ["--equil-dir", equil_dir]
    elif ef_in == "prod":
        cmd_efield += ["--input", os.path.join(prod_dir, "prod_traj.extxyz")]
    else:
        cmd_efield += ["--input", _abs_path(work_dir, ef_in)]

    if ef.get("efield_V_per_A") is not None:
        cmd_efield += ["--efield", str(ef["efield_V_per_A"])]
    else:
        cmd_efield += ["--voltage-V", str(ef.get("voltage_V", 1.0))]
    if ef.get("no_bonds", False):
        cmd_efield.append("--no-bonds")
    if ef.get("reinit_vel", False):
        cmd_efield.append("--reinit-vel")

    # Stage 5: analyze_md.py (efield)
    cmd_analyze_efield = _build_analyze_cmd(
        python_bin=python_bin,
        traj_path=os.path.join(efield_dir, "efield_traj.extxyz"),
        ts_path=os.path.join(efield_dir, "efield_timeseries.csv"),
        outdir=os.path.join(efield_dir, "analysis"),
        temp_K=float(ef.get("temp", 298.0)),
        ana=ana,
        clusters_cfg=clusters_cfg,
    )

    enabled = {
        "equil": bool(stages_cfg.get("equil", True)),
        "prod": bool(stages_cfg.get("prod", True)),
        "analyze_prod": bool(stages_cfg.get("analyze_prod", True)),
        "efield": bool(stages_cfg.get("efield", False)),
        "analyze_efield": bool(stages_cfg.get("analyze_efield", True)) and bool(stages_cfg.get("efield", False)),
    }

    return {
        "work_dir": work_dir,
        "python_bin": python_bin,
        "console_log": console_log,
        "equil_dir": equil_dir,
        "prod_dir": prod_dir,
        "efield_dir": efield_dir,
        "background": bool(rt.get("background", True)),
        "enabled": enabled,
        "commands": {
            "equil": cmd_equil,
            "prod": cmd_prod,
            "analyze_prod": cmd_analyze_prod,
            "efield": cmd_efield,
            "analyze_efield": cmd_analyze_efield,
        },
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="基于全局 config.yaml 的 MD_ANA 一键全流程调度器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-c", "--config", default=os.path.join(SCRIPT_DIR, "config.yaml"), help="全局 YAML 配置文件路径")
    p.add_argument("--only", default=None,
                   help="仅执行指定阶段 (逗号分隔: equil,prod,analyze_prod,efield,analyze_efield)，忽略 YAML 中的 stages 开关")
    p.add_argument("--gpu", default=None, help="临时覆盖配置文件中的 GPU 编号")
    p.add_argument("--fg", action="store_true", help="强制前台运行 (覆盖 runtime.background)")
    p.add_argument("--bg", action="store_true", help="强制后台运行 (覆盖 runtime.background)")
    p.add_argument("--dry-run", action="store_true", help="仅打印将要执行的命令，不实际运行")
    p.add_argument("--_daemon", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not os.path.isfile(args.config):
        raise SystemExit(f"找不到配置文件: {args.config}")

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    plan = build_stage_commands(cfg, gpu_override=args.gpu)

    if args.only:
        req = [s.strip() for s in args.only.split(",") if s.strip()]
        bad = [s for s in req if s not in ALL_STAGES]
        if bad:
            raise SystemExit(f"未知阶段名称 {bad}，可选: {', '.join(ALL_STAGES)}")
        selected = req
    else:
        selected = [s for s in ALL_STAGES if plan["enabled"][s]]

    if not selected:
        print("[pipeline] 未启用任何阶段 (请检查 config.yaml 中的 stages 开关或使用 --only)。")
        return 0

    run_bg = plan["background"]
    if args.fg:
        run_bg = False
    elif args.bg:
        run_bg = True

    if not args.dry_run:
        os.makedirs(plan["work_dir"], exist_ok=True)
        if "equil" in selected:
            os.makedirs(plan["equil_dir"], exist_ok=True)
        os.makedirs(os.path.dirname(plan["console_log"]), exist_ok=True)

    print("=" * 74)
    print(f"配置文件   : {os.path.abspath(args.config)}")
    print(f"工作目录   : {plan['work_dir']}")
    print(f"计划阶段   : {' -> '.join(selected)}")
    print(f"控制台日志 : {plan['console_log']}")
    print("=" * 74)

    if args.dry_run:
        for idx, st in enumerate(selected, 1):
            print(f"\n[Dry-Run {idx}/{len(selected)} | {st}]")
            print("  " + " ".join(shlex.quote(x) for x in plan["commands"][st]))
        return 0

    # 后台模式: 启动自身子进程 (带 --_daemon) 并立即返回 PID
    if run_bg and not args._daemon:
        relaunch = [sys.executable, os.path.abspath(__file__), "-c", os.path.abspath(args.config), "--_daemon", "--fg"]
        if args.only:
            relaunch += ["--only", args.only]
        if args.gpu is not None:
            relaunch += ["--gpu", args.gpu]
        with open(plan["console_log"], "w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                relaunch,
                cwd=plan["work_dir"],
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        pid_dir = plan["equil_dir"] if "equil" in selected else plan["work_dir"]
        pid_file = os.path.join(pid_dir, "run.pid")
        with open(pid_file, "w", encoding="utf-8") as fh:
            fh.write(f"{proc.pid}\n")
        print(f"[已后台启动] PID={proc.pid} (已保存至 {pid_file})")
        print(f"查看日志: tail -f {plan['console_log']}")
        print(f"安全停止: kill -TERM {proc.pid}")
        return 0

    # 前台顺序执行各阶段
    env = _build_env(plan["python_bin"])
    for idx, st in enumerate(selected, 1):
        cmd = plan["commands"][st]
        print(f"\n>>> [Stage {idx}/{len(selected)} | {st}] 启动:")
        print("    " + " ".join(shlex.quote(x) for x in cmd), flush=True)
        res = subprocess.run(cmd, cwd=plan["work_dir"], env=env)
        if res.returncode != 0:
            print(f"[pipeline] 阶段 {st} 失败 (exit code {res.returncode})，流程终止。", file=sys.stderr, flush=True)
            return res.returncode

    print("\n>>> [pipeline] 全部选定阶段执行完成!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
