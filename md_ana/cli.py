"""Command-line interface and report generator for md_ana."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .energy import analyze_energy_evolution
from .io import load_equil21_logs, load_trajectory, unwrap_positions
from .msd import analyze_msd_diffusion
from .plotting import (
    plot_energy_evolution,
    plot_msd_diffusion,
    plot_rdf_and_evolution,
    plot_residence_and_solvation,
)
from .rdf import DEFAULT_RDF_PAIRS, analyze_rdf
from .residence import analyze_residence_and_solvation


def _parse_pairs(spec: Optional[str], default: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    if not spec:
        return list(default)
    out = []
    for item in spec.split(","):
        item = item.strip()
        if "-" in item:
            a, b = item.split("-", 1)
            out.append((a.strip(), b.strip()))
    return out


def _parse_cutoffs(spec: Optional[str]) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    if not spec:
        return out
    for item in spec.split(","):
        if ":" in item and "-" in item:
            pair_str, val_str = item.split(":", 1)
            a, b = pair_str.split("-", 1)
            out[(a.strip(), b.strip())] = float(val_str.strip())
    return out


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items() if not isinstance(v, (np.ndarray, pd.DataFrame))}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _format_tau_md(fit: Dict[str, object]) -> str:
    status = fit.get("status", "")
    tau_m = fit.get("tau_mean_ps", float("nan"))
    c_end = fit.get("c_end", float("nan"))
    t_lb = fit.get("tau_lower_bound_ps", float("nan"))
    if status == "fitted" and np.isfinite(tau_m):
        return f"{tau_m:.2f}"
    if status == "locked" and np.isfinite(t_lb):
        return f"> {t_lb:.0f} (C={c_end:.3f})"
    if status == "slow_decay" and np.isfinite(t_lb):
        return f"≫ {t_lb:.0f} (C={c_end:.3f})"
    return "N/A"


def _write_csv_tables(outdir: str, energy_res: Dict, msd_res: Dict, rdf_res: Dict, res_data: Dict) -> List[str]:
    csv_dir = os.path.join(outdir, "tables")
    os.makedirs(csv_dir, exist_ok=True)
    written = []

    if energy_res.get("available"):
        p = os.path.join(csv_dir, "energy_timeseries.csv")
        energy_res["dataframe"].to_csv(p, index=False)
        written.append(p)

    if msd_res.get("available") and msd_res.get("species"):
        df_msd = pd.DataFrame({"lag_ps": msd_res["lags_ps"]})
        for sp, data in msd_res["species"].items():
            df_msd[f"MSD_{sp}_A2"] = data["msd_total_A2"]
            df_msd[f"MSD_{sp}_std_A2"] = data["msd_std_A2"]
        p = os.path.join(csv_dir, "msd_curves.csv")
        df_msd.to_csv(p, index=False)
        written.append(p)

    if rdf_res.get("available") and rdf_res.get("pairs"):
        first = next(iter(rdf_res["pairs"].values()))
        df_rdf = pd.DataFrame({"r_A": first["r_A"]})
        for pname, pdata in rdf_res["pairs"].items():
            if len(pdata["r_A"]) == len(df_rdf):
                df_rdf[f"g_{pname}"] = pdata["g_r"]
                df_rdf[f"CN_{pname}"] = pdata["cn_r"]
        p = os.path.join(csv_dir, "rdf_curves.csv")
        df_rdf.to_csv(p, index=False)
        written.append(p)

    if res_data.get("available") and res_data.get("pairs"):
        first = next(iter(res_data["pairs"].values()))
        df_cn = pd.DataFrame({"t_ps": first["times_ps"]})
        for pname, pdata in res_data["pairs"].items():
            df_cn[f"CN_{pname}"] = pdata["cn_t"]
        p = os.path.join(csv_dir, "cn_evolution.csv")
        df_cn.to_csv(p, index=False)
        written.append(p)

        if len(first["C_intermittent"]) > 0:
            df_acf = pd.DataFrame({"lag_ps": first["lags_ps"]})
            for pname, pdata in res_data["pairs"].items():
                if len(pdata["C_intermittent"]) == len(df_acf):
                    df_acf[f"CI_{pname}"] = pdata["C_intermittent"]
                    df_acf[f"CC_{pname}"] = pdata["C_continuous"]
            p2 = os.path.join(csv_dir, "residence_acf.csv")
            df_acf.to_csv(p2, index=False)
            written.append(p2)

    return written


def _write_markdown_report(
    outdir: str,
    traj_info: Dict,
    energy_res: Dict,
    msd_res: Dict,
    rdf_res: Dict,
    res_data: Dict,
    figures: List[str],
) -> str:
    lines: List[str] = [
        "# MD 后处理与时间演化分析报告",
        "",
        "## 1. 轨迹与体系概览",
        f"- 轨迹来源: `{traj_info.get('source', 'N/A')}`",
        f"- 帧数: **{traj_info.get('n_frames', 0)}** | 原子数: **{traj_info.get('n_atoms', 0)}** | 时间跨度: **{traj_info.get('t_start_ps', 0):.2f} – {traj_info.get('t_end_ps', 0):.2f} ps** (Δt ≈ {traj_info.get('dt_ps', 0):.3f} ps)",
        f"- 元素组成: `{traj_info.get('composition', {})}`",
        "",
    ]

    # 2. Energy
    lines.append("## 2. 能量与热力学演化")
    if energy_res.get("available"):
        es = energy_res["summary"]
        lines.append(f"- 数据源: `{es['source']}` ({es['n_points']} 个采样点, 尾部 {int(es['tail_frac']*100)}% 统计)")
        lines.append("")
        lines.append("| 物理量 | 尾部均值 | 尾部标准差 | 线性漂移 (/ps) |")
        lines.append("|---|---:|---:|---:|")
        for k, v in es.get("tail_metrics", {}).items():
            lines.append(f"| `{k}` | {v['mean']:.5g} | {v['std']:.4g} | {v['drift_per_ps']:.3e} |")
    else:
        lines.append(f"- 未提供能量时序数据（{energy_res.get('reason', '')}）。")
    lines.append("")

    # 3. MSD & Diffusion
    lines.append("## 3. Mn / Li 均方位移 (MSD) 与扩散系数")
    if msd_res.get("available") and msd_res.get("species"):
        lines.append(f"- 可靠滞后时间窗口: **0 – {msd_res.get('max_lag_ps', 0):.1f} ps** (总轨迹的 {int(msd_res.get('max_lag_frac', 0.5)*100)}%，已截断尾部高噪声滞后)")
        lines.append("")
        lines.append("| 物种 | 原子数 | 传输机制 | RMSD (Å) | D (cm²/s) | ±误差 (cm²/s) | R² | 对数斜率 β | σ_NE (mS/cm) | α₂ 峰值 |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        any_non_diff = False
        for sp, d in msd_res["species"].items():
            f = d["fit"]
            regime = f.get("regime", "unknown")
            if not f.get("is_diffusive", False):
                any_non_diff = True
            a2max = d["ngp_vanhove"].get("alpha2_max", float("nan"))
            rmsd_val = f.get("rmsd_max_reliable_A", float("nan"))
            d_str = f"{f['D_cm2_per_s']:.3e}" if f.get("is_diffusive", False) else f"≤ {f['D_cm2_per_s']:.2e} (表观)"
            lines.append(
                f"| **{sp}** | {d['count']} | `{regime}` | {rmsd_val:.2f} | {d_str} | {f['D_err_cm2_per_s']:.2e} | "
                f"{f['r2']:.4f} | {f['beta_loglog']:.2f} | {d['sigma_NE_mS_cm']:.4f} | {a2max:.2f} |"
            )
        lines.append(f"\n- 估算总 Nernst-Einstein 离子电导率 ({msd_res['temperature_K']:.1f} K): **{msd_res['sigma_NE_total_mS_cm']:.4f} mS/cm**")
        if any_non_diff:
            lines.append("- **物理解读提示**: 当前温度/时长下部分或全部离子处于 `caged`（笼效应局域振动）或 `subdiffusive`（亚扩散）状态（β < 0.85 或 RMSD < 1 Å），尚未进入真正 Fickian 线性扩散区。表中 $D$ 仅作表观上限参考；如需定量室温扩散系数，建议提高采样温度（如 360–450 K）配合 Arrhenius 外推，或延长生产轨迹至纳秒级。")
    else:
        lines.append(f"- 跳过 MSD 分析（{msd_res.get('reason', '帧数不足')}）。")
    lines.append("")

    # 4. RDF
    lines.append("## 4. 径向分布函数 (RDF) 与配位数")
    if rdf_res.get("available") and rdf_res.get("pairs"):
        lines.append("| 原子对 | 第一峰 r_peak (Å) | g(r_peak) | 第一谷 r_min (Å) | 第一壳层配位数 CN |")
        lines.append("|---|---:|---:|---:|---:|")
        for pname, p in rdf_res["pairs"].items():
            lines.append(
                f"| **{pname}** | {p['r_peak_A']:.2f} | {p['g_peak']:.2f} | {p['r_min_A']:.2f} | {p['cn_at_rmin']:.2f} |"
            )
    lines.append("")

    # 5. Residence Time & Solvation
    lines.append("## 5. Mn / Li 停留时间与溶剂化壳层演化")
    if res_data.get("available") and res_data.get("pairs"):
        lines.append(f"- 可靠自相关滞后窗口: **0 – {res_data.get('max_lag_ps', 0):.1f} ps** (当窗口末端存活率 $C > 0.85$ 时标记为强配位锁定态 `> T_max`，避免 KWW 失真外推)")
        lines.append("")
        lines.append("| 配位对 | 截断半径 (Å) | 平均 CN | 间歇 ⟨τ_I⟩ (ps) | 连续 ⟨τ_C⟩ (ps) | 平均驻留时长 (ps) | 配体交换速率 (/ps) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for pname, p in res_data["pairs"].items():
            tau_i_str = _format_tau_md(p["fit_intermittent"])
            tau_c_str = _format_tau_md(p["fit_continuous"])
            lines.append(
                f"| **{pname}** | {p['cutoff_A']:.2f} | {p['cn_mean']:.2f} ± {p['cn_std']:.2f} | "
                f"{tau_i_str} | {tau_c_str} | "
                f"{p['dwell_stats']['mean_dwell_ps']:.2f} | {p['exchange_rate_per_ps']:.4f} |"
            )
        if res_data.get("speciation"):
            lines.append("\n### 溶剂化构型统计 (SSIP / CIP / AGG)")
            lines.append("| 中心离子 | 总配位数 (O+N+F) | SSIP (0 F) | CIP (1 F) | AGG (≥2 F) |")
            lines.append("|---|---:|---:|---:|---:|")
            for center, s in res_data["speciation"].items():
                lines.append(
                    f"| **{center}** | {s['total_cn_mean']:.2f} | {s['ssip_mean']*100:.1f}% | "
                    f"{s['cip_mean']*100:.1f}% | {s['agg_mean']*100:.1f}% |"
                )
    lines.append("")

    if figures:
        lines.append("## 6. 生成图表")
        for fig_path in figures:
            rel = os.path.basename(fig_path)
            lines.append(f"- `{rel}`")

    report_path = os.path.join(outdir, "analysis_report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return report_path


def _write_diagnostic_feedback(outdir: str, traj_arg: str, traj_info: Dict, msd_res: Dict, res_data: Dict, figures: List[str]) -> str:
    lines = [
        "=== MD_ANA Run Diagnostic Feedback ===",
        f"Input --traj: {traj_arg}",
        f"Resolved source: {traj_info.get('source')}",
        f"Frames loaded: {traj_info.get('n_frames')} | Atoms: {traj_info.get('n_atoms')} | Time: {traj_info.get('t_start_ps'):.3f}..{traj_info.get('t_end_ps'):.3f} ps (dt={traj_info.get('dt_ps'):.3f} ps)",
        f"MSD available: {bool(msd_res.get('available'))} ({msd_res.get('reason', 'ok')})",
        f"Residence ACF available: {int(res_data.get('n_frames', 0)) >= 4}",
        f"Figures generated: {[os.path.basename(x) for x in figures]}",
    ]
    if traj_info.get("n_frames", 0) < 4 and os.path.isfile(traj_arg):
        parent = os.path.dirname(os.path.abspath(traj_arg))
        sibs = sorted(f for f in os.listdir(parent) if f.endswith((".xyz", ".extxyz", ".traj", ".csv")))
        lines.append(f"Parent directory: {parent}")
        lines.append(f"Sibling trajectory/csv files: {sibs}")
        lines.append("HINT: Single-frame snapshot detected. For dynamic MSD & residence C(t), pass a multi-frame trajectory (e.g., generated by run_prod_md.py) or pass the 21step_out directory directly.")
    diag_path = os.path.join(outdir, "diagnostic_feedback.txt")
    with open(diag_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return diag_path


def _discover_timeseries(traj_arg: str, explicit_ts: Optional[str]) -> Optional[str]:
    """Find timeseries CSV automatically when --timeseries is omitted."""
    if explicit_ts:
        return explicit_ts
    if os.path.isdir(traj_arg):
        return traj_arg
    if os.path.isfile(traj_arg):
        parent = os.path.dirname(os.path.abspath(traj_arg))
        for fname in ("prod_timeseries.csv", "timeseries.csv"):
            cand = os.path.join(parent, fname)
            if os.path.isfile(cand):
                return cand
    return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="MD 后处理与时间演化分析工具 (适配 equil21_fast.py 与 extxyz/ASE 轨迹)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--traj", required=True, help="轨迹文件 (.xyz/.extxyz/.traj) 或 equil21_fast.py 输出目录")
    p.add_argument("--timeseries", default=None, help="equil21_fast.py/run_prod_md.py 的 timeseries.csv 或其所在目录 (留空将自动检测同目录)")
    p.add_argument("--outdir", default="md_analysis_out", help="分析结果输出目录")
    p.add_argument("--dt-frame-ps", type=float, default=1.0, help="轨迹相邻两帧时间间隔 (ps, 仅当轨迹不含时间戳时使用)")
    p.add_argument("--start", type=int, default=0, help="起始帧索引")
    p.add_argument("--stop", type=int, default=None, help="结束帧索引")
    p.add_argument("--stride", type=int, default=1, help="抽帧步长")
    p.add_argument("--species", default="Mn,Li,Na", help="MSD 扩散分析的目标物种 (逗号分隔)")
    p.add_argument("--rdf-pairs", default=None, help="RDF 原子对, 如 'Mn-O,Mn-F,Li-O,Li-F'")
    p.add_argument("--residence-pairs", default="Mn-O,Mn-F,Mn-N,Li-O,Li-F,Li-N", help="停留时间分析配位对")
    p.add_argument("--cutoffs", default=None, help="手动指定截断半径 (Å), 如 'Mn-O:2.75,Li-O:2.65'")
    p.add_argument("--r-max", type=float, default=10.0, help="RDF 最大截断半径 (Å)")
    p.add_argument("--dr", type=float, default=0.05, help="RDF 径向步长 (Å)")
    p.add_argument("--msd-fit-frac", type=float, nargs=2, default=[0.1, 0.5], help="MSD 线性拟合区间比例 (相对于总轨迹时长)")
    p.add_argument("--max-lag-frac", type=float, default=0.5, help="MSD 与停留时间自相关函数的最大可靠滞后比例 (默认 0.5)")
    p.add_argument("--temperature", type=float, default=298.0, help="温度 (K), 用于 Nernst-Einstein 电导率估算")
    p.add_argument("--grace-frames", type=int, default=1, help="连续停留时间容忍短暂断开的帧数 (消除热抖动)")
    p.add_argument("--no-remove-com", action="store_true", help="关闭质心漂移扣除")
    p.add_argument("--time-blocks", type=int, default=4, help="RDF 分时段演化的时间窗口数")
    p.add_argument("--msd-windows", type=int, default=5, help="滑动窗口有效扩散系数 D(t) 的窗口数")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)

    print(f"[md_ana] Loading trajectory: {args.traj}")
    traj = load_trajectory(
        args.traj, dt_frame_ps=args.dt_frame_ps, start=args.start, stop=args.stop, stride=args.stride
    )
    vals, cnts = np.unique(traj.species, return_counts=True)
    comp = {str(v): int(c) for v, c in zip(vals, cnts)}
    traj_info = {
        "source": traj.metadata.get("source", args.traj),
        "n_frames": traj.n_frames,
        "n_atoms": traj.n_atoms,
        "t_start_ps": float(traj.times_ps[0]),
        "t_end_ps": float(traj.times_ps[-1]),
        "dt_ps": traj.dt_ps,
        "composition": comp,
    }
    print(f"[md_ana] Loaded {traj.n_frames} frames, {traj.n_atoms} atoms, composition={comp}")

    # 1. Energy & thermodynamics (auto-discover sibling prod_timeseries.csv / timeseries.csv)
    ts_df = None
    ts_src = _discover_timeseries(args.traj, args.timeseries)
    if ts_src:
        logs = load_equil21_logs(ts_src)
        ts_df = logs.get("timeseries")
        if ts_df is not None and not ts_df.empty:
            print(f"[md_ana] Loaded timeseries log: {ts_src} ({len(ts_df)} rows)")
    energy_res = analyze_energy_evolution(ts_df=ts_df, traj=traj, n_atoms=traj.n_atoms)

    # 2. MSD & Diffusion
    species_list = [s.strip() for s in args.species.split(",") if s.strip()]
    unwrapped = unwrap_positions(traj, remove_com=not args.no_remove_com) if traj.n_frames >= 2 else None
    msd_res = analyze_msd_diffusion(
        traj,
        species_list=species_list,
        remove_com=not args.no_remove_com,
        fit_frac=tuple(args.msd_fit_frac),
        max_lag_frac=args.max_lag_frac,
        temperature_K=args.temperature,
        n_windows=args.msd_windows,
        unwrapped=unwrapped,
    )

    # 3. RDF & time-sliced RDF
    rdf_pairs = _parse_pairs(args.rdf_pairs, DEFAULT_RDF_PAIRS)
    rdf_res = analyze_rdf(traj, pairs=rdf_pairs, r_max=args.r_max, dr=args.dr, n_time_blocks=args.time_blocks)

    # 4. Residence time & solvation speciation
    res_pairs = _parse_pairs(args.residence_pairs, [("Mn", "O"), ("Mn", "F"), ("Li", "O"), ("Li", "F")])
    manual_cutoffs = _parse_cutoffs(args.cutoffs)
    res_data = analyze_residence_and_solvation(
        traj,
        pairs=res_pairs,
        cutoffs=manual_cutoffs,
        rdf_results=rdf_res,
        grace_frames=args.grace_frames,
        max_lag_frac=args.max_lag_frac,
    )

    # 5. Figures
    fig_dir = os.path.join(args.outdir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    figures: List[str] = []
    for p_out in [
        plot_energy_evolution(energy_res, os.path.join(fig_dir, "01_energy_evolution.png")),
        plot_msd_diffusion(msd_res, os.path.join(fig_dir, "02_msd_diffusion.png")),
        plot_residence_and_solvation(res_data, os.path.join(fig_dir, "04_residence_solvation.png")),
    ]:
        if p_out:
            figures.append(p_out)
    figures.extend(
        plot_rdf_and_evolution(
            rdf_res,
            os.path.join(fig_dir, "03_rdf_cn.png"),
            os.path.join(fig_dir, "03b_rdf_time_evolution.png"),
        )
    )

    # 6. Export CSVs, JSON summary, and Markdown report
    _write_csv_tables(args.outdir, energy_res, msd_res, rdf_res, res_data)
    summary_payload = _json_safe({
        "trajectory": traj_info,
        "energy": energy_res.get("summary") if energy_res.get("available") else energy_res,
        "msd": msd_res,
        "rdf": rdf_res,
        "residence": res_data,
    })
    json_path = os.path.join(args.outdir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, ensure_ascii=False, indent=2)

    report_path = _write_markdown_report(args.outdir, traj_info, energy_res, msd_res, rdf_res, res_data, figures)
    diag_path = _write_diagnostic_feedback(args.outdir, args.traj, traj_info, msd_res, res_data, figures)
    print(f"[md_ana] Done! Report: {report_path} | Diagnostic: {diag_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
