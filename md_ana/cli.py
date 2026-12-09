"""Command-line interface, report generator, and res.out validity summary for md_ana."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .coordination import (
    analyze_chelator_chelation_and_mobility,
    analyze_coordination_evolution,
    check_nvt_stationarity,
)
from .clusters import extract_local_clusters, parse_cluster_spec
from .efield import analyze_efield_drift_mobility, discover_efield_metadata
from .energy import analyze_energy_evolution
from .io import Trajectory, load_equil21_logs, load_trajectory, unwrap_positions
from .msd import analyze_msd_diffusion
from .plotting import (
    plot_chelator_mn_locking,
    plot_coordination_transfer,
    plot_efield_drift_mobility,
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


def _slice_trajectory(traj: Trajectory, start_idx: int) -> Trajectory:
    """Return a sub-trajectory starting from `start_idx` (for skipping initial NVT relaxation)."""
    if start_idx <= 0 or start_idx >= traj.n_frames - 1:
        return traj
    return Trajectory(
        positions=traj.positions[start_idx:],
        cells=traj.cells[start_idx:],
        species=traj.species,
        times_ps=traj.times_ps[start_idx:],
        energies_eV=traj.energies_eV[start_idx:] if traj.energies_eV is not None else None,
        temperatures_K=traj.temperatures_K[start_idx:] if traj.temperatures_K is not None else None,
        pbc=traj.pbc,
        metadata=dict(traj.metadata),
    )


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


def _write_csv_tables(
    outdir: str,
    energy_res: Dict,
    msd_res: Dict,
    rdf_res: Dict,
    res_data: Dict,
    coord_res: Dict,
    chel_res: Dict,
    efield_res: Optional[Dict] = None,
) -> List[str]:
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
        if chel_res.get("available") and len(chel_res.get("lags_ps", [])) == len(df_msd):
            df_msd["MSD_Chelator_COM_A2"] = chel_res["chelator_msd"]["msd_total_A2"]
            df_msd["MSD_Chelator_COM_std_A2"] = chel_res["chelator_msd"]["msd_std_A2"]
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

    if coord_res.get("available") and coord_res.get("centers"):
        first_c = next(iter(coord_res["centers"].values()))
        df_grp = pd.DataFrame({"t_ps": first_c["times_ps"]})
        for cname, cdata in coord_res["centers"].items():
            df_grp[f"Jaccard_{cname}"] = cdata["jaccard_t"]
            df_grp[f"Retained_{cname}"] = cdata["retained_frac_t"]
            for grp, arr in cdata["group_cn_t"].items():
                safe_grp = grp.replace(" ", "_").replace("(", "_").replace(")", "")
                df_grp[f"CN_{cname}_{safe_grp}"] = arr
        p3 = os.path.join(csv_dir, "coordination_groups.csv")
        df_grp.to_csv(p3, index=False)
        written.append(p3)

    if efield_res and efield_res.get("available") and efield_res.get("species"):
        df_ef = pd.DataFrame({"t_ps": efield_res["times_ps"]})
        for sp, d in efield_res["species"].items():
            safe_sp = sp.replace(" ", "_").replace("-", "")
            df_ef[f"drift_para_{safe_sp}_A"] = d["mean_parallel_A"]
            df_ef[f"drift_sem_{safe_sp}_A"] = d["sem_parallel_A"]
            df_ef[f"drift_axis_{safe_sp}_A"] = d["mean_axis_signed_A"]
            df_ef[f"rmsd_para_{safe_sp}_A"] = d["rmsd_parallel_A"]
            df_ef[f"rmsd_perp_{safe_sp}_A"] = d["rmsd_perp_A"]
        p4 = os.path.join(csv_dir, "efield_drift.csv")
        df_ef.to_csv(p4, index=False)
        written.append(p4)

    return written


def _write_markdown_report(
    outdir: str,
    traj_info: Dict,
    energy_res: Dict,
    msd_res: Dict,
    rdf_res: Dict,
    res_data: Dict,
    coord_res: Dict,
    chel_res: Dict,
    stationarity_res: Dict,
    figures: List[str],
    efield_res: Optional[Dict] = None,
    cluster_res: Optional[Dict] = None,
) -> str:
    lines: List[str] = [
        "# MD 后处理与时间演化分析报告",
        "",
        "## 1. 轨迹与体系概览",
        f"- 轨迹来源: `{traj_info.get('source', 'N/A')}`",
        f"- 总帧数: **{traj_info.get('n_frames_total', traj_info.get('n_frames', 0))}** | 用于统计帧数: **{traj_info.get('n_frames', 0)}** | 原子数: **{traj_info.get('n_atoms', 0)}**",
        f"- 统计时间窗口: **{traj_info.get('t_start_ps', 0):.2f} – {traj_info.get('t_end_ps', 0):.2f} ps** (Δt ≈ {traj_info.get('dt_ps', 0):.3f} ps)",
        f"- 元素组成: `{traj_info.get('composition', {})}`",
        "",
    ]

    # 2. Energy & NVT Stationarity
    lines.append("## 2. 能量演化与 NVT 前后半段平稳性检验")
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

    if stationarity_res.get("available") and stationarity_res.get("metrics"):
        lines.append("\n### NVT 前半段 vs 后半段对比")
        lines.append("| 指标 | 前半段均值 | 后半段均值 | 变化量 (后-前) |")
        lines.append("|---|---:|---:|---:|")
        for _, m in stationarity_res["metrics"].items():
            lines.append(f"| {m['label']} | {m['first_half_mean']:.4g} | {m['second_half_mean']:.4g} | {m['delta']:+.4g} |")
        for note in stationarity_res.get("notes", []):
            lines.append(f"- {note}")
    lines.append("")

    # 3. MSD & Diffusion
    lines.append("## 3. 均方位移 (MSD)、线性区判别与扩散系数")
    if msd_res.get("available") and msd_res.get("species"):
        lines.append(
            f"- 滞后曲线范围: **0 – {msd_res.get('max_lag_ps', 0):.1f} ps**（全部 NVT 帧均参与多时间原点平均；"
            f"双端截断自动线性区搜索区间 [{int(msd_res.get('fit_min_lag_frac', 0.10)*100)}%T, {int(msd_res.get('fit_max_lag_frac', 0.50)*100)}%T]，采用时间原点加权拟合）"
        )
        lines.append("")
        lines.append("| 物种 | 数量 | 传输机制 | 拟合窗口 (ps) | RMSD@0.5T (Å) | D (cm²/s) | D_上限 (cm²/s) | R² | 对数斜率 β | σ_NE (mS/cm) |")
        lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
        any_non_diff = False
        for sp, d in msd_res["species"].items():
            f = d["fit"]
            regime = f.get("regime", "unknown")
            if not f.get("is_diffusive", False):
                any_non_diff = True
            rmsd_val = f.get("rmsd_max_reliable_A", float("nan"))
            win_str = f"{f['fit_t_start_ps']:.1f}–{f['fit_t_end_ps']:.1f}" if np.isfinite(f.get("fit_t_start_ps", float("nan"))) else "N/A"
            d_str = f"{f['D_cm2_per_s']:.3e}" if f.get("is_diffusive", False) else f"{f['D_cm2_per_s']:.2e} (表观)"
            d_ub = f.get("D_upper_bound_cm2_per_s", float("nan"))
            lines.append(
                f"| **{sp}** | {d['count']} | `{regime}` | {win_str} | {rmsd_val:.2f} | {d_str} | "
                f"{d_ub:.2e} | {f['r2']:.4f} | {f['beta_loglog']:.2f} | {d['sigma_NE_mS_cm']:.4f} |"
            )
        if chel_res.get("available"):
            cf = chel_res["chelator_msd"]["fit"]
            c_win = f"{cf['fit_t_start_ps']:.1f}–{cf['fit_t_end_ps']:.1f}" if np.isfinite(cf.get("fit_t_start_ps", float("nan"))) else "N/A"
            c_dstr = f"{cf['D_cm2_per_s']:.3e}" if cf.get("is_diffusive", False) else f"{cf['D_cm2_per_s']:.2e} (表观)"
            lines.append(
                f"| **Chelator COM** | {chel_res['n_chelators']} | `{cf['regime']}` | {c_win} | "
                f"{cf['rmsd_max_reliable_A']:.2f} | {c_dstr} | {cf['D_upper_bound_cm2_per_s']:.2e} | "
                f"{cf['r2']:.4f} | {cf['beta_loglog']:.2f} | — |"
            )
        lines.append(f"\n- 估算总 Nernst-Einstein 离子电导率 ({msd_res['temperature_K']:.1f} K): **{msd_res['sigma_NE_total_mS_cm']:.4f} mS/cm**")
        if any_non_diff:
            lines.append("- **线性区判别说明**: 详见 `02_msd_diffusion.png` 子图 (c) 的局部斜率 β(Δt) 曲线。当 β < 0.85 或 RMSD < 1 Å 时，离子处于 `caged`（溶剂化笼局域振动）或 `subdiffusive`（亚扩散）状态，表中的 `D (表观)` 与 `D_上限 = MSD(0.5T)/(3T)` 反映当前时长内的表观迁移能力。")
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
        lines.append(f"- 可靠自相关滞后窗口: **0 – {res_data.get('max_lag_ps', 0):.1f} ps** (窗口末端存活率 C > 0.85 标记为强配位锁定态 `> T_max`)")
        lines.append("")
        lines.append("| 配位对 | 截断半径 (Å) | 平均 CN | 间歇 ⟨τ_I⟩ (ps) | 连续 ⟨τ_C⟩ (ps) | 平均驻留时长 (ps) | 配体交换速率 (/ps) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for pname, p in res_data["pairs"].items():
            lines.append(
                f"| **{pname}** | {p['cutoff_A']:.2f} | {p['cn_mean']:.2f} ± {p['cn_std']:.2f} | "
                f"{_format_tau_md(p['fit_intermittent'])} | {_format_tau_md(p['fit_continuous'])} | "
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

    # 6. Chemical Environment & Coordination Transfer
    lines.append("## 6. Mn / Li 周围化学基团组成与配位转移演化")
    if coord_res.get("available") and coord_res.get("centers"):
        lines.append(f"- 自动识别的分子组成: `{coord_res['topology']['molecule_counts']}`")
        lines.append("")
        for cname, cd in coord_res["centers"].items():
            lines.append(f"### {cname} 配位环境与转移统计 (N={cd['count']}, 状态: `{cd['transfer_status']}`)")
            lines.append(
                f"- 初始-末态壳层 Jaccard 相似度: **{cd['jaccard_init_final_mean']:.3f}** | "
                f"发生净配体转移的离子比例: **{cd['n_ions_transferred']}/{cd['count']} ({cd['transfer_ion_fraction']*100:.1f}%)** | "
                f"净失去配体数: {cd['n_total_ligands_lost']}, 净新增配体数: {cd['n_total_ligands_gained']}"
            )
            if cd["lost_by_group"] or cd["gained_by_group"]:
                lines.append(f"- 转移基团明细: 脱离 `{cd['lost_by_group']}` → 新增 `{cd['gained_by_group']}`")
            lines.append("")
            lines.append("| 化学基团 | 全程平均 CN | 前半段 CN | 后半段 CN | 变化 (后-前) |")
            lines.append("|---|---:|---:|---:|---:|")
            for grp, gs in sorted(cd["group_summary"].items(), key=lambda kv: -kv[1]["mean"]):
                lines.append(
                    f"| `{grp}` | {gs['mean']:.2f} ± {gs['std']:.2f} | {gs['first_half_mean']:.2f} | "
                    f"{gs['second_half_mean']:.2f} | {gs['delta_2nd_minus_1st']:+.2f} |"
                )
            lines.append("")

    # 7. N-Chelator Locking & Mobility
    lines.append("## 7. 含 N 螯合剂分子对 Mn 的持续螯合限制与自身迁移能力")
    if chel_res.get("available"):
        lines.append(f"- 识别到的含 N 螯合剂分子: **{chel_res['n_chelators']} 个** `{chel_res['chelator_formulas']}` (配位判据 ≤ {chel_res['rcut_A']:.2f} Å)")
        cf = chel_res["chelator_msd"]["fit"]
        lines.append(
            f"- **螯合剂自身迁移能力 (COM)**: RMSD@0.5T = **{cf['rmsd_max_reliable_A']:.2f} Å**, "
            f"D = **{cf['D_cm2_per_s']:.2e} cm²/s** (D_上限 = {cf['D_upper_bound_cm2_per_s']:.2e} cm²/s, β={cf['beta_loglog']:.2f}, `{cf['regime']}`)"
        )
        if chel_res.get("bound_chelator_msd"):
            bf = chel_res["bound_chelator_msd"]["fit"]
            lines.append(f"  - 与 Mn 结合的螯合剂 (N={chel_res['bound_chelator_msd']['count']}): RMSD@0.5T = **{bf['rmsd_max_reliable_A']:.2f} Å**, D = {bf['D_cm2_per_s']:.2e} cm²/s")
        if chel_res.get("free_chelator_msd"):
            ff = chel_res["free_chelator_msd"]["fit"]
            lines.append(f"  - 未结合 Mn 的游离螯合剂 (N={chel_res['free_chelator_msd']['count']}): RMSD@0.5T = **{ff['rmsd_max_reliable_A']:.2f} Å**, D = {ff['D_cm2_per_s']:.2e} cm²/s")
        if chel_res.get("chelated_metal_msd"):
            cm = chel_res["chelated_metal_msd"]
            lines.append(f"- **被螯合 Mn (N={cm['count']})**: RMSD@0.5T = **{cm['fit']['rmsd_max_reliable_A']:.2f} Å**, D = {cm['fit']['D_cm2_per_s']:.2e} cm²/s")
        if chel_res.get("unchelated_metal_msd"):
            um = chel_res["unchelated_metal_msd"]
            lines.append(f"- **未被螯合 Mn (N={um['count']})**: RMSD@0.5T = **{um['fit']['rmsd_max_reliable_A']:.2f} Å**, D = {um['fit']['D_cm2_per_s']:.2e} cm²/s")
        lines.append("")
        lines.append("| Mn 编号 | 初始螯合剂 Mol# | 末态螯合剂 Mol# | 平均配位齿数 | 初始螯合保留率 | Mn–螯合剂 COM 距 (Å) | RMSD@0.5T (Å) | 状态判断 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---|")
        for rec in chel_res.get("per_metal", []):
            ret_s = f"{rec['init_chelator_retention_frac']*100:.1f}%" if np.isfinite(rec["init_chelator_retention_frac"]) else "—"
            dist_s = f"{rec['com_dist_mean_A']:.2f}±{rec['com_dist_std_A']:.2f}" if np.isfinite(rec["com_dist_mean_A"]) else "—"
            lines.append(
                f"| Mn #{rec['ion_rank']} | {rec['init_chelator_mols'] or '无'} | {rec['final_chelator_mols'] or '无'} | "
                f"{rec['mean_denticity']:.2f} (max {rec['max_denticity']}) | {ret_s} | {dist_s} | "
                f"{rec['rmsd_at_half_T_A']:.2f} | `{rec['status']}` |"
            )
    else:
        lines.append(f"- 未检测到含 N 螯合剂分子（{chel_res.get('reason', '')}）。")
    lines.append("")

    if efield_res and efield_res.get("available") and efield_res.get("species"):
        lines.append("## 8. 外加电场漂移位移与电泳迁移率 (NEMD)")
        em = efield_res["meta"]
        lines.append(
            f"- 电场参数: 方向 **`{efield_res['axis']}`** | 有效电势差 **{efield_res['voltage_V']:.3f} V** "
            f"(L={em['L_axis_A']:.3f} Å) | 场强 **|E| = {efield_res['efield_mag_V_per_A']:.5f} V/Å** "
            f"({efield_res['efield_mag_V_per_A']*100:.2f} MV/cm) | 电荷模式 `{em['charge_mode']}` (缩放 {em['charge_scale']:.2f}×)"
        )
        lines.append(f"- 稳态线性拟合起始时间: **{efield_res['t_fit_start_ps']:.1f} ps** (漂移位移正值表示顺电场 `{efield_res['axis']}` 方向移动)")
        lines.append("")
        lines.append("| 物种 | 数量 | 有效电荷 (e) | 末态漂移 ⟨Δr∥(T)⟩ (Å) | 漂移速度 v_d (Å/ps) | 迁移率 μ (cm²/(V·s)) | σ_E (mS/cm) | R² | SNR | 状态 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for sp, d in efield_res["species"].items():
            mu_err_s = f" ± {d['mobility_err_cm2_per_Vs']:.2e}" if np.isfinite(d["mobility_err_cm2_per_Vs"]) else ""
            lines.append(
                f"| **{sp}** | {d['count']} | {d['q_eff_e']:+.2f} | "
                f"{d['final_drift_A']:+.3f} ± {d['final_drift_sem_A']:.3f} | "
                f"{d['v_drift_A_per_ps']:+.3e} | {d['mobility_cm2_per_Vs']:+.2e}{mu_err_s} | "
                f"{d['sigma_field_mS_cm']:.4f} | {d['r2']:.3f} | {d['snr_slope']:.2f} | `{d['status']}` |"
            )
        lines.append(f"\n- 电场估算总离子电导率: **{efield_res['sigma_field_total_mS_cm']:.4f} mS/cm**")
        lines.append("")

    if cluster_res and cluster_res.get("available"):
        lines.append("## 局域溶剂化结构抓取 (PBC 最小镜像)")
        lines.append(
            f"- 输出目录: `{cluster_res['outdir']}` | 抓取帧: `{cluster_res['frames_extracted']}` | "
            f"截断配置: `{cluster_res['element_cutoffs']}` (Å) | 共导出 **{cluster_res['total_clusters']}** 个 `.xyz` 团簇文件 (`{cluster_res['counts_by_element']}`)"
        )
        lines.append("- 汇总清单: `local_clusters/clusters_summary.csv`（所有团簇均已以中心离子为原点做周期性最小镜像解包裹）")
        lines.append("")

    if figures:
        sec_num = 9 if (efield_res and efield_res.get("available")) else 8
        lines.append(f"## {sec_num}. 生成图表")
        for fig_path in figures:
            lines.append(f"- `{os.path.basename(fig_path)}`")

    report_path = os.path.join(outdir, "analysis_report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return report_path


def _build_res_out_summary(
    traj_info: Dict,
    energy_res: Dict,
    stationarity_res: Dict,
    msd_res: Dict,
    rdf_res: Dict,
    res_data: Dict,
    coord_res: Dict,
    chel_res: Dict,
    outdir: str,
    efield_res: Optional[Dict] = None,
    cluster_res: Optional[Dict] = None,
) -> str:
    """Build structured Chinese executive summary & data-validity audit for stdout and res.out."""
    out: List[str] = [
        "=" * 78,
        "                 MD_ANA 分析关键结果与数据合理性诊断报告 (res.out)",
        "=" * 78,
        f"[1. 轨迹概览]",
        f"  来源: {traj_info.get('source')}",
        f"  帧数: {traj_info.get('n_frames')} / {traj_info.get('n_frames_total')} | 原子数: {traj_info.get('n_atoms')} | "
        f"时间: {traj_info.get('t_start_ps', 0):.2f} ~ {traj_info.get('t_end_ps', 0):.2f} ps (dt = {traj_info.get('dt_ps', 0):.3f} ps)",
        "",
    ]

    warnings: List[str] = []
    # 2. Energy & NVT Stationarity
    out.append("[2. 能量与 NVT 平稳性检查]")
    if energy_res.get("available"):
        tm = energy_res["summary"].get("tail_metrics", {})
        if "E_per_atom_eV" in tm:
            out.append(f"  单原子势能 (尾部均值±标准差): {tm['E_per_atom_eV']['mean']:.5f} ± {tm['E_per_atom_eV']['std']:.5f} eV/atom (漂移 {tm['E_per_atom_eV']['drift_per_ps']:+.2e} /ps)")
        if "T_K" in tm:
            out.append(f"  温度 (尾部均值±标准差):       {tm['T_K']['mean']:.2f} ± {tm['T_K']['std']:.2f} K")
    if stationarity_res.get("available") and stationarity_res.get("metrics"):
        for k, m in stationarity_res["metrics"].items():
            out.append(f"  前后半段 {m['label']:22s}: 前半={m['first_half_mean']:.4g}, 后半={m['second_half_mean']:.4g}, 变化={m['delta']:+.4g}")
        for note in stationarity_res.get("notes", []):
            out.append(f"  -> {note}")
            if "仍在弛豫" in note or "仍在缓慢重组" in note:
                warnings.append(note)
    out.append("")

    # 3. MSD & Diffusion
    out.append("[3. MSD 线性区判别与扩散系数 (含螯合剂 COM)]")
    if msd_res.get("available") and msd_res.get("species"):
        for sp, d in msd_res["species"].items():
            f = d["fit"]
            tag = "Fickian线性" if f["is_diffusive"] else f"非Fickian/{f['regime']}"
            out.append(
                f"  {sp:8s} (N={d['count']:2d}): D={f['D_cm2_per_s']:.2e} cm²/s (上限 {f['D_upper_bound_cm2_per_s']:.2e}), "
                f"拟合区 [{f['fit_t_start_ps']:.1f}–{f['fit_t_end_ps']:.1f} ps], β={f['beta_loglog']:.2f}, R²={f['r2']:.3f}, "
                f"RMSD@0.5T={f['rmsd_max_reliable_A']:.2f} Å  [{tag}]"
            )
            if not f["is_diffusive"]:
                warnings.append(f"{sp} 处于 {f['regime']} 状态 (β={f['beta_loglog']:.2f}, RMSD={f['rmsd_max_reliable_A']:.2f} Å)，当前 D 仅为表观值/上限。")
        if chel_res.get("available"):
            cf = chel_res["chelator_msd"]["fit"]
            out.append(
                f"  Chelator (N={chel_res['n_chelators']:2d}): D={cf['D_cm2_per_s']:.2e} cm²/s (上限 {cf['D_upper_bound_cm2_per_s']:.2e}), "
                f"拟合区 [{cf['fit_t_start_ps']:.1f}–{cf['fit_t_end_ps']:.1f} ps], β={cf['beta_loglog']:.2f}, R²={cf['r2']:.3f}, "
                f"RMSD@0.5T={cf['rmsd_max_reliable_A']:.2f} Å  [{cf['regime']}]"
            )
    else:
        out.append(f"  跳过 MSD ({msd_res.get('reason', '帧数不足')})")
    out.append("")

    # 4. RDF & Residence
    out.append("[4. 关键配位与停留时间]")
    if res_data.get("available") and res_data.get("pairs"):
        for pname, p in res_data["pairs"].items():
            out.append(
                f"  {pname:6s}: CN={p['cn_mean']:.2f}±{p['cn_std']:.2f} (rcut={p['cutoff_A']:.2f}Å) | "
                f"⟨τ_I⟩={_format_tau_md(p['fit_intermittent']):16s} | ⟨τ_C⟩={_format_tau_md(p['fit_continuous']):16s} | 交换率={p['exchange_rate_per_ps']:.4f}/ps"
            )
    out.append("")

    # 5. Chelator-Mn Locking & Transfer
    out.append("[5. 含 N 螯合剂对 Mn 的持续螯合与配位转移结论]")
    if chel_res.get("available"):
        per_m = chel_res.get("per_metal", [])
        n_init_chel = sum(1 for r in per_m if r["init_chelator_mols"])
        n_persist = sum(1 for r in per_m if r["status"] == "persistently_chelated")
        n_trans = sum(1 for r in per_m if r["transferred_to_new_chelator"])
        out.append(
            f"  螯合剂分子数: {chel_res['n_chelators']} {chel_res['chelator_formulas']} | "
            f"初始被螯合 Mn: {n_init_chel}/{len(per_m)} | 持续锁定同一初始螯合剂: {n_persist}/{n_init_chel} | 转移至新螯合剂: {n_trans}"
        )
        for rec in per_m:
            ret_s = f"{rec['init_chelator_retention_frac']*100:.1f}%" if np.isfinite(rec["init_chelator_retention_frac"]) else "—"
            out.append(
                f"  Mn#{rec['ion_rank']}: 初始Mol{rec['init_chelator_mols']} -> 末态Mol{rec['final_chelator_mols']} | "
                f"平均齿数={rec['mean_denticity']:.2f} | 保留率={ret_s} | RMSD@0.5T={rec['rmsd_at_half_T_A']:.2f} Å | {rec['status']}"
            )
        if chel_res.get("chelated_metal_msd") and chel_res.get("unchelated_metal_msd"):
            r_c = chel_res["chelated_metal_msd"]["fit"]["rmsd_max_reliable_A"]
            r_u = chel_res["unchelated_metal_msd"]["fit"]["rmsd_max_reliable_A"]
            verdict = "被螯合 Mn 迁移明显受限" if r_c < r_u * 0.9 else ("两者均处于高度受限笼态" if max(r_c, r_u) < 1.0 else "被螯合 Mn 未显著低于游离 Mn")
            out.append(f"  对比: 被螯合 Mn RMSD={r_c:.2f} Å vs 未螯合 Mn RMSD={r_u:.2f} Å  ==> {verdict}")
    else:
        out.append(f"  无含 N 螯合剂分子数据 ({chel_res.get('reason', '')})")
    out.append("")

    # 6. Coordination Transfer summary for Mn & Li
    if coord_res.get("available") and coord_res.get("centers"):
        out.append("[6. Mn / Li 化学基团配位转移概览]")
        for cname, cd in coord_res["centers"].items():
            top3 = ", ".join(f"{g}:{gs['mean']:.2f}" for g, gs in sorted(cd["group_summary"].items(), key=lambda kv: -kv[1]["mean"])[:4])
            out.append(
                f"  {cname}: 总CN={cd['total_cn_mean']:.2f} ({top3}) | "
                f"壳层相似度 J={cd['jaccard_init_final_mean']:.2f} | 净转移离子={cd['n_ions_transferred']}/{cd['count']} ({cd['transfer_status']})"
            )
        out.append("")

    # 7. Electric-Field Drift & Mobility (only when E-field is present)
    if efield_res and efield_res.get("available") and efield_res.get("species"):
        em = efield_res["meta"]
        out.append("[7. 外加电场漂移与迁移率分析 (NEMD)]")
        out.append(
            f"  电场: 方向={efield_res['axis']} | V={efield_res['voltage_V']:.3f} V | "
            f"|E|={efield_res['efield_mag_V_per_A']:.5f} V/Å ({efield_res['efield_mag_V_per_A']*100:.2f} MV/cm) | "
            f"电荷模式={em['charge_mode']} (scale={em['charge_scale']:.2f})"
        )
        for sp, d in efield_res["species"].items():
            out.append(
                f"  {sp:12s} (N={d['count']:2d}): Δr∥(T)={d['final_drift_A']:+.3f}±{d['final_drift_sem_A']:.3f} Å | "
                f"v_d={d['v_drift_A_per_ps']:+.2e} Å/ps | μ={d['mobility_cm2_per_Vs']:+.2e} cm²/(V·s) | "
                f"SNR={d['snr_slope']:.2f} [{d['status']}]"
            )
            if sp in ("Mn", "Li", "Na") and d["status"] == "noise_or_caged":
                warnings.append(
                    f"电场下 {sp} 沿 {efield_res['axis']} 的定向漂移信噪比偏低 (SNR={d['snr_slope']:.2f})，仍受笼效应/热涨落主导，建议延长时长或提高场强。"
                )
        out.append("")
        out.append("[8. 数据合理性综合判定]")
    else:
        # 7. Data Validity Verdict
        out.append("[7. 数据合理性综合判定]")
    if not warnings:
        out.append("  [合理 / PASS] 热力学平稳、采样充分、各项指标均处于统计可靠区间。")
    else:
        out.append("  [部分受限 / 注意以下事项]:")
        for wi, w in enumerate(warnings, 1):
            out.append(f"    {wi}. {w}")
    if cluster_res and cluster_res.get("available"):
        out.append(
            f"  局域结构: 已导出 {cluster_res['total_clusters']} 个 PBC 团簇 ({cluster_res['counts_by_element']}, "
            f"截断 {cluster_res['element_cutoffs']} Å) -> {cluster_res['outdir']}"
        )
    out.append(f"  输出目录: {os.path.abspath(outdir)}")
    out.append("=" * 78)
    return "\n".join(out) + "\n"


def _write_diagnostic_feedback(outdir: str, traj_arg: str, traj_info: Dict, msd_res: Dict, res_data: Dict, figures: List[str]) -> str:
    lines = [
        "=== MD_ANA Run Diagnostic Feedback ===",
        f"Input --traj: {traj_arg}",
        f"Resolved source: {traj_info.get('source')}",
        f"Frames analyzed: {traj_info.get('n_frames')} / {traj_info.get('n_frames_total')} | Atoms: {traj_info.get('n_atoms')} | Time: {traj_info.get('t_start_ps'):.3f}..{traj_info.get('t_end_ps'):.3f} ps (dt={traj_info.get('dt_ps'):.3f} ps)",
        f"MSD available: {bool(msd_res.get('available'))} ({msd_res.get('reason', 'ok')})",
        f"Residence ACF available: {int(res_data.get('n_frames', 0)) >= 4}",
        f"Figures generated: {[os.path.basename(x) for x in figures]}",
    ]
    diag_path = os.path.join(outdir, "diagnostic_feedback.txt")
    with open(diag_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return diag_path


def _discover_timeseries(traj_arg: str, explicit_ts: Optional[str]) -> Optional[str]:
    if explicit_ts:
        return explicit_ts
    if os.path.isdir(traj_arg):
        return traj_arg
    if os.path.isfile(traj_arg):
        parent = os.path.dirname(os.path.abspath(traj_arg))
        for fname in ("efield_timeseries.csv", "prod_timeseries.csv", "timeseries.csv"):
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
    p.add_argument("--timeseries", default=None, help="equil21_fast.py/run_prod_md.py 的 timeseries.csv 或其所在目录 (留空自动检测)")
    p.add_argument("--outdir", default="md_analysis_out", help="分析结果输出目录")
    p.add_argument("--dt-frame-ps", type=float, default=1.0, help="轨迹相邻两帧时间间隔 (ps, 仅当轨迹不含时间戳时使用)")
    p.add_argument("--start", type=int, default=0, help="起始帧索引")
    p.add_argument("--stop", type=int, default=None, help="结束帧索引")
    p.add_argument("--stride", type=int, default=1, help="抽帧步长")
    p.add_argument("--equil-skip-frac", type=float, default=0.0, help="跳过轨迹前段弛豫比例 (如 0.5 表示仅用后半段统计 MSD/RDF/配位)")
    p.add_argument("--species", default="Mn,Li,Na", help="MSD 扩散分析的目标物种 (逗号分隔)")
    p.add_argument("--coord-centers", default="Mn,Li", help="化学配位环境与转移追踪的中心离子 (逗号分隔)")
    p.add_argument("--chelator-element", default="N", help="识别螯合剂分子的特征元素 (默认 N)")
    p.add_argument("--chelator-cutoff", type=float, default=2.80, help="螯合剂供体原子与 Mn 的配位截断半径 (Å)")
    p.add_argument("--rdf-pairs", default=None, help="RDF 原子对, 如 'Mn-O,Mn-F,Li-O,Li-F'")
    p.add_argument("--residence-pairs", default="Mn-O,Mn-F,Mn-N,Li-O,Li-F,Li-N", help="停留时间分析配位对")
    p.add_argument("--cutoffs", default=None, help="手动指定截断半径 (Å), 如 'Mn-O:2.75,Li-O:2.65'")
    p.add_argument("--r-max", type=float, default=10.0, help="RDF 最大截断半径 (Å)")
    p.add_argument("--dr", type=float, default=0.05, help="RDF 径向步长 (Å)")
    p.add_argument("--msd-fit-frac", type=float, nargs=2, default=None, help="手动指定 MSD 拟合区间比例 (默认留空=在 0..fit-max-lag-frac 内自动搜索最佳线性区)")
    p.add_argument("--fit-min-lag-frac", type=float, default=0.10, help="MSD 拟合排除前段弹道/笼内快松弛的最小滞后比例 (默认 0.10, 即 500 ps 跳过前 50 ps)")
    p.add_argument("--fit-max-lag-frac", type=float, default=0.50, help="MSD 拟合排除尾部高噪声的最大滞后比例 (默认 0.50, 即 500 ps 截断至 250 ps)")
    p.add_argument("--plot-max-lag-frac", type=float, default=0.50, help="MSD 绘图展示的最大滞后比例 (默认 0.50 隐藏低统计噪尾; 设为 1.0 可看全 0..T)")
    p.add_argument("--max-lag-frac", type=float, default=0.5, help="停留时间自相关函数 C(t) 的最大可靠滞后比例 (默认 0.5)")
    p.add_argument("--temperature", type=float, default=298.0, help="温度 (K), 用于 Nernst-Einstein 电导率估算")
    p.add_argument("--grace-frames", type=int, default=1, help="连续停留时间容忍短暂断开的帧数 (消除热抖动)")
    p.add_argument("--no-remove-com", action="store_true", help="关闭质心漂移扣除")
    p.add_argument("--time-blocks", type=int, default=4, help="RDF 分时段演化的时间窗口数")
    p.add_argument("--msd-windows", type=int, default=5, help="滑动窗口有效扩散系数 D(t) 的窗口数")
    p.add_argument("--efield", type=float, default=None, help="手动指定外加电场强度 (V/Å; 留空则自动读取同目录 efield_meta.json)")
    p.add_argument("--voltage-V", type=float, default=None, help="手动指定施加在盒子轴向上的电势差 (V; 留空则自动读取 efield_meta.json)")
    p.add_argument("--efield-axis", default=None, choices=["-z", "+z", "-x", "+x", "-y", "+y"], help="电场方向 (默认从 efield_meta.json 读取或 -z)")
    p.add_argument("--efield-skip-frac", type=float, default=0.10, help="电场漂移速度线性拟合跳过前段瞬态的比例 (默认 0.10)")
    p.add_argument("--extract-clusters", default="Mn:5.0,Li:5.0", help="按 PBC 最小镜像抓取中心元素周围局域结构 (格式 'Mn:5.0,Li:5.0'; 传 'none' 关闭)")
    p.add_argument("--cluster-frames", default="last", help="抓取局域结构的帧选择: last | first | first,last | 逗号分隔帧号")
    p.add_argument("--cluster-whole-mol-max", type=int, default=30, help="默认 30: 保持原子数 ≤ 30 的分子(PF6-/EC/DMC/EMC/小螯合剂)100%完整并 BFS 解包裹，大分子补全环与官能团; -1=全部大分子完整; 0=严格球形原子截断")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    fixed_argv = []
    i = 0
    while i < len(raw_argv):
        if raw_argv[i] == "--efield-axis" and i + 1 < len(raw_argv) and raw_argv[i + 1] in ("-z", "+z", "-x", "+x", "-y", "+y"):
            fixed_argv.append(f"--efield-axis={raw_argv[i + 1]}")
            i += 2
        else:
            fixed_argv.append(raw_argv[i])
            i += 1
    return p.parse_args(fixed_argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)

    print(f"[md_ana] Loading trajectory: {args.traj}")
    traj_full = load_trajectory(
        args.traj, dt_frame_ps=args.dt_frame_ps, start=args.start, stop=args.stop, stride=args.stride
    )

    skip_idx = 0
    if 0.0 < args.equil_skip_frac < 0.9 and traj_full.n_frames >= 8:
        skip_idx = int(np.floor(traj_full.n_frames * args.equil_skip_frac))
        traj = _slice_trajectory(traj_full, skip_idx)
        print(f"[md_ana] Skipping initial {args.equil_skip_frac*100:.0f}% ({skip_idx} frames); analyzing t={traj.times_ps[0]:.2f}..{traj.times_ps[-1]:.2f} ps ({traj.n_frames} frames)")
    else:
        traj = traj_full

    vals, cnts = np.unique(traj.species, return_counts=True)
    comp = {str(v): int(c) for v, c in zip(vals, cnts)}
    traj_info = {
        "source": traj.metadata.get("source", args.traj),
        "n_frames_total": traj_full.n_frames,
        "n_frames": traj.n_frames,
        "n_atoms": traj.n_atoms,
        "t_start_ps": float(traj.times_ps[0]),
        "t_end_ps": float(traj.times_ps[-1]),
        "dt_ps": traj.dt_ps,
        "equil_skip_frac": args.equil_skip_frac,
        "composition": comp,
    }
    print(f"[md_ana] Loaded {traj.n_frames} frames, {traj.n_atoms} atoms, composition={comp}")

    # 1. Energy & thermodynamics
    ts_df = None
    ts_src = _discover_timeseries(args.traj, args.timeseries)
    if ts_src:
        logs = load_equil21_logs(ts_src)
        ts_df = logs.get("timeseries")
        if ts_df is not None and not ts_df.empty:
            print(f"[md_ana] Loaded timeseries log: {ts_src} ({len(ts_df)} rows)")
    energy_res = analyze_energy_evolution(ts_df=ts_df, traj=traj_full, n_atoms=traj_full.n_atoms)

    # 2. MSD & Diffusion (full 0..T lag curve + weighted auto linear-region search)
    species_list = [s.strip() for s in args.species.split(",") if s.strip()]
    unwrapped = unwrap_positions(traj, remove_com=not args.no_remove_com) if traj.n_frames >= 2 else None
    msd_res = analyze_msd_diffusion(
        traj,
        species_list=species_list,
        remove_com=not args.no_remove_com,
        fit_frac=tuple(args.msd_fit_frac) if args.msd_fit_frac is not None else None,
        max_lag_frac=1.0,
        fit_min_lag_frac=args.fit_min_lag_frac,
        fit_max_lag_frac=args.fit_max_lag_frac,
        temperature_K=args.temperature,
        n_windows=args.msd_windows,
        unwrapped=unwrapped,
        auto_linear_region=(args.msd_fit_frac is None),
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

    # 5. Chemical-environment evolution, N-chelator Mn locking & mobility, and NVT stationarity
    coord_centers = [s.strip() for s in args.coord_centers.split(",") if s.strip()]
    coord_res = analyze_coordination_evolution(
        traj_full,
        centers=coord_centers,
        cutoffs=manual_cutoffs,
        rdf_results=rdf_res,
    )
    chel_res = analyze_chelator_chelation_and_mobility(
        traj,
        unwrapped=unwrapped,
        chelator_element=args.chelator_element,
        target_metal="Mn",
        rcut_A=args.chelator_cutoff,
        fit_frac=tuple(args.msd_fit_frac) if args.msd_fit_frac is not None else None,
        fit_min_lag_frac=args.fit_min_lag_frac,
        fit_max_lag_frac=args.fit_max_lag_frac,
    )
    stationarity_res = check_nvt_stationarity(energy_res, coord_res, traj_full)

    # 5b. Electric-field NEMD drift & mobility (auto-detected via efield_meta.json or CLI flags)
    efield_meta = discover_efield_metadata(
        args.traj, traj,
        explicit_efield=args.efield,
        explicit_voltage_V=args.voltage_V,
        explicit_axis=args.efield_axis,
    )
    efield_res = analyze_efield_drift_mobility(
        traj,
        unwrapped=unwrapped,
        efield_meta=efield_meta,
        species_list=species_list,
        chelator_element=args.chelator_element,
        fit_skip_frac=args.efield_skip_frac,
        temperature_K=args.temperature,
    )
    if efield_res.get("available"):
        print(f"[md_ana] Electric field detected ({efield_res['axis']}, |E|={efield_res['efield_mag_V_per_A']:.5f} V/Å, V={efield_res['voltage_V']:.3f} V)")

    # 5c. PBC-aware local cluster extraction (e.g., all Mn & Li within 5.0 Å)
    cluster_cutoffs = parse_cluster_spec(args.extract_clusters)
    if cluster_cutoffs:
        cluster_dir = os.path.join(args.outdir, "local_clusters")
        cluster_res = extract_local_clusters(
            traj,
            outdir=cluster_dir,
            element_cutoffs=cluster_cutoffs,
            frames=args.cluster_frames,
            whole_small_mol_max_atoms=args.cluster_whole_mol_max,
        )
        if cluster_res.get("available"):
            print(f"[md_ana] Extracted {cluster_res['total_clusters']} local PBC clusters ({cluster_res['counts_by_element']}) -> {cluster_dir}")
    else:
        cluster_res = {"available": False, "reason": "Disabled by --extract-clusters"}

    # 6. Figures
    fig_dir = os.path.join(args.outdir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    figures: List[str] = []
    prod_start_ps = float(traj.times_ps[0]) if skip_idx > 0 else None
    for p_out in [
        plot_energy_evolution(energy_res, os.path.join(fig_dir, "01_energy_evolution.png"), prod_start_ps=prod_start_ps),
        plot_msd_diffusion(msd_res, os.path.join(fig_dir, "02_msd_diffusion.png"), chelator_res=chel_res, plot_max_lag_frac=args.plot_max_lag_frac),
        plot_residence_and_solvation(res_data, os.path.join(fig_dir, "04_residence_solvation.png")),
        plot_coordination_transfer(coord_res, os.path.join(fig_dir, "05_coordination_transfer.png")),
        plot_chelator_mn_locking(chel_res, msd_res, os.path.join(fig_dir, "06_chelator_mn_locking.png")),
        plot_efield_drift_mobility(efield_res, os.path.join(fig_dir, "07_efield_drift_mobility.png")),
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

    # 7. Export CSVs, JSON summary, Markdown report, and res.out
    _write_csv_tables(args.outdir, energy_res, msd_res, rdf_res, res_data, coord_res, chel_res, efield_res=efield_res)
    summary_payload = _json_safe({
        "trajectory": traj_info,
        "energy": energy_res.get("summary") if energy_res.get("available") else energy_res,
        "stationarity": stationarity_res,
        "msd": msd_res,
        "rdf": rdf_res,
        "residence": res_data,
        "coordination": coord_res,
        "chelator": chel_res,
        "efield": efield_res,
        "local_clusters": {k: v for k, v in cluster_res.items() if k != "records"},
    })
    json_path = os.path.join(args.outdir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, ensure_ascii=False, indent=2)

    report_path = _write_markdown_report(
        args.outdir, traj_info, energy_res, msd_res, rdf_res, res_data, coord_res, chel_res, stationarity_res, figures,
        efield_res=efield_res,
        cluster_res=cluster_res,
    )
    diag_path = _write_diagnostic_feedback(args.outdir, args.traj, traj_info, msd_res, res_data, figures)

    res_out_text = _build_res_out_summary(
        traj_info, energy_res, stationarity_res, msd_res, rdf_res, res_data, coord_res, chel_res, args.outdir,
        efield_res=efield_res,
        cluster_res=cluster_res,
    )
    res_out_path = os.path.join(args.outdir, "res.out")
    with open(res_out_path, "w", encoding="utf-8") as fh:
        fh.write(res_out_text)

    print("\n" + res_out_text)
    print(f"[md_ana] Done! Report: {report_path} | Summary: {res_out_path} | Diagnostic: {diag_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
