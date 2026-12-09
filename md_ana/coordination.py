"""Chemical-environment identification, coordination transfer tracking,
and first-half vs second-half NVT stationarity diagnostics for Mn/Li electrolytes."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .io import Trajectory, mic_distance_matrix
from .residence import DEFAULT_CUTOFFS_A

# Standard covalent radii (Å) for molecular topology reconstruction on frame 0
_RCOV_A: Dict[str, float] = {
    "H": 0.37,
    "B": 0.82,
    "C": 0.77,
    "N": 0.75,
    "O": 0.73,
    "F": 0.71,
    "Si": 1.11,
    "P": 1.10,
    "S": 1.02,
    "Cl": 0.99,
    "Br": 1.14,
}
_METAL_SPECIES = {"Li", "Na", "K", "Mg", "Ca", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Al"}
_LIGAND_ELEMENTS = {"O", "N", "F", "S", "Cl"}


def _build_molecular_topology(traj: Trajectory) -> Dict[str, object]:
    """Infer non-metal covalent bond graph, molecular species, and functional-group labels from frame 0."""
    pos = traj.positions[0]
    cell = traj.cells[0]
    sp = traj.species
    n = traj.n_atoms

    non_metal = [i for i in range(n) if sp[i] not in _METAL_SPECIES]
    adj: Dict[int, List[int]] = defaultdict(list)

    if len(non_metal) > 1:
        d_nm = mic_distance_matrix(pos[non_metal], pos[non_metal], cell, traj.pbc)
        rc_arr = np.array([_RCOV_A.get(sp[i], 0.80) for i in non_metal], dtype=np.float64)
        rc_mat = (rc_arr[:, None] + rc_arr[None, :]) * 1.22
        ii, jj = np.where((d_nm > 0.4) & (d_nm <= rc_mat))
        for a_i, b_i in zip(ii, jj):
            if a_i < b_i:
                u, v = non_metal[a_i], non_metal[b_i]
                adj[u].append(v)
                adj[v].append(u)

    # Connected components -> molecules
    atom_to_mol: Dict[int, int] = {}
    mol_formulas: Dict[int, str] = {}
    visited = set()
    mol_id = 0
    for i in non_metal:
        if i in visited:
            continue
        comp = []
        stack = [i]
        visited.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        counts = Counter(sp[x] for x in comp)
        formula = "".join(f"{el}{counts[el]}" for el in sorted(counts))
        mol_formulas[mol_id] = formula
        for x in comp:
            atom_to_mol[x] = mol_id
        mol_id += 1

    # Classify each coordinating ligand atom (O, N, F, S, Cl)
    ligand_indices = [i for i in non_metal if sp[i] in _LIGAND_ELEMENTS]
    atom_group: Dict[int, str] = {}

    for idx in ligand_indices:
        el = sp[idx]
        nbrs = adj[idx]
        nbr_els = sorted(sp[j] for j in nbrs)
        if el == "F":
            if "P" in nbr_els:
                label = "F(PF6-)"
            elif "B" in nbr_els:
                label = "F(BF4-)"
            elif "S" in nbr_els:
                label = "F(FSI/TFSI)"
            elif "C" in nbr_els:
                label = "F(C-F)"
            else:
                label = f"F({''.join(nbr_els) or 'free'})"
        elif el == "N":
            if "S" in nbr_els:
                label = "N(FSI/TFSI)"
            elif nbr_els == ["C"]:
                label = "N(C≡N)"
            else:
                label = f"N({''.join(nbr_els) or 'free'})"
        elif el == "O":
            if nbr_els == ["H", "H"]:
                label = "O(H2O)"
            elif nbr_els == ["C", "H"]:
                label = "O(C-OH)"
            elif nbr_els == ["C", "C"]:
                label = "O(C-O-C)"
            elif nbr_els == ["C"]:
                c_idx = nbrs[0]
                c_nbrs = [sp[k] for k in adj[c_idx]]
                n_o = c_nbrs.count("O")
                if n_o >= 3:
                    label = "O(carb C=O)"
                elif n_o == 2:
                    label = "O(COO-)"
                else:
                    label = "O(C=O)"
            elif "S" in nbr_els:
                label = "O(S=O)"
            elif "P" in nbr_els:
                label = "O(P=O)"
            else:
                label = f"O({''.join(nbr_els) or 'free'})"
        else:
            label = f"{el}({''.join(nbr_els) or 'free'})"
        atom_group[idx] = label

    mol_counts = Counter(mol_formulas.values())
    return {
        "ligand_indices": ligand_indices,
        "atom_group": atom_group,
        "atom_to_mol": atom_to_mol,
        "mol_formulas": mol_formulas,
        "molecule_counts": dict(mol_counts.most_common()),
        "ligand_group_counts": dict(Counter(atom_group.values()).most_common()),
    }


def analyze_coordination_evolution(
    traj: Trajectory,
    centers: Sequence[str] = ("Mn", "Li"),
    cutoffs: Optional[Dict[Tuple[str, str], float]] = None,
    rdf_results: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Analyze chemical-group coordination around Mn/Li, ligand transfer events, and 1st- vs 2nd-half stability."""
    if traj.n_frames < 1:
        return {"available": False, "reason": "Empty trajectory."}

    topo = _build_molecular_topology(traj)
    ligand_indices: List[int] = topo["ligand_indices"]
    atom_group: Dict[int, str] = topo["atom_group"]
    if not ligand_indices:
        return {"available": False, "reason": "No coordinating ligand atoms (O/N/F/S/Cl) found."}

    eff_cutoffs: Dict[Tuple[str, str], float] = dict(DEFAULT_CUTOFFS_A)
    if rdf_results and rdf_results.get("available"):
        for _, pdata in rdf_results.get("pairs", {}).items():
            ea, eb = pdata["elem_a"], pdata["elem_b"]
            r_min = pdata.get("r_min_A", float("nan"))
            if np.isfinite(r_min) and 1.8 <= r_min <= 3.6:
                eff_cutoffs[(ea, eb)] = float(r_min)
    if cutoffs:
        eff_cutoffs.update(cutoffs)

    n_frames = traj.n_frames
    lig_idx_arr = np.array(ligand_indices, dtype=np.int64)
    lig_elems = [str(traj.species[i]) for i in ligand_indices]
    lig_groups = [atom_group[i] for i in ligand_indices]
    all_groups = sorted(set(lig_groups))

    half_idx = max(1, n_frames // 2)
    edge_win = max(1, min(10, n_frames // 20))  # first 5% vs last 5% for net transfer detection

    center_results: Dict[str, object] = {}

    for center in centers:
        c_idx = traj.indices(center)
        if len(c_idx) == 0:
            continue

        rcut_vec = np.array(
            [eff_cutoffs.get((center, el), 2.75) for el in lig_elems],
            dtype=np.float64,
        )

        # Contact tensor (T, N_center, N_lig)
        contacts = np.zeros((n_frames, len(c_idx), len(lig_idx_arr)), dtype=np.bool_)
        for t in range(n_frames):
            dmat = mic_distance_matrix(
                traj.positions[t, c_idx], traj.positions[t, lig_idx_arr], traj.cells[t], traj.pbc
            )
            contacts[t] = dmat <= rcut_vec[None, :]

        # 1. Chemical-group CN(t) and 1st-half vs 2nd-half comparison
        group_cn_t: Dict[str, np.ndarray] = {}
        group_summary: Dict[str, Dict[str, float]] = {}
        for grp in all_groups:
            g_mask = np.array([lg == grp for lg in lig_groups], dtype=bool)
            if not np.any(g_mask):
                continue
            cn_g_per_ion = np.sum(contacts[:, :, g_mask], axis=2)  # (T, N_center)
            cn_g_t = np.mean(cn_g_per_ion, axis=1)                 # (T,)
            mean_all = float(np.mean(cn_g_t))
            if mean_all < 1e-4 and float(np.max(cn_g_t)) < 1e-4:
                continue
            m1 = float(np.mean(cn_g_t[:half_idx]))
            m2 = float(np.mean(cn_g_t[half_idx:])) if half_idx < n_frames else m1
            group_cn_t[grp] = cn_g_t
            group_summary[grp] = {
                "mean": mean_all,
                "std": float(np.std(cn_g_t, ddof=1)) if n_frames > 1 else 0.0,
                "first_half_mean": m1,
                "second_half_mean": m2,
                "delta_2nd_minus_1st": m2 - m1,
            }

        total_cn_t = np.mean(np.sum(contacts, axis=2), axis=1)
        tot_m1 = float(np.mean(total_cn_t[:half_idx]))
        tot_m2 = float(np.mean(total_cn_t[half_idx:])) if half_idx < n_frames else tot_m1

        # 2. Shell retention vs t=0: Jaccard similarity J(t) and retained fraction R(t)
        s0 = contacts[0]  # (N_center, N_lig)
        jaccard_t = np.ones(n_frames, dtype=np.float64)
        retained_frac_t = np.ones(n_frames, dtype=np.float64)
        for t in range(n_frames):
            inter = np.sum(s0 & contacts[t], axis=1).astype(np.float64)
            union = np.sum(s0 | contacts[t], axis=1).astype(np.float64)
            s0_cnt = np.sum(s0, axis=1).astype(np.float64)
            j_ion = np.where(union > 0, inter / union, 1.0)
            r_ion = np.where(s0_cnt > 0, inter / s0_cnt, 1.0)
            jaccard_t[t] = float(np.mean(j_ion))
            retained_frac_t[t] = float(np.mean(r_ion))

        # 3. Net ligand transfer / switching between initial window (first 5%) and final window (last 5%)
        # A ligand is considered persistently present in a window if bound >= 50% of frames in that window.
        init_shell = np.mean(contacts[:edge_win], axis=0) >= 0.5
        final_shell = np.mean(contacts[-edge_win:], axis=0) >= 0.5

        per_ion_records: List[Dict[str, object]] = []
        n_ions_transferred = 0
        lost_group_counts: Counter = Counter()
        gained_group_counts: Counter = Counter()
        n_total_lost = 0
        n_total_gained = 0

        for mi in range(len(c_idx)):
            init_set = set(np.where(init_shell[mi])[0].tolist())
            final_set = set(np.where(final_shell[mi])[0].tolist())
            retained = init_set & final_set
            lost = init_set - final_set
            gained = final_set - init_set
            transferred = bool(len(lost) > 0 or len(gained) > 0)
            if transferred:
                n_ions_transferred += 1

            n_total_lost += len(lost)
            n_total_gained += len(gained)
            for l_i in lost:
                lost_group_counts[lig_groups[l_i]] += 1
            for g_i in gained:
                gained_group_counts[lig_groups[g_i]] += 1

            u_sz = len(init_set | final_set)
            j_end = float(len(retained) / u_sz) if u_sz > 0 else 1.0

            init_comp = dict(Counter(lig_groups[k] for k in init_set))
            final_comp = dict(Counter(lig_groups[k] for k in final_set))
            per_ion_records.append({
                "ion_rank": mi + 1,
                "atom_index": int(c_idx[mi]),
                "cn_init": len(init_set),
                "cn_final": len(final_set),
                "n_retained": len(retained),
                "n_lost": len(lost),
                "n_gained": len(gained),
                "jaccard_init_final": j_end,
                "transferred": transferred,
                "init_groups": init_comp,
                "final_groups": final_comp,
            })

        # Transfer summary classification
        transfer_frac = float(n_ions_transferred / max(1, len(c_idx)))
        j_final_mean = float(np.mean([r["jaccard_init_final"] for r in per_ion_records]))
        if j_final_mean >= 0.90 and transfer_frac < 0.25:
            transfer_status = "locked"
        elif j_final_mean >= 0.65:
            transfer_status = "partial_exchange"
        else:
            transfer_status = "active_transfer"

        center_results[center] = {
            "count": int(len(c_idx)),
            "times_ps": traj.times_ps,
            "total_cn_t": total_cn_t,
            "total_cn_mean": float(np.mean(total_cn_t)),
            "total_cn_first_half": tot_m1,
            "total_cn_second_half": tot_m2,
            "total_cn_delta": tot_m2 - tot_m1,
            "group_cn_t": group_cn_t,
            "group_summary": group_summary,
            "jaccard_t": jaccard_t,
            "retained_frac_t": retained_frac_t,
            "jaccard_end": float(jaccard_t[-1]),
            "jaccard_init_final_mean": j_final_mean,
            "retained_frac_end": float(retained_frac_t[-1]),
            "n_ions_transferred": int(n_ions_transferred),
            "transfer_ion_fraction": transfer_frac,
            "n_total_ligands_lost": int(n_total_lost),
            "n_total_ligands_gained": int(n_total_gained),
            "lost_by_group": dict(lost_group_counts.most_common()),
            "gained_by_group": dict(gained_group_counts.most_common()),
            "transfer_status": transfer_status,
            "per_ion": per_ion_records,
        }

    return {
        "available": True,
        "n_frames": n_frames,
        "edge_window_frames": edge_win,
        "topology": {
            "molecule_counts": topo["molecule_counts"],
            "ligand_group_counts": topo["ligand_group_counts"],
        },
        "centers": center_results,
    }


def check_nvt_stationarity(
    energy_res: Dict[str, object],
    coord_res: Dict[str, object],
    traj: Trajectory,
) -> Dict[str, object]:
    """Compare first-half vs second-half thermodynamics and coordination to assess NVT sampling quality."""
    report: Dict[str, object] = {
        "available": True,
        "t_total_ps": float(traj.times_ps[-1] - traj.times_ps[0]) if traj.n_frames > 1 else 0.0,
        "dt_ps": traj.dt_ps,
        "n_frames": traj.n_frames,
        "metrics": {},
        "notes": [],
    }

    if energy_res.get("available"):
        df = energy_res["dataframe"]
        n = len(df)
        h = max(1, n // 2)
        for col, label in [("E_model_eV", "Potential Energy (eV)"), ("E_per_atom_eV", "E/atom (eV)"), ("T_K", "Temperature (K)")]:
            if col in df.columns and df[col].notna().sum() >= 4:
                vals = df[col].to_numpy(dtype=np.float64)
                m1, s1 = float(np.nanmean(vals[:h])), float(np.nanstd(vals[:h], ddof=1))
                m2, s2 = float(np.nanmean(vals[h:])), float(np.nanstd(vals[h:], ddof=1))
                report["metrics"][col] = {
                    "label": label,
                    "first_half_mean": m1,
                    "first_half_std": s1,
                    "second_half_mean": m2,
                    "second_half_std": s2,
                    "delta": m2 - m1,
                }
        if "E_per_atom_eV" in report["metrics"]:
            de = abs(report["metrics"]["E_per_atom_eV"]["delta"])
            if de > 0.005:
                report["notes"].append(
                    f"前后半段单原子势能偏移 {de:.4f} eV/atom (>0.005 eV/atom)，说明前半段仍在弛豫，建议配合 --equil-skip-frac 0.3~0.5 仅分析后半段。"
                )
            else:
                report["notes"].append(
                    f"前后半段单原子势能偏移仅 {de:.5f} eV/atom，热力学能量已充分平稳。"
                )

    if coord_res.get("available"):
        for center, cdata in coord_res.get("centers", {}).items():
            dcn = abs(cdata["total_cn_delta"])
            report["metrics"][f"CN_{center}"] = {
                "label": f"{center} Total CN",
                "first_half_mean": cdata["total_cn_first_half"],
                "second_half_mean": cdata["total_cn_second_half"],
                "delta": cdata["total_cn_delta"],
            }
            if dcn > 0.15:
                report["notes"].append(
                    f"{center} 总配位数在前后半段变化 {cdata['total_cn_delta']:+.2f}，配位壳层仍在缓慢重组。"
                )

    if report["t_total_ps"] > 0 and report["t_total_ps"] < 1000.0:
        report["notes"].append(
            f"当前总采样时长 {report['t_total_ps']:.1f} ps（帧间隔 {report['dt_ps']:.2f} ps）：对局部配位/RDF/快配体(F)交换已足够充分，但对 298 K 聚合物体系的 Fickian 离子扩散通常需 ≥ 1–5 ns 或升温采样。"
        )
    return report
