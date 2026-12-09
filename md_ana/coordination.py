"""Chemical-environment identification, coordination transfer tracking,
N-chelator molecule-level Mn locking & chelator mobility analysis,
and first-half vs second-half NVT stationarity diagnostics."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .io import ATOMIC_MASSES, Trajectory, mic_distance_matrix
from .msd import compute_local_beta, fit_diffusion, msd_fft_per_atom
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

    atom_to_mol: Dict[int, int] = {}
    mol_atoms: Dict[int, List[int]] = {}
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
        mol_atoms[mol_id] = sorted(comp)
        for x in comp:
            atom_to_mol[x] = mol_id
        mol_id += 1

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
        "adj": adj,
        "ligand_indices": ligand_indices,
        "atom_group": atom_group,
        "atom_to_mol": atom_to_mol,
        "mol_atoms": mol_atoms,
        "mol_formulas": mol_formulas,
        "molecule_counts": dict(mol_counts.most_common()),
        "ligand_group_counts": dict(Counter(atom_group.values()).most_common()),
    }


def _unwrap_molecule_whole_frame0(
    mol_atom_ids: List[int],
    adj: Dict[int, List[int]],
    pos0: np.ndarray,
    cell0: np.ndarray,
    pbc: Tuple[bool, bool, bool],
) -> np.ndarray:
    """Reconstruct whole-molecule coordinates on frame 0 using BFS along covalent bonds."""
    inv_cell0 = np.linalg.inv(cell0)
    pbc_arr = np.asarray(pbc, dtype=bool)
    local_pos: Dict[int, np.ndarray] = {mol_atom_ids[0]: pos0[mol_atom_ids[0]].copy()}
    queue = [mol_atom_ids[0]]
    mol_set = set(mol_atom_ids)
    while queue:
        u = queue.pop(0)
        pu = local_pos[u]
        for v in adj[u]:
            if v in mol_set and v not in local_pos:
                dr = pos0[v] - pu
                frac = dr @ inv_cell0
                frac[:, ] = np.where(pbc_arr, frac - np.round(frac), frac)
                local_pos[v] = pu + frac @ cell0
                queue.append(v)
    return np.array([local_pos.get(a, pos0[a]) for a in mol_atom_ids], dtype=np.float64)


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
    edge_win = max(1, min(10, n_frames // 20))

    center_results: Dict[str, object] = {}

    for center in centers:
        c_idx = traj.indices(center)
        if len(c_idx) == 0:
            continue

        rcut_vec = np.array(
            [eff_cutoffs.get((center, el), 2.75) for el in lig_elems],
            dtype=np.float64,
        )

        contacts = np.zeros((n_frames, len(c_idx), len(lig_idx_arr)), dtype=np.bool_)
        for t in range(n_frames):
            dmat = mic_distance_matrix(
                traj.positions[t, c_idx], traj.positions[t, lig_idx_arr], traj.cells[t], traj.pbc
            )
            contacts[t] = dmat <= rcut_vec[None, :]

        group_cn_t: Dict[str, np.ndarray] = {}
        group_summary: Dict[str, Dict[str, float]] = {}
        for grp in all_groups:
            g_mask = np.array([lg == grp for lg in lig_groups], dtype=bool)
            if not np.any(g_mask):
                continue
            cn_g_per_ion = np.sum(contacts[:, :, g_mask], axis=2)
            cn_g_t = np.mean(cn_g_per_ion, axis=1)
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

        s0 = contacts[0]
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


def analyze_chelator_chelation_and_mobility(
    traj: Trajectory,
    unwrapped: Optional[np.ndarray] = None,
    chelator_element: str = "N",
    target_metal: str = "Mn",
    rcut_A: float = 2.80,
    fit_frac: Optional[Tuple[float, float]] = None,
    fit_min_lag_frac: float = 0.10,
    fit_max_lag_frac: float = 0.50,
) -> Dict[str, object]:
    """Molecule-level analysis of N-containing chelators:
      1) Persistent chelation & denticity of chelators to each target metal (Mn),
         testing whether Mn transfers from its initial chelator molecule(s).
      2) Chelator Center-of-Mass (COM) MSD, RMSD, and diffusion coefficient
         (overall, Mn-bound chelators vs unbound chelators).
      3) Mobility comparison: chelated Mn vs unchelated Mn vs chelator COM.
    """
    if traj.n_frames < 2:
        return {"available": False, "reason": "Requires >= 2 frames for chelator dynamics."}

    topo = _build_molecular_topology(traj)
    mol_atoms: Dict[int, List[int]] = topo["mol_atoms"]
    mol_formulas: Dict[int, str] = topo["mol_formulas"]
    adj = topo["adj"]
    sp = traj.species

    chelator_mids = sorted(
        mid for mid, atoms in mol_atoms.items()
        if any(sp[i] == chelator_element for i in atoms)
    )
    if not chelator_mids:
        return {"available": False, "reason": f"No {chelator_element}-containing chelator molecules found."}

    n_frames = traj.n_frames
    n_chel = len(chelator_mids)
    dt_ps = traj.dt_ps
    lags_ps = np.arange(n_frames, dtype=np.float64) * dt_ps
    chel_formulas = Counter(mol_formulas[m] for m in chelator_mids)

    # 1. Build unwrapped COM trajectory for each chelator molecule (T, N_chel, 3)
    pos_u = unwrapped if unwrapped is not None else traj.positions
    chel_com_u = np.zeros((n_frames, n_chel, 3), dtype=np.float64)
    chel_donor_atoms: List[List[int]] = []

    for ci, mid in enumerate(chelator_mids):
        aids = mol_atoms[mid]
        chel_donor_atoms.append([i for i in aids if sp[i] in ("O", "N", "S")])
        masses = np.array([ATOMIC_MASSES.get(str(sp[i]), 12.0) for i in aids], dtype=np.float64)
        w = masses / np.sum(masses)
        # Reconstruct whole molecule on frame 0 and apply unwrapped displacements
        whole0 = _unwrap_molecule_whole_frame0(aids, adj, traj.positions[0], traj.cells[0], traj.pbc)
        disp_atoms = pos_u[:, aids, :] - pos_u[0:1, aids, :]  # (T, n_a, 3)
        whole_t = whole0[None, :, :] + disp_atoms
        chel_com_u[:, ci, :] = np.tensordot(whole_t, w, axes=([1], [0]))

    # 2. Chelator COM MSD & Diffusion (all chelators)
    msd_chel_atom, _ = msd_fft_per_atom(chel_com_u)
    msd_chel_tot = np.mean(msd_chel_atom, axis=1)
    msd_chel_std = np.std(msd_chel_atom, axis=1, ddof=1) if n_chel > 1 else np.zeros_like(msd_chel_tot)
    fit_chel_all = fit_diffusion(
        lags_ps, msd_chel_tot, msd_atom=msd_chel_atom,
        fit_frac=fit_frac, total_frames=n_frames,
        auto_linear_region=(fit_frac is None), fit_min_lag_frac=fit_min_lag_frac, fit_max_lag_frac=fit_max_lag_frac,
    )
    beta_chel = compute_local_beta(lags_ps, msd_chel_tot, max_lag_idx=max(5, int(n_frames * 0.85)))

    # 3. Molecule-level Mn <-> Chelator chelation tracking
    m_idx = traj.indices(target_metal)
    n_m = len(m_idx)
    edge_win = max(1, min(10, n_frames // 20))

    # denticity[t, mi, ci] = number of donor atoms of chelator ci within rcut_A of metal mi at frame t
    denticity = np.zeros((n_frames, n_m, n_chel), dtype=np.int16)
    if n_m > 0:
        for t in range(n_frames):
            m_pos = traj.positions[t, m_idx]
            for ci, donors in enumerate(chel_donor_atoms):
                if not donors:
                    continue
                dmat = mic_distance_matrix(m_pos, traj.positions[t, donors], traj.cells[t], traj.pbc)
                denticity[t, :, ci] = np.sum(dmat <= rcut_A, axis=1)

    bound_mat = denticity > 0  # (T, n_m, n_chel)
    total_denticity_t = np.sum(denticity, axis=2)  # (T, n_m)

    # Individual Mn MSD & per-Mn chelation records
    mn_records: List[Dict[str, object]] = []
    mn_chel_dist_t: Dict[str, np.ndarray] = {}
    chelated_mn_indices: List[int] = []
    unchelated_mn_indices: List[int] = []
    bound_chel_ci_set = set()

    if n_m > 0:
        mn_pos_u = pos_u[:, m_idx, :]
        msd_mn_atom, _ = msd_fft_per_atom(mn_pos_u)
        half_idx = min(n_frames - 1, max(1, n_frames // 2))

        for mi in range(n_m):
            init_c = set(np.where(np.mean(bound_mat[:edge_win, mi, :], axis=0) >= 0.5)[0].tolist())
            final_c = set(np.where(np.mean(bound_mat[-edge_win:, mi, :], axis=0) >= 0.5)[0].tolist())
            ever_c = set(np.where(np.any(bound_mat[:, mi, :], axis=0))[0].tolist())

            mean_bound_frac = float(np.mean(np.any(bound_mat[:, mi, :], axis=1)))
            if mean_bound_frac >= 0.5:
                chelated_mn_indices.append(mi)
            else:
                unchelated_mn_indices.append(mi)

            for ci in ever_c:
                if float(np.mean(bound_mat[:, mi, ci])) >= 0.5:
                    bound_chel_ci_set.add(ci)

            # Persistence with initial chelator molecule(s)
            if init_c:
                init_list = sorted(init_c)
                still_init_t = np.any(bound_mat[:, mi, init_list], axis=1)
                init_retention_frac = float(np.mean(still_init_t))
                transferred_to_new = bool(len(final_c - init_c) > 0)
                dissociated_from_init = bool(len(init_c - final_c) > 0)

                # Primary initial chelator (highest initial denticity)
                prim_ci = max(init_list, key=lambda c: float(np.mean(denticity[:edge_win, mi, c])))
                # MIC distance between Mn and primary chelator COM along time
                d_com = np.zeros(n_frames, dtype=np.float64)
                for t in range(n_frames):
                    # Wrapped COM approx via MIC shift from frame 0
                    diff = mn_pos_u[t, mi] - chel_com_u[t, prim_ci]
                    inv_c = np.linalg.inv(traj.cells[t])
                    frac = diff @ inv_c
                    frac = np.where(np.asarray(traj.pbc, dtype=bool), frac - np.round(frac), frac)
                    d_com[t] = float(np.linalg.norm(frac @ traj.cells[t]))
                mn_chel_dist_t[f"{target_metal}#{mi+1}–Mol#{chelator_mids[prim_ci]}"] = d_com
                com_dist_mean = float(np.mean(d_com))
                com_dist_std = float(np.std(d_com, ddof=1)) if n_frames > 1 else 0.0
                status = (
                    "persistently_chelated"
                    if (init_retention_frac >= 0.90 and not transferred_to_new and not dissociated_from_init)
                    else ("chelator_transferred" if transferred_to_new else "partially_dissociated")
                )
            else:
                init_retention_frac = float("nan")
                transferred_to_new = bool(len(final_c) > 0)
                dissociated_from_init = False
                com_dist_mean = float("nan")
                com_dist_std = float("nan")
                status = "captured_by_chelator" if len(final_c) > 0 else "unchelated"

            mn_rmsd_half = float(np.sqrt(max(0.0, msd_mn_atom[half_idx, mi])))
            mn_records.append({
                "ion_rank": mi + 1,
                "atom_index": int(m_idx[mi]),
                "init_chelator_mols": [int(chelator_mids[c]) for c in sorted(init_c)],
                "final_chelator_mols": [int(chelator_mids[c]) for c in sorted(final_c)],
                "mean_denticity": float(np.mean(total_denticity_t[:, mi])),
                "max_denticity": int(np.max(total_denticity_t[:, mi])),
                "bound_time_frac": mean_bound_frac,
                "init_chelator_retention_frac": init_retention_frac,
                "transferred_to_new_chelator": transferred_to_new,
                "dissociated_from_initial": dissociated_from_init,
                "com_dist_mean_A": com_dist_mean,
                "com_dist_std_A": com_dist_std,
                "rmsd_at_half_T_A": mn_rmsd_half,
                "status": status,
            })

        # Compare chelated Mn vs unchelated Mn MSD
        def _sub_msd(indices: List[int]) -> Optional[Dict[str, object]]:
            if not indices:
                return None
            sub_a = msd_mn_atom[:, indices]
            sub_tot = np.mean(sub_a, axis=1)
            sub_fit = fit_diffusion(
                lags_ps, sub_tot, msd_atom=sub_a,
                fit_frac=fit_frac, total_frames=n_frames,
                auto_linear_region=(fit_frac is None), fit_min_lag_frac=fit_min_lag_frac, fit_max_lag_frac=fit_max_lag_frac,
            )
            return {"count": len(indices), "msd_A2": sub_tot, "fit": sub_fit}

        chelated_mn_msd = _sub_msd(chelated_mn_indices)
        unchelated_mn_msd = _sub_msd(unchelated_mn_indices)
    else:
        chelated_mn_msd = None
        unchelated_mn_msd = None

    # Compare Mn-bound chelators vs free chelators COM MSD
    bound_ci_list = sorted(bound_chel_ci_set)
    free_ci_list = [ci for ci in range(n_chel) if ci not in bound_chel_ci_set]

    def _chel_sub_msd(ci_list: List[int]) -> Optional[Dict[str, object]]:
        if not ci_list:
            return None
        sub_a = msd_chel_atom[:, ci_list]
        sub_tot = np.mean(sub_a, axis=1)
        sub_fit = fit_diffusion(
            lags_ps, sub_tot, msd_atom=sub_a,
            fit_frac=fit_frac, total_frames=n_frames,
            auto_linear_region=(fit_frac is None), fit_min_lag_frac=fit_min_lag_frac, fit_max_lag_frac=fit_max_lag_frac,
        )
        return {"count": len(ci_list), "msd_A2": sub_tot, "fit": sub_fit}

    return {
        "available": True,
        "chelator_element": chelator_element,
        "target_metal": target_metal,
        "rcut_A": float(rcut_A),
        "n_chelators": n_chel,
        "chelator_formulas": dict(chel_formulas),
        "chelator_mol_ids": chelator_mids,
        "times_ps": traj.times_ps,
        "lags_ps": lags_ps,
        "chelator_msd": {
            "count": n_chel,
            "msd_total_A2": msd_chel_tot,
            "msd_std_A2": msd_chel_std,
            "fit": fit_chel_all,
            "local_beta": beta_chel,
        },
        "bound_chelator_msd": _chel_sub_msd(bound_ci_list),
        "free_chelator_msd": _chel_sub_msd(free_ci_list),
        "chelated_metal_msd": chelated_mn_msd,
        "unchelated_metal_msd": unchelated_mn_msd,
        "total_denticity_t": total_denticity_t,
        "mn_chelator_com_dist_t": mn_chel_dist_t,
        "per_metal": mn_records,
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
