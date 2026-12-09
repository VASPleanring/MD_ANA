"""PBC-aware local solvation cluster extraction around specified center elements.

Extracts local solvation clusters (default 5.0 Å around every Mn and Li ion) using exact
3D periodic minimum-image convention (MIC) and BFS covalent-bond unwrapping so that:
  - Every small molecule (<= `whole_small_mol_max_atoms`, default 30: PF6-, EC, DMC, EMC,
    small chelators) with any atom inside `rcut` is extracted 100% complete with zero
    PBC-broken bonds.
  - For macromolecules (> `whole_small_mol_max_atoms`, e.g., 210-atom CMC polymer chains),
    touched rings (<=6-membered), coordinating functional groups (-COO-, -POx-, -OH), and
    bonded H atoms are cleanly completed so there are no single-atom or half-ring fragments.
  - Setting `whole_small_mol_max_atoms = -1` extracts ALL touched molecules completely
    regardless of size; setting `0` reverts to strict spherical atom-level cutoff.
"""
from __future__ import annotations

from collections import Counter, deque
import csv
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .coordination import _build_molecular_topology
from .io import Trajectory


def parse_cluster_spec(spec: Optional[str]) -> Dict[str, float]:
    """Parse 'Mn:5.0,Li:5.0' into {'Mn': 5.0, 'Li': 5.0}. Empty or 'none' returns {}."""
    if not spec:
        return {}
    s = str(spec).strip()
    if not s or s.lower() in ("none", "off", "false"):
        return {}
    out: Dict[str, float] = {}
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"--extract-clusters 格式应为 'Mn:5.0,Li:5.0'，无法解析: {item!r}")
        el, r_str = item.split(":", 1)
        r_val = float(r_str.strip())
        if r_val <= 0.0:
            raise ValueError(f"截断半径必须大于 0: {item!r}")
        out[el.strip()] = r_val
    return out


def _resolve_frame_indices(frames_spec: str, n_frames: int) -> List[int]:
    """Resolve 'last', 'first', 'first,last', or integer index list to unique 0-based indices."""
    if n_frames <= 0:
        return []
    spec = str(frames_spec or "last").strip().lower()
    raw: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "last":
            raw.append(n_frames - 1)
        elif tok == "first":
            raw.append(0)
        elif tok == "mid":
            raw.append(n_frames // 2)
        else:
            idx = int(tok)
            if idx < 0:
                idx = n_frames + idx
            if 0 <= idx < n_frames:
                raw.append(idx)
    if not raw:
        raw = [n_frames - 1]
    seen = set()
    out = []
    for i in raw:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _mic_vectors_from_center(
    pos: np.ndarray,
    center_pos: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return minimum-image displacement vectors d_j = MIC(r_j - r_c) and distances |d_j|."""
    diff = pos - center_pos[None, :]
    pbc_arr = np.asarray(pbc, dtype=bool)
    if np.any(pbc_arr) and abs(float(np.linalg.det(cell))) > 1e-12:
        inv_cell = np.linalg.inv(cell)
        frac = diff @ inv_cell
        for ax in range(3):
            if pbc_arr[ax]:
                frac[:, ax] -= np.round(frac[:, ax])
        diff = frac @ cell
    dists = np.linalg.norm(diff, axis=1)
    return diff, dists


def _mic_single(vec: np.ndarray, cell: np.ndarray, inv_cell: Optional[np.ndarray], pbc_arr: np.ndarray) -> np.ndarray:
    """Minimum-image of a single 3D displacement vector."""
    if inv_cell is None or not np.any(pbc_arr):
        return vec
    frac = vec @ inv_cell
    for ax in range(3):
        if pbc_arr[ax]:
            frac[ax] -= np.round(frac[ax])
    return frac @ cell


def _find_small_rings(adj: Dict[int, List[int]], nodes: Sequence[int], max_len: int = 6) -> List[Set[int]]:
    """Find all rings of length <= max_len inside a macromolecule."""
    rings: List[Set[int]] = []
    node_set = set(nodes)
    for u in nodes:
        for v in adj[u]:
            if v <= u or v not in node_set:
                continue
            q = deque([(u, [u])])
            visited = {u}
            while q:
                cur, path = q.popleft()
                if len(path) >= max_len:
                    continue
                for nxt in adj[cur]:
                    if cur == u and nxt == v:
                        continue
                    if nxt == v:
                        rings.append(set(path + [v]))
                        q.clear()
                        break
                    if nxt in node_set and nxt not in visited:
                        visited.add(nxt)
                        q.append((nxt, path + [nxt]))
    return rings


def _unwrap_selected_components_bfs(
    sel_ids: Set[int],
    center_idx: int,
    adj: Dict[int, List[int]],
    pos: np.ndarray,
    rel_vecs: np.ndarray,
    dists: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> Dict[int, np.ndarray]:
    """Unwrap every connected covalent component via BFS from its atom closest to center_idx.

    Guarantees that no molecule or completed polymer unit is ever split across PBC boundaries.
    """
    pbc_arr = np.asarray(pbc, dtype=bool)
    inv_cell = np.linalg.inv(cell) if (np.any(pbc_arr) and abs(float(np.linalg.det(cell))) > 1e-12) else None

    coords_map: Dict[int, np.ndarray] = {center_idx: np.zeros(3, dtype=np.float64)}
    remaining = set(sel_ids) - {center_idx}
    visited: Set[int] = {center_idx}

    # Process connected components of `remaining` in order of closest distance to center
    for start_node in sorted(remaining, key=lambda a: dists[a]):
        if start_node in visited:
            continue
        # Collect connected component inside `remaining`
        comp: List[int] = []
        stack = [start_node]
        comp_seen = {start_node}
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj.get(u, ()):
                if v in remaining and v not in comp_seen:
                    comp_seen.add(v)
                    stack.append(v)

        # Anchor at the atom in this component closest to the center ion
        seed = min(comp, key=lambda a: dists[a])
        coords_map[seed] = rel_vecs[seed].copy()
        visited.add(seed)
        q = deque([seed])
        while q:
            u = q.popleft()
            pu = coords_map[u]
            for v in adj.get(u, ()):
                if v in comp_seen and v not in visited:
                    bond_vec = _mic_single(pos[v] - pos[u], cell, inv_cell, pbc_arr)
                    coords_map[v] = pu + bond_vec
                    visited.add(v)
                    q.append(v)

    return coords_map


def _write_xyz(path: str, symbols: Sequence[str], coords: np.ndarray, comment: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{len(symbols)}\n")
        fh.write(f"{comment}\n")
        for s, xyz in zip(symbols, coords):
            fh.write(f"{s:2s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}\n")


def extract_local_clusters(
    traj: Trajectory,
    outdir: str,
    element_cutoffs: Dict[str, float],
    frames: str = "last",
    whole_small_mol_max_atoms: int = 30,
) -> Dict[str, object]:
    """Extract PBC-wrapped local clusters around all atoms of specified elements.

    Args:
        traj: Loaded MD Trajectory.
        outdir: Destination directory for all cluster .xyz files (e.g., `<analysis_out>/local_clusters`).
        element_cutoffs: Mapping of center element -> cutoff radius in Å, e.g., {'Mn': 5.0, 'Li': 5.0}.
        frames: Frame selector ('last', 'first', 'first,last', or comma-separated indices).
        whole_small_mol_max_atoms:
            - `> 0` (default 30): keep every covalent molecule with `<= N` atoms 100% intact
              (BFS PBC-unwrapped); for macromolecules `> N` atoms, complete touched rings (<=6),
              coordinating functional groups (-COO-, -POx-, -OH), and bonded H atoms.
            - `-1`: keep ALL touched covalent molecules 100% intact regardless of atom count.
            - `0`: strict spherical atom-level cutoff (no molecule completion).
    """
    if not element_cutoffs or traj.n_frames < 1:
        return {"available": False, "reason": "No elements specified or empty trajectory."}

    frame_indices = _resolve_frame_indices(frames, traj.n_frames)
    os.makedirs(outdir, exist_ok=True)

    # Build covalent molecular topology (and ring membership for macromolecules if needed)
    topo = _build_molecular_topology(traj)
    adj: Dict[int, List[int]] = topo["adj"]
    atom_to_mol: Dict[int, int] = topo["atom_to_mol"]
    mol_atoms: Dict[int, List[int]] = topo["mol_atoms"]

    atom_rings: Dict[int, List[Set[int]]] = {}
    if whole_small_mol_max_atoms > 0:
        for mid, aids in mol_atoms.items():
            if len(aids) > whole_small_mol_max_atoms:
                for rset in _find_small_rings(adj, aids, max_len=6):
                    for a in rset:
                        atom_rings.setdefault(a, []).append(rset)

    records: List[Dict[str, object]] = []
    counts_by_element: Dict[str, int] = {}
    multi_frame = len(frame_indices) > 1

    for f_idx in frame_indices:
        pos = traj.positions[f_idx]
        cell = traj.cells[f_idx]
        t_ps = float(traj.times_ps[f_idx])

        for elem, rcut in element_cutoffs.items():
            center_ids = traj.indices(elem)
            if len(center_ids) == 0:
                continue
            counts_by_element.setdefault(elem, 0)

            for rank, c_idx in enumerate(center_ids, start=1):
                c_idx_int = int(c_idx)
                rel_vecs, dists = _mic_vectors_from_center(pos, pos[c_idx_int], cell, traj.pbc)
                sel_mask = dists <= float(rcut)
                sel_mask[c_idx_int] = True
                in_ids = set(int(i) for i in np.where(sel_mask)[0])
                sel_ids = set(in_ids)

                n_whole_mols = 0
                n_poly_units = 0
                touched_mols = set(atom_to_mol[a] for a in in_ids if a in atom_to_mol)

                if whole_small_mol_max_atoms != 0:
                    for mid in touched_mols:
                        m_list = mol_atoms[mid]
                        if whole_small_mol_max_atoms < 0 or len(m_list) <= whole_small_mol_max_atoms:
                            sel_ids.update(m_list)
                            n_whole_mols += 1
                        else:
                            # Macromolecule (> max_atoms): complete touched rings + coordinating groups + bonded H
                            n_poly_units += 1
                            touched_in_mol = [a for a in m_list if a in in_ids]
                            seeds = set(touched_in_mol)
                            for a in touched_in_mol:
                                if traj.species[a] in ("H", "O", "F", "N"):
                                    seeds.update(adj.get(a, ()))
                            for s in list(seeds):
                                sel_ids.add(s)
                                for rset in atom_rings.get(s, ()):
                                    sel_ids.update(rset)
                                # Include terminal coordinating oxygens/fluorines & hydroxyl H attached to s
                                for nb in adj.get(s, ()):
                                    if traj.species[nb] in ("H", "O", "F") and len(adj.get(nb, ())) <= 2:
                                        sel_ids.add(nb)
                                        for nb2 in adj.get(nb, ()):
                                            if traj.species[nb2] == "H":
                                                sel_ids.add(nb2)
                    # Attach all H atoms directly bonded to any included heavy atom
                    for a in list(sel_ids):
                        for nb in adj.get(a, ()):
                            if traj.species[nb] == "H":
                                sel_ids.add(nb)

                # Unwrap all selected molecules/units via BFS along covalent bonds (no PBC splits!)
                coords_map = _unwrap_selected_components_bfs(
                    sel_ids, c_idx_int, adj, pos, rel_vecs, dists, cell, traj.pbc
                )

                others = sorted(
                    (i for i in sel_ids if i != c_idx_int),
                    key=lambda i: float(np.linalg.norm(coords_map[i])),
                )
                ordered_ids = [c_idx_int] + others

                cl_syms = [str(traj.species[i]) for i in ordered_ids]
                cl_coords = np.array([coords_map[i] for i in ordered_ids], dtype=np.float64)
                cl_coords[0] = 0.0

                comp = Counter(cl_syms)
                formula = "".join(f"{el}{comp[el]}" for el in sorted(comp))
                r_tag = f"{rcut:g}".replace(".", "p")
                if multi_frame:
                    fname = f"f{f_idx:04d}_{elem}_{rank:02d}_idx{c_idx_int:04d}_r{r_tag}A.xyz"
                else:
                    fname = f"{elem}_{rank:02d}_idx{c_idx_int:04d}_r{r_tag}A.xyz"
                fpath = os.path.join(outdir, fname)

                comment = (
                    f"center={elem} center_rank={rank} center_atom_idx={c_idx_int} "
                    f"frame={f_idx} t_ps={t_ps:.3f} rcut_A={rcut:.2f} "
                    f"whole_mol_max={whole_small_mol_max_atoms} whole_mols={n_whole_mols} "
                    f"poly_units={n_poly_units} n_atoms={len(ordered_ids)} pbc_mic_bfs=True formula={formula}"
                )
                _write_xyz(fpath, cl_syms, cl_coords, comment)

                counts_by_element[elem] += 1
                records.append({
                    "filename": fname,
                    "center_element": elem,
                    "center_rank": rank,
                    "center_atom_idx": c_idx_int,
                    "frame": f_idx,
                    "t_ps": round(t_ps, 3),
                    "rcut_A": float(rcut),
                    "whole_mol_max": int(whole_small_mol_max_atoms),
                    "n_whole_mols": n_whole_mols,
                    "n_poly_units": n_poly_units,
                    "n_atoms": len(ordered_ids),
                    "formula": formula,
                })

    summary_csv = os.path.join(outdir, "clusters_summary.csv")
    if records:
        with open(summary_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    return {
        "available": len(records) > 0,
        "outdir": os.path.abspath(outdir),
        "element_cutoffs": {k: float(v) for k, v in element_cutoffs.items()},
        "frames_extracted": frame_indices,
        "whole_small_mol_max_atoms": int(whole_small_mol_max_atoms),
        "total_clusters": len(records),
        "counts_by_element": counts_by_element,
        "summary_csv": summary_csv if records else None,
        "records": records,
    }
