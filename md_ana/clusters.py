"""PBC-aware local solvation cluster extraction around specified center elements.

Extracts spherical cutouts (default 5.0 Å around every Mn and Li ion) using exact
3D periodic minimum-image convention (MIC), centers each cluster at the origin (0, 0, 0)
so there are no periodic-boundary-broken bonds, and writes standard .xyz files plus a
summary CSV into a single `local_clusters/` directory.
"""
from __future__ import annotations

from collections import Counter
import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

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
    """Resolve 'last', 'first', 'first,last', or integer index list to sorted unique 0-based indices."""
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
    # Deduplicate preserving order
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
    whole_small_mol_max_atoms: int = 0,
) -> Dict[str, object]:
    """Extract PBC-wrapped local spherical clusters around all atoms of specified elements.

    Args:
        traj: Loaded MD Trajectory.
        outdir: Destination directory for all cluster .xyz files (e.g., `<analysis_out>/local_clusters`).
        element_cutoffs: Mapping of center element -> cutoff radius in Å, e.g., {'Mn': 5.0, 'Li': 5.0}.
        frames: Frame selector ('last', 'first', 'first,last', or comma-separated indices).
        whole_small_mol_max_atoms: If > 0, keep intact any covalent molecule with <= this many atoms
            when at least one of its atoms falls inside the cutoff (prevents truncating PF6-/EC/DMC).
    """
    if not element_cutoffs or traj.n_frames < 1:
        return {"available": False, "reason": "No elements specified or empty trajectory."}

    frame_indices = _resolve_frame_indices(frames, traj.n_frames)
    os.makedirs(outdir, exist_ok=True)

    # Optional molecular topology for whole small-molecule completion
    atom_to_mol: Dict[int, int] = {}
    mol_atoms: Dict[int, List[int]] = {}
    if whole_small_mol_max_atoms > 0:
        topo = _build_molecular_topology(traj)
        atom_to_mol = topo["atom_to_mol"]
        mol_atoms = topo["mol_atoms"]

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
                sel_ids = set(int(i) for i in np.where(sel_mask)[0])

                # Optional: complete small molecules (e.g., PF6-, EC, DMC, EMC) without pulling huge polymer chains
                if whole_small_mol_max_atoms > 0:
                    extra = set()
                    for aid in sel_ids:
                        mid = atom_to_mol.get(aid)
                        if mid is not None:
                            m_list = mol_atoms[mid]
                            if len(m_list) <= whole_small_mol_max_atoms:
                                extra.update(m_list)
                    sel_ids.update(extra)

                # Order: center atom first, then sorted by distance from center
                others = sorted((i for i in sel_ids if i != c_idx_int), key=lambda i: dists[i])
                ordered_ids = [c_idx_int] + others

                cl_syms = [str(traj.species[i]) for i in ordered_ids]
                cl_coords = rel_vecs[ordered_ids]
                cl_coords[0] = 0.0  # Center ion strictly at origin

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
                    f"n_atoms={len(ordered_ids)} pbc_mic=True formula={formula}"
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
