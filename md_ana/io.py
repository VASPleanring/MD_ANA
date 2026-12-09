"""Trajectory and workflow log I/O for equil21_fast.py and general MD trajectories.

Supports:
  - Multi-frame extxyz (.xyz / .extxyz) via a fast pure-NumPy parser (no ASE required)
  - ASE .traj files (automatically uses ase.io when installed)
  - equil21_fast.py output directories (timeseries.csv, equil_log.json, run_meta.json,
    step_*.xyz / step_*.traj, final_equilibrated.xyz)
  - Exact PBC unwrapping for both constant-cell NVT and variable-cell NPT trajectories
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Standard atomic masses (amu) for density / COM calculations without ASE
ATOMIC_MASSES: Dict[str, float] = {
    "H": 1.00794, "Li": 6.941, "B": 10.811, "C": 12.0107, "N": 14.0067,
    "O": 15.9994, "F": 18.9984, "Na": 22.98977, "Mg": 24.305, "Al": 26.9815,
    "Si": 28.0855, "P": 30.97376, "S": 32.065, "Cl": 35.453, "K": 39.0983,
    "Ca": 40.078, "Ti": 47.867, "V": 50.9415, "Cr": 51.9961, "Mn": 54.93804,
    "Fe": 55.845, "Co": 58.93319, "Ni": 58.6934, "Cu": 63.546, "Zn": 65.38,
    "Br": 79.904, "I": 126.90447,
}

_KV_RE = re.compile(r'(\w+)=("([^"]*)"|(\S+))')


@dataclasses.dataclass
class Trajectory:
    """In-memory representation of an MD trajectory."""
    species: np.ndarray            # (N,) str
    positions: np.ndarray          # (T, N, 3) float64, Å (wrapped as stored)
    cells: np.ndarray              # (T, 3, 3) float64, Å (row vectors)
    times_ps: np.ndarray           # (T,) float64, ps
    pbc: np.ndarray                # (3,) bool
    energies_eV: Optional[np.ndarray] = None      # (T,) float64 or None
    temperatures_K: Optional[np.ndarray] = None   # (T,) float64 or None
    momenta: Optional[np.ndarray] = None          # (T, N, 3) float64 or None
    metadata: Dict = dataclasses.field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[1])

    @property
    def dt_ps(self) -> float:
        if self.n_frames < 2:
            return 0.0
        diffs = np.diff(self.times_ps)
        return float(np.median(diffs))

    def masses(self) -> np.ndarray:
        return np.array([ATOMIC_MASSES.get(str(s), 12.0) for s in self.species], dtype=np.float64)

    def indices(self, element: str) -> np.ndarray:
        return np.where(self.species == element)[0]

    def volumes(self) -> np.ndarray:
        return np.abs(np.linalg.det(self.cells))

    def densities_gcm3(self) -> np.ndarray:
        total_mass = float(np.sum(self.masses()))
        return total_mass / self.volumes() * 1.66053906660

    def slice_frames(self, start: int = 0, stop: Optional[int] = None, stride: int = 1) -> "Trajectory":
        sl = slice(start, stop, stride)
        return Trajectory(
            species=self.species.copy(),
            positions=self.positions[sl].copy(),
            cells=self.cells[sl].copy(),
            times_ps=self.times_ps[sl].copy(),
            pbc=self.pbc.copy(),
            energies_eV=None if self.energies_eV is None else self.energies_eV[sl].copy(),
            temperatures_K=None if self.temperatures_K is None else self.temperatures_K[sl].copy(),
            momenta=None if self.momenta is None else self.momenta[sl].copy(),
            metadata=dict(self.metadata),
        )


def _parse_extxyz_comment(comment: str) -> Dict[str, str]:
    info: Dict[str, str] = {}
    for m in _KV_RE.finditer(comment):
        key = m.group(1)
        val = m.group(3) if m.group(3) is not None else m.group(4)
        info[key] = val
    return info


def _parse_properties(prop_str: Optional[str]) -> Tuple[int, int, Optional[int]]:
    """Return (species_col, pos_col, momenta_col) from extxyz Properties string."""
    if not prop_str:
        return 0, 1, None
    tokens = prop_str.split(":")
    col = 0
    sp_col, pos_col, mom_col = 0, 1, None
    for i in range(0, len(tokens) - 2, 3):
        name, _dtype, count = tokens[i], tokens[i + 1], int(tokens[i + 2])
        if name == "species":
            sp_col = col
        elif name == "pos":
            pos_col = col
        elif name in ("momenta", "vel", "velocities"):
            mom_col = col
        col += count
    return sp_col, pos_col, mom_col


def load_extxyz(
    path: str,
    dt_frame_ps: float = 1.0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    default_cell: Optional[Sequence[float]] = None,
) -> Trajectory:
    """Fast pure-Python/NumPy reader for single- or multi-frame extxyz files."""
    positions_list: List[np.ndarray] = []
    cells_list: List[np.ndarray] = []
    times_list: List[float] = []
    energies_list: List[float] = []
    temps_list: List[float] = []
    momenta_list: List[np.ndarray] = []
    species_ref: Optional[np.ndarray] = None
    pbc_ref = np.array([True, True, True], dtype=bool)
    has_energy = True
    has_temp = True
    has_momenta = True

    frame_idx = 0
    with open(path, "r", encoding="utf-8") as f:
        while True:
            header = f.readline()
            if not header:
                break
            header = header.strip()
            if not header:
                continue
            n_atoms = int(header)
            comment = f.readline().strip()

            keep = (frame_idx >= start) and (stop is None or frame_idx < stop) and ((frame_idx - start) % stride == 0)
            if not keep:
                for _ in range(n_atoms):
                    f.readline()
                frame_idx += 1
                if stop is not None and frame_idx >= stop:
                    break
                continue

            info = _parse_extxyz_comment(comment)
            sp_col, pos_col, mom_col = _parse_properties(info.get("Properties"))

            # Cell / Lattice
            if "Lattice" in info:
                vals = [float(x) for x in info["Lattice"].split()]
                if len(vals) == 9:
                    cell = np.array(vals, dtype=np.float64).reshape(3, 3)
                elif len(vals) == 3:
                    cell = np.diag(vals).astype(np.float64)
                else:
                    raise ValueError(f"Unsupported Lattice format in frame {frame_idx}: {info['Lattice']}")
            elif default_cell is not None:
                c = np.asarray(default_cell, dtype=np.float64)
                cell = np.diag(c) if c.shape == (3,) else c.reshape(3, 3)
            elif "cell" in info:
                val = float(info["cell"])
                cell = np.diag([val, val, val])
            else:
                cell = np.zeros((3, 3), dtype=np.float64)

            if "pbc" in info:
                pbc_ref = np.array([tok.upper().startswith("T") for tok in info["pbc"].split()[:3]], dtype=bool)

            # Time
            t_val = None
            for tk in ("time_ps", "t_ps", "Time", "time"):
                if tk in info:
                    try:
                        t_val = float(info[tk])
                        if tk in ("Time", "time") and "fs" in comment.lower():
                            t_val *= 1e-3
                        break
                    except ValueError:
                        pass
            if t_val is None:
                t_val = frame_idx * dt_frame_ps

            # Energy
            e_val = None
            for ek in ("energy", "Energy", "E_model_eV", "free_energy"):
                if ek in info:
                    try:
                        e_val = float(info[ek])
                        break
                    except ValueError:
                        pass
            if e_val is None:
                has_energy = False

            temp_val = None
            for tk in ('T_K', 'temperature', 'temp', 'Temp'):
                if tk in info:
                    try:
                        temp_val = float(info[tk])
                        break
                    except ValueError:
                        pass
            if temp_val is None:
                has_temp = False

            sp_frame = []
            pos_frame = np.empty((n_atoms, 3), dtype=np.float64)
            mom_frame = np.empty((n_atoms, 3), dtype=np.float64) if mom_col is not None else None
            if mom_col is None:
                has_momenta = False

            for i in range(n_atoms):
                parts = f.readline().split()
                if species_ref is None:
                    sp_frame.append(parts[sp_col])
                pos_frame[i, 0] = float(parts[pos_col])
                pos_frame[i, 1] = float(parts[pos_col + 1])
                pos_frame[i, 2] = float(parts[pos_col + 2])
                if mom_frame is not None and len(parts) >= mom_col + 3:
                    mom_frame[i, 0] = float(parts[mom_col])
                    mom_frame[i, 1] = float(parts[mom_col + 1])
                    mom_frame[i, 2] = float(parts[mom_col + 2])

            if species_ref is None:
                species_ref = np.array(sp_frame, dtype="U8")

            positions_list.append(pos_frame)
            cells_list.append(cell)
            times_list.append(t_val)
            if has_energy and e_val is not None:
                energies_list.append(e_val)
            if has_temp and temp_val is not None:
                temps_list.append(temp_val)
            if has_momenta and mom_frame is not None:
                momenta_list.append(mom_frame)

            frame_idx += 1
            if stop is not None and frame_idx >= stop:
                break

    if not positions_list or species_ref is None:
        raise ValueError(f"No frames loaded from {path}")

    times_arr = np.array(times_list, dtype=np.float64)
    pos_arr = np.stack(positions_list, axis=0)
    cell_arr = np.stack(cells_list, axis=0)
    e_arr = np.array(energies_list, dtype=np.float64) if has_energy and len(energies_list) == len(positions_list) else None
    t_arr = np.array(temps_list, dtype=np.float64) if has_temp and len(temps_list) == len(positions_list) else None
    m_arr = np.stack(momenta_list, axis=0) if has_momenta and len(momenta_list) == len(positions_list) else None

    # Deduplicate consecutive identical timestamps (e.g. duplicate t=0.0 snapshot)
    n_dedup = 0
    if len(times_arr) >= 2:
        keep = np.ones(len(times_arr), dtype=bool)
        keep[1:] = np.diff(times_arr) > 1e-12
        n_dedup = int(np.sum(~keep))
        if n_dedup > 0 and np.sum(keep) >= 1:
            times_arr = times_arr[keep]
            pos_arr = pos_arr[keep]
            cell_arr = cell_arr[keep]
            if e_arr is not None:
                e_arr = e_arr[keep]
            if t_arr is not None:
                t_arr = t_arr[keep]
            if m_arr is not None:
                m_arr = m_arr[keep]

    return Trajectory(
        species=species_ref,
        positions=pos_arr,
        cells=cell_arr,
        times_ps=times_arr,
        pbc=pbc_ref,
        energies_eV=e_arr,
        temperatures_K=t_arr,
        momenta=m_arr,
        metadata={"source": os.path.abspath(path), "format": "extxyz",
                  "total_frames_scanned": frame_idx, "deduplicated_frames": n_dedup},
    )


def load_ase_trajectory(
    path: str,
    dt_frame_ps: float = 1.0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Trajectory:
    """Load an ASE .traj or any ASE-readable trajectory file (requires ase)."""
    try:
        from ase.io import read as ase_read
    except ImportError as exc:
        raise ImportError(
            f"Reading '{path}' requires ASE (`pip install ase`). "
            "Alternatively, convert to .xyz/.extxyz which md_ana parses natively."
        ) from exc

    index_str = f"{start}:{'' if stop is None else stop}:{stride}"
    frames = ase_read(path, index=index_str)
    if not isinstance(frames, list):
        frames = [frames]
    if not frames:
        raise ValueError(f"No frames loaded from {path}")

    species = np.array(frames[0].get_chemical_symbols(), dtype="U8")
    positions = np.stack([a.get_positions() for a in frames], axis=0).astype(np.float64)
    cells = np.stack([np.array(a.cell) for a in frames], axis=0).astype(np.float64)
    pbc = np.array(frames[0].get_pbc(), dtype=bool)

    times = []
    energies = []
    has_e = True
    for idx, a in enumerate(frames):
        t = a.info.get("t_ps", a.info.get("time_ps", (start + idx * stride) * dt_frame_ps))
        times.append(float(t))
        e = a.info.get("energy", None)
        if e is None and a.calc is not None:
            try:
                e = float(a.get_potential_energy())
            except Exception:
                e = None
        if e is None:
            has_e = False
        else:
            energies.append(float(e))

    return Trajectory(
        species=species,
        positions=positions,
        cells=cells,
        times_ps=np.array(times, dtype=np.float64),
        pbc=pbc,
        energies_eV=np.array(energies, dtype=np.float64) if has_e and len(energies) == len(frames) else None,
        metadata={"source": os.path.abspath(path), "format": "ase"},
    )



def load_prod_npz(
    prod_dir: str,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
) -> Trajectory:
    """Load unwrapped production trajectory chunks (meta.json + chunk_*.npz) written by equil21_fast.py v2."""
    meta_path = os.path.join(prod_dir, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    chunks = sorted(
        [f for f in os.listdir(prod_dir) if re.match(r"^chunk_\d+\.npz$", f)]
    )
    if not chunks:
        raise FileNotFoundError(f"No chunk_*.npz files found in {prod_dir}")
    pos_list, cell_list, t_list = [], [], []
    for cf in chunks:
        z = np.load(os.path.join(prod_dir, cf))
        pos_list.append(z["pos"].astype(np.float64))
        cell_list.append(z["cell"].astype(np.float64))
        t_list.append(z["t_rel_ps"].astype(np.float64) if "t_rel_ps" in z else z["t_ps"].astype(np.float64))
    pos = np.concatenate(pos_list, axis=0)[start:stop:stride]
    cells = np.concatenate(cell_list, axis=0)[start:stop:stride]
    times = np.concatenate(t_list, axis=0)[start:stop:stride]
    species = np.array(meta["symbols"], dtype="U8")
    return Trajectory(
        species=species,
        positions=pos,
        cells=cells,
        times_ps=times,
        pbc=np.array([True, True, True], dtype=bool),
        metadata={"source": os.path.abspath(prod_dir), "format": "equil21_v2_npz", "unwrapped": True, "meta": meta},
    )


def load_trajectory(
    path: str,
    dt_frame_ps: float = 1.0,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    default_cell: Optional[Sequence[float]] = None,
) -> Trajectory:
    """Auto-dispatch trajectory loader for .xyz/.extxyz, .traj, or equil21_fast.py directory."""
    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, "meta.json")) and any(re.match(r"^chunk_\d+\.npz$", f) for f in os.listdir(path)):
            return load_prod_npz(path, start=start, stop=stop, stride=stride)
        # Load step_XX.xyz or step_XX.traj from an equil21_fast.py output directory
        xyz_steps = sorted(
            [f for f in os.listdir(path) if re.match(r"^step_\d+\.xyz$", f)]
        )
        if xyz_steps:
            trajs = [load_extxyz(os.path.join(path, f), dt_frame_ps=dt_frame_ps) for f in xyz_steps]
            times = np.arange(len(trajs), dtype=np.float64) * dt_frame_ps
            # Try to attach actual cumulative times from equil_log.json if available
            log_path = os.path.join(path, "equil_log.json")
            if os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8") as fh:
                    rows = json.load(fh)
                t_map = {0: 0.0}
                t_cum = 0.0
                for r in rows:
                    t_cum += float(r.get("duration_ps", 0.0))
                    t_map[int(r["step"])] = t_cum
                times = np.array([
                    t_map.get(int(re.search(r"(\d+)", f).group(1)), i * dt_frame_ps)
                    for i, f in enumerate(xyz_steps)
                ], dtype=np.float64)
            return Trajectory(
                species=trajs[0].species,
                positions=np.concatenate([tr.positions for tr in trajs], axis=0),
                cells=np.concatenate([tr.cells for tr in trajs], axis=0),
                times_ps=times,
                pbc=trajs[0].pbc,
                metadata={"source": os.path.abspath(path), "format": "equil21_steps", "files": xyz_steps},
            )
        final_xyz = os.path.join(path, "final_equilibrated.xyz")
        if os.path.exists(final_xyz):
            return load_extxyz(final_xyz, dt_frame_ps=dt_frame_ps, default_cell=default_cell)
        raise FileNotFoundError(f"No trajectory files (step_*.xyz or final_equilibrated.xyz) found in {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext in (".xyz", ".extxyz"):
        return load_extxyz(path, dt_frame_ps=dt_frame_ps, start=start, stop=stop, stride=stride, default_cell=default_cell)
    return load_ase_trajectory(path, dt_frame_ps=dt_frame_ps, start=start, stop=stop, stride=stride)


def load_equil21_logs(outdir: str) -> Dict[str, object]:
    """Load timeseries.csv, equil_log.json, and run_meta.json from an equil21_fast.py directory."""
    result: Dict[str, object] = {"timeseries": None, "equil_log": None, "run_meta": None}
    ts_path = os.path.join(outdir, "timeseries.csv") if os.path.isdir(outdir) else outdir
    if os.path.isfile(ts_path) and ts_path.endswith(".csv"):
        result["timeseries"] = pd.read_csv(ts_path)
    if os.path.isdir(outdir):
        for name, key in (("equil_log.json", "equil_log"), ("run_meta.json", "run_meta")):
            p = os.path.join(outdir, name)
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as fh:
                    result[key] = json.load(fh)
    return result


def unwrap_positions(traj: Trajectory, remove_com: bool = True) -> np.ndarray:
    """Unwrap atomic positions across PBC, supporting variable-cell NPT trajectories.

    Uses fractional-coordinate step unwrapping mapped via the midpoint cell matrix:
        ds = s(t) - s(t-1) - round(s(t) - s(t-1))
        dr = ds @ (0.5 * (cell(t) + cell(t-1)))
    which reduces to standard minimum-image unwrapping for constant-volume NVT.
    """
    n_frames, n_atoms, _ = traj.positions.shape
    if n_frames <= 1:
        return traj.positions.copy()

    # Compute fractional coordinates s = r @ inv(cell)
    frac = np.empty_like(traj.positions)
    for t in range(n_frames):
        cell = traj.cells[t]
        if np.abs(np.linalg.det(cell)) < 1e-12:
            return traj.positions.copy()
        inv_cell = np.linalg.inv(cell)
        frac[t] = traj.positions[t] @ inv_cell

    unwrapped = np.empty_like(traj.positions)
    unwrapped[0] = traj.positions[0]
    pbc_mask = traj.pbc.astype(np.float64)

    for t in range(1, n_frames):
        ds = frac[t] - frac[t - 1]
        ds -= np.round(ds) * pbc_mask
        cell_mid = 0.5 * (traj.cells[t] + traj.cells[t - 1])
        unwrapped[t] = unwrapped[t - 1] + ds @ cell_mid

    if remove_com:
        masses = traj.masses()
        w = masses / np.sum(masses)
        com = np.tensordot(unwrapped, w, axes=([1], [0]))  # (T, 3)
        com_drift = com - com[0:1]
        unwrapped -= com_drift[:, None, :]

    return unwrapped


def mic_distance_matrix(pos_a: np.ndarray, pos_b: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Compute minimum-image Euclidean distances (len(pos_a), len(pos_b)) for any cell."""
    diff = pos_a[:, None, :] - pos_b[None, :, :]  # (Na, Nb, 3)
    # Fast path for orthorhombic cells
    if np.allclose(cell - np.diag(np.diag(cell)), 0.0, atol=1e-8):
        box = np.diag(cell)
        for dim in range(3):
            if pbc[dim] and box[dim] > 0:
                diff[:, :, dim] -= box[dim] * np.round(diff[:, :, dim] / box[dim])
    else:
        inv_cell = np.linalg.inv(cell)
        frac = diff @ inv_cell
        frac -= np.round(frac) * pbc.astype(np.float64)
        diff = frac @ cell
    return np.linalg.norm(diff, axis=-1)
