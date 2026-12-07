"""Radial Distribution Function (RDF), running coordination number, and time-sliced RDF evolution."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import savgol_filter

from .io import Trajectory, mic_distance_matrix

DEFAULT_RDF_PAIRS: List[Tuple[str, str]] = [
    ("Mn", "O"),
    ("Mn", "F"),
    ("Mn", "N"),
    ("Li", "O"),
    ("Li", "F"),
    ("Li", "N"),
    ("Li", "Li"),
    ("Mn", "Li"),
]


def _detect_first_peak_and_min(
    r: np.ndarray, g: np.ndarray, cn: np.ndarray, r_search_min: float = 1.4, r_search_max: float = 4.2
) -> Dict[str, float]:
    """Detect first peak position r_peak, first minimum r_min, and first-shell CN."""
    mask = (r >= r_search_min) & (r <= r_search_max)
    if np.sum(mask) < 5:
        return {"r_peak_A": float("nan"), "g_peak": float("nan"), "r_min_A": float("nan"), "cn_at_rmin": float("nan")}

    g_smooth = savgol_filter(g, window_length=min(9, len(g) if len(g) % 2 == 1 else len(g) - 1), polyorder=2) if len(g) >= 9 else g
    idx_candidates = np.where(mask)[0]
    i_peak = idx_candidates[int(np.argmax(g_smooth[idx_candidates]))]
    r_peak = float(r[i_peak])
    g_peak = float(g[i_peak])

    if g_peak < 0.2:
        return {"r_peak_A": float("nan"), "g_peak": g_peak, "r_min_A": float("nan"), "cn_at_rmin": float("nan")}

    # Search for first minimum after peak up to r_peak + 1.8 A
    min_mask = (r > r_peak + 0.15) & (r <= min(r_peak + 1.8, r[-1]))
    min_idx = np.where(min_mask)[0]
    if len(min_idx) == 0:
        return {"r_peak_A": r_peak, "g_peak": g_peak, "r_min_A": float("nan"), "cn_at_rmin": float("nan")}

    i_min = min_idx[int(np.argmin(g_smooth[min_idx]))]
    return {
        "r_peak_A": r_peak,
        "g_peak": g_peak,
        "r_min_A": float(r[i_min]),
        "cn_at_rmin": float(cn[i_min]),
    }


def compute_pair_rdf(
    traj: Trajectory,
    elem_a: str,
    elem_b: str,
    r_max: float = 10.0,
    dr: float = 0.05,
    frame_indices: Optional[np.ndarray] = None,
) -> Optional[Dict[str, object]]:
    """Compute pair RDF g(r) and running coordination number CN(r) over selected frames."""
    idx_a = traj.indices(elem_a)
    idx_b = traj.indices(elem_b)
    if len(idx_a) == 0 or len(idx_b) == 0:
        return None
    if elem_a == elem_b and len(idx_a) < 2:
        return None

    frames = np.arange(traj.n_frames) if frame_indices is None else np.asarray(frame_indices, dtype=int)
    if len(frames) == 0:
        return None

    # Cap r_max at half the minimum box dimension to avoid periodic self-images
    box_lens = np.linalg.norm(traj.cells[frames], axis=2)  # (T_sub, 3)
    max_safe_r = float(0.5 * np.min(box_lens))
    r_max_eff = min(r_max, max_safe_r) if max_safe_r > 0 else r_max
    n_bins = max(10, int(np.floor(r_max_eff / dr)))
    edges = np.linspace(0.0, n_bins * dr, n_bins + 1)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)

    hist_total = np.zeros(n_bins, dtype=np.float64)
    rho_b_sum = 0.0
    same = (elem_a == elem_b)

    for t in frames:
        dmat = mic_distance_matrix(traj.positions[t, idx_a], traj.positions[t, idx_b], traj.cells[t], traj.pbc)
        if same:
            # Exclude self-distances on diagonal
            d_vals = dmat[~np.eye(len(idx_a), dtype=bool)]
            n_b_eff = len(idx_b) - 1
        else:
            d_vals = dmat.ravel()
            n_b_eff = len(idx_b)
        h, _ = np.histogram(d_vals, bins=edges)
        hist_total += h
        vol = float(np.abs(np.linalg.det(traj.cells[t])))
        rho_b_sum += n_b_eff / max(vol, 1e-12)

    n_f = float(len(frames))
    avg_hist_per_a = hist_total / (n_f * len(idx_a))
    rho_b_avg = rho_b_sum / n_f
    g_r = avg_hist_per_a / np.maximum(shell_vol * rho_b_avg, 1e-18)
    cn_r = np.cumsum(avg_hist_per_a)

    peaks = _detect_first_peak_and_min(r_centers, g_r, cn_r)
    return {
        "pair": f"{elem_a}-{elem_b}",
        "elem_a": elem_a,
        "elem_b": elem_b,
        "n_a": int(len(idx_a)),
        "n_b": int(len(idx_b)),
        "r_A": r_centers,
        "g_r": g_r,
        "cn_r": cn_r,
        **peaks,
    }


def analyze_rdf(
    traj: Trajectory,
    pairs: Sequence[Tuple[str, str]] = DEFAULT_RDF_PAIRS,
    r_max: float = 10.0,
    dr: float = 0.05,
    n_time_blocks: int = 4,
) -> Dict[str, object]:
    """Compute overall RDF/CN and time-block resolved RDF/CN evolution for all pairs."""
    results: Dict[str, object] = {
        "available": True,
        "r_max_A": r_max,
        "dr_A": dr,
        "n_frames": traj.n_frames,
        "pairs": {},
        "time_blocks": [],
    }

    # Define time blocks for time-resolved RDF evolution
    n_blocks = min(n_time_blocks, traj.n_frames) if traj.n_frames >= 4 else 1
    block_splits = np.array_split(np.arange(traj.n_frames), n_blocks)
    for b_idx, f_ids in enumerate(block_splits):
        results["time_blocks"].append({
            "block": b_idx,
            "t_start_ps": float(traj.times_ps[f_ids[0]]),
            "t_end_ps": float(traj.times_ps[f_ids[-1]]),
            "n_frames": int(len(f_ids)),
        })

    for elem_a, elem_b in pairs:
        overall = compute_pair_rdf(traj, elem_a, elem_b, r_max=r_max, dr=dr)
        if overall is None:
            continue

        # Time-resolved slices
        block_curves = []
        r_min_ref = overall["r_min_A"]
        for b_idx, f_ids in enumerate(block_splits):
            sub = compute_pair_rdf(traj, elem_a, elem_b, r_max=r_max, dr=dr, frame_indices=f_ids)
            if sub is None:
                continue
            cn_at_ref = float("nan")
            if np.isfinite(r_min_ref):
                j = int(np.argmin(np.abs(sub["r_A"] - r_min_ref)))
                cn_at_ref = float(sub["cn_r"][j])
            block_curves.append({
                "block": b_idx,
                "t_mid_ps": 0.5 * (float(traj.times_ps[f_ids[0]]) + float(traj.times_ps[f_ids[-1]])),
                "g_r": sub["g_r"],
                "cn_r": sub["cn_r"],
                "cn_at_ref_rmin": cn_at_ref,
                "r_peak_A": sub["r_peak_A"],
                "g_peak": sub["g_peak"],
            })

        overall["time_evolution"] = block_curves
        results["pairs"][overall["pair"]] = overall

    return results
