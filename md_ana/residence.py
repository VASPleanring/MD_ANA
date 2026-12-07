"""Residence time autocorrelation C(t), KWW fitting, dwell-time statistics,
ligand exchange rates, and solvation-shell speciation (SSIP/CIP/AGG) along time."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import gamma as gamma_fn

from .io import Trajectory, mic_distance_matrix

_TRAPZ = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

DEFAULT_CUTOFFS_A: Dict[Tuple[str, str], float] = {
    ("Mn", "O"): 2.75,
    ("Mn", "N"): 2.80,
    ("Mn", "F"): 2.75,
    ("Li", "O"): 2.65,
    ("Li", "N"): 2.70,
    ("Li", "F"): 2.65,
    ("Na", "O"): 3.00,
    ("Na", "F"): 2.95,
}


def _kww_func(t: np.ndarray, tau: float, beta: float) -> np.ndarray:
    return np.exp(-np.power(np.maximum(t, 0.0) / max(tau, 1e-12), beta))


def _fit_kww(lags_ps: np.ndarray, c_t: np.ndarray) -> Dict[str, float]:
    """Fit stretched exponential C(t) = exp(-(t/tau)^beta) and compute mean <tau>."""
    valid = np.isfinite(c_t) & (c_t > 0.02)
    if np.sum(valid) < 4 or c_t[-1] > 0.995:
        tau_int = float(_TRAPZ(np.maximum(c_t, 0.0), lags_ps))
        return {
            "tau_kww_ps": float("nan"),
            "beta_kww": float("nan"),
            "tau_mean_ps": float("nan"),
            "tau_integral_ps": tau_int,
            "r2": float("nan"),
        }

    x = lags_ps[valid]
    y = c_t[valid]
    # Initial guess: time where C(t) crosses 1/e
    below = np.where(y <= np.exp(-1.0))[0]
    tau0 = float(x[below[0]]) if len(below) > 0 else float(x[-1])
    tau0 = max(tau0, float(lags_ps[1]) if len(lags_ps) > 1 else 1.0)

    try:
        popt, _ = curve_fit(
            _kww_func,
            x,
            y,
            p0=[tau0, 0.8],
            bounds=([1e-6, 0.1], [1e7, 2.0]),
            maxfev=5000,
        )
        tau_kww, beta = float(popt[0]), float(popt[1])
        tau_mean = float((tau_kww / beta) * gamma_fn(1.0 / beta))
        y_pred = _kww_func(x, tau_kww, beta)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else float("nan")
    except Exception:
        tau_kww = beta = tau_mean = r2 = float("nan")

    tau_int = float(_TRAPZ(np.maximum(c_t, 0.0), lags_ps))
    return {
        "tau_kww_ps": tau_kww,
        "beta_kww": beta,
        "tau_mean_ps": tau_mean,
        "tau_integral_ps": tau_int,
        "r2": r2,
    }


def _intermittent_acf_fft(h_mat: np.ndarray) -> np.ndarray:
    """Compute intermittent residence autocorrelation C_I(lag) for binary matrix (T, M)."""
    n_frames, n_pairs = h_mat.shape
    if n_frames < 2 or n_pairs == 0:
        return np.ones(n_frames, dtype=np.float64)

    nfft = 1 << (2 * n_frames - 1).bit_length()
    fh = np.fft.rfft(h_mat, n=nfft, axis=0)
    ac_sum = np.sum(np.fft.irfft(fh * np.conj(fh), n=nfft, axis=0)[:n_frames], axis=1)

    # Denominator: sum_{t0=0}^{T-1-lag} sum_pairs h(t0)
    # Using prefix sums of active pairs per frame
    active_per_frame = np.sum(h_mat, axis=1)  # (T,)
    csum = np.cumsum(active_per_frame)
    denom = csum[n_frames - 1::-1]  # denom[lag] = sum_{t0=0}^{T-1-lag} active(t0)

    c_i = np.where(denom > 1e-12, ac_sum / denom, np.nan)
    c_i[0] = 1.0
    return np.clip(c_i, 0.0, 1.0)


def _continuous_acf_and_dwell(
    h_mat: np.ndarray, dt_ps: float, grace_frames: int = 0
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute continuous residence autocorrelation C_C(lag) and dwell-time statistics.

    A contact broken for <= grace_frames is bridged to suppress thermal rattling.
    """
    n_frames, n_pairs = h_mat.shape
    if n_frames < 2 or n_pairs == 0:
        return np.ones(n_frames, dtype=np.float64), {
            "n_events": 0, "mean_dwell_ps": float("nan"),
            "median_dwell_ps": float("nan"), "max_dwell_ps": float("nan"),
        }

    # Apply grace period bridging (fill short zero gaps <= grace_frames)
    h_bridged = h_mat.astype(bool).copy()
    if grace_frames > 0:
        for p in range(n_pairs):
            col = h_bridged[:, p]
            if not np.any(col):
                continue
            # Find runs of False bounded by True on both sides
            idx = np.where(col)[0]
            if len(idx) >= 2:
                gaps = np.diff(idx) - 1
                short_gaps = np.where((gaps > 0) & (gaps <= grace_frames))[0]
                for g in short_gaps:
                    col[idx[g] + 1:idx[g + 1]] = True

    # Extract continuous run lengths per pair
    # A run of length L contributes (L - lag) surviving origins at lag < L,
    # while total available origins at lag is sum_{t0=0}^{T-1-lag} h(t0).
    num = np.zeros(n_frames, dtype=np.float64)
    dwell_lengths: List[int] = []

    for p in range(n_pairs):
        col = h_bridged[:, p]
        if not np.any(col):
            continue
        padded = np.concatenate(([False], col, [False]))
        changes = np.diff(padded.astype(np.int8))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]
        for s, e in zip(starts, ends):
            run_len = int(e - s)
            dwell_lengths.append(run_len)


    # Exact survival count via histogram of run lengths (very fast: O(T))
    num = np.zeros(n_frames, dtype=np.float64)
    if dwell_lengths:
        counts_by_len = np.bincount(dwell_lengths, minlength=n_frames + 1)
        # num[lag] = sum_{L > lag} (L - lag) * counts[L]
        # Note: d/dlag num = -sum_{L > lag} counts[L]
        tail_counts = np.cumsum(counts_by_len[::-1])[::-1]  # tail_counts[k] = sum_{L >= k} counts[L]
        # num[lag] = sum_{k=lag+1}^{T} tail_counts[k]
        num = np.cumsum(tail_counts[n_frames:0:-1])[::-1].astype(np.float64)

    active_per_frame = np.sum(h_bridged, axis=1).astype(np.float64)
    denom = np.cumsum(active_per_frame)[n_frames - 1::-1]
    c_c = np.where(denom > 1e-12, num / denom, np.nan)
    c_c[0] = 1.0
    c_c = np.clip(c_c, 0.0, 1.0)

    dwell_ps = np.array(dwell_lengths, dtype=np.float64) * dt_ps
    dwell_stats = {
        "n_events": int(len(dwell_ps)),
        "mean_dwell_ps": float(np.mean(dwell_ps)) if len(dwell_ps) else float("nan"),
        "median_dwell_ps": float(np.median(dwell_ps)) if len(dwell_ps) else float("nan"),
        "max_dwell_ps": float(np.max(dwell_ps)) if len(dwell_ps) else float("nan"),
    }
    return c_c, dwell_stats


def analyze_residence_and_solvation(
    traj: Trajectory,
    pairs: Sequence[Tuple[str, str]] = (
        ("Mn", "O"), ("Mn", "F"), ("Mn", "N"),
        ("Li", "O"), ("Li", "F"), ("Li", "N"),
    ),
    cutoffs: Optional[Dict[Tuple[str, str], float]] = None,
    rdf_results: Optional[Dict[str, object]] = None,
    grace_frames: int = 1,
) -> Dict[str, object]:
    """Compute residence time C_I(t), C_C(t), CN(t), ligand exchange rate, and solvation speciation."""
    eff_cutoffs: Dict[Tuple[str, str], float] = dict(DEFAULT_CUTOFFS_A)
    if rdf_results and rdf_results.get("available"):
        for pair_key, pdata in rdf_results.get("pairs", {}).items():
            ea, eb = pdata["elem_a"], pdata["elem_b"]
            r_min = pdata.get("r_min_A", float("nan"))
            if np.isfinite(r_min) and 1.8 <= r_min <= 3.6:
                eff_cutoffs[(ea, eb)] = float(r_min)
    if cutoffs:
        eff_cutoffs.update(cutoffs)

    n_frames = traj.n_frames
    dt_ps = traj.dt_ps
    lags_ps = np.arange(n_frames, dtype=np.float64) * dt_ps

    pair_results: Dict[str, object] = {}
    # Store per-center contact counts per frame for solvation speciation
    center_contacts: Dict[str, Dict[str, np.ndarray]] = {}

    for elem_a, elem_b in pairs:
        idx_a = traj.indices(elem_a)
        idx_b = traj.indices(elem_b)
        if len(idx_a) == 0 or len(idx_b) == 0:
            continue
        rcut = eff_cutoffs.get((elem_a, elem_b), 2.75)

        # Build binary contact tensor (T, Na, Nb)
        contacts = np.zeros((n_frames, len(idx_a), len(idx_b)), dtype=np.bool_)
        for t in range(n_frames):
            dmat = mic_distance_matrix(traj.positions[t, idx_a], traj.positions[t, idx_b], traj.cells[t], traj.pbc)
            contacts[t] = dmat <= rcut

        # Per-frame coordination number CN(t) averaged over center ions
        cn_per_ion_t = np.sum(contacts, axis=2)  # (T, Na)
        cn_t = np.mean(cn_per_ion_t, axis=1)     # (T,)
        center_contacts.setdefault(elem_a, {})[elem_b] = cn_per_ion_t

        # Ligand exchange events per center ion per frame (bond formed or broken)
        if n_frames >= 2:
            changes = np.abs(np.diff(contacts.astype(np.int8), axis=0))  # (T-1, Na, Nb)
            exchange_per_ion_frame = np.sum(changes, axis=(1, 2)) / float(len(idx_a))  # (T-1,)
            exchange_rate_per_ps = float(np.mean(exchange_per_ion_frame) / max(dt_ps, 1e-12))
        else:
            exchange_per_ion_frame = np.array([])
            exchange_rate_per_ps = float("nan")

        # Keep only pairs that are ever in contact (dramatically speeds up FFT/run extraction)
        h_flat = contacts.reshape(n_frames, -1)
        ever_active = np.any(h_flat, axis=0)
        h_active = h_flat[:, ever_active].astype(np.float64)

        if n_frames >= 4 and h_active.shape[1] > 0:
            c_i = _intermittent_acf_fft(h_active)
            c_c, dwell_stats = _continuous_acf_and_dwell(h_active, dt_ps, grace_frames=grace_frames)
            kww_i = _fit_kww(lags_ps, c_i)
            kww_c = _fit_kww(lags_ps, c_c)
        else:
            c_i = np.array([])
            c_c = np.array([])
            dwell_stats = {"n_events": 0, "mean_dwell_ps": float("nan"), "median_dwell_ps": float("nan"), "max_dwell_ps": float("nan")}
            kww_i = {"tau_kww_ps": float("nan"), "beta_kww": float("nan"), "tau_mean_ps": float("nan"), "tau_integral_ps": float("nan"), "r2": float("nan")}
            kww_c = dict(kww_i)

        pair_key = f"{elem_a}-{elem_b}"
        pair_results[pair_key] = {
            "pair": pair_key,
            "elem_a": elem_a,
            "elem_b": elem_b,
            "cutoff_A": float(rcut),
            "n_ever_contact_pairs": int(h_active.shape[1]),
            "cn_mean": float(np.mean(cn_t)),
            "cn_std": float(np.std(cn_t, ddof=1)) if n_frames > 1 else 0.0,
            "cn_t": cn_t,
            "cn_per_ion_mean": np.mean(cn_per_ion_t, axis=0),
            "times_ps": traj.times_ps,
            "lags_ps": lags_ps,
            "C_intermittent": c_i,
            "C_continuous": c_c,
            "fit_intermittent": kww_i,
            "fit_continuous": kww_c,
            "dwell_stats": dwell_stats,
            "exchange_rate_per_ps": exchange_rate_per_ps,
            "exchange_per_ion_frame": exchange_per_ion_frame,
        }

    # Solvation-shell speciation along time (SSIP / CIP / AGG) for each center (Mn, Li)
    # SSIP: 0 F contacts (pure polymer/solvent O/N coordinated)
    # CIP: 1 F contact (single anion contact)
    # AGG: >= 2 F contacts (anion aggregate / bidentate PF6-)
    speciation: Dict[str, object] = {}
    for center, lig_map in center_contacts.items():
        if "F" not in lig_map:
            continue
        f_cnt = lig_map["F"]  # (T, Na)
        o_cnt = lig_map.get("O", np.zeros_like(f_cnt))
        n_cnt = lig_map.get("N", np.zeros_like(f_cnt))
        tot_cn = o_cnt + n_cnt + f_cnt

        ssip_frac_t = np.mean(f_cnt == 0, axis=1)
        cip_frac_t = np.mean(f_cnt == 1, axis=1)
        agg_frac_t = np.mean(f_cnt >= 2, axis=1)
        speciation[center] = {
            "times_ps": traj.times_ps,
            "total_cn_t": np.mean(tot_cn, axis=1),
            "total_cn_mean": float(np.mean(tot_cn)),
            "ssip_frac_t": ssip_frac_t,
            "cip_frac_t": cip_frac_t,
            "agg_frac_t": agg_frac_t,
            "ssip_mean": float(np.mean(ssip_frac_t)),
            "cip_mean": float(np.mean(cip_frac_t)),
            "agg_mean": float(np.mean(agg_frac_t)),
        }

    return {
        "available": True,
        "n_frames": n_frames,
        "dt_ps": dt_ps,
        "grace_frames": grace_frames,
        "pairs": pair_results,
        "speciation": speciation,
    }
