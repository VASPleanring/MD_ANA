"""MSD, local diffusive exponent beta(t), automatic linear-region detection,
diffusion coefficient, sliding-window D(t), non-Gaussian parameter, and van Hove analysis.

Key statistical safeguards for polymer/solid-electrolyte MD:
  - Truncates statistically reliable lag window to `max_lag_frac` (default 0.50 of trajectory)
    so noisy tail lags (lag -> T with few independent origins) never corrupt fits or plots.
  - Computes local log-log slope beta(dt) = d(ln MSD)/d(ln dt) to diagnose linearity directly.
  - Automatically identifies the best linear/Fickian region (or best positive-slope apparent
    diffusive window when ions are subdiffusive/caged) so a quantitative D is always obtained
    and clearly labeled by transport regime.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .io import Trajectory, unwrap_positions

_E_CHARGE = 1.602176634e-19
_K_B = 1.380649e-23
DEFAULT_CHARGES: Dict[str, int] = {"Li": 1, "Na": 1, "K": 1, "Mn": 2, "Mg": 2, "Zn": 2}


def _autocorr_fft_1d(x: np.ndarray) -> np.ndarray:
    """Exact unnormalized autocorrelation sum_{k=0}^{N-1-m} x[k] * x[k+m] via FFT."""
    n = len(x)
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft)
    return np.fft.irfft(fx * np.conj(fx), n=nfft)[:n]


def msd_fft_per_atom(pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact multi-origin time-averaged MSD for each atom via FFT (O(T log T))."""
    n_frames, n_sel, _ = pos.shape
    msd_atom = np.zeros((n_frames, n_sel), dtype=np.float64)
    msd_xyz = np.zeros((n_frames, 3), dtype=np.float64)
    if n_frames < 2 or n_sel == 0:
        return msd_atom, msd_xyz

    counts = np.arange(n_frames, 0, -1, dtype=np.float64)

    for i in range(n_sel):
        r = pos[:, i, :]
        d2 = np.sum(r * r, axis=1)
        s1 = np.zeros(n_frames, dtype=np.float64)
        s1[0] = 2.0 * np.sum(d2)
        if n_frames > 1:
            csum_fwd = np.cumsum(d2)
            csum_rev = np.cumsum(d2[::-1])
            s1[1:] = csum_fwd[n_frames - 2::-1] + csum_rev[n_frames - 2::-1]

        ac_xyz = np.zeros((n_frames, 3), dtype=np.float64)
        for dim in range(3):
            ac_xyz[:, dim] = _autocorr_fft_1d(r[:, dim])
            d2_c = r[:, dim] ** 2
            s1_c = np.zeros(n_frames, dtype=np.float64)
            s1_c[0] = 2.0 * np.sum(d2_c)
            if n_frames > 1:
                cf = np.cumsum(d2_c)
                cr = np.cumsum(d2_c[::-1])
                s1_c[1:] = cf[n_frames - 2::-1] + cr[n_frames - 2::-1]
            msd_xyz[:, dim] += np.maximum(0.0, (s1_c - 2.0 * ac_xyz[:, dim]) / counts)

        ac_tot = np.sum(ac_xyz, axis=1)
        msd_atom[:, i] = np.maximum(0.0, (s1 - 2.0 * ac_tot) / counts)

    msd_xyz /= float(n_sel)
    msd_atom[0, :] = 0.0
    msd_xyz[0, :] = 0.0
    return msd_atom, msd_xyz


def compute_local_beta(lags_ps: np.ndarray, msd_total: np.ndarray, n_points: int = 45) -> Dict[str, np.ndarray]:
    """Compute local log-log diffusive exponent beta(dt) = d(ln MSD)/d(ln dt) via rolling log-space fit."""
    valid = (lags_ps > 0) & (msd_total > 0)
    if np.sum(valid) < 5:
        return {"lags_ps": np.array([]), "beta": np.array([])}

    lx = np.log(lags_ps[valid])
    ly = np.log(msd_total[valid])
    x_grid = np.linspace(lx[0], lx[-1], min(n_points, len(lx)))
    half_w = max(0.22, 0.14 * (lx[-1] - lx[0]))

    out_t, out_b = [], []
    for xc in x_grid:
        m = np.abs(lx - xc) <= half_w
        if np.sum(m) < 3:
            # Nearest 3 points fallback
            order = np.argsort(np.abs(lx - xc))[:3]
            m = np.zeros_like(lx, dtype=bool)
            m[order] = True
        if np.ptp(lx[m]) > 1e-9:
            b = float(np.polyfit(lx[m], ly[m], 1)[0])
            out_t.append(float(np.exp(xc)))
            out_b.append(b)

    return {"lags_ps": np.array(out_t, dtype=np.float64), "beta": np.array(out_b, dtype=np.float64)}


def _eval_window(lags_ps: np.ndarray, msd_total: np.ndarray, i0: int, i1: int) -> Tuple[float, float, float, float]:
    """Return (slope, intercept, r2, beta) for lags_ps[i0:i1]."""
    x = lags_ps[i0:i1]
    y = msd_total[i0:i1]
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    pos = (x > 0) & (y > 0)
    beta = float(np.polyfit(np.log(x[pos]), np.log(y[pos]), 1)[0]) if np.sum(pos) >= 2 else float("nan")
    return float(slope), float(intercept), float(r2), beta


def _find_best_linear_window(lags_ps: np.ndarray, msd_total: np.ndarray) -> Tuple[int, int]:
    """Automatically search the reliable lag range for the best linear/Fickian fitting window.

    Tier 1: True Fickian window (slope > 0, 0.85 <= beta <= 1.15, R^2 >= 0.90), preferring
            wider windows with beta closest to 1.0 and high R^2.
    Tier 2: Best quasi-linear positive-slope window (slope > 0, R^2 >= 0.50), preferring
            higher beta (closer to 1.0) and reasonable width.
    Tier 3: Fallback to [10%, 100%] of reliable lag range (or earliest positive segment).
    """
    n = len(lags_ps)
    if n < 8:
        return 1, n

    min_span = max(5, int(round(0.22 * n)))
    grid = np.unique(np.linspace(1, n, min(28, n)).astype(int))

    best_t1 = None
    best_t1_score = -1e18
    best_t2 = None
    best_t2_score = -1e18

    for a_idx in range(len(grid)):
        i0 = int(grid[a_idx])
        if i0 >= n - min_span:
            break
        for b_idx in range(a_idx + 1, len(grid)):
            i1 = int(grid[b_idx])
            span = i1 - i0
            if span < min_span:
                continue
            slope, _, r2, beta = _eval_window(lags_ps, msd_total, i0, i1)
            if slope <= 0 or not np.isfinite(beta):
                continue
            width_frac = span / float(n)
            # Tier 1: true Fickian linear region
            if 0.85 <= beta <= 1.15 and r2 >= 0.90:
                score = 2.0 * r2 - 2.5 * abs(beta - 1.0) + 0.8 * width_frac
                if score > best_t1_score:
                    best_t1_score = score
                    best_t1 = (i0, i1)
            # Tier 2: best positive-slope quasi-linear region
            if r2 >= 0.40 and beta > 0.05:
                score2 = 1.5 * min(beta, 1.0) - 0.5 * max(0.0, beta - 1.15) + 1.0 * r2 + 0.5 * width_frac
                if score2 > best_t2_score:
                    best_t2_score = score2
                    best_t2 = (i0, i1)

    if best_t1 is not None:
        return best_t1
    if best_t2 is not None:
        return best_t2
    i0_fb = max(1, int(round(0.10 * n)))
    return i0_fb, n


def fit_diffusion(
    lags_ps: np.ndarray,
    msd_total: np.ndarray,
    msd_atom: Optional[np.ndarray] = None,
    fit_frac: Optional[Tuple[float, float]] = None,
    total_frames: Optional[int] = None,
    auto_linear_region: bool = True,
) -> Dict[str, object]:
    """Fit 3D Einstein relation MSD(t) = 6 D t + c on the auto-detected or user-specified linear region."""
    n_avail = len(lags_ps)
    n_ref = total_frames if total_frames is not None else n_avail
    if n_avail < 3:
        return {
            "D_A2_per_ps": float("nan"),
            "D_raw_A2_per_ps": float("nan"),
            "D_cm2_per_s": float("nan"),
            "D_upper_bound_cm2_per_s": float("nan"),
            "D_err_cm2_per_s": float("nan"),
            "intercept_A2": float("nan"),
            "r2": float("nan"),
            "beta_loglog": float("nan"),
            "regime": "insufficient_data",
            "is_diffusive": False,
            "msd_max_reliable_A2": float("nan"),
            "rmsd_max_reliable_A": float("nan"),
            "fit_t_start_ps": float("nan"),
            "fit_t_end_ps": float("nan"),
            "fit_mode": "none",
        }

    if auto_linear_region and fit_frac is None:
        i0, i1 = _find_best_linear_window(lags_ps, msd_total)
        fit_mode = "auto_linear"
    else:
        ff = fit_frac if fit_frac is not None else (0.1, 0.5)
        i0 = max(1, int(np.floor(n_ref * ff[0])))
        i1 = min(n_avail, max(i0 + 2, int(np.ceil(n_ref * ff[1]))))
        if i1 - i0 < 2:
            i0, i1 = 1, n_avail
        fit_mode = "manual_window"

    x = lags_ps[i0:i1]
    slope, intercept, r2, beta = _eval_window(lags_ps, msd_total, i0, i1)

    D_raw_A2_ps = float(slope / 6.0)
    D_A2_ps = max(0.0, D_raw_A2_ps)
    D_cm2_s = D_A2_ps * 1e-4

    # Upper-bound diffusivity from total displacement at max reliable lag: MSD(t_max) / (6 t_max)
    msd_end = float(msd_total[-1])
    t_end = float(lags_ps[-1])
    rmsd_end = float(np.sqrt(max(0.0, msd_end)))
    D_upper_cm2_s = float((msd_end / (6.0 * max(t_end, 1e-12))) * 1e-4)

    # Classify transport regime
    if np.isfinite(beta) and 0.85 <= beta <= 1.25 and r2 >= 0.90 and D_raw_A2_ps > 0 and msd_end >= 1.0:
        regime = "diffusive"
        is_diffusive = True
    elif D_raw_A2_ps > 0 and np.isfinite(beta) and beta >= 0.40:
        regime = "subdiffusive"
        is_diffusive = False
    else:
        regime = "caged"
        is_diffusive = False

    # Standard error across individual ions
    d_err_cm2_s = float("nan")
    if msd_atom is not None and msd_atom.shape[1] > 1:
        ion_ds = []
        for k in range(msd_atom.shape[1]):
            sk, _ = np.polyfit(x, msd_atom[i0:i1, k], 1)
            ion_ds.append(max(0.0, sk / 6.0) * 1e-4)
        d_err_cm2_s = float(np.std(ion_ds, ddof=1) / np.sqrt(len(ion_ds)))

    return {
        "D_A2_per_ps": D_A2_ps,
        "D_raw_A2_per_ps": D_raw_A2_ps,
        "D_cm2_per_s": D_cm2_s,
        "D_upper_bound_cm2_per_s": D_upper_cm2_s,
        "D_err_cm2_per_s": d_err_cm2_s,
        "intercept_A2": float(intercept),
        "r2": float(r2),
        "beta_loglog": beta,
        "regime": regime,
        "is_diffusive": is_diffusive,
        "msd_max_reliable_A2": msd_end,
        "rmsd_max_reliable_A": rmsd_end,
        "fit_t_start_ps": float(x[0]),
        "fit_t_end_ps": float(x[-1]),
        "fit_mode": fit_mode,
    }


def compute_ngp_and_vanhove(
    pos_sel: np.ndarray,
    dt_ps: float,
    max_lag_frames: Optional[int] = None,
    r_max: float = 10.0,
    n_bins: int = 100,
) -> Dict[str, object]:
    """Compute Non-Gaussian parameter alpha_2(t) and self van Hove distribution Gs(r, t)."""
    n_frames, n_sel, _ = pos_sel.shape
    if n_frames < 4 or n_sel == 0:
        return {"available": False}

    max_lag = min(n_frames // 2, max_lag_frames or (n_frames // 2))
    if max_lag > 80:
        lag_indices = np.unique(
            np.concatenate([
                np.arange(1, min(20, max_lag)),
                np.geomspace(20, max_lag - 1, 60).astype(int),
            ])
        )
    else:
        lag_indices = np.arange(1, max_lag)

    alpha2 = np.zeros(len(lag_indices), dtype=np.float64)
    lags_ps = lag_indices * dt_ps
    for idx, lag in enumerate(lag_indices):
        disp = pos_sel[lag:] - pos_sel[:-lag]
        r2 = np.sum(disp * disp, axis=-1)
        m2 = float(np.mean(r2))
        m4 = float(np.mean(r2 * r2))
        alpha2[idx] = (3.0 * m4 / (5.0 * m2 * m2) - 1.0) if m2 > 1e-12 else 0.0

    vh_lags = sorted(set(
        max(1, int(round(f * (max_lag - 1)))) for f in (0.1, 0.3, 0.6, 1.0)
    ))
    edges = np.linspace(0.0, r_max, n_bins + 1)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    dr = edges[1] - edges[0]
    van_hove: Dict[str, np.ndarray] = {}
    for lag in vh_lags:
        disp = pos_sel[lag:] - pos_sel[:-lag]
        dists = np.linalg.norm(disp, axis=-1).ravel()
        hist, _ = np.histogram(dists, bins=edges, density=False)
        prob = hist / max(1, len(dists)) / dr
        van_hove[f"{lag * dt_ps:.2f}ps"] = prob

    return {
        "available": True,
        "lags_ps": lags_ps,
        "alpha2": alpha2,
        "alpha2_max": float(np.max(alpha2)) if len(alpha2) else 0.0,
        "alpha2_max_t_ps": float(lags_ps[int(np.argmax(alpha2))]) if len(alpha2) else 0.0,
        "r_A": r_centers,
        "van_hove_P_r": van_hove,
    }


def compute_sliding_diffusivity(
    pos_sel: np.ndarray,
    times_ps: np.ndarray,
    n_windows: int = 5,
    fit_frac: Optional[Tuple[float, float]] = None,
) -> Dict[str, np.ndarray]:
    """Compute time-windowed MSD & apparent diffusivity D_eff(t) along the trajectory."""
    n_frames = pos_sel.shape[0]
    win_len = n_frames // n_windows
    if win_len < 8:
        return {"t_mid_ps": np.array([]), "D_cm2_per_s": np.array([]), "beta_loglog": np.array([]), "msd_win_end_A2": np.array([])}

    t_mids, d_vals, betas, msd_ends = [], [], [], []
    dt_ps = float(np.median(np.diff(times_ps)))
    for w in range(n_windows):
        s = w * win_len
        e = (w + 1) * win_len if w < n_windows - 1 else n_frames
        sub_pos = pos_sel[s:e]
        msd_a, _ = msd_fft_per_atom(sub_pos)
        max_l = max(3, len(sub_pos) // 2)
        msd_tot = np.mean(msd_a[:max_l], axis=1)
        lags = np.arange(max_l, dtype=np.float64) * dt_ps
        fit = fit_diffusion(lags, msd_tot, msd_atom=msd_a[:max_l], fit_frac=fit_frac, total_frames=len(sub_pos), auto_linear_region=(fit_frac is None))
        t_mids.append(0.5 * (times_ps[s] + times_ps[e - 1]))
        d_vals.append(fit["D_cm2_per_s"])
        betas.append(fit["beta_loglog"])
        msd_ends.append(fit["msd_max_reliable_A2"])

    return {
        "t_mid_ps": np.array(t_mids, dtype=np.float64),
        "D_cm2_per_s": np.array(d_vals, dtype=np.float64),
        "beta_loglog": np.array(betas, dtype=np.float64),
        "msd_win_end_A2": np.array(msd_ends, dtype=np.float64),
    }


def analyze_msd_diffusion(
    traj: Trajectory,
    species_list: Sequence[str] = ("Mn", "Li", "Na"),
    remove_com: bool = True,
    fit_frac: Optional[Tuple[float, float]] = None,
    max_lag_frac: float = 0.5,
    temperature_K: float = 298.0,
    n_windows: int = 5,
    unwrapped: Optional[np.ndarray] = None,
    auto_linear_region: bool = True,
) -> Dict[str, object]:
    """Run full MSD, local beta(t), auto linear-region diffusivity, sliding D(t), NGP, and Nernst-Einstein."""
    if traj.n_frames < 4:
        return {
            "available": False,
            "reason": f"MSD requires >= 4 frames (got {traj.n_frames}).",
        }

    pos_u = unwrapped if unwrapped is not None else unwrap_positions(traj, remove_com=remove_com)
    dt_ps = traj.dt_ps
    max_lag_idx = max(3, min(traj.n_frames, int(np.floor(traj.n_frames * max_lag_frac)) + 1))
    lags_ps = np.arange(max_lag_idx, dtype=np.float64) * dt_ps
    mean_vol_m3 = float(np.mean(traj.volumes())) * 1e-30

    results: Dict[str, object] = {
        "available": True,
        "dt_ps": dt_ps,
        "n_frames": traj.n_frames,
        "max_lag_frames": max_lag_idx,
        "max_lag_ps": float(lags_ps[-1]),
        "max_lag_frac": max_lag_frac,
        "remove_com": remove_com,
        "temperature_K": temperature_K,
        "lags_ps": lags_ps,
        "species": {},
    }

    sigma_total_mS_cm = 0.0
    for sp in species_list:
        idx = traj.indices(sp)
        if len(idx) == 0:
            continue
        pos_sel = pos_u[:, idx, :]
        msd_atom_full, msd_xyz_full = msd_fft_per_atom(pos_sel)
        msd_atom = msd_atom_full[:max_lag_idx]
        msd_xyz = msd_xyz_full[:max_lag_idx]
        msd_tot = np.mean(msd_atom, axis=1)
        msd_std = np.std(msd_atom, axis=1, ddof=1) if len(idx) > 1 else np.zeros_like(msd_tot)

        fit = fit_diffusion(
            lags_ps,
            msd_tot,
            msd_atom=msd_atom,
            fit_frac=fit_frac,
            total_frames=traj.n_frames,
            auto_linear_region=auto_linear_region and (fit_frac is None),
        )
        local_beta = compute_local_beta(lags_ps, msd_tot)
        disp0 = np.linalg.norm(pos_sel - pos_sel[0:1], axis=-1)

        z = DEFAULT_CHARGES.get(sp, 1)
        D_m2_s = max(0.0, fit["D_cm2_per_s"]) * 1e-4 if np.isfinite(fit["D_cm2_per_s"]) else 0.0
        sigma_S_m = (len(idx) * (z * _E_CHARGE) ** 2 * D_m2_s) / (mean_vol_m3 * _K_B * temperature_K)
        sigma_mS_cm = float(sigma_S_m * 10.0)
        sigma_total_mS_cm += sigma_mS_cm

        sliding = compute_sliding_diffusivity(pos_sel, traj.times_ps, n_windows=n_windows, fit_frac=fit_frac)
        ngp = compute_ngp_and_vanhove(pos_sel, dt_ps, max_lag_frames=max_lag_idx)

        results["species"][sp] = {
            "count": int(len(idx)),
            "charge": int(z),
            "msd_total_A2": msd_tot,
            "msd_std_A2": msd_std,
            "msd_xyz_A2": msd_xyz,
            "fit": fit,
            "local_beta": local_beta,
            "sigma_NE_mS_cm": sigma_mS_cm,
            "sliding_D": sliding,
            "ngp_vanhove": ngp,
            "disp_from_t0_A": disp0,
            "times_ps": traj.times_ps,
        }

    results["sigma_NE_total_mS_cm"] = float(sigma_total_mS_cm)
    return results
