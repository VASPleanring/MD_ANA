"""Electric-field non-equilibrium MD (NEMD) drift and mobility analysis.

Computes:
  - Unwrapped mean drift displacement along the applied field axis <Δr∥(t)> and signed <Δz(t)>
  - Drift velocity v_d (Å/ps) and electrophoretic mobility μ = v_d / E (cm²/(V·s))
  - Per-ion drift distribution and signal-to-noise ratio (SNR = |<Δr∥>| / SEM)
  - Field-parallel vs transverse RMSD anisotropy
  - Field-driven partial ionic conductivity σ_s (mS/cm) and Einstein effective diffusivity
  - Optional Chelator COM and PF6- anion COM drift as physical sanity checks
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .coordination import _build_molecular_topology
from .io import ATOMIC_MASSES, Trajectory

_AXIS_MAP: Dict[str, Tuple[int, float]] = {
    "+x": (0, 1.0), "-x": (0, -1.0),
    "+y": (1, 1.0), "-y": (1, -1.0),
    "+z": (2, 1.0), "-z": (2, -1.0),
}

_KB_EV_PER_K = 8.617333262e-5
_E_COULOMB = 1.602176634e-19
_DEFAULT_FORMAL_Q = {"Li": 1.0, "Na": 1.0, "Mn": 2.0, "K": 1.0, "Mg": 2.0, "Ca": 2.0, "PF6-": -1.0}


def discover_efield_metadata(
    traj_arg: str,
    traj: Trajectory,
    explicit_efield: Optional[float] = None,
    explicit_voltage_V: Optional[float] = None,
    explicit_axis: Optional[str] = None,
) -> Optional[Dict[str, object]]:
    """Auto-detect electric field metadata from sibling efield_meta.json or explicit CLI args."""
    meta: Optional[Dict[str, object]] = None
    parent = os.path.abspath(traj_arg) if os.path.isdir(traj_arg) else os.path.dirname(os.path.abspath(traj_arg))
    meta_file = os.path.join(parent, "efield_meta.json")
    if os.path.isfile(meta_file):
        try:
            with open(meta_file, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            meta["source"] = meta_file
        except Exception:
            meta = None

    if explicit_efield is None and explicit_voltage_V is None and meta is None:
        return None

    axis = explicit_axis or (str(meta.get("axis", "-z")) if meta else "-z")
    if axis not in _AXIS_MAP:
        axis = "-z"
    ax_idx, ax_sign = _AXIS_MAP[axis]
    l_axis = float(np.linalg.norm(traj.cells[0, ax_idx]))

    if explicit_efield is not None:
        e_mag = abs(float(explicit_efield))
        v_eff = e_mag * l_axis
    elif explicit_voltage_V is not None:
        v_eff = float(explicit_voltage_V)
        e_mag = abs(v_eff) / max(l_axis, 1e-6)
    else:
        e_mag = abs(float(meta.get("efield_mag_V_per_A", 0.0)))
        v_eff = float(meta.get("voltage_V", e_mag * l_axis))

    if e_mag <= 1e-12:
        return None

    e_vec = np.zeros(3, dtype=np.float64)
    e_vec[ax_idx] = ax_sign * e_mag

    charge_summary = meta.get("charge_summary", {}) if meta else {}
    charge_scale = float(charge_summary.get("charge_scale", 1.0))
    formal_q = dict(_DEFAULT_FORMAL_Q)
    if isinstance(charge_summary.get("cation_charges_formal"), dict):
        for k, v in charge_summary["cation_charges_formal"].items():
            formal_q[str(k)] = float(v)

    return {
        "source": (meta.get("source") if meta else "CLI"),
        "axis": axis,
        "axis_index": ax_idx,
        "axis_sign": ax_sign,
        "efield_vec_V_per_A": e_vec.tolist(),
        "efield_mag_V_per_A": float(e_mag),
        "voltage_V": float(v_eff),
        "L_axis_A": float(l_axis),
        "ramp_ps": float(meta.get("ramp_ps", 0.0)) if meta else 0.0,
        "charge_mode": str(charge_summary.get("charge_mode", "unknown")),
        "charge_scale": charge_scale,
        "formal_charges": formal_q,
    }


def _fit_drift_series(
    times_ps: np.ndarray,
    per_particle_parallel: np.ndarray,
    t_fit_start: float,
    e_mag_V_per_A: float,
    q_eff_e: float,
    volume_A3: float,
    temperature_K: float,
) -> Dict[str, object]:
    """Fit mean drift velocity, per-particle slope error, mobility, and SNR."""
    t = np.asarray(times_ps, dtype=np.float64)
    dr_p = np.asarray(per_particle_parallel, dtype=np.float64)  # (T, N_p)
    n_p = int(dr_p.shape[1])

    mean_p = np.mean(dr_p, axis=1)
    std_p = np.std(dr_p, axis=1, ddof=1) if n_p > 1 else np.zeros_like(mean_p)
    sem_p = std_p / np.sqrt(max(n_p, 1))

    fit_mask = t >= t_fit_start
    if int(np.sum(fit_mask)) < 3:
        fit_mask = np.ones_like(t, dtype=bool)
    t_f = t[fit_mask]
    y_f = mean_p[fit_mask]

    # Linear fit on mean drift <Δr∥(t)> = v_d * t + b
    slope, intercept = np.polyfit(t_f, y_f, 1)
    y_hat = slope * t_f + intercept
    ss_res = float(np.sum((y_f - y_hat) ** 2))
    ss_tot = float(np.sum((y_f - np.mean(y_f)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0

    # Per-particle slope standard error (accounts for correlated trajectory noise)
    t_c = t_f - np.mean(t_f)
    denom = float(np.sum(t_c ** 2))
    if n_p > 1 and denom > 1e-18:
        indiv_slopes = (t_c[:, None] * (dr_p[fit_mask] - np.mean(dr_p[fit_mask], axis=0, keepdims=True))).sum(axis=0) / denom
        slope_err = float(np.std(indiv_slopes, ddof=1) / np.sqrt(n_p))
    else:
        indiv_slopes = np.array([slope], dtype=np.float64)
        slope_err = float("nan")

    # Unit conversion: 1 (Å/ps) / (V/Å) = 1e-4 cm²/(V·s)
    mu = float(slope / e_mag_V_per_A * 1e-4)
    mu_err = float(slope_err / e_mag_V_per_A * 1e-4) if np.isfinite(slope_err) else float("nan")

    # Einstein relation D_eff = μ * k_B T / (|q| e)
    q_abs = abs(float(q_eff_e))
    d_einstein = float(abs(mu) * (_KB_EV_PER_K * temperature_K) / q_abs) if q_abs > 1e-9 else float("nan")

    # Partial conductivity σ_s = N_s * q * e * v_d / (V * E)  [mS/cm]
    # Note: signed charge * signed drift velocity -> positive if moving along expected charge direction
    vol_cm3 = float(volume_A3) * 1e-24
    if vol_cm3 > 0.0 and q_abs > 1e-9:
        sigma_mS_cm = float((n_p * float(q_eff_e) * _E_COULOMB * mu / vol_cm3) * 1e3)
    else:
        sigma_mS_cm = 0.0

    final_mean = float(mean_p[-1])
    final_sem = float(sem_p[-1])
    snr_final = abs(final_mean) / final_sem if final_sem > 1e-12 else (float("inf") if abs(final_mean) > 0 else 0.0)
    snr_slope = abs(slope) / slope_err if (np.isfinite(slope_err) and slope_err > 1e-12) else snr_final

    if snr_slope >= 2.0 and r2 >= 0.5:
        status = "significant_drift"
    elif snr_slope >= 1.0 or snr_final >= 1.5:
        status = "weak_drift"
    else:
        status = "noise_or_caged"

    return {
        "count": n_p,
        "q_eff_e": float(q_eff_e),
        "mean_parallel_A": mean_p,
        "sem_parallel_A": sem_p,
        "std_parallel_A": std_p,
        "per_ion_final_parallel_A": dr_p[-1].copy(),
        "final_drift_A": final_mean,
        "final_drift_sem_A": final_sem,
        "fit_t_start_ps": float(t_f[0]),
        "fit_t_end_ps": float(t_f[-1]),
        "fit_intercept_A": float(intercept),
        "v_drift_A_per_ps": float(slope),
        "v_drift_err_A_per_ps": float(slope_err),
        "mobility_cm2_per_Vs": mu,
        "mobility_err_cm2_per_Vs": mu_err,
        "D_einstein_cm2_per_s": d_einstein,
        "sigma_field_mS_cm": sigma_mS_cm,
        "r2": float(r2),
        "snr_final": float(snr_final),
        "snr_slope": float(snr_slope),
        "status": status,
    }


def analyze_efield_drift_mobility(
    traj: Trajectory,
    unwrapped: Optional[np.ndarray],
    efield_meta: Optional[Dict[str, object]],
    species_list: Sequence[str] = ("Mn", "Li", "Na"),
    chelator_element: str = "N",
    fit_skip_frac: float = 0.10,
    temperature_K: float = 298.0,
) -> Dict[str, object]:
    """Compute field-axis drift <Δr∥(t)>, mobility μ, and anisotropy for ions, chelator COM, and PF6- COM."""
    if efield_meta is None:
        return {"available": False, "reason": "No electric field detected."}
    if traj.n_frames < 4 or unwrapped is None:
        return {"available": False, "reason": "Need at least 4 frames for drift/mobility analysis."}

    ax_idx = int(efield_meta["axis_index"])
    ax_sign = float(efield_meta["axis_sign"])
    e_mag = float(efield_meta["efield_mag_V_per_A"])
    ramp_ps = float(efield_meta.get("ramp_ps", 0.0))
    q_scale = float(efield_meta.get("charge_scale", 1.0))
    formal_q = efield_meta.get("formal_charges", _DEFAULT_FORMAL_Q)

    times = traj.times_ps - traj.times_ps[0]
    t_total = float(times[-1])
    t_fit_start = max(ramp_ps, float(fit_skip_frac) * t_total)
    if t_fit_start >= 0.8 * t_total:
        t_fit_start = 0.0

    perp_axes = [a for a in (0, 1, 2) if a != ax_idx]
    dr_all = unwrapped - unwrapped[0:1]  # (T, N, 3)
    mean_vol = float(np.mean(traj.volumes()))

    species_results: Dict[str, Dict[str, object]] = {}

    for sp in species_list:
        idx = traj.indices(sp)
        if len(idx) == 0:
            continue
        dr_sp = dr_all[:, idx, :]  # (T, N_sp, 3)
        dr_para = dr_sp[:, :, ax_idx] * ax_sign
        dr_axis_signed = dr_sp[:, :, ax_idx]
        rmsd_para = np.sqrt(np.mean(dr_para ** 2, axis=1))
        rmsd_perp = np.sqrt(0.5 * np.mean(dr_sp[:, :, perp_axes[0]] ** 2 + dr_sp[:, :, perp_axes[1]] ** 2, axis=1))

        q_eff = float(formal_q.get(sp, 1.0)) * q_scale
        res = _fit_drift_series(times, dr_para, t_fit_start, e_mag, q_eff, mean_vol, temperature_K)
        res["mean_axis_signed_A"] = np.mean(dr_axis_signed, axis=1)
        res["rmsd_parallel_A"] = rmsd_para
        res["rmsd_perp_A"] = rmsd_perp
        species_results[sp] = res

    # Also track Chelator COM and PF6- COM if present in topology
    topo = _build_molecular_topology(traj)
    mol_atoms: Dict[int, List[int]] = topo["mol_atoms"]
    mol_formulas: Dict[int, str] = topo["mol_formulas"]
    masses = traj.masses()

    def _add_mol_group(label: str, mol_ids: List[int], q_eff_mol: float):
        if not mol_ids:
            return
        com_dr = np.zeros((traj.n_frames, len(mol_ids), 3), dtype=np.float64)
        for j, mid in enumerate(mol_ids):
            aids = mol_atoms[mid]
            m_sub = masses[aids]
            w = m_sub / np.sum(m_sub)
            com_dr[:, j, :] = np.tensordot(dr_all[:, aids, :], w, axes=([1], [0]))
        dr_para = com_dr[:, :, ax_idx] * ax_sign
        dr_axis_signed = com_dr[:, :, ax_idx]
        rmsd_para = np.sqrt(np.mean(dr_para ** 2, axis=1))
        rmsd_perp = np.sqrt(0.5 * np.mean(com_dr[:, :, perp_axes[0]] ** 2 + com_dr[:, :, perp_axes[1]] ** 2, axis=1))
        res = _fit_drift_series(times, dr_para, t_fit_start, e_mag, q_eff_mol, mean_vol, temperature_K)
        res["mean_axis_signed_A"] = np.mean(dr_axis_signed, axis=1)
        res["rmsd_parallel_A"] = rmsd_para
        res["rmsd_perp_A"] = rmsd_perp
        species_results[label] = res

    chel_mols = [mid for mid, aids in mol_atoms.items() if any(traj.species[a] == chelator_element for a in aids)]
    if chel_mols:
        _add_mol_group("Chelator COM", chel_mols, 0.0)

    pf6_mols = [mid for mid, f in mol_formulas.items() if f == "F6P1"]
    if pf6_mols:
        _add_mol_group("PF6- COM", pf6_mols, -1.0 * q_scale)

    sigma_total = sum(max(0.0, d["sigma_field_mS_cm"]) for sp, d in species_results.items() if sp != "Chelator COM")

    return {
        "available": True,
        "meta": efield_meta,
        "times_ps": times,
        "axis": efield_meta["axis"],
        "axis_index": ax_idx,
        "axis_sign": ax_sign,
        "efield_mag_V_per_A": e_mag,
        "voltage_V": float(efield_meta["voltage_V"]),
        "t_fit_start_ps": float(t_fit_start),
        "sigma_field_total_mS_cm": float(sigma_total),
        "species": species_results,
    }
