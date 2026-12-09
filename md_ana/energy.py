"""Energy and thermodynamic evolution analysis for equil21_fast.py and MD trajectories."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .io import Trajectory


def _tail_stats(t: np.ndarray, y: np.ndarray, tail_frac: float = 0.25) -> Dict[str, float]:
    """Compute mean, std, and linear drift rate over the final fraction of a time series."""
    mask = np.isfinite(t) & np.isfinite(y)
    t, y = t[mask], y[mask]
    if len(y) == 0:
        return {"mean": float("nan"), "std": float("nan"), "drift_per_ps": float("nan")}
    i0 = max(0, int(len(y) * (1.0 - tail_frac)))
    tw, yw = t[i0:], y[i0:]
    drift = 0.0
    if len(tw) >= 2 and (tw[-1] - tw[0]) > 1e-12:
        slope, _ = np.polyfit(tw - tw[0], yw, 1)
        drift = float(slope)
    return {
        "mean": float(np.mean(yw)),
        "std": float(np.std(yw, ddof=1)) if len(yw) > 1 else 0.0,
        "drift_per_ps": drift,
    }


def analyze_energy_evolution(
    ts_df: Optional[pd.DataFrame] = None,
    traj: Optional[Trajectory] = None,
    n_atoms: Optional[int] = None,
    rolling_window: int = 15,
    tail_frac: float = 0.25,
) -> Dict[str, object]:
    """Analyze time evolution of energy, temperature, density, pressure, and bond guard.

    Prefers `timeseries.csv` / `prod_timeseries.csv` produced by `equil21_fast.py` or `run_prod_md.py`.
    Falls back to per-frame properties extracted from `traj` (including `T_K` if present) if unavailable.
    """
    if ts_df is None or ts_df.empty:
        if traj is None:
            return {"available": False, "reason": "No timeseries.csv or trajectory energies provided."}
        data: Dict[str, np.ndarray] = {
            "t_ps": traj.times_ps,
            "V_A3": traj.volumes(),
            "rho_gcm3": traj.densities_gcm3(),
            "L_A": np.cbrt(traj.volumes()),
        }
        if traj.energies_eV is not None and np.any(np.isfinite(traj.energies_eV)):
            data["E_model_eV"] = traj.energies_eV
        if traj.temperatures_K is not None and np.any(np.isfinite(traj.temperatures_K)):
            data["T_K"] = traj.temperatures_K
        df = pd.DataFrame(data)
        source = "trajectory"
        n_atoms = n_atoms or traj.n_atoms
    else:
        df = ts_df.copy()
        source = "timeseries.csv"
        if n_atoms is None and traj is not None:
            n_atoms = traj.n_atoms

    df = df.sort_values("t_ps").reset_index(drop=True)
    # Drop consecutive duplicate timestamps if present (e.g. legacy double frame 0)
    if len(df) > 1 and "t_ps" in df.columns:
        t_vals = pd.to_numeric(df["t_ps"], errors="coerce").to_numpy(dtype=np.float64)
        keep = np.ones(len(df), dtype=bool)
        keep[1:] = np.diff(t_vals) > 1e-12
        if not np.all(keep):
            df = df.loc[keep].reset_index(drop=True)

    win = min(rolling_window, max(1, len(df)))
    if "E_model_eV" in df.columns and n_atoms and n_atoms > 0:
        df["E_per_atom_eV"] = df["E_model_eV"] / float(n_atoms)
        df["E_model_smooth_eV"] = df["E_model_eV"].rolling(window=win, min_periods=1, center=True).mean()
    if "T_K" in df.columns:
        df["T_smooth_K"] = df["T_K"].rolling(window=win, min_periods=1, center=True).mean()
    if "rho_gcm3" in df.columns:
        df["rho_smooth_gcm3"] = df["rho_gcm3"].rolling(window=win, min_periods=1, center=True).mean()

    t_arr = df["t_ps"].to_numpy(dtype=np.float64)
    summary: Dict[str, object] = {
        "available": True,
        "source": source,
        "n_points": int(len(df)),
        "t_start_ps": float(t_arr[0]) if len(t_arr) else 0.0,
        "t_end_ps": float(t_arr[-1]) if len(t_arr) else 0.0,
        "n_atoms": int(n_atoms) if n_atoms else None,
        "tail_frac": tail_frac,
        "tail_metrics": {},
    }

    # If multi-step equil21_fast.py data, compute tail stats on the final step (e.g., Step 21/22)
    if "step" in df.columns and df["step"].nunique() > 1:
        last_step = int(df["step"].max())
        df_tail_scope = df[df["step"] == last_step]
        summary["final_step"] = last_step
        per_step = []
        for step_id, grp in df.groupby("step", sort=True):
            row = {
                "step": int(step_id),
                "ensemble": str(grp["ensemble"].iloc[0]) if "ensemble" in grp.columns else "",
                "t_start_ps": float(grp["t_ps"].iloc[0]),
                "t_end_ps": float(grp["t_ps"].iloc[-1]),
                "T_mean_K": float(grp["T_K"].mean()) if "T_K" in grp.columns else float("nan"),
                "rho_end_gcm3": float(grp["rho_gcm3"].iloc[-1]) if "rho_gcm3" in grp.columns else float("nan"),
                "E_end_eV": float(grp["E_model_eV"].iloc[-1]) if "E_model_eV" in grp.columns else float("nan"),
            }
            per_step.append(row)
        summary["per_step_summary"] = per_step
    else:
        df_tail_scope = df

    t_scope = df_tail_scope["t_ps"].to_numpy(dtype=np.float64)
    for col in ("E_model_eV", "E_per_atom_eV", "E_bias_eV", "T_K", "rho_gcm3", "P_bar", "V_A3", "bond_max_ratio"):
        if col in df_tail_scope.columns:
            summary["tail_metrics"][col] = _tail_stats(
                t_scope, pd.to_numeric(df_tail_scope[col], errors="coerce").to_numpy(dtype=np.float64), tail_frac=tail_frac
            )

    return {"available": True, "summary": summary, "dataframe": df}
