"""Publication-quality matplotlib visualizations for MD post-processing."""
from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Clean publication styling
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.8,
    "savefig.dpi": 220,
    "figure.facecolor": "white",
})

SPECIES_COLORS = {
    "Mn": "#D62728",
    "Li": "#1F77B4",
    "Na": "#2CA02C",
    "O": "#FF7F0E",
    "F": "#9467BD",
    "N": "#17BECF",
}
PAIR_COLORS = {
    "Mn-O": "#D62728",
    "Mn-F": "#FF7F0E",
    "Mn-N": "#8C564B",
    "Li-O": "#1F77B4",
    "Li-F": "#9467BD",
    "Li-N": "#17BECF",
    "Li-Li": "#2CA02C",
    "Mn-Li": "#E377C2",
}


def _rolling_mean(y: np.ndarray, window: int) -> np.ndarray:
    """Centered rolling mean without boundary drop-off."""
    n = len(y)
    if n < 3 or window <= 1:
        return y
    w = min(window, n)
    if w % 2 == 0:
        w = max(1, w - 1)
    pad = w // 2
    padded = np.pad(y.astype(np.float64), pad, mode="edge")
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(padded, kernel, mode="valid")


def _kww_curve(t: np.ndarray, tau: float, beta: float) -> np.ndarray:
    return np.exp(-np.power(np.maximum(t, 0.0) / max(tau, 1e-12), beta))


def plot_energy_evolution(energy_res: Dict[str, object], outpath: str) -> Optional[str]:
    if not energy_res.get("available"):
        return None
    df = energy_res["dataframe"]
    t = df["t_ps"].to_numpy(dtype=np.float64)

    candidate_panels = []
    if "E_model_eV" in df.columns and df["E_model_eV"].notna().any():
        candidate_panels.append(("E_model_eV", "Potential Energy (eV)", "#1F77B4", "E_model_smooth_eV", False))
    if "T_K" in df.columns and df["T_K"].notna().any():
        candidate_panels.append(("T_K", "Temperature (K)", "#D62728", "T_smooth_K", False))
    if "rho_gcm3" in df.columns and df["rho_gcm3"].notna().any():
        candidate_panels.append(("rho_gcm3", "Density (g/cm³)", "#2CA02C", "rho_smooth_gcm3", True))
    if "P_bar" in df.columns and df["P_bar"].notna().any():
        candidate_panels.append(("P_bar", "Pressure (bar)", "#9467BD", None, False))
    elif "V_A3" in df.columns and df["V_A3"].notna().any():
        candidate_panels.append(("V_A3", "Volume (Å³)", "#9467BD", None, True))

    if not candidate_panels:
        return None

    # Filter out constant NVT density/volume panels when dynamic panels exist
    panels = []
    nvt_notes = []
    for col, ylabel, color, smooth_col, skip_if_const in candidate_panels:
        y = df[col].to_numpy(dtype=np.float64)
        is_const = np.nanstd(y) < 1e-10
        if skip_if_const and is_const:
            val = float(np.nanmean(y))
            if col == "rho_gcm3":
                nvt_notes.append(f"ρ={val:.4f} g/cm³")
            elif col == "V_A3":
                nvt_notes.append(f"V={val:.1f} Å³")
            continue
        panels.append((col, ylabel, color, smooth_col))

    if not panels:
        panels = [(c, yl, colr, sm) for c, yl, colr, sm, _ in candidate_panels]

    fig, axes = plt.subplots(len(panels), 1, figsize=(8.8, max(3.2, 2.7 * len(panels))), sharex=True)
    if len(panels) == 1:
        axes = [axes]

    step_bounds = []
    if "step" in df.columns and df["step"].nunique() > 1:
        for _, grp in df.groupby("step", sort=True):
            step_bounds.append(float(grp["t_ps"].iloc[0]))

    for ax, (col, ylabel, color, smooth_col) in zip(axes, panels):
        y = df[col].to_numpy(dtype=np.float64)
        ax.plot(t, y, color=color, alpha=0.35 if smooth_col and smooth_col in df.columns else 0.9, lw=1.1, label="Raw")
        if smooth_col and smooth_col in df.columns:
            ax.plot(t, df[smooth_col].to_numpy(dtype=np.float64), color=color, lw=2.0, label="Rolling Mean")
        if col == "T_K" and "T_target_K" in df.columns:
            ax.plot(t, df["T_target_K"].to_numpy(dtype=np.float64), "--", color="black", lw=1.0, alpha=0.7, label="Target T")
        for sb in step_bounds[1:]:
            ax.axvline(sb, color="gray", ls=":", lw=0.7, alpha=0.6)
        ax.set_ylabel(ylabel)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(True, ls="--", alpha=0.3)
        ax.legend(loc="best", frameon=False)

    title = "MD Energy & Thermodynamic Evolution"
    if nvt_notes:
        title += f" (NVT fixed: {', '.join(nvt_notes)})"
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time (ps)")
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    return outpath


def plot_msd_diffusion(msd_res: Dict[str, object], outpath: str) -> Optional[str]:
    if not msd_res.get("available") or not msd_res.get("species"):
        return None

    lags = msd_res["lags_ps"]
    species_map = msd_res["species"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.4))
    ax_lin, ax_log, ax_slide, ax_ngp = axes.ravel()

    all_caged = all(d["fit"].get("regime") == "caged" for d in species_map.values())
    fit_window_shaded = False

    for sp, data in species_map.items():
        c = SPECIES_COLORS.get(sp, "#333333")
        msd = data["msd_total_A2"]
        fit = data["fit"]
        regime = fit.get("regime", "unknown")
        is_diff = bool(fit.get("is_diffusive", False))
        d_cm2 = fit.get("D_cm2_per_s", float("nan"))
        rmsd = fit.get("rmsd_max_reliable_A", float("nan"))

        if not fit_window_shaded and np.isfinite(fit.get("fit_t_start_ps", float("nan"))) and np.isfinite(fit.get("fit_t_end_ps", float("nan"))):
            ax_lin.axvspan(fit["fit_t_start_ps"], fit["fit_t_end_ps"], color="#888888", alpha=0.08, label="Fit window")
            fit_window_shaded = True

        if is_diff and np.isfinite(d_cm2):
            d_label = f"{sp} (D={d_cm2:.2e} cm²/s, diffusive)"
        elif regime == "subdiffusive" and np.isfinite(d_cm2):
            d_label = f"{sp} (D_app={d_cm2:.2e}, subdiff., RMSD={rmsd:.2f} Å)"
        else:
            d_label = f"{sp} (caged, RMSD={rmsd:.2f} Å)"

        ax_lin.plot(lags, msd, color=c, label=d_label)

        # Only overlay linear Einstein fit when diffusive or subdiffusive with positive slope
        if (is_diff or regime == "subdiffusive") and np.isfinite(fit.get("D_A2_per_ps", float("nan"))) and fit["D_A2_per_ps"] > 0:
            mask = (lags >= fit["fit_t_start_ps"]) & (lags <= fit["fit_t_end_ps"])
            ax_lin.plot(
                lags[mask],
                6.0 * fit["D_A2_per_ps"] * lags[mask] + fit["intercept_A2"],
                "--" if is_diff else ":",
                color=c,
                lw=1.3,
                alpha=0.85,
            )

        pos_m = (lags > 0) & (msd > 0)
        if np.any(pos_m):
            beta = fit.get("beta_loglog", float("nan"))
            b_lbl = f"{sp} (β={beta:.2f}, {regime})" if np.isfinite(beta) else sp
            ax_log.loglog(lags[pos_m], msd[pos_m], color=c, label=b_lbl)

        sl = data["sliding_D"]
        if len(sl.get("t_mid_ps", [])) > 0:
            if all_caged and "msd_win_end_A2" in sl and len(sl["msd_win_end_A2"]) == len(sl["t_mid_ps"]):
                win_rmsd = np.sqrt(np.maximum(0.0, sl["msd_win_end_A2"]))
                ax_slide.plot(sl["t_mid_ps"], win_rmsd, "o-", color=c, label=sp)
            else:
                ax_slide.plot(sl["t_mid_ps"], sl["D_cm2_per_s"], "o-", color=c, label=sp)

        ngp = data["ngp_vanhove"]
        if ngp.get("available"):
            ax_ngp.plot(ngp["lags_ps"], ngp["alpha2"], color=c, label=sp)

    if len(lags) > 2:
        t_ref = np.array([lags[1], lags[-1]])
        y_vals = [d["msd_total_A2"][1] for d in species_map.values() if len(d["msd_total_A2"]) > 1 and d["msd_total_A2"][1] > 0]
        if y_vals:
            y0 = float(np.median(y_vals))
            ax_log.loglog(t_ref, y0 * (t_ref / t_ref[0]), "k:", lw=1.2, alpha=0.65, label="Slope = 1 (Fickian)")

    max_lag_ps = float(lags[-1]) if len(lags) else 0.0
    ax_lin.set_title(f"(a) Mean Squared Displacement (reliable Δt ≤ {max_lag_ps:.0f} ps)")
    ax_lin.set_xlabel("Lag Time Δt (ps)")
    ax_lin.set_ylabel("MSD (Å²)")
    ax_lin.set_ylim(bottom=0.0)
    ax_lin.grid(True, ls="--", alpha=0.3)
    ax_lin.legend(frameon=False, fontsize=8)

    ax_log.set_title("(b) Log-Log MSD & Diffusive Exponent β")
    ax_log.set_xlabel("Lag Time Δt (ps)")
    ax_log.set_ylabel("MSD (Å²)")
    ax_log.grid(True, which="both", ls="--", alpha=0.25)
    ax_log.legend(frameon=False, fontsize=8)

    if all_caged:
        ax_slide.set_title("(c) Time-Windowed Local RMSD (Caged Regime)")
        ax_slide.set_xlabel("Window Midpoint Time (ps)")
        ax_slide.set_ylabel("Window RMSD (Å)")
        ax_slide.set_ylim(bottom=0.0)
    else:
        ax_slide.set_title("(c) Time-Windowed Apparent Diffusivity D_eff(t)")
        ax_slide.set_xlabel("Window Midpoint Time (ps)")
        ax_slide.set_ylabel("D_eff (cm²/s)")
        ax_slide.set_ylim(bottom=0.0)
    ax_slide.grid(True, ls="--", alpha=0.3)
    ax_slide.legend(frameon=False, fontsize=8)

    ax_ngp.set_title("(d) Non-Gaussian Parameter α₂(t)")
    ax_ngp.set_xlabel("Lag Time Δt (ps)")
    ax_ngp.set_ylabel("α₂(t)")
    ax_ngp.axhline(0.0, color="black", ls=":", lw=0.9)
    ax_ngp.grid(True, ls="--", alpha=0.3)
    ax_ngp.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    return outpath


def plot_rdf_and_evolution(rdf_res: Dict[str, object], outpath_rdf: str, outpath_evo: str) -> List[str]:
    if not rdf_res.get("available") or not rdf_res.get("pairs"):
        return []

    saved = []
    pair_items = list(rdf_res["pairs"].items())
    n_pairs = len(pair_items)
    ncols = min(3, n_pairs)
    nrows = int(np.ceil(n_pairs / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.3 * nrows), squeeze=False)
    for idx, (pname, pdata) in enumerate(pair_items):
        ax = axes[idx // ncols][idx % ncols]
        c = PAIR_COLORS.get(pname, "#1F77B4")
        r = pdata["r_A"]
        g = pdata["g_r"]
        cn = pdata["cn_r"]
        ax.plot(r, g, color=c, label="g(r)")
        ax.axhline(1.0, color="gray", ls=":", lw=0.8)
        if np.isfinite(pdata["r_min_A"]):
            ax.axvline(pdata["r_min_A"], color="black", ls="--", lw=0.9, alpha=0.65,
                       label=f"r_min={pdata['r_min_A']:.2f} Å")
        ax.set_title(f"{pname} (CN={pdata['cn_at_rmin']:.2f})" if np.isfinite(pdata["cn_at_rmin"]) else pname)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("g(r)", color=c)
        ax.set_xlim(0.0, min(8.0, float(r[-1])))
        ax.grid(True, ls="--", alpha=0.25)

        ax2 = ax.twinx()
        ax2.plot(r, cn, color="#555555", ls="-.", lw=1.2, alpha=0.75, label="CN(r)")
        ax2.set_ylabel("CN(r)", color="#555555")
        ax.legend(loc="upper right", frameon=False, fontsize=7.5)

    for idx in range(n_pairs, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("Radial Distribution Functions g(r) & Running Coordination Numbers", y=1.01)
    fig.tight_layout()
    fig.savefig(outpath_rdf, bbox_inches="tight")
    plt.close(fig)
    saved.append(outpath_rdf)

    if len(rdf_res.get("time_blocks", [])) >= 2:
        key_pairs = [p for p in ("Mn-O", "Mn-F", "Li-O", "Li-F") if p in rdf_res["pairs"]]
        if not key_pairs:
            key_pairs = [p for p, _ in pair_items[:4]]
        fig2, axes2 = plt.subplots(1, len(key_pairs), figsize=(4.0 * len(key_pairs), 3.4), squeeze=False)
        cmap = plt.cm.viridis
        for j, pname in enumerate(key_pairs):
            ax = axes2[0][j]
            pdata = rdf_res["pairs"][pname]
            r = pdata["r_A"]
            blocks = pdata["time_evolution"]
            for bi, b in enumerate(blocks):
                color = cmap(bi / max(1, len(blocks) - 1))
                ax.plot(r, b["g_r"], color=color, lw=1.4, label=f"t≈{b['t_mid_ps']:.1f} ps")
            ax.set_title(f"{pname} RDF Time Evolution")
            ax.set_xlabel("r (Å)")
            ax.set_ylabel("g(r)")
            ax.set_xlim(1.0, min(6.5, float(r[-1])))
            ax.grid(True, ls="--", alpha=0.25)
            ax.legend(frameon=False, fontsize=7.5)
        fig2.tight_layout()
        fig2.savefig(outpath_evo, bbox_inches="tight")
        plt.close(fig2)
        saved.append(outpath_evo)

    return saved


def _plot_static_solvation_summary(res_data: Dict[str, object], outpath: str) -> str:
    """Rich 4-panel static coordination & solvation chart when n_frames < 4 (e.g., single snapshot)."""
    pairs = res_data["pairs"]
    speciation = res_data.get("speciation", {})
    n_frames = res_data.get("n_frames", 1)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    ax_cn, ax_spec, ax_li_dist, ax_mn_dist = axes.ravel()

    pnames = list(pairs.keys())
    cn_vals = [pairs[p]["cn_mean"] for p in pnames]
    cutoffs = [pairs[p]["cutoff_A"] for p in pnames]
    colors = [PAIR_COLORS.get(p, "#1F77B4") for p in pnames]
    x = np.arange(len(pnames))
    bars = ax_cn.bar(x, cn_vals, color=colors, alpha=0.88, edgecolor="black", linewidth=0.7)
    for bar, val, rc in zip(bars, cn_vals, cutoffs):
        ax_cn.text(bar.get_x() + bar.get_width() / 2.0, val + 0.08,
                   f"{val:.2f}\n({rc:.2f}Å)", ha="center", va="bottom", fontsize=8)
    ax_cn.set_xticks(x)
    ax_cn.set_xticklabels(pnames)
    ax_cn.set_ylabel("First-Shell Coordination Number")
    ax_cn.set_ylim(0, max(cn_vals) * 1.28 if cn_vals else 5.0)
    ax_cn.set_title(f"(a) Mean First-Shell Coordination Numbers (n_frames={n_frames})")
    ax_cn.grid(True, axis="y", ls="--", alpha=0.3)

    if speciation:
        centers = list(speciation.keys())
        xc = np.arange(len(centers))
        ssip = np.array([speciation[c]["ssip_mean"] * 100.0 for c in centers])
        cip = np.array([speciation[c]["cip_mean"] * 100.0 for c in centers])
        agg = np.array([speciation[c]["agg_mean"] * 100.0 for c in centers])

        ax_spec.bar(xc, ssip, width=0.5, label="SSIP (0 F)", color="#2CA02C", alpha=0.85, edgecolor="black", lw=0.7)
        ax_spec.bar(xc, cip, width=0.5, bottom=ssip, label="CIP (1 F)", color="#FF7F0E", alpha=0.85, edgecolor="black", lw=0.7)
        ax_spec.bar(xc, agg, width=0.5, bottom=ssip + cip, label="AGG (≥2 F)", color="#D62728", alpha=0.85, edgecolor="black", lw=0.7)
        for i in range(len(centers)):
            if ssip[i] >= 5:
                ax_spec.text(i, ssip[i] / 2, f"{ssip[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
            if cip[i] >= 5:
                ax_spec.text(i, ssip[i] + cip[i] / 2, f"{cip[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
            if agg[i] >= 5:
                ax_spec.text(i, ssip[i] + cip[i] + agg[i] / 2, f"{agg[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax_spec.set_xticks(xc)
        ax_spec.set_xticklabels([f"{c}\n(Total CN={speciation[c]['total_cn_mean']:.2f})" for c in centers])
        ax_spec.set_ylabel("Ion Fraction (%)")
        ax_spec.set_ylim(0, 112)
        ax_spec.legend(loc="upper right", frameon=False, ncol=3, fontsize=8)
    ax_spec.set_title("(b) Solvation Shell Speciation (SSIP / CIP / AGG)")
    ax_spec.grid(True, axis="y", ls="--", alpha=0.3)

    if "Li-O" in pairs and "cn_per_ion_mean" in pairs["Li-O"]:
        li_o = np.round(pairs["Li-O"]["cn_per_ion_mean"]).astype(int)
        li_f = np.round(pairs["Li-F"]["cn_per_ion_mean"]).astype(int) if "Li-F" in pairs else np.zeros_like(li_o)
        bins = np.arange(0, max(int(li_o.max()), int(li_f.max()), 5) + 2) - 0.5
        ax_li_dist.hist([li_o, li_f], bins=bins, label=["Li-O", "Li-F"],
                        color=[PAIR_COLORS["Li-O"], PAIR_COLORS["Li-F"]], alpha=0.8, edgecolor="black", lw=0.6)
        ax_li_dist.set_xlabel("Coordination Number per Li⁺ Ion")
        ax_li_dist.set_ylabel("Number of Li⁺ Ions")
        ax_li_dist.set_title(f"(c) Per-Ion Coordination Distribution: Li⁺ (N={len(li_o)})")
        ax_li_dist.legend(frameon=False)
        ax_li_dist.grid(True, axis="y", ls="--", alpha=0.3)
    else:
        ax_li_dist.axis("off")

    if "Mn-O" in pairs and "cn_per_ion_mean" in pairs["Mn-O"]:
        mn_o = pairs["Mn-O"]["cn_per_ion_mean"]
        mn_f = pairs["Mn-F"]["cn_per_ion_mean"] if "Mn-F" in pairs else np.zeros_like(mn_o)
        mn_n = pairs["Mn-N"]["cn_per_ion_mean"] if "Mn-N" in pairs else np.zeros_like(mn_o)
        xm = np.arange(len(mn_o))
        w = 0.26
        ax_mn_dist.bar(xm - w, mn_o, width=w, label="Mn-O", color=PAIR_COLORS["Mn-O"], edgecolor="black", lw=0.6)
        ax_mn_dist.bar(xm, mn_f, width=w, label="Mn-F", color=PAIR_COLORS["Mn-F"], edgecolor="black", lw=0.6)
        ax_mn_dist.bar(xm + w, mn_n, width=w, label="Mn-N", color=PAIR_COLORS["Mn-N"], edgecolor="black", lw=0.6)
        ax_mn_dist.set_xticks(xm)
        ax_mn_dist.set_xticklabels([f"Mn #{i+1}" for i in xm])
        ax_mn_dist.set_ylabel("Coordination Number")
        ax_mn_dist.set_title(f"(d) Individual Mn²⁺ Ion Coordination (N={len(mn_o)})")
        ax_mn_dist.legend(frameon=False, ncol=3)
        ax_mn_dist.grid(True, axis="y", ls="--", alpha=0.3)
    else:
        ax_mn_dist.axis("off")

    fig.suptitle(
        "Static Coordination & Solvation Summary (Dynamic C_I(t)/C_C(t) requires multi-frame trajectory ≥ 4 frames)",
        fontsize=11, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(outpath)
    plt.close(fig)
    return outpath


def _format_tau_legend(pname: str, fit: Dict[str, object]) -> str:
    status = fit.get("status", "")
    tau_m = fit.get("tau_mean_ps", float("nan"))
    c_end = fit.get("c_end", float("nan"))
    t_lb = fit.get("tau_lower_bound_ps", float("nan"))
    if status == "fitted" and np.isfinite(tau_m):
        return f"{pname} (⟨τ⟩={tau_m:.1f} ps)"
    if status == "locked" and np.isfinite(t_lb):
        return f"{pname} (>{t_lb:.0f} ps, C={c_end:.2f})"
    if status == "slow_decay" and np.isfinite(c_end):
        return f"{pname} (slow, C={c_end:.2f})"
    return pname


def plot_residence_and_solvation(res_data: Dict[str, object], outpath: str) -> Optional[str]:
    if not res_data.get("available") or not res_data.get("pairs"):
        return None

    n_frames = int(res_data.get("n_frames", 0))
    if n_frames < 4:
        return _plot_static_solvation_summary(res_data, outpath)

    pairs = res_data["pairs"]
    speciation = res_data.get("speciation", {})
    use_marker = "o" if n_frames <= 30 else None
    smooth_win = max(5, min(31, (n_frames // 25) | 1)) if n_frames >= 40 else 1

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.4))
    ax_ci, ax_cc, ax_cn, ax_spec = axes.ravel()

    for pname, pdata in pairs.items():
        c = PAIR_COLORS.get(pname, "#1F77B4")
        t_arr = pdata["times_ps"]
        cn_t = pdata["cn_t"]
        if smooth_win > 1:
            ax_cn.plot(t_arr, cn_t, color=c, alpha=0.22, lw=0.8)
            ax_cn.plot(t_arr, _rolling_mean(cn_t, smooth_win), color=c, lw=1.9,
                       label=f"{pname} ({pdata['cn_mean']:.2f}±{pdata['cn_std']:.2f})")
        else:
            ax_cn.plot(t_arr, cn_t, color=c, marker=use_marker, ms=3.5,
                       label=f"{pname} (avg {pdata['cn_mean']:.2f})")

        if len(pdata["C_intermittent"]) > 1:
            lags = pdata["lags_ps"]
            fit_i = pdata["fit_intermittent"]
            ax_ci.plot(lags, pdata["C_intermittent"], color=c, label=_format_tau_legend(pname, fit_i))
            if fit_i.get("status") == "fitted" and np.isfinite(fit_i.get("tau_kww_ps", float("nan"))):
                ax_ci.plot(lags, _kww_curve(lags, fit_i["tau_kww_ps"], fit_i["beta_kww"]),
                           "--", color=c, lw=1.0, alpha=0.65)

            fit_c = pdata["fit_continuous"]
            ax_cc.plot(lags, pdata["C_continuous"], color=c, label=_format_tau_legend(pname, fit_c))
            if fit_c.get("status") == "fitted" and np.isfinite(fit_c.get("tau_kww_ps", float("nan"))):
                ax_cc.plot(lags, _kww_curve(lags, fit_c["tau_kww_ps"], fit_c["beta_kww"]),
                           "--", color=c, lw=1.0, alpha=0.65)

    max_lag_ps = float(res_data.get("max_lag_ps", 0.0))
    ax_ci.set_title(f"(a) Intermittent Residence C_I(t) (Δt ≤ {max_lag_ps:.0f} ps)")
    ax_ci.set_xlabel("Lag Time Δt (ps)")
    ax_ci.set_ylabel("C_I(t)")
    ax_ci.set_ylim(-0.02, 1.05)
    ax_ci.grid(True, ls="--", alpha=0.3)
    ax_ci.legend(frameon=False, fontsize=7.8, loc="best")

    ax_cc.set_title(f"(b) Continuous Residence C_C(t) (Δt ≤ {max_lag_ps:.0f} ps)")
    ax_cc.set_xlabel("Lag Time Δt (ps)")
    ax_cc.set_ylabel("C_C(t)")
    ax_cc.set_ylim(-0.02, 1.05)
    ax_cc.grid(True, ls="--", alpha=0.3)
    ax_cc.legend(frameon=False, fontsize=7.8, loc="best")

    ax_cn.set_title("(c) Coordination Number Evolution CN(t)")
    ax_cn.set_xlabel("Time (ps)")
    ax_cn.set_ylabel("Coordination Number")
    ax_cn.grid(True, ls="--", alpha=0.3)
    ax_cn.legend(frameon=False, fontsize=7.8, ncol=2)

    ax_spec.set_title("(d) Solvation Speciation Along Time (SSIP vs CIP/AGG)")
    ax_spec.set_xlabel("Time (ps)")
    ax_spec.set_ylabel("Ion Fraction")
    ax_spec.set_ylim(-0.05, 1.05)
    for center, sdata in speciation.items():
        c = SPECIES_COLORS.get(center, "#333333")
        t_s = sdata["times_ps"]
        ssip_t = sdata["ssip_frac_t"]
        cip_agg_t = sdata["cip_frac_t"] + sdata["agg_frac_t"]
        if smooth_win > 1:
            ax_spec.plot(t_s, ssip_t, "-", color=c, alpha=0.22, lw=0.8)
            ax_spec.plot(t_s, _rolling_mean(ssip_t, smooth_win), "-", color=c, lw=1.9,
                         label=f"{center} SSIP ({sdata['ssip_mean']*100:.0f}%)")
            ax_spec.plot(t_s, cip_agg_t, "--", color=c, alpha=0.22, lw=0.8)
            ax_spec.plot(t_s, _rolling_mean(cip_agg_t, smooth_win), "--", color=c, lw=1.7,
                         label=f"{center} CIP+AGG ({(sdata['cip_mean']+sdata['agg_mean'])*100:.0f}%)")
        else:
            ax_spec.plot(t_s, ssip_t, "-", color=c, marker=use_marker, ms=3.5, label=f"{center} SSIP (0 F)")
            ax_spec.plot(t_s, cip_agg_t, "--", color=c, marker=use_marker, ms=3.5, alpha=0.8, label=f"{center} CIP+AGG (≥1 F)")
    ax_spec.grid(True, ls="--", alpha=0.3)
    if speciation:
        ax_spec.legend(frameon=False, fontsize=7.8, ncol=2)

    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    return outpath
