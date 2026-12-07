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


def plot_energy_evolution(energy_res: Dict[str, object], outpath: str) -> Optional[str]:
    if not energy_res.get("available"):
        return None
    df = energy_res["dataframe"]
    t = df["t_ps"].to_numpy()

    panels = []
    if "E_model_eV" in df.columns:
        panels.append(("E_model_eV", "Potential Energy (eV)", "#1F77B4", "E_model_smooth_eV"))
    if "T_K" in df.columns:
        panels.append(("T_K", "Temperature (K)", "#D62728", "T_smooth_K"))
    if "rho_gcm3" in df.columns:
        panels.append(("rho_gcm3", "Density (g/cm³)", "#2CA02C", "rho_smooth_gcm3"))
    if "P_bar" in df.columns and df["P_bar"].notna().any():
        panels.append(("P_bar", "Pressure (bar)", "#9467BD", None))
    elif "V_A3" in df.columns:
        panels.append(("V_A3", "Volume (Å³)", "#9467BD", None))

    if not panels:
        return None

    fig, axes = plt.subplots(len(panels), 1, figsize=(8.8, 2.5 * len(panels)), sharex=True)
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
        ax.grid(True, ls="--", alpha=0.3)
        ax.legend(loc="best", frameon=False)

    axes[0].set_title("MD Energy & Thermodynamic Evolution")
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

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2))
    ax_lin, ax_log, ax_slide, ax_ngp = axes.ravel()

    for sp, data in species_map.items():
        c = SPECIES_COLORS.get(sp, "#333333")
        msd = data["msd_total_A2"]
        fit = data["fit"]
        d_cm2 = fit["D_cm2_per_s"]
        d_label = f"{sp} (D={d_cm2:.2e} cm²/s)" if np.isfinite(d_cm2) else sp

        ax_lin.plot(lags, msd, color=c, label=d_label)
        if np.isfinite(fit["D_A2_per_ps"]):
            mask = (lags >= fit["fit_t_start_ps"]) & (lags <= fit["fit_t_end_ps"])
            ax_lin.plot(lags[mask], 6.0 * fit["D_A2_per_ps"] * lags[mask] + fit["intercept_A2"],
                        "--", color=c, lw=1.2, alpha=0.85)

        pos_m = (lags > 0) & (msd > 0)
        if np.any(pos_m):
            beta = fit["beta_loglog"]
            b_lbl = f"{sp} (β={beta:.2f})" if np.isfinite(beta) else sp
            ax_log.loglog(lags[pos_m], msd[pos_m], color=c, label=b_lbl)

        sl = data["sliding_D"]
        if len(sl["t_mid_ps"]) > 0:
            ax_slide.plot(sl["t_mid_ps"], sl["D_cm2_per_s"], "o-", color=c, label=sp)

        ngp = data["ngp_vanhove"]
        if ngp.get("available"):
            ax_ngp.plot(ngp["lags_ps"], ngp["alpha2"], color=c, label=sp)

    if len(lags) > 2:
        t_ref = np.array([lags[1], lags[-1]])
        y_mid = np.median([np.median(d["msd_total_A2"][1:]) for d in species_map.values() if len(d["msd_total_A2"]) > 1])
        if np.isfinite(y_mid) and y_mid > 0:
            ax_log.loglog(t_ref, y_mid * (t_ref / np.sqrt(t_ref[0] * t_ref[1])), "k:", lw=1.1, alpha=0.6, label="Slope = 1 (Diffusive)")

    ax_lin.set_title("(a) Mean Squared Displacement (MSD)")
    ax_lin.set_xlabel("Lag Time Δt (ps)")
    ax_lin.set_ylabel("MSD (Å²)")
    ax_lin.grid(True, ls="--", alpha=0.3)
    ax_lin.legend(frameon=False)

    ax_log.set_title("(b) Log-Log MSD & Diffusive Exponent β")
    ax_log.set_xlabel("Lag Time Δt (ps)")
    ax_log.set_ylabel("MSD (Å²)")
    ax_log.grid(True, which="both", ls="--", alpha=0.25)
    ax_log.legend(frameon=False)

    ax_slide.set_title("(c) Time-Windowed Effective Diffusivity D(t)")
    ax_slide.set_xlabel("Window Midpoint Time (ps)")
    ax_slide.set_ylabel("D_eff (cm²/s)")
    ax_slide.grid(True, ls="--", alpha=0.3)
    ax_slide.legend(frameon=False)

    ax_ngp.set_title("(d) Non-Gaussian Parameter α₂(t)")
    ax_ngp.set_xlabel("Lag Time Δt (ps)")
    ax_ngp.set_ylabel("α₂(t)")
    ax_ngp.axhline(0.0, color="black", ls=":", lw=0.9)
    ax_ngp.grid(True, ls="--", alpha=0.3)
    ax_ngp.legend(frameon=False)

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

    # (a) First-shell Coordination Number bar chart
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

    # (b) Solvation Speciation stacked bar chart (SSIP / CIP / AGG)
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

    # (c) Per-ion CN distribution for Li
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

    # (d) Per-ion CN bar chart for Mn + multi-frame note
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


def plot_residence_and_solvation(res_data: Dict[str, object], outpath: str) -> Optional[str]:
    if not res_data.get("available") or not res_data.get("pairs"):
        return None

    # Switch to rich static summary chart when fewer than 4 frames are available
    if int(res_data.get("n_frames", 0)) < 4:
        return _plot_static_solvation_summary(res_data, outpath)

    pairs = res_data["pairs"]
    speciation = res_data.get("speciation", {})
    use_marker = "o" if int(res_data.get("n_frames", 0)) <= 30 else None

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    ax_ci, ax_cc, ax_cn, ax_spec = axes.ravel()

    for pname, pdata in pairs.items():
        c = PAIR_COLORS.get(pname, "#1F77B4")
        t_arr = pdata["times_ps"]
        ax_cn.plot(t_arr, pdata["cn_t"], color=c, marker=use_marker, ms=3.5,
                   label=f"{pname} (avg {pdata['cn_mean']:.2f})")

        if len(pdata["C_intermittent"]) > 1:
            lags = pdata["lags_ps"]
            tau_i = pdata["fit_intermittent"]["tau_mean_ps"]
            lbl_i = f"{pname} (⟨τ⟩={tau_i:.1f} ps)" if np.isfinite(tau_i) else pname
            ax_ci.plot(lags, pdata["C_intermittent"], color=c, label=lbl_i)

            tau_c = pdata["fit_continuous"]["tau_mean_ps"]
            lbl_c = f"{pname} (⟨τ⟩={tau_c:.1f} ps)" if np.isfinite(tau_c) else pname
            ax_cc.plot(lags, pdata["C_continuous"], color=c, label=lbl_c)

    ax_ci.set_title("(a) Intermittent Residence Autocorrelation C_I(t)")
    ax_ci.set_xlabel("Lag Time Δt (ps)")
    ax_ci.set_ylabel("C_I(t)")
    ax_ci.set_ylim(-0.02, 1.05)
    ax_ci.grid(True, ls="--", alpha=0.3)
    ax_ci.legend(frameon=False, fontsize=8)

    ax_cc.set_title("(b) Continuous Residence Autocorrelation C_C(t)")
    ax_cc.set_xlabel("Lag Time Δt (ps)")
    ax_cc.set_ylabel("C_C(t)")
    ax_cc.set_ylim(-0.02, 1.05)
    ax_cc.grid(True, ls="--", alpha=0.3)
    ax_cc.legend(frameon=False, fontsize=8)

    ax_cn.set_title("(c) Coordination Number Evolution CN(t)")
    ax_cn.set_xlabel("Time (ps)")
    ax_cn.set_ylabel("Coordination Number")
    ax_cn.grid(True, ls="--", alpha=0.3)
    ax_cn.legend(frameon=False, fontsize=8)

    ax_spec.set_title("(d) Solvation Speciation Along Time (SSIP vs CIP/AGG)")
    ax_spec.set_xlabel("Time (ps)")
    ax_spec.set_ylabel("Ion Fraction")
    ax_spec.set_ylim(-0.05, 1.05)
    for center, sdata in speciation.items():
        c = SPECIES_COLORS.get(center, "#333333")
        t_s = sdata["times_ps"]
        ax_spec.plot(t_s, sdata["ssip_frac_t"], "-", color=c, marker=use_marker, ms=3.5, label=f"{center} SSIP (0 F)")
        ax_spec.plot(t_s, sdata["cip_frac_t"] + sdata["agg_frac_t"], "--", color=c, marker=use_marker, ms=3.5,
                     alpha=0.8, label=f"{center} CIP+AGG (≥1 F)")
    ax_spec.grid(True, ls="--", alpha=0.3)
    if speciation:
        ax_spec.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    return outpath
