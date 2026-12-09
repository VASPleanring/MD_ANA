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
    "Chelator": "#8C564B",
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
GROUP_COLORS = {
    "O(COO-)": "#D62728",
    "O(carb C=O)": "#FF7F0E",
    "O(C-OH)": "#2CA02C",
    "O(C-O-C)": "#1F77B4",
    "F(PF6-)": "#9467BD",
    "N(CCC)": "#17BECF",
    "O(H2O)": "#8C564B",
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


def plot_energy_evolution(
    energy_res: Dict[str, object],
    outpath: str,
    prod_start_ps: Optional[float] = None,
) -> Optional[str]:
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
        if prod_start_ps is not None and prod_start_ps > float(t[0]):
            ax.axvline(prod_start_ps, color="#222222", ls="--", lw=1.2, alpha=0.8, label=f"Analysis start ({prod_start_ps:.1f} ps)")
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


def plot_msd_diffusion(
    msd_res: Dict[str, object],
    outpath: str,
    chelator_res: Optional[Dict[str, object]] = None,
    plot_max_lag_frac: float = 0.50,
) -> Optional[str]:
    """2x2 MSD & Diffusion diagnostic figure (full 0..T lag curve):
      (a) Full-range Linear MSD (solid 0..0.5T high-stat, dotted 0.5T..T tail) + Einstein linear fit
      (b) Log-Log MSD with Slope=1 (Fickian) reference
      (c) Local diffusive exponent beta(dt) = d(ln MSD)/d(ln dt) for linear-region identification
      (d) Non-Gaussian parameter alpha_2(t)
    """
    if not msd_res.get("available") or not msd_res.get("species"):
        return None

    lags_all = msd_res["lags_ps"]
    n_plot = max(3, min(len(lags_all), int(np.floor(len(lags_all) * plot_max_lag_frac)) + 1))
    lags = lags_all[:n_plot]
    rel_ps = float(msd_res.get("reliable_lag_ps", 0.5 * float(lags_all[-1]) if len(lags_all) else 0.0))
    min_rel_ps = float(msd_res.get("min_reliable_lag_ps", 0.0))
    species_map = dict(msd_res["species"])

    # Optionally overlay Chelator COM MSD alongside ions
    if chelator_res and chelator_res.get("available") and len(chelator_res.get("lags_ps", [])) == len(lags_all):
        cm = chelator_res["chelator_msd"]
        species_map["Chelator"] = {
            "msd_total_A2": cm["msd_total_A2"],
            "fit": cm["fit"],
            "local_beta": cm.get("local_beta", {}),
            "ngp_vanhove": {"available": False},
        }

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6))
    ax_lin, ax_log, ax_beta, ax_ngp = axes.ravel()

    hi_mask = lags <= rel_ps + 1e-9
    tail_mask = lags >= rel_ps - 1e-9

    for sp, data in species_map.items():
        c = SPECIES_COLORS.get(sp, "#333333")
        msd = data["msd_total_A2"][:n_plot]
        fit = data["fit"]
        regime = fit.get("regime", "unknown")
        is_diff = bool(fit.get("is_diffusive", False))
        d_cm2 = fit.get("D_cm2_per_s", float("nan"))
        beta_fit = fit.get("beta_loglog", float("nan"))
        r2_fit = fit.get("r2", float("nan"))
        t0_f = fit.get("fit_t_start_ps", float("nan"))
        t1_f = fit.get("fit_t_end_ps", float("nan"))

        if is_diff and np.isfinite(d_cm2):
            d_label = f"{sp}: D={d_cm2:.2e} cm²/s (β={beta_fit:.2f}, R²={r2_fit:.2f})"
        elif np.isfinite(d_cm2) and d_cm2 > 0:
            d_label = f"{sp}: D_app={d_cm2:.2e} cm²/s [{regime}, β={beta_fit:.2f}]"
        else:
            d_ub = fit.get("D_upper_bound_cm2_per_s", float("nan"))
            d_label = f"{sp}: D≤{d_ub:.2e} cm²/s [{regime}, β={beta_fit:.2f}]"

        # Solid line in high-statistics region (0..0.5T), faint dotted in low-statistics tail (0.5T..T)
        ax_lin.plot(lags[hi_mask], msd[hi_mask], color=c, lw=2.0, label=d_label)
        if np.sum(tail_mask) > 1:
            ax_lin.plot(lags[tail_mask], msd[tail_mask], color=c, lw=1.2, ls=":", alpha=0.55)

        if np.isfinite(fit.get("D_A2_per_ps", float("nan"))) and fit["D_A2_per_ps"] > 0 and np.isfinite(t0_f) and np.isfinite(t1_f):
            mask = (lags >= t0_f) & (lags <= t1_f)
            if np.any(mask):
                ax_lin.plot(
                    lags[mask],
                    6.0 * fit["D_A2_per_ps"] * lags[mask] + fit["intercept_A2"],
                    "--",
                    color=c,
                    lw=1.35,
                    alpha=0.92,
                )
                ax_lin.axvspan(t0_f, t1_f, color=c, alpha=0.04)

        pos_hi = hi_mask & (lags > 0) & (msd > 0)
        pos_tl = tail_mask & (lags > 0) & (msd > 0)
        if np.any(pos_hi):
            b_lbl = f"{sp} ([{t0_f:.0f}–{t1_f:.0f} ps], β={beta_fit:.2f})" if np.isfinite(beta_fit) else sp
            ax_log.loglog(lags[pos_hi], msd[pos_hi], color=c, lw=1.9, label=b_lbl)
        if np.sum(pos_tl) > 1:
            ax_log.loglog(lags[pos_tl], msd[pos_tl], color=c, lw=1.1, ls=":", alpha=0.5)

        lb = data.get("local_beta", {})
        if len(lb.get("lags_ps", [])) > 1:
            lb_m = lb["lags_ps"] <= float(lags[-1]) + 1e-9
            if np.sum(lb_m) > 1:
                ax_beta.semilogx(lb["lags_ps"][lb_m], lb["beta"][lb_m], color=c, lw=1.7, label=f"{sp} (fit β={beta_fit:.2f})")

        ngp = data.get("ngp_vanhove", {})
        if ngp.get("available"):
            ax_ngp.plot(ngp["lags_ps"], ngp["alpha2"], color=c, label=sp)

    if len(lags) > 2:
        t_ref = np.array([lags[1], lags[-1]])
        y_vals = [d["msd_total_A2"][1] for d in species_map.values() if len(d["msd_total_A2"]) > 1 and d["msd_total_A2"][1] > 0]
        if y_vals:
            y0 = float(np.median(y_vals))
            ax_log.loglog(t_ref, y0 * (t_ref / t_ref[0]), "k:", lw=1.3, alpha=0.75, label="Slope = 1 (Fickian)")

    if min_rel_ps > 0 and min_rel_ps < float(lags[-1]):
        ax_lin.axvspan(0.0, min_rel_ps, color="#AAAAAA", alpha=0.14, label=f"Excluded head (0–{min_rel_ps:.0f} ps, ballistic/cage)")
        ax_log.axvline(min_rel_ps, color="#888888", ls=":", lw=1.0, alpha=0.75)
        ax_beta.axvline(min_rel_ps, color="#888888", ls=":", lw=1.0, alpha=0.75)
    if rel_ps > 0 and rel_ps < float(lags[-1]) - 1e-6:
        ax_lin.axvline(rel_ps, color="gray", ls="-.", lw=1.0, alpha=0.7, label=f"0.5T ({rel_ps:.0f} ps, high-stat boundary)")
        ax_log.axvline(rel_ps, color="gray", ls="-.", lw=0.9, alpha=0.6)
        ax_beta.axvline(rel_ps, color="gray", ls="-.", lw=0.9, alpha=0.6)

    ax_lin.set_title(f"(a) MSD (0–{float(lags[-1]):.0f} ps) & Two-Sided Truncated Linear Fit")
    ax_lin.set_xlabel("Lag Time Δt (ps)")
    ax_lin.set_ylabel("MSD (Å²)")
    ax_lin.set_ylim(bottom=0.0)
    ax_lin.grid(True, ls="--", alpha=0.3)
    ax_lin.legend(frameon=False, fontsize=7.5, loc="upper left")

    ax_log.set_title("(b) Log-Log MSD & Diffusive Scaling")
    ax_log.set_xlabel("Lag Time Δt (ps)")
    ax_log.set_ylabel("MSD (Å²)")
    ax_log.grid(True, which="both", ls="--", alpha=0.25)
    ax_log.legend(frameon=False, fontsize=7.5, loc="upper left")

    ax_beta.axhspan(0.85, 1.15, color="#2CA02C", alpha=0.12, label="Fickian linear band (0.85–1.15)")
    ax_beta.axhline(1.0, color="#2CA02C", ls="--", lw=1.1, alpha=0.8)
    ax_beta.axhline(0.4, color="#FF7F0E", ls=":", lw=1.0, alpha=0.75, label="Caged threshold (β=0.40)")
    ax_beta.axhline(0.0, color="black", ls="-", lw=0.7, alpha=0.4)
    ax_beta.set_title("(c) Local Diffusive Exponent β(Δt) = d(ln MSD)/d(ln Δt)")
    ax_beta.set_xlabel("Lag Time Δt (ps)")
    ax_beta.set_ylabel("Local Slope β(Δt)")
    ax_beta.set_ylim(-0.2, 1.5)
    ax_beta.grid(True, which="both", ls="--", alpha=0.25)
    ax_beta.legend(frameon=False, fontsize=7.4, loc="upper right")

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


def plot_coordination_transfer(coord_res: Dict[str, object], outpath: str) -> Optional[str]:
    """2x2 Chemical-Environment Evolution & Ligand-Transfer figure for Mn and Li."""
    if not coord_res.get("available") or not coord_res.get("centers"):
        return None

    centers = coord_res["centers"]
    n_frames = int(coord_res.get("n_frames", 1))
    smooth_win = max(5, min(31, (n_frames // 25) | 1)) if n_frames >= 40 else 1
    cmap_fallback = plt.cm.tab10

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6))
    ax_mn, ax_li, ax_jac, ax_half = axes.ravel()

    def _plot_center_groups(ax, center_name: str, panel_tag: str):
        if center_name not in centers:
            ax.axis("off")
            return
        cd = centers[center_name]
        t_arr = cd["times_ps"]
        t_mid = 0.5 * (float(t_arr[0]) + float(t_arr[-1]))
        groups_sorted = sorted(cd["group_summary"].items(), key=lambda kv: -kv[1]["mean"])
        for gi, (grp, gstat) in enumerate(groups_sorted):
            y = cd["group_cn_t"][grp]
            col = GROUP_COLORS.get(grp, cmap_fallback(gi % 10))
            if smooth_win > 1:
                ax.plot(t_arr, y, color=col, alpha=0.22, lw=0.8)
                ax.plot(t_arr, _rolling_mean(y, smooth_win), color=col, lw=1.9,
                        label=f"{grp} ({gstat['mean']:.2f})")
            else:
                ax.plot(t_arr, y, color=col, lw=1.8, label=f"{grp} ({gstat['mean']:.2f})")
        if n_frames > 4:
            ax.axvline(t_mid, color="gray", ls=":", lw=1.0, alpha=0.75)
        ax.set_title(f"{panel_tag} {center_name} First-Shell Chemical Groups (Total CN={cd['total_cn_mean']:.2f})")
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("Mean CN per Ion")
        ax.grid(True, ls="--", alpha=0.3)
        ax.legend(frameon=False, fontsize=7.8, ncol=2)

    _plot_center_groups(ax_mn, "Mn", "(a)")
    _plot_center_groups(ax_li, "Li", "(b)")

    for cname, cd in centers.items():
        c = SPECIES_COLORS.get(cname, "#333333")
        t_arr = cd["times_ps"]
        j_t = cd["jaccard_t"]
        if smooth_win > 1:
            ax_jac.plot(t_arr, j_t, color=c, alpha=0.25, lw=0.9)
            ax_jac.plot(t_arr, _rolling_mean(j_t, smooth_win), color=c, lw=2.0,
                        label=f"{cname}: J_end={cd['jaccard_init_final_mean']:.2f} ({cd['transfer_status']})")
        else:
            ax_jac.plot(t_arr, j_t, color=c, lw=2.0,
                        label=f"{cname}: J_end={cd['jaccard_init_final_mean']:.2f} ({cd['transfer_status']})")
    ax_jac.axhline(0.90, color="#2CA02C", ls="--", lw=0.9, alpha=0.7, label="Locked threshold (0.90)")
    ax_jac.set_title("(c) Coordination Shell Retention vs t=0 (Jaccard Similarity)")
    ax_jac.set_xlabel("Time (ps)")
    ax_jac.set_ylabel("Jaccard Similarity J(t)")
    ax_jac.set_ylim(-0.02, 1.05)
    ax_jac.grid(True, ls="--", alpha=0.3)
    ax_jac.legend(frameon=False, fontsize=7.8, loc="lower left")

    bar_labels, v1_list, v2_list = [], [], []
    for cname in ("Mn", "Li"):
        if cname not in centers:
            continue
        cd = centers[cname]
        top_grps = sorted(cd["group_summary"].items(), key=lambda kv: -kv[1]["mean"])[:4]
        for grp, gs in top_grps:
            bar_labels.append(f"{cname}\n{grp}")
            v1_list.append(gs["first_half_mean"])
            v2_list.append(gs["second_half_mean"])
    if bar_labels:
        x = np.arange(len(bar_labels))
        w = 0.36
        ax_half.bar(x - w / 2, v1_list, width=w, label="1st Half", color="#4C72B0", alpha=0.88, edgecolor="black", lw=0.6)
        ax_half.bar(x + w / 2, v2_list, width=w, label="2nd Half", color="#DD8452", alpha=0.88, edgecolor="black", lw=0.6)
        ax_half.set_xticks(x)
        ax_half.set_xticklabels(bar_labels, fontsize=7.5)
        ax_half.set_ylabel("Mean Coordination Number")
        ax_half.set_title("(d) NVT Stationarity: 1st Half vs 2nd Half Coordination")
        ax_half.grid(True, axis="y", ls="--", alpha=0.3)
        ax_half.legend(frameon=False, fontsize=8.2)
    else:
        ax_half.axis("off")

    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    return outpath


def plot_chelator_mn_locking(
    chel_res: Dict[str, object],
    msd_res: Dict[str, object],
    outpath: str,
) -> Optional[str]:
    """2x2 Molecule-level N-Chelator Mn Locking & Chelator Mobility comparison figure."""
    if not chel_res.get("available"):
        return None

    t_arr = chel_res["times_ps"]
    lags = chel_res["lags_ps"]
    n_frames = len(t_arr)
    smooth_win = max(5, min(31, (n_frames // 25) | 1)) if n_frames >= 40 else 1
    metal = chel_res.get("target_metal", "Mn")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6))
    ax_dent, ax_dist, ax_msd, ax_bar = axes.ravel()
    cmap = plt.cm.tab10

    # (a) Per-Mn denticity with N-chelator molecules over time
    dent_t = chel_res.get("total_denticity_t")
    per_m = chel_res.get("per_metal", [])
    if dent_t is not None and dent_t.shape[1] > 0:
        for mi in range(dent_t.shape[1]):
            col = cmap(mi % 10)
            y = dent_t[:, mi].astype(np.float64)
            rec = per_m[mi]
            lbl = f"{metal}#{mi+1} (avg={rec['mean_denticity']:.1f}, {rec['status']})"
            if smooth_win > 1:
                ax_dent.plot(t_arr, y, color=col, alpha=0.25, lw=0.8)
                ax_dent.plot(t_arr, _rolling_mean(y, smooth_win), color=col, lw=1.9, label=lbl)
            else:
                ax_dent.plot(t_arr, y, color=col, lw=1.8, label=lbl)
        ax_dent.set_title(f"(a) {metal}–Chelator Donor Denticity Evolution")
        ax_dent.set_xlabel("Time (ps)")
        ax_dent.set_ylabel("Bound Chelator Donor Atoms")
        ax_dent.grid(True, ls="--", alpha=0.3)
        ax_dent.legend(frameon=False, fontsize=7.6)
    else:
        ax_dent.axis("off")

    # (b) Mn - Primary Initial Chelator COM distance over time
    dist_map = chel_res.get("mn_chelator_com_dist_t", {})
    if dist_map:
        for di, (k, d_arr) in enumerate(dist_map.items()):
            col = cmap(di % 10)
            if smooth_win > 1:
                ax_dist.plot(t_arr, d_arr, color=col, alpha=0.25, lw=0.8)
                ax_dist.plot(t_arr, _rolling_mean(d_arr, smooth_win), color=col, lw=1.9,
                             label=f"{k} ({np.mean(d_arr):.2f}±{np.std(d_arr):.2f} Å)")
            else:
                ax_dist.plot(t_arr, d_arr, color=col, lw=1.8, label=f"{k} ({np.mean(d_arr):.2f} Å)")
        ax_dist.set_title(f"(b) {metal}–Initial Chelator COM Distance (Locking Test)")
        ax_dist.set_xlabel("Time (ps)")
        ax_dist.set_ylabel("Distance |r_Mn - r_Chel_COM| (Å)")
        ax_dist.grid(True, ls="--", alpha=0.3)
        ax_dist.legend(frameon=False, fontsize=7.6)
    else:
        ax_dist.text(0.5, 0.5, f"No initially chelated {metal} ions", ha="center", va="center", transform=ax_dist.transAxes)
        ax_dist.set_title(f"(b) {metal}–Initial Chelator COM Distance")

    # (c) Mobility Comparison MSD: Chelated Mn vs Unchelated Mn vs Chelator COM (bound/free) vs Li
    half_idx = max(2, len(lags) // 2)
    curves = []
    if chel_res.get("chelated_metal_msd"):
        cm = chel_res["chelated_metal_msd"]
        curves.append((f"{metal} chelated (N={cm['count']})", cm["msd_A2"], "#D62728", "-"))
    if chel_res.get("unchelated_metal_msd"):
        um = chel_res["unchelated_metal_msd"]
        curves.append((f"{metal} unchelated (N={um['count']})", um["msd_A2"], "#FF7F0E", "--"))
    cm_all = chel_res["chelator_msd"]
    curves.append((f"Chelator COM all (N={cm_all['count']})", cm_all["msd_total_A2"], "#8C564B", "-"))
    if chel_res.get("bound_chelator_msd"):
        bc = chel_res["bound_chelator_msd"]
        curves.append((f"Chelator Mn-bound (N={bc['count']})", bc["msd_A2"], "#9467BD", "-."))
    if chel_res.get("free_chelator_msd"):
        fc = chel_res["free_chelator_msd"]
        curves.append((f"Chelator free (N={fc['count']})", fc["msd_A2"], "#17BECF", ":"))
    if msd_res.get("available") and "Li" in msd_res.get("species", {}):
        curves.append(("Li+ (reference)", msd_res["species"]["Li"]["msd_total_A2"], "#1F77B4", "-"))

    for lbl, y_msd, col, ls in curves:
        if len(y_msd) == len(lags):
            ax_msd.plot(lags[:half_idx], y_msd[:half_idx], color=col, ls=ls, lw=1.9, label=lbl)
            ax_msd.plot(lags[half_idx - 1:], y_msd[half_idx - 1:], color=col, ls=":", lw=1.0, alpha=0.45)
    ax_msd.axvline(lags[half_idx - 1], color="gray", ls="-.", lw=0.9, alpha=0.6)
    ax_msd.set_title("(c) Mobility Comparison: Chelated vs Free Mn & Chelator COM")
    ax_msd.set_xlabel("Lag Time Δt (ps)")
    ax_msd.set_ylabel("MSD (Å²)")
    ax_msd.set_ylim(bottom=0.0)
    ax_msd.grid(True, ls="--", alpha=0.3)
    ax_msd.legend(frameon=False, fontsize=7.5, loc="upper left")

    # (d) Bar chart comparing RMSD at 0.5T
    bar_names, bar_rmsd, bar_cols = [], [], []
    if chel_res.get("chelated_metal_msd"):
        bar_names.append(f"{metal}\n(chelated)")
        bar_rmsd.append(chel_res["chelated_metal_msd"]["fit"]["rmsd_max_reliable_A"])
        bar_cols.append("#D62728")
    if chel_res.get("unchelated_metal_msd"):
        bar_names.append(f"{metal}\n(free)")
        bar_rmsd.append(chel_res["unchelated_metal_msd"]["fit"]["rmsd_max_reliable_A"])
        bar_cols.append("#FF7F0E")
    bar_names.append("Chelator\n(all COM)")
    bar_rmsd.append(cm_all["fit"]["rmsd_max_reliable_A"])
    bar_cols.append("#8C564B")
    if chel_res.get("free_chelator_msd"):
        bar_names.append("Chelator\n(free)")
        bar_rmsd.append(chel_res["free_chelator_msd"]["fit"]["rmsd_max_reliable_A"])
        bar_cols.append("#17BECF")
    if msd_res.get("available"):
        for sp_k in ("Li", "Na"):
            if sp_k in msd_res.get("species", {}):
                bar_names.append(sp_k)
                bar_rmsd.append(msd_res["species"][sp_k]["fit"]["rmsd_max_reliable_A"])
                bar_cols.append(SPECIES_COLORS.get(sp_k, "#1F77B4"))

    xb = np.arange(len(bar_names))
    bars = ax_bar.bar(xb, bar_rmsd, color=bar_cols, alpha=0.88, edgecolor="black", lw=0.7)
    for bar, val in zip(bars, bar_rmsd):
        ax_bar.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f"{val:.2f} Å", ha="center", va="bottom", fontsize=8)
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(bar_names, fontsize=8)
    ax_bar.set_ylabel("RMSD at Δt = 0.5T (Å)")
    ax_bar.set_ylim(0, max(bar_rmsd) * 1.25 if bar_rmsd else 2.0)
    ax_bar.set_title("(d) Displacement Mobility Comparison (RMSD at 0.5T)")
    ax_bar.grid(True, axis="y", ls="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    return outpath


def plot_efield_drift_mobility(
    efield_res: Dict[str, object],
    outpath: str,
) -> Optional[str]:
    """2x2 Electric-Field NEMD Drift & Electrophoretic Mobility figure."""
    if not efield_res.get("available") or not efield_res.get("species"):
        return None

    times = efield_res["times_ps"]
    axis_str = str(efield_res.get("axis", "-z"))
    e_mag = float(efield_res.get("efield_mag_V_per_A", 0.0))
    v_eff = float(efield_res.get("voltage_V", 0.0))
    t_fit_start = float(efield_res.get("t_fit_start_ps", 0.0))
    species = efield_res["species"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    ax_drift, ax_aniso, ax_dist, ax_mu = axes.ravel()

    color_map = dict(SPECIES_COLORS)
    color_map.update({
        "Chelator COM": "#8C564B",
        "PF6- COM": "#9467BD",
    })

    # (a) Mean drift along field direction <Δr∥(t)> with ±SEM and linear fit
    if t_fit_start > 0.0:
        ax_drift.axvspan(0.0, t_fit_start, color="gray", alpha=0.10, label=f"Transient skip (0-{t_fit_start:.0f} ps)")
    for sp, d in species.items():
        col = color_map.get(sp, "#333333")
        y = d["mean_parallel_A"]
        sem = d["sem_parallel_A"]
        ax_drift.plot(times, y, color=col, lw=1.9,
                      label=f"{sp} (N={d['count']}, v={d['v_drift_A_per_ps']:+.2e} Å/ps)")
        if np.any(sem > 0):
            ax_drift.fill_between(times, y - sem, y + sem, color=col, alpha=0.15)
        fit_mask = times >= d["fit_t_start_ps"]
        if np.any(fit_mask):
            t_f = times[fit_mask]
            y_fit = d["v_drift_A_per_ps"] * t_f + d["fit_intercept_A"]
            ax_drift.plot(t_f, y_fit, color=col, ls="--", lw=1.2, alpha=0.85)

    ax_drift.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax_drift.set_title(f"(a) Field-Axis Mean Drift <Δr∥(t)> (E={e_mag:.4f} V/Å, V={v_eff:.2f} V, {axis_str})")
    ax_drift.set_xlabel("Time (ps)")
    ax_drift.set_ylabel(f"Mean Drift Along {axis_str} (Å)")
    ax_drift.grid(True, ls="--", alpha=0.3)
    ax_drift.legend(frameon=False, fontsize=7.6, loc="best")

    # (b) Field-parallel vs transverse RMSD (anisotropy check)
    for sp in ("Mn", "Li", "Na"):
        if sp not in species:
            continue
        d = species[sp]
        col = color_map.get(sp, "#333333")
        ax_aniso.plot(times, d["rmsd_parallel_A"], color=col, ls="-", lw=1.9, label=f"{sp} RMSD∥")
        ax_aniso.plot(times, d["rmsd_perp_A"], color=col, ls=":", lw=1.6, alpha=0.85, label=f"{sp} RMSD⊥")
    ax_aniso.set_title("(b) Parallel (∥E) vs Transverse (⊥E) RMSD Anisotropy")
    ax_aniso.set_xlabel("Time (ps)")
    ax_aniso.set_ylabel("RMSD (Å)")
    ax_aniso.set_ylim(bottom=0.0)
    ax_aniso.grid(True, ls="--", alpha=0.3)
    ax_aniso.legend(frameon=False, fontsize=7.8, ncol=2)

    # (c) Per-ion final drift distribution at t = T
    ion_keys = [sp for sp in ("Mn", "Li", "Na", "Chelator COM", "PF6- COM") if sp in species]
    rng = np.random.default_rng(42)
    for xi, sp in enumerate(ion_keys):
        d = species[sp]
        vals = d["per_ion_final_parallel_A"]
        col = color_map.get(sp, "#333333")
        jitter = rng.uniform(-0.18, 0.18, size=len(vals)) if len(vals) > 1 else np.array([0.0])
        ax_dist.scatter(np.full(len(vals), xi) + jitter, vals, color=col, alpha=0.72, s=28, edgecolors="white", lw=0.4)
        ax_dist.errorbar(
            xi, d["final_drift_A"], yerr=d["final_drift_sem_A"],
            fmt="D", color="black", ecolor="black", elinewidth=1.4, capsize=4, markersize=5, zorder=5,
        )
    ax_dist.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax_dist.set_xticks(range(len(ion_keys)))
    ax_dist.set_xticklabels([k.replace(" ", "\n") for k in ion_keys], fontsize=8.5)
    ax_dist.set_ylabel(f"Final Drift Δr∥(T) Along {axis_str} (Å)")
    ax_dist.set_title("(c) Per-Ion Final Drift Distribution (Diamond = Mean ± SEM)")
    ax_dist.grid(True, axis="y", ls="--", alpha=0.3)

    # (d) Electrophoretic mobility μ bar chart with error bars
    mu_names = ion_keys
    mu_vals = [species[k]["mobility_cm2_per_Vs"] * 1e6 for k in mu_names]
    mu_errs = [
        (species[k]["mobility_err_cm2_per_Vs"] * 1e6 if np.isfinite(species[k]["mobility_err_cm2_per_Vs"]) else 0.0)
        for k in mu_names
    ]
    mu_cols = [color_map.get(k, "#333333") for k in mu_names]
    xb = np.arange(len(mu_names))
    bars = ax_mu.bar(xb, mu_vals, yerr=mu_errs, capsize=4, color=mu_cols, alpha=0.86, edgecolor="black", lw=0.7)
    ax_mu.axhline(0.0, color="black", lw=0.8)
    for bar, val, err, k in zip(bars, mu_vals, mu_errs, mu_names):
        snr = species[k]["snr_slope"]
        y_txt = val + err + (0.04 * max(1.0, max(abs(v) + e for v, e in zip(mu_vals, mu_errs)))) if val >= 0 else val - err
        va = "bottom" if val >= 0 else "top"
        ax_mu.text(bar.get_x() + bar.get_width() / 2.0, y_txt, f"{val:+.2f}\n(SNR={snr:.1f})",
                   ha="center", va=va, fontsize=7.5)
    ax_mu.set_xticks(xb)
    ax_mu.set_xticklabels([k.replace(" ", "\n") for k in mu_names], fontsize=8.5)
    ax_mu.set_ylabel("Mobility μ (10⁻⁶ cm²/(V·s))")
    ax_mu.set_title("(d) Electrophoretic Mobility μ = v_d / E")
    ax_mu.grid(True, axis="y", ls="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    return outpath
