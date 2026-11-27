# -*- coding: utf-8 -*-
"""
2_gd1_density_phi1_fig2.py

Strict empirical density and 3D gravitational acceleration audit of the GD-1
stellar stream (Stream ID = 8, N = 811 stars) from the raw Gaia EDR3
STREAMFINDER catalog (Ibata et al. 2021, asu.tsv).

Methodological corrections applied (zero free parameters, zero data manipulation):
  - Projects GD-1 into the standard Koposov et al. (2010) orthogonal stream
    great-circle frame (phi1, phi2) with uniform 2.0-deg bins (eliminating
    equatorial RA projection distortion).
  - Replaces the naive 1-sample Poisson test with the exact 2-sample
    Conditional Binomial test against the 4-bin symmetric flanking continuum
    (interior bins only, excluding incomplete footprint edges), applying both
    Benjamini-Hochberg FDR (q_BH) and Bonferroni (p_Bonf) corrections.
  - Evaluates exact 3D Galactocentric acceleration |grad Phi(R_cyl, z)| / a0
    in both literature-native Milky Way potentials:
      1. Primary Reference : McMillan17 (R0 = 8.21 kpc, V0 = 233.1 km/s)
      2. Sensitivity Model : MWPotential2014 (R0 = 8.00 kpc, V0 = 220.0 km/s)

Outputs:
  - Console bin-by-bin audit summary and canonical GD-1 gap loci report.
  - gd1_density_phi1_audit.csv
  - figure2_gd1_density_phi1.pdf (synchronized 1-to-1 with Manuscript Figure 2)
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric
import galpy.potential as gp

try:
    from galpy.potential.mwpotentials import McMillan17
except ImportError:
    from galpy.potential import McMillan17

# Silence only the known NumPy 2.x / galpy SCFPotential internal UserWarning
warnings.filterwarnings(
    "ignore",
    message=r".*'where' used without 'out'.*",
    category=UserWarning,
)

# =============================================================================
# 1. PHYSICAL CONSTANTS, COORDINATE MATRIX, AND AUDIT CONFIGURATION
# =============================================================================
A0_MS2 = 1.2001e-10            # Critical acceleration threshold [m/s^2]
Z_SUN_KPC = 0.0208             # Solar height above Galactic midplane [kpc]
KPC_TO_M = 3.08567758128e19    # Meters per kiloparsec [m/kpc]

GD1_STREAM_ID = 8              # Ibata et al. (2021) Stream ID for GD-1
BIN_WIDTH_DEG = 2.0            # Uniform intrinsic phi1 bin width [deg]
ALPHA_RAW = 0.05               # Nominal single-bin threshold
ALPHA_FDR = 0.05               # Benjamini-Hochberg FDR threshold

# Exact Koposov et al. (2010) orthogonal rotation matrix ICRS -> GD-1 (phi1, phi2)
R_KOPOSOV10 = np.array([
    [-0.4776303088, -0.1738432154,  0.8611897727],
    [ 0.5108445890, -0.8524449229,  0.1112450420],
    [ 0.7147776536,  0.4930681392,  0.4959603976],
])

# Canonical literature GD-1 gap loci (Price-Whelan & Bonaca 2018; de Boer et al. 2020)
CANONICAL_GD1_GAPS_PHI1 = [-40.0, -20.0]


# =============================================================================
# 2. COORDINATE TRANSFORMATIONS & EXACT ACCELERATION ENGINE
# =============================================================================
def radec_to_gd1_phi(ra_deg, dec_deg):
    """Transform ICRS (RA, Dec) [deg] to Koposov et al. (2010) (phi1, phi2) [deg]."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    xyz = np.vstack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])
    g = R_KOPOSOV10 @ xyz
    phi1 = np.degrees(np.arctan2(g[1], g[0]))
    phi2 = np.degrees(np.arcsin(np.clip(g[2], -1.0, 1.0)))
    return phi1, phi2


def eval_acceleration_ms2(pot, ro_kpc, vo_kms, R_kpc, z_kpc):
    """Evaluate |grad Phi(R_cyl, z)| in m/s^2 in the potential's native (ro, vo)."""
    acc_conv = ((vo_kms * 1000.0) ** 2) / (ro_kpc * KPC_TO_M)
    R_arr = np.maximum(np.atleast_1d(np.asarray(R_kpc, dtype=float)), 1e-6) / ro_kpc
    z_arr = np.atleast_1d(np.asarray(z_kpc, dtype=float)) / ro_kpc
    F_R = np.asarray(gp.evaluateRforces(pot, R_arr, z_arr, use_physical=False), dtype=float)
    F_z = np.asarray(gp.evaluatezforces(pot, R_arr, z_arr, use_physical=False), dtype=float)
    return np.hypot(F_R, F_z) * acc_conv


def benjamini_hochberg(pvals):
    """Compute Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


# =============================================================================
# 3. CATALOG INGESTION AND MULTI-POTENTIAL 3D AUDIT
# =============================================================================
def load_gd1_members(filepath="asu.tsv"):
    """Load GD-1 members (Stream == 8) from the raw Ibata et al. (2021) catalog."""
    cols = [
        "Gaia", "RAJ2000", "DEJ2000", "plx", "pmRA", "pmDE",
        "Gmag0", "BP_RP0", "dSF", "HRV", "e_HRV", "r_HRV", "Stream", "Sloan"
    ]
    df = pd.read_csv(
        filepath, sep="|", comment="#", skiprows=3, header=None, names=cols
    )
    for c in ["RAJ2000", "DEJ2000", "dSF", "Stream"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    gd1 = df[df["Stream"] == GD1_STREAM_ID].dropna(
        subset=["RAJ2000", "DEJ2000", "dSF"]
    ).copy()
    if len(gd1) == 0:
        raise ValueError(f"No valid stars found for Stream ID {GD1_STREAM_ID}.")

    gd1["phi1"], gd1["phi2"] = radec_to_gd1_phi(
        gd1["RAJ2000"].values, gd1["DEJ2000"].values
    )

    coords = SkyCoord(
        ra=gd1["RAJ2000"].values * u.deg,
        dec=gd1["DEJ2000"].values * u.deg,
        distance=gd1["dSF"].values * u.kpc,
        frame="icrs",
    )

    # 1) Primary Reference: McMillan17 native (R0 = 8.21 kpc, V0 = 233.1 km/s)
    gc_mcm = coords.transform_to(
        Galactocentric(galcen_distance=8.21 * u.kpc, z_sun=Z_SUN_KPC * u.kpc)
    )
    gd1["R_cyl_mcm"] = np.hypot(gc_mcm.x.to_value(u.kpc), gc_mcm.y.to_value(u.kpc))
    gd1["Z_gc_mcm"] = gc_mcm.z.to_value(u.kpc)
    gd1["abs_z_mcm"] = np.abs(gd1["Z_gc_mcm"])
    gd1["r_3D_mcm"] = np.sqrt(
        gc_mcm.x.to_value(u.kpc) ** 2
        + gc_mcm.y.to_value(u.kpc) ** 2
        + gd1["Z_gc_mcm"] ** 2
    )
    gd1["a_mcm_ms2"] = eval_acceleration_ms2(
        McMillan17, 8.21, 233.1, gd1["R_cyl_mcm"].values, gd1["Z_gc_mcm"].values
    )

    # 2) Sensitivity Reference: MWPotential2014 native (R0 = 8.00 kpc, V0 = 220.0 km/s)
    gc_mw = coords.transform_to(
        Galactocentric(galcen_distance=8.00 * u.kpc, z_sun=Z_SUN_KPC * u.kpc)
    )
    gd1["R_cyl_mw14"] = np.hypot(gc_mw.x.to_value(u.kpc), gc_mw.y.to_value(u.kpc))
    gd1["Z_gc_mw14"] = gc_mw.z.to_value(u.kpc)
    gd1["r_3D_mw14"] = np.sqrt(
        gc_mw.x.to_value(u.kpc) ** 2
        + gc_mw.y.to_value(u.kpc) ** 2
        + gd1["Z_gc_mw14"] ** 2
    )
    gd1["a_mw14_ms2"] = eval_acceleration_ms2(
        gp.MWPotential2014, 8.00, 220.0, gd1["R_cyl_mw14"].values, gd1["Z_gc_mw14"].values
    )

    return gd1


# =============================================================================
# 4. EXACT CONDITIONAL BINOMIAL + BH/BONFERRONI LONGITUDINAL DENSITY AUDIT
# =============================================================================
def run_phi1_density_audit(gd1):
    """
    Bin GD-1 uniformly along Koposov+2010 phi1 (2.0-deg bins) and test every
    interior bin (complete 4-bin symmetric flanking window [i-2, i-1, i+1, i+2])
    via the exact 2-sample Conditional Binomial test:
        p_binom = P(X <= N_i | X ~ Binom(N_i + N_flank, 1/5))
    followed by Benjamini-Hochberg FDR and Bonferroni multiple-testing corrections.
    """
    p1_min = np.floor(gd1["phi1"].min() / BIN_WIDTH_DEG) * BIN_WIDTH_DEG
    p1_max = np.ceil(gd1["phi1"].max() / BIN_WIDTH_DEG) * BIN_WIDTH_DEG
    edges = np.arange(p1_min, p1_max + BIN_WIDTH_DEG, BIN_WIDTH_DEG)
    counts, _ = np.histogram(gd1["phi1"].values, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = len(centers)

    rows = []
    for i in range(n_bins):
        is_interior = (2 <= i <= n_bins - 3)
        n_obs = int(counts[i])

        if is_interior:
            flank_idx = [i - 2, i - 1, i + 1, i + 2]
            n_flank = int(np.sum(counts[flank_idx]))
            bg_mean = n_flank / 4.0
            n_tot = n_obs + n_flank
            p_binom = float(binom.cdf(n_obs, n_tot, 1.0 / 5.0)) if n_tot > 0 else 1.0
            ratio = (n_obs / bg_mean) if bg_mean > 0.0 else np.nan
        else:
            n_flank = np.nan
            bg_mean = np.nan
            p_binom = np.nan
            ratio = np.nan

        m = (gd1["phi1"] >= edges[i]) & (gd1["phi1"] < edges[i + 1])
        r3d_mcm = float(gd1.loc[m, "r_3D_mcm"].median()) if m.any() else np.nan
        rcyl_mcm = float(gd1.loc[m, "R_cyl_mcm"].median()) if m.any() else np.nan
        z_mcm = float(gd1.loc[m, "abs_z_mcm"].median()) if m.any() else np.nan
        a_mcm_rat = float(gd1.loc[m, "a_mcm_ms2"].median() / A0_MS2) if m.any() else np.nan
        a_mw_rat = float(gd1.loc[m, "a_mw14_ms2"].median() / A0_MS2) if m.any() else np.nan

        rows.append({
            "phi1_min_deg": round(float(edges[i]), 2),
            "phi1_max_deg": round(float(edges[i + 1]), 2),
            "phi1_center_deg": round(float(centers[i]), 2),
            "Is_Interior": is_interior,
            "N_stars": n_obs,
            "N_flank_sum": int(n_flank) if is_interior else np.nan,
            "Local_BG_mean": round(bg_mean, 3) if is_interior else np.nan,
            "Density_Ratio": round(ratio, 4) if (is_interior and not np.isnan(ratio)) else np.nan,
            "p_CondBinom": p_binom,
            "Med_r3D_McM17_kpc": round(r3d_mcm, 3) if not np.isnan(r3d_mcm) else np.nan,
            "Med_Rcyl_McM17_kpc": round(rcyl_mcm, 3) if not np.isnan(rcyl_mcm) else np.nan,
            "Med_absz_kpc": round(z_mcm, 3) if not np.isnan(z_mcm) else np.nan,
            "Med_a_over_a0_McM17": round(a_mcm_rat, 4) if not np.isnan(a_mcm_rat) else np.nan,
            "Med_a_over_a0_MW14": round(a_mw_rat, 4) if not np.isnan(a_mw_rat) else np.nan,
        })

    audit_df = pd.DataFrame(rows)
    int_mask = audit_df["Is_Interior"].values
    m_tests = int(np.sum(int_mask))

    p_int = audit_df.loc[int_mask, "p_CondBinom"].values
    audit_df["q_BH"] = np.nan
    audit_df["p_Bonferroni"] = np.nan
    audit_df.loc[int_mask, "q_BH"] = benjamini_hochberg(p_int)
    audit_df.loc[int_mask, "p_Bonferroni"] = np.minimum(1.0, p_int * m_tests)

    audit_df["Raw_Dip_p05"] = (
        audit_df["Is_Interior"]
        & (audit_df["p_CondBinom"] < ALPHA_RAW)
        & (audit_df["N_stars"] < audit_df["Local_BG_mean"])
    )
    audit_df["FDR_Sig_q05"] = (
        audit_df["Raw_Dip_p05"] & (audit_df["q_BH"] < ALPHA_FDR)
    )
    return audit_df, m_tests


# =============================================================================
# 5. EXECUTION, AUDIT TABLES, CSV EXPORT, AND FIGURE 2 GENERATION
# =============================================================================
def main():
    print("=" * 108)
    print(" GD-1 (STREAM ID = 8) EMPIRICAL DENSITY & ACCELERATION AUDIT IN KOPOSOV+2010 (phi1, phi2)")
    print(" Raw Gaia EDR3 STREAMFINDER Catalog (Ibata et al. 2021, asu.tsv)")
    print("=" * 108)

    gd1 = load_gd1_members("asu.tsv")
    pct_mcm = float(100.0 * np.mean(gd1["a_mcm_ms2"].values <= A0_MS2))
    pct_mw = float(100.0 * np.mean(gd1["a_mw14_ms2"].values <= A0_MS2))

    print(f"Verified GD-1 Members (Stream == {GD1_STREAM_ID})       : {len(gd1)} stars")
    print(f"Koposov+2010 phi1 span                    : [{gd1['phi1'].min():.2f}, {gd1['phi1'].max():.2f}] deg (med phi2 = {gd1['phi2'].median():.2f} deg)")
    print(f"McMillan17 Native (8.21, 233.1) r_3D span : [{gd1['r_3D_mcm'].min():.2f}, {gd1['r_3D_mcm'].max():.2f}] kpc (med {gd1['r_3D_mcm'].median():.2f} kpc)")
    print(f"McMillan17 Sub-Threshold (a <= a0)        : {pct_mcm:.1f}% (median a/a0 = {gd1['a_mcm_ms2'].median() / A0_MS2:.4f})")
    print(f"MWPotential2014 Native (8.00, 220.0)      : {pct_mw:.1f}% (median a/a0 = {gd1['a_mw14_ms2'].median() / A0_MS2:.4f})\n")

    audit_df, m_tests = run_phi1_density_audit(gd1)
    raw_dips = audit_df[audit_df["Raw_Dip_p05"]]
    fdr_dips = audit_df[audit_df["FDR_Sig_q05"]]

    print(f"Interior bins tested ({BIN_WIDTH_DEG:.1f}-deg uniform phi1 bins, excluding edges): M_tests = {m_tests}")
    print(f"Raw Conditional Binomial dips (p < {ALPHA_RAW}) : {len(raw_dips)}")
    print(f"BH-FDR surviving dips (q_BH < {ALPHA_FDR})      : {len(fdr_dips)}\n")

    header = (
        f"{'phi1_c':>7} | {'N':>3} | {'BG':>6} | {'Ratio':>6} | "
        f"{'p_Binom':>10} | {'q_BH':>8} | {'p_Bonf':>8} | "
        f"{'r3D_M17':>7} | {'a/a0_M17':>8} | {'a/a0_MW14':>9}"
    )
    print("All interior bins with raw Conditional Binomial p < 0.05:")
    print(header)
    print("-" * len(header))
    for _, row in raw_dips.iterrows():
        print(
            f"{row['phi1_center_deg']:+7.1f} | {int(row['N_stars']):3d} | {row['Local_BG_mean']:6.2f} | "
            f"{row['Density_Ratio']:6.3f} | {row['p_CondBinom']:10.4e} | {row['q_BH']:8.4f} | "
            f"{row['p_Bonferroni']:8.4f} | {row['Med_r3D_McM17_kpc']:7.2f} | "
            f"{row['Med_a_over_a0_McM17']:8.4f} | {row['Med_a_over_a0_MW14']:9.4f}"
        )

    print("\nCanonical Deep-Photometry GD-1 Gap Loci Evaluated Directly on Raw Gaia EDR3 Counts:")
    print(header)
    print("-" * len(header))
    int_df = audit_df[audit_df["Is_Interior"]]
    for target in CANONICAL_GD1_GAPS_PHI1:
        near = int_df[(int_df["phi1_center_deg"] >= target - 2.0) & (int_df["phi1_center_deg"] <= target + 2.0)]
        for _, row in near.iterrows():
            print(
                f"{row['phi1_center_deg']:+7.1f} | {int(row['N_stars']):3d} | {row['Local_BG_mean']:6.2f} | "
                f"{row['Density_Ratio']:6.3f} | {row['p_CondBinom']:10.4e} | {row['q_BH']:8.4f} | "
                f"{row['p_Bonferroni']:8.4f} | {row['Med_r3D_McM17_kpc']:7.2f} | "
                f"{row['Med_a_over_a0_McM17']:8.4f} | {row['Med_a_over_a0_MW14']:9.4f}"
            )

    out_csv = "gd1_density_phi1_audit.csv"
    audit_df.to_csv(out_csv, index=False)
    print(f"\n[OK] Exported full bin-by-bin phi1 audit to '{out_csv}'.")

    # -------------------------------------------------------------------------
    # Publication Figure 2 (Synchronized 1-to-1 with Manuscript Figure 2)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "font.family": "serif",
        "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 7.2), sharex=True)

    p1_c = audit_df["phi1_center_deg"].values
    n_obs = audit_df["N_stars"].values
    bg_v = audit_df["Local_BG_mean"].values
    int_m = audit_df["Is_Interior"].values

    # Panel A: Observed Star Counts in Koposov+2010 phi1
    ax1.errorbar(
        p1_c, n_obs, yerr=np.sqrt(np.maximum(n_obs, 0)), fmt="o-", color="#1976D2",
        ecolor="black", elinewidth=0.9, capsize=2.2, lw=1.5, markersize=4.2,
        label=f"Gaia EDR3 GD-1 Counts (Stream ID=8, N={len(gd1)}, {BIN_WIDTH_DEG:.0f}° $\\phi_1$ bins)"
    )
    ax1.plot(
        p1_c[int_m], bg_v[int_m], color="#616161", linestyle="--", lw=1.3,
        label="Local Flanking Continuum (4-bin interior mean)"
    )

    first_raw = True
    for _, row in raw_dips.iterrows():
        lbl = f"Nominal Conditional Binomial Dip ($p < {ALPHA_RAW}$, prior to BH)" if first_raw else None
        ax1.axvspan(row["phi1_min_deg"], row["phi1_max_deg"], color="#EF9A9A", alpha=0.35, label=lbl)
        first_raw = False

    first_canon = True
    for g_loc in CANONICAL_GD1_GAPS_PHI1:
        lbl = r"Canonical Deep-Photometry Gap Loci ($\phi_1 \approx -40^\circ, -20^\circ$)" if first_canon else None
        ax1.axvline(g_loc, color="#B71C1C", linestyle=":", lw=1.6, label=lbl)
        first_canon = False

    ax1.set_title(
        r"Panel A: GD-1 Longitudinal Star Count Profile in Koposov+2010 $\phi_1$ (Raw Gaia EDR3)",
        fontweight="bold"
    )
    ax1.set_ylabel(f"Star Count per {BIN_WIDTH_DEG:.0f}° $\\phi_1$ Bin")
    ax1.set_ylim(0, max(n_obs) * 1.22)
    ax1.legend(loc="upper left", fontsize=8.1, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Exact 3D Acceleration Ratio a/a0 in Both Native Potentials
    valid_m = audit_df["Med_a_over_a0_McM17"].notna()
    a_mcm_plot = audit_df.loc[valid_m, "Med_a_over_a0_McM17"].values
    a_mw_plot = audit_df.loc[valid_m, "Med_a_over_a0_MW14"].values
    p1_valid = audit_df.loc[valid_m, "phi1_center_deg"].values

    ax2.axhline(1.0, color="black", linestyle="--", lw=1.6,
                label=r"Critical Threshold $a / a_0 = 1.0$")
    ax2.axhspan(0.0, 1.0, color="#90CAF9", alpha=0.16,
                label=rf"Sub-Threshold Regime (McM17: {pct_mcm:.1f}%, MW14: {pct_mw:.1f}%)")
    ax2.fill_between(
        p1_valid, a_mw_plot, a_mcm_plot, color="#FFB74D", alpha=0.25,
        label=r"Multi-Potential Sensitivity Band (MW2014 $\leftrightarrow$ McMillan17)"
    )
    ax2.plot(
        p1_valid, a_mcm_plot, "s-", color="#1B5E20", lw=1.8, markersize=4.2,
        label=r"McMillan17 Native ($R_0=8.21$ kpc, $V_0=233.1$ km/s)"
    )
    ax2.plot(
        p1_valid, a_mw_plot, "^--", color="#455A64", lw=1.4, markersize=3.8,
        label=r"MWPotential2014 Native ($R_0=8.00$ kpc, $V_0=220.0$ km/s)"
    )

    for _, row in raw_dips.iterrows():
        ax2.axvspan(row["phi1_min_deg"], row["phi1_max_deg"], color="#EF9A9A", alpha=0.30)
    for g_loc in CANONICAL_GD1_GAPS_PHI1:
        ax2.axvline(g_loc, color="#B71C1C", linestyle=":", lw=1.6)

    y_lo = min(float(np.nanmin(a_mw_plot)), 0.70) * 0.92
    y_hi = max(float(np.nanmax(a_mcm_plot)), 1.08) * 1.08
    ax2.set_title(
        r"Panel B: Local 3D Gravitational Acceleration Along GD-1 ($\phi_1$)",
        fontweight="bold"
    )
    ax2.set_xlabel(r"Stream-Aligned Longitude $\phi_1$ (deg, Koposov et al. 2010)")
    ax2.set_ylabel(r"Acceleration Ratio $a(R_{\mathrm{cyl}}, z) / a_0$")
    ax2.set_ylim(y_lo, y_hi)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out_pdf = "figure2_gd1_density_phi1.pdf"
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved publication figure to '{out_pdf}'.")


if __name__ == "__main__":
    main()