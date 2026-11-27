# -*- coding: utf-8 -*-
"""
5_epaulet_morphology_fig5.py

Strict empirical morphological shoulder ("epaulet" pile-up vs. smooth expansive
depletion) audit around the two canonical deep-photometry gap loci of the GD-1
stellar stream (phi1 ~ -40 deg and phi1 ~ -20 deg; Price-Whelan & Bonaca 2018;
de Boer et al. 2020) using raw Gaia EDR3 STREAMFINDER data (Stream ID = 8,
N = 811 stars; Ibata et al. 2021, asu.tsv).

Methodological corrections applied (Points 4 & 7 — zero data manipulation):
  - Projects GD-1 into the exact Koposov et al. (2010) orthogonal great-circle
    frame (phi1, phi2) using the identical uniform 2.0-deg bin grid as Script 2.
  - Replaces the naive 1-sample Poisson test with the exact 2-sample
    Conditional Binomial test against the 4-bin outer continuum
    [j-3, j-2, j+2, j+3] for:
      * Gap core underdensity      : P(X <= N_gap | Binom(N_gap + N_outer, 1/5))
      * Left shoulder overdensity  : P(X >= N_left | Binom(N_left + N_outer, 1/5))
      * Right shoulder overdensity : P(X >= N_right | Binom(N_right + N_outer, 1/5))
      * Combined shoulders test    : P(X >= N_L+N_R | Binom(N_L+N_R+N_outer, 2/6))
  - Transparently audits all four bracketing bins around phi1 = -40 deg and
    -20 deg in both console output and CSV (zero cherry-picking).

Outputs:
  - Console Conditional Binomial shoulder/epaulet audit table.
  - gd1_epaulet_audit.csv
  - figure5_epaulet_morphology.pdf (synchronized 1-to-1 with Manuscript Figure 5)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom

# =============================================================================
# 1. AUDIT CONFIGURATION AND KOPOSOV+2010 COORDINATE MATRIX
# =============================================================================
GD1_STREAM_ID = 8              # Ibata et al. (2021) Stream ID for GD-1
BIN_WIDTH_DEG = 2.0            # Uniform intrinsic phi1 bin width [deg] (matches Script 2)
EPAULET_ALPHA = 0.05           # Exact Conditional Binomial overdensity cut

# Exact Koposov et al. (2010) orthogonal rotation matrix ICRS -> GD-1 (phi1, phi2)
R_KOPOSOV10 = np.array([
    [-0.4776303088, -0.1738432154,  0.8611897727],
    [ 0.5108445890, -0.8524449229,  0.1112450420],
    [ 0.7147776536,  0.4930681392,  0.4959603976],
])

# Canonical literature GD-1 gap loci (Price-Whelan & Bonaca 2018; de Boer et al. 2020)
CANONICAL_LOCI = [
    {"label": r"Canonical Gap Locus $\phi_1 \approx -40^\circ$", "target_phi1": -40.0},
    {"label": r"Canonical Gap Locus $\phi_1 \approx -20^\circ$", "target_phi1": -20.0},
]


# =============================================================================
# 2. CATALOG INGESTION AND INTRINSIC PROJECTION
# =============================================================================
def radec_to_gd1_phi1(ra_deg, dec_deg):
    """Transform ICRS (RA, Dec) [deg] to Koposov et al. (2010) phi1 [deg]."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    xyz = np.vstack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])
    g = R_KOPOSOV10 @ xyz
    return np.degrees(np.arctan2(g[1], g[0]))


def load_gd1_phi1(filepath="asu.tsv"):
    """Load verified GD-1 members (Stream == 8) and compute Koposov+2010 phi1."""
    cols = [
        "Gaia", "RAJ2000", "DEJ2000", "plx", "pmRA", "pmDE",
        "Gmag0", "BP_RP0", "dSF", "HRV", "e_HRV", "r_HRV", "Stream", "Sloan"
    ]
    df = pd.read_csv(
        filepath, sep="|", comment="#", skiprows=3, header=None, names=cols
    )
    for c in ["RAJ2000", "DEJ2000", "Stream"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    gd1 = df[df["Stream"] == GD1_STREAM_ID].dropna(subset=["RAJ2000", "DEJ2000"]).copy()
    if len(gd1) == 0:
        raise ValueError(f"No valid stars found for Stream ID {GD1_STREAM_ID}.")
    return radec_to_gd1_phi1(gd1["RAJ2000"].values, gd1["DEJ2000"].values)


# =============================================================================
# 3. EXACT 2-SAMPLE CONDITIONAL BINOMIAL EPAULET AUDIT ENGINE
# =============================================================================
def eval_shoulder_bin(counts, centers, j):
    """
    Evaluate exact 2-sample Conditional Binomial tests for bin j against its
    symmetric 4-bin outer continuum [j-3, j-2, j+2, j+3].
    """
    outer_idx = [j - 3, j - 2, j + 2, j + 3]
    n_outer = int(np.sum(counts[outer_idx]))
    outer_mean = n_outer / 4.0

    n_left = int(counts[j - 1])
    n_gap = int(counts[j])
    n_right = int(counts[j + 1])

    p_gap_under = float(binom.cdf(n_gap, n_gap + n_outer, 1.0 / 5.0)) if (n_gap + n_outer) > 0 else 1.0
    p_left_over = float(binom.sf(n_left - 1, n_left + n_outer, 1.0 / 5.0)) if n_left > 0 else 1.0
    p_right_over = float(binom.sf(n_right - 1, n_right + n_outer, 1.0 / 5.0)) if n_right > 0 else 1.0
    p_comb_over = (
        float(binom.sf((n_left + n_right) - 1, n_left + n_right + n_outer, 2.0 / 6.0))
        if (n_left + n_right) > 0 else 1.0
    )

    return {
        "bin_index": int(j),
        "phi1_center_deg": round(float(centers[j]), 2),
        "N_gap": n_gap,
        "N_outer_sum": n_outer,
        "Outer_Continuum": round(outer_mean, 3),
        "Gap_Ratio": round(n_gap / outer_mean, 4) if outer_mean > 0 else np.nan,
        "p_Gap_Under_Binom": p_gap_under,
        "phi1_left_deg": round(float(centers[j - 1]), 2),
        "N_left_shoulder": n_left,
        "Left_Ratio": round(n_left / outer_mean, 4) if outer_mean > 0 else np.nan,
        "p_Left_Epaulet_Binom": p_left_over,
        "phi1_right_deg": round(float(centers[j + 1]), 2),
        "N_right_shoulder": n_right,
        "Right_Ratio": round(n_right / outer_mean, 4) if outer_mean > 0 else np.nan,
        "p_Right_Epaulet_Binom": p_right_over,
        "p_Combined_Shoulders_Binom": p_comb_over,
        "Epaulet_Detected": bool(
            (p_left_over < EPAULET_ALPHA) or (p_right_over < EPAULET_ALPHA)
        ),
    }


def audit_canonical_loci(phi1_vals):
    """
    Build the exact uniform 2.0-deg phi1 histogram (identical to Script 2) and
    audit all bracketing bins within +/-2.0 deg of each canonical gap locus.
    """
    p1_min = np.floor(phi1_vals.min() / BIN_WIDTH_DEG) * BIN_WIDTH_DEG
    p1_max = np.ceil(phi1_vals.max() / BIN_WIDTH_DEG) * BIN_WIDTH_DEG
    edges = np.arange(p1_min, p1_max + BIN_WIDTH_DEG, BIN_WIDTH_DEG)
    counts, _ = np.histogram(phi1_vals, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = len(centers)

    all_rows = []
    panel_rows = []

    for locus in CANONICAL_LOCI:
        target = locus["target_phi1"]
        cand_idx = [
            j for j in range(3, n_bins - 3)
            if abs(centers[j] - target) <= BIN_WIDTH_DEG
        ]
        locus_rows = []
        for j in cand_idx:
            rec = eval_shoulder_bin(counts, centers, j)
            rec["Canonical_Locus_deg"] = target
            locus_rows.append(rec)
            all_rows.append(rec)

        # Select the deepest bin bracketing the canonical locus for the 2-panel figure
        best_rec = min(locus_rows, key=lambda r: r["Gap_Ratio"])
        panel_rows.append((locus["label"], best_rec))

    return centers, counts, pd.DataFrame(all_rows), panel_rows


# =============================================================================
# 4. EXECUTION, AUDIT TABLE, CSV EXPORT, AND FIGURE 5 GENERATION
# =============================================================================
def main():
    print("=" * 114)
    print(" EMPIRICAL MORPHOLOGICAL SHOULDER ('EPAULET') AUDIT IN KOPOSOV+2010 phi1: GD-1 (RAW GAIA EDR3)")
    print("=" * 114)

    phi1_vals = load_gd1_phi1("asu.tsv")
    centers, counts, audit_df, panel_rows = audit_canonical_loci(phi1_vals)

    print(
        f"Stream: GD-1 (ID={GD1_STREAM_ID}, N={len(phi1_vals)}) | "
        f"Grid: uniform {BIN_WIDTH_DEG:.1f}-deg Koposov+2010 phi1 bins | "
        f"Test: exact 2-sample Conditional Binomial (alpha_epaulet = {EPAULET_ALPHA})\n"
    )

    header = (
        f"{'Locus':>6} | {'Bin phi1':>8} | {'N_gap':>5} | {'OuterBG':>7} | {'Gap/BG':>6} | "
        f"{'p_Under':>9} | {'Left/BG':>7} | {'p_Left':>7} | {'Right/BG':>8} | {'p_Right':>7} | "
        f"{'p_Comb':>7} | {'Epaulet?'}"
    )
    print("All bracketing bins around canonical deep-photometry GD-1 gap loci (phi1 ~ -40 deg, -20 deg):")
    print(header)
    print("-" * len(header))
    for _, row in audit_df.iterrows():
        ep_str = "YES" if row["Epaulet_Detected"] else "NO"
        print(
            f"{row['Canonical_Locus_deg']:+6.1f} | {row['phi1_center_deg']:+8.1f} | "
            f"{int(row['N_gap']):5d} | {row['Outer_Continuum']:7.2f} | {row['Gap_Ratio']:6.3f} | "
            f"{row['p_Gap_Under_Binom']:9.4e} | {row['Left_Ratio']:7.3f} | "
            f"{row['p_Left_Epaulet_Binom']:7.4f} | {row['Right_Ratio']:8.3f} | "
            f"{row['p_Right_Epaulet_Binom']:7.4f} | {row['p_Combined_Shoulders_Binom']:7.4f} | {ep_str}"
        )

    out_csv = "gd1_epaulet_audit.csv"
    audit_df.to_csv(out_csv, index=False)
    print(f"\n[OK] Exported Conditional Binomial epaulet audit to '{out_csv}'.")

    # -------------------------------------------------------------------------
    # Publication Figure 5 (Synchronized 1-to-1 with Manuscript Figure 5)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "font.family": "serif",
        "axes.linewidth": 0.9,
    })
    fig, axes = plt.subplots(1, len(panel_rows), figsize=(12.6, 5.0), sharey=True)

    y_global_max = 1.65
    plot_items = []
    for locus_lbl, rec in panel_rows:
        idx = int(rec["bin_index"])
        outer_bg = rec["Outer_Continuum"]
        sl = slice(idx - 3, idx + 4)
        delta_p1 = centers[sl] - rec["phi1_center_deg"]
        norm_cnt = counts[sl] / outer_bg
        norm_err = np.sqrt(np.maximum(counts[sl], 0)) / outer_bg
        y_global_max = max(y_global_max, float(np.max(norm_cnt + norm_err)) * 1.18)
        plot_items.append((locus_lbl, rec, delta_p1, norm_cnt, norm_err))

    for p_idx, (ax, (locus_lbl, rec, delta_p1, norm_cnt, norm_err)) in enumerate(zip(axes, plot_items)):
        ax.axhline(1.0, color="black", linestyle=":", lw=1.4,
                   label=r"Outer Continuum ($\rho / \rho_0 = 1.0$, 4-bin mean)")
        ax.axvspan(-0.5 * BIN_WIDTH_DEG, 0.5 * BIN_WIDTH_DEG, color="#1976D2", alpha=0.14,
                   label="Canonical Gap Core Bin")
        ax.axvspan(-1.5 * BIN_WIDTH_DEG, -0.5 * BIN_WIDTH_DEG, color="#D32F2F", alpha=0.09,
                   label="Flanking Shoulder Bins (Epaulet Test)")
        ax.axvspan(0.5 * BIN_WIDTH_DEG, 1.5 * BIN_WIDTH_DEG, color="#D32F2F", alpha=0.09)

        ax.errorbar(
            delta_p1, norm_cnt, yerr=norm_err, fmt="o-", color="#1976D2",
            ecolor="black", elinewidth=1.1, capsize=3.0, lw=1.8, markersize=6,
            label=f"Gaia EDR3 GD-1 Relative Density ({BIN_WIDTH_DEG:.0f}° bins)"
        )

        ax.set_title(
            f"{locus_lbl} (Bin $\\phi_1 = {rec['phi1_center_deg']:+.1f}^\\circ$)\n"
            rf"Gap $p_{{\mathrm{{under}}}}={rec['p_Gap_Under_Binom']:.3f}$ | "
            rf"Shoulders: $p_{{\mathrm{{left}}}}={rec['p_Left_Epaulet_Binom']:.3f}$, "
            rf"$p_{{\mathrm{{right}}}}={rec['p_Right_Epaulet_Binom']:.3f}$",
            fontweight="bold", fontsize=9.8
        )
        ax.set_xlabel(r"Offset from Gap Bin Center $\Delta\phi_1$ (deg, Koposov+2010)")
        ax.set_xlim(-7.2, 7.2)
        ax.set_ylim(0.0, y_global_max)
        ax.legend(loc="upper right" if p_idx == 1 else "upper left", fontsize=7.9, frameon=True, framealpha=0.95)
        ax.grid(True, linestyle=":", alpha=0.6)

    axes[0].set_ylabel(r"Normalized Relative Density $\rho(\Delta\phi_1) / \rho_0$")

    plt.tight_layout()
    out_pdf = "figure5_epaulet_morphology.pdf"
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved publication figure to '{out_pdf}'.")


if __name__ == "__main__":
    main()