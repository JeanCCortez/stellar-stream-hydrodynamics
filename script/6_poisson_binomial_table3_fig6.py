# -*- coding: utf-8 -*-
"""
6_poisson_binomial_table3_fig6.py

Computes exact, realistic Poisson-Binomial null-hypothesis probabilities
(via discrete convolution of stream-specific probabilities p_i) directly from
the audited 3D orbital forecasts exported by Script 3 (table2_3d_forecasts.csv).

Methodological corrections applied (Points 1, 2, 6, 7 — zero data manipulation):
  - Replaces the integration-duration-dependent oblate shell width dr_shell
    with the T_span-invariant, realistic observational onset window
    [r_3D,crit - 10%, r_3D,crit + 10%] clipped strictly to each stream's
    observable radial baseline [r_peri, r_hi].
  - Evaluates two explicit survey horizons:
      * Gaia DR4 Horizon : r_hi = min(r_apo, 25.0 kpc)
      * LSST Full Orbit  : r_hi = r_apo
  - Explicitly corrects for multi-gap look-elsewhere multiplicity under the null
    hypothesis (M = 1, 2, 3 independent random gaps per stream):
      p_{i, M} = 1 - (1 - p_{i, 1})^M
  - Reports both the Bar-Free primary sample (r_peri >= 1.0 kpc, N = 9) and the
    Full Blind sample (including bar-perturbed Hríd, N = 10), plus the
    conservative Full Sub-Threshold Zone check and MWPotential2014 sensitivity.

Outputs:
  - Console per-stream probabilities and Table 3 significance matrices.
  - table3_poisson_binomial_audit.csv
  - table3_per_stream_probs.csv
  - figure6_poisson_binomial.pdf (synchronized 1-to-1 with Manuscript Figure 6)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# =============================================================================
# 1. AUDIT PARAMETERS
# =============================================================================
INPUT_CSV = "table2_3d_forecasts.csv"
GAIA_DR4_RMAX_KPC = 25.0       # Realistic Gaia DR4 narrow-stream horizon [kpc]
MULTIPLICITY_LIST = [1, 2, 3]  # Independent random gaps per stream under H0


# =============================================================================
# 2. EXACT POISSON-BINOMIAL STATISTICAL ENGINE
# =============================================================================
def poisson_binomial_pmf(probs):
    """
    Compute the exact Probability Mass Function P(K = k) for k = 0..N
    of independent non-identical Bernoulli trials via discrete convolution.
    """
    pmf = np.array([1.0], dtype=float)
    for p in probs:
        if not (0.0 <= p <= 1.0 + 1e-12):
            raise ValueError(f"Probability out of [0, 1] bounds: {p}")
        p_clamped = float(np.clip(p, 0.0, 1.0))
        pmf = np.convolve(pmf, [1.0 - p_clamped, p_clamped])
    return pmf


def compute_onset_window_prob(r_peri, r_apo, r_crit, sigma_r, r_horizon=None):
    """
    Exact geometric probability p_{i,1} that a single random gap uniformly
    distributed over the observable radial baseline [r_peri, r_hi] falls within
    the +/-10% distance-error tolerance window [r_crit - sigma_r, r_crit + sigma_r].
    """
    r_hi = min(float(r_apo), float(r_horizon)) if r_horizon is not None else float(r_apo)
    r_lo = float(r_peri)
    L_eff = max(r_hi - r_lo, 1e-9)
    win_lo = max(r_lo, float(r_crit) - float(sigma_r))
    win_hi = min(r_hi, float(r_crit) + float(sigma_r))
    overlap = max(0.0, win_hi - win_lo)
    p1 = min(1.0, overlap / L_eff)
    return p1, L_eff, overlap


def compute_subzone_prob(r_peri, r_apo, r_crit, r_horizon=None):
    """
    Conservative geometric probability that a single random gap falls anywhere
    in the sub-threshold region [r_crit, r_hi] within [r_peri, r_hi].
    """
    r_hi = min(float(r_apo), float(r_horizon)) if r_horizon is not None else float(r_apo)
    r_lo = float(r_peri)
    L_eff = max(r_hi - r_lo, 1e-9)
    sub_span = max(0.0, r_hi - float(r_crit))
    return min(1.0, sub_span / L_eff)


def evaluate_null_model(sample_name, potential_name, horizon_name, zone_type, m_gaps, probs):
    """Return exact PMF and tail-significance table for a given null configuration."""
    pmf = poisson_binomial_pmf(probs)
    n = len(probs)
    rows = []
    for k in range(1, n + 1):
        p_val = float(np.sum(pmf[k:]))
        p_val = max(p_val, 0.0)
        conf_pct = (1.0 - p_val) * 100.0
        z_one_sided = float(norm.isf(p_val)) if p_val > 0.0 else np.inf
        rows.append({
            "Sample": sample_name,
            "Potential": potential_name,
            "Horizon": horizon_name,
            "Zone_Type": zone_type,
            "M_gaps_per_stream": int(m_gaps),
            "N_streams": int(n),
            "k_min": int(k),
            "Mean_p_i": round(float(np.mean(probs)), 5),
            "p_value": p_val,
            "Confidence_pct": round(conf_pct, 5),
            "Z_one_sided_sigma": round(z_one_sided, 3),
        })
    return pmf, pd.DataFrame(rows)


def min_k_for_sigma(res_df, sigma_thresh):
    """Return minimum integer k achieving one-sided Z >= sigma_thresh, or None."""
    p_cut = float(norm.sf(sigma_thresh))
    sub = res_df[res_df["p_value"] <= p_cut]
    return int(sub["k_min"].min()) if len(sub) > 0 else None


# =============================================================================
# 3. EXECUTION, AUDIT TABLES, CSV EXPORT, AND FIGURE 6 GENERATION
# =============================================================================
def main():
    df = pd.read_csv(INPUT_CSV)

    required_cols = [
        "Stream", "Stream_ID", "Bar_Perturbed_McM17",
        "r_peri_McM17", "r_apo_McM17", "r3D_crit_McM17", "sigma_r10_McM17",
        "r_peri_MW14", "r_apo_MW14", "r3D_crit_MW14", "sigma_r10_MW14",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in '{INPUT_CSV}': {missing}")

    per_stream_rows = []
    for _, r in df.iterrows():
        p1_dr4, L_dr4, ov_dr4 = compute_onset_window_prob(
            r["r_peri_McM17"], r["r_apo_McM17"], r["r3D_crit_McM17"],
            r["sigma_r10_McM17"], r_horizon=GAIA_DR4_RMAX_KPC
        )
        p1_lsst, L_lsst, ov_lsst = compute_onset_window_prob(
            r["r_peri_McM17"], r["r_apo_McM17"], r["r3D_crit_McM17"],
            r["sigma_r10_McM17"], r_horizon=None
        )
        psub_dr4 = compute_subzone_prob(
            r["r_peri_McM17"], r["r_apo_McM17"], r["r3D_crit_McM17"],
            r_horizon=GAIA_DR4_RMAX_KPC
        )
        psub_lsst = compute_subzone_prob(
            r["r_peri_McM17"], r["r_apo_McM17"], r["r3D_crit_McM17"],
            r_horizon=None
        )

        if pd.notna(r["r3D_crit_MW14"]):
            p1_mw_dr4, _, _ = compute_onset_window_prob(
                r["r_peri_MW14"], r["r_apo_MW14"], r["r3D_crit_MW14"],
                r["sigma_r10_MW14"], r_horizon=GAIA_DR4_RMAX_KPC
            )
            p1_mw_lsst, _, _ = compute_onset_window_prob(
                r["r_peri_MW14"], r["r_apo_MW14"], r["r3D_crit_MW14"],
                r["sigma_r10_MW14"], r_horizon=None
            )
        else:
            p1_mw_dr4, p1_mw_lsst = np.nan, np.nan

        per_stream_rows.append({
            "Stream": r["Stream"],
            "Stream_ID": int(r["Stream_ID"]),
            "Bar_Perturbed": bool(r["Bar_Perturbed_McM17"]),
            "r_peri_McM17": r["r_peri_McM17"],
            "r_apo_McM17": r["r_apo_McM17"],
            "r3D_crit_McM17": r["r3D_crit_McM17"],
            "sigma_r10_McM17": r["sigma_r10_McM17"],
            "L_DR4_kpc": round(L_dr4, 3),
            "Win_DR4_kpc": round(ov_dr4, 3),
            "p1_Onset_DR4": round(p1_dr4, 5),
            "L_LSST_kpc": round(L_lsst, 3),
            "Win_LSST_kpc": round(ov_lsst, 3),
            "p1_Onset_LSST": round(p1_lsst, 5),
            "p1_SubZone_DR4": round(psub_dr4, 5),
            "p1_SubZone_LSST": round(psub_lsst, 5),
            "p1_MW14_DR4": round(p1_mw_dr4, 5) if not np.isnan(p1_mw_dr4) else np.nan,
            "p1_MW14_LSST": round(p1_mw_lsst, 5) if not np.isnan(p1_mw_lsst) else np.nan,
        })

    ps_df = pd.DataFrame(per_stream_rows)
    ps_df.to_csv("table3_per_stream_probs.csv", index=False)

    print("=" * 116)
    print(" EXACT POISSON-BINOMIAL NULL-HYPOTHESIS AUDIT (REALISTIC +/-10% ONSET TOLERANCE, T_span-INVARIANT)")
    print(f" Source: '{INPUT_CSV}' | Gaia DR4 horizon r_max = {GAIA_DR4_RMAX_KPC:.1f} kpc vs. LSST full orbit")
    print("=" * 116)
    print("Per-Stream Geometric Single-Gap Probabilities (McMillan17 Primary):")
    hdr_s = (
        f"{'Stream':<11} | {'Bar?':>4} | {'r_crit':>7} | {'+/-10%':>6} | "
        f"{'L_DR4':>6} | {'p1_DR4':>7} | {'L_LSST':>6} | {'p1_LSST':>7} | {'p_SubDR4':>8}"
    )
    print(hdr_s)
    print("-" * len(hdr_s))
    for _, row in ps_df.iterrows():
        b_flag = "BAR" if row["Bar_Perturbed"] else "NO"
        print(
            f"{row['Stream']:<11} | {b_flag:>4} | {row['r3D_crit_McM17']:7.3f} | {row['sigma_r10_McM17']:6.3f} | "
            f"{row['L_DR4_kpc']:6.2f} | {row['p1_Onset_DR4']:7.4f} | "
            f"{row['L_LSST_kpc']:6.2f} | {row['p1_Onset_LSST']:7.4f} | {row['p1_SubZone_DR4']:8.4f}"
        )

    all_tables = []
    stored_curves = {}

    sample_defs = [
        ("BarFree_N9", ps_df[~ps_df["Bar_Perturbed"]].copy()),
        ("FullBlind_N10", ps_df.copy()),
    ]

    for s_name, sub_df in sample_defs:
        print("\n" + "=" * 116)
        print(f" SAMPLE: {s_name} (N = {len(sub_df)} streams) — McMillan17 Native Primary")
        print("=" * 116)
        for h_name, col_p1 in [("Gaia_DR4_25kpc", "p1_Onset_DR4"), ("LSST_FullOrbit", "p1_Onset_LSST")]:
            p1_arr = sub_df[col_p1].values
            print(f"\n  Horizon: {h_name} (+/-10% onset window, mean p1 = {np.mean(p1_arr):.4f})")
            print(f"  {'M':>2} | {'mean p_i':>8} | {'k(>=3s)':>7} | {'k(>=5s)':>7} | {'p(k >= N-1)':>12} | {'Z(N-1)':>7} | {'p(k = N)':>12} | {'Z(N)':>7}")
            print("  " + "-" * 78)
            for m_g in MULTIPLICITY_LIST:
                p_m = 1.0 - (1.0 - p1_arr) ** m_g
                pmf, res_df = evaluate_null_model(s_name, "McMillan17", h_name, "Onset_pm10pct", m_g, p_m)
                all_tables.append(res_df)
                if s_name == "BarFree_N9":
                    stored_curves[(h_name, m_g)] = (pmf, res_df, float(np.mean(p_m)))

                n_s = len(p_m)
                k3 = min_k_for_sigma(res_df, 3.0)
                k5 = min_k_for_sigma(res_df, 5.0)
                r_nm1 = res_df[res_df["k_min"] == n_s - 1].iloc[0]
                r_n = res_df[res_df["k_min"] == n_s].iloc[0]
                k3_s = f"{k3}/{n_s}" if k3 is not None else "  ---"
                k5_s = f"{k5}/{n_s}" if k5 is not None else "  ---"
                print(
                    f"  {m_g:2d} | {np.mean(p_m):8.4f} | {k3_s:>7} | {k5_s:>7} | "
                    f"{r_nm1['p_value']:12.4e} | {r_nm1['Z_one_sided_sigma']:6.2f}s | "
                    f"{r_n['p_value']:12.4e} | {r_n['Z_one_sided_sigma']:6.2f}s"
                )

        for h_name, col_sub in [("Gaia_DR4_25kpc", "p1_SubZone_DR4"), ("LSST_FullOrbit", "p1_SubZone_LSST")]:
            p_sub = sub_df[col_sub].values
            _, res_sub = evaluate_null_model(s_name, "McMillan17", h_name, "Full_SubZone", 1, p_sub)
            all_tables.append(res_sub)
            r_all = res_sub[res_sub["k_min"] == len(p_sub)].iloc[0]
            print(
                f"  [Conservative Check] Full Sub-Threshold Zone ({h_name}, M=1): "
                f"mean p_i={np.mean(p_sub):.4f} | p(k={len(p_sub)})={r_all['p_value']:.4e} ({r_all['Z_one_sided_sigma']:.2f} sigma)"
            )

    mw_sub = ps_df[(~ps_df["Bar_Perturbed"]) & ps_df["p1_MW14_DR4"].notna()].copy()
    print("\n" + "=" * 116)
    print(f" SENSITIVITY CHECK: MWPotential2014 Native Bar-Free Crossing Subset (N = {len(mw_sub)} streams)")
    print("=" * 116)
    for h_name, col_mw in [("Gaia_DR4_25kpc", "p1_MW14_DR4"), ("LSST_FullOrbit", "p1_MW14_LSST")]:
        p1_mw = mw_sub[col_mw].values
        for m_g in MULTIPLICITY_LIST:
            p_m = 1.0 - (1.0 - p1_mw) ** m_g
            _, res_mw = evaluate_null_model(f"BarFree_MW14_N{len(mw_sub)}", "MWPotential2014", h_name, "Onset_pm10pct", m_g, p_m)
            all_tables.append(res_mw)
            if m_g == 1:
                r_all = res_mw[res_mw["k_min"] == len(p_m)].iloc[0]
                k3 = min_k_for_sigma(res_mw, 3.0)
                print(
                    f"  {h_name:<15} (M=1): mean p_i={np.mean(p_m):.4f} | "
                    f"k(>=3s)={k3}/{len(p_m)} | p(k={len(p_m)})={r_all['p_value']:.4e} ({r_all['Z_one_sided_sigma']:.2f} sigma)"
                )

    all_res_df = pd.concat(all_tables, ignore_index=True)
    out_csv = "table3_poisson_binomial_audit.csv"
    all_res_df.to_csv(out_csv, index=False)
    print(f"\n[OK] Exported 'table3_per_stream_probs.csv' and '{out_csv}'.")

    # -------------------------------------------------------------------------
    # Publication Figure 6 (Synchronized 1-to-1 with Manuscript Figure 6)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "font.family": "serif",
        "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    n_bf = int((~ps_df["Bar_Perturbed"]).sum())
    k_vals = np.arange(0, n_bf + 1)
    k_tail = np.arange(1, n_bf + 1)

    m_colors = {1: "#1565C0", 2: "#F57C00", 3: "#C62828"}
    width = 0.26

    # Panel A: Exact Null PMF P(K = k) for Bar-Free Sample (N=9) under Gaia DR4 Horizon (M = 1, 2, 3)
    for idx_m, m_g in enumerate(MULTIPLICITY_LIST):
        pmf_dr4, _, mean_p = stored_curves[("Gaia_DR4_25kpc", m_g)]
        offset = (idx_m - 1) * width
        ax1.bar(
            k_vals + offset, pmf_dr4, width=width, color=m_colors[m_g], alpha=0.88,
            edgecolor="black", linewidth=0.4,
            label=rf"$M={m_g}$ random gap(s)/stream ($\bar{{p}}_i = {mean_p:.3f}$)"
        )

    ax1.set_title(
        f"Panel A: Exact Null PMF $P(K=k)$ — Gaia DR4 ($r_{{\\max}}=25$ kpc, Bar-Free $N={n_bf}$)",
        fontweight="bold", fontsize=10.0
    )
    ax1.set_xlabel("Number of Aligned Blind-Forecast Streams $k$")
    ax1.set_ylabel("Null-Hypothesis Probability Mass $P(K = k)$")
    ax1.set_xticks(k_vals)
    ax1.set_ylim(0.0, 0.42)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Exact Tail Significance P(K >= k) — Gaia DR4 vs. LSST across M = 1, 2, 3
    for m_g in MULTIPLICITY_LIST:
        _, res_dr4, _ = stored_curves[("Gaia_DR4_25kpc", m_g)]
        _, res_lsst, _ = stored_curves[("LSST_FullOrbit", m_g)]
        col = m_colors[m_g]
        ax2.semilogy(
            k_tail, res_dr4["p_value"].values, "o-", color=col, lw=2.0, markersize=5.5,
            label=rf"Gaia DR4 ($r_{{\max}}=25$ kpc), $M={m_g}$"
        )
        ax2.semilogy(
            k_tail, res_lsst["p_value"].values, "s--", color=col, lw=1.4, markersize=4.5, alpha=0.75,
            label=rf"LSST Full Orbit, $M={m_g}$"
        )

    for sig, col_s in [(3.0, "#6A1B9A"), (5.0, "#1B5E20")]:
        p_ref = float(norm.sf(sig))
        ax2.axhline(
            p_ref, color=col_s, linestyle=":", lw=1.4,
            label=rf"${sig:.0f}\sigma$ threshold ($p = {p_ref:.2e}$)"
        )

    min_p_plot = min(
        float(stored_curves[("LSST_FullOrbit", 1)][1]["p_value"].min()),
        1e-10
    )
    ax2.set_title(
        f"Panel B: Exact Tail Significance $P(K \\geq k)$ ($\\pm 10\\%$ Onset Window, Bar-Free $N={n_bf}$)",
        fontweight="bold", fontsize=10.0
    )
    ax2.set_xlabel("Minimum Number of Aligned Streams $k$")
    ax2.set_ylabel(r"Null-Hypothesis Tail Probability $P(K \geq k)$")
    ax2.set_xticks(k_tail)
    ax2.set_ylim(max(min_p_plot * 0.15, 1e-12), 2.5)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.95, ncol=1)
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_pdf = "figure6_poisson_binomial.pdf"
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved publication figure to '{out_pdf}'.")


if __name__ == "__main__":
    main()