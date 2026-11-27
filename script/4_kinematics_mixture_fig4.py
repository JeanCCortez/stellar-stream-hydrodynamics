# -*- coding: utf-8 -*-
"""
4_kinematics_mixture_fig4.py

Empirical radial-velocity dispersion audit for the two sub-threshold calibration
streams — GD-1 (Stream ID = 8) and Palomar 5 (Stream ID = 19) — directly from
raw spectroscopic measurements in the Gaia EDR3 STREAMFINDER catalog
(Ibata et al. 2021, asu.tsv).

Methodological corrections applied (Points 2, 5, 7 — zero data manipulation):
  - Intrinsic stream coordinates (phi1):
      * GD-1      : Koposov et al. (2010) orthogonal great-circle frame (deg = 3).
      * Palomar 5 : 3D unit-vector PCA great-circle frame (deg = 1).
  - Consistent Milky Way bound velocity ceiling: |HRV| < 600 km/s, e_HRV <= 2.0 km/s.
  - Zero hard 3-sigma clipping:
      * Fits a joint 2-Gaussian mixture model (stream core over smooth polynomial
        track + broad halo/envelope background component) to 100% of high-precision
        stars, preserving kinematic tails probabilistically via posterior weights P_mem.
  - Exact degrees-of-freedom (DOF) bias correction:
      * Computes intrinsic core dispersion sigma_int and its 1-sigma profile-likelihood
        confidence interval (Delta ln L = 0.5) via posterior-weighted Restricted
        Maximum Likelihood (REML), explicitly accounting for the p = deg + 1
        fitted orbital-track parameters.
  - Abandons the artificial > 5.0 km/s "thermal spray" threshold.

Outputs:
  - Console kinematic audit table and preserved tail-star report.
  - kinematics_calibration_audit.csv
  - figure4_kinematics_mixture.pdf (synchronized 1-to-1 with Manuscript Figure 4)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar, brentq

# =============================================================================
# 1. AUDIT PARAMETERS AND COORDINATE MATRICES
# =============================================================================
MAX_HRV_ABS_KMS = 600.0        # Bound Milky Way velocity ceiling [km/s]
MAX_ERR_KMS = 2.0              # High-precision spectroscopic cut [km/s]

# Exact Koposov et al. (2010) orthogonal rotation matrix ICRS -> GD-1 (phi1, phi2)
R_KOPOSOV10 = np.array([
    [-0.4776303088, -0.1738432154,  0.8611897727],
    [ 0.5108445890, -0.8524449229,  0.1112450420],
    [ 0.7147776536,  0.4930681392,  0.4959603976],
])

CALIBRATION_STREAMS = [
    {
        "name": "GD-1",
        "id": 8,
        "poly_deg": 3,
        "frame": "koposov",
        "xlabel": r"Stream-Aligned Longitude $\phi_1$ (deg, Koposov et al. 2010)",
        "color": "#1565C0",
    },
    {
        "name": "Palomar 5",
        "id": 19,
        "poly_deg": 1,
        "frame": "pca",
        "xlabel": r"Stream-Aligned Longitude $\phi_1$ (deg, PCA Great-Circle Frame)",
        "color": "#2E7D32",
    },
]


# =============================================================================
# 2. CATALOG INGESTION AND INTRINSIC COORDINATE PROJECTIONS
# =============================================================================
def load_catalog(filepath="asu.tsv"):
    """Load the raw Gaia EDR3 STREAMFINDER catalog (Ibata et al. 2021)."""
    cols = [
        "Gaia", "RAJ2000", "DEJ2000", "plx", "pmRA", "pmDE",
        "Gmag0", "BP_RP0", "dSF", "HRV", "e_HRV", "r_HRV", "Stream", "Sloan"
    ]
    df = pd.read_csv(
        filepath, sep="|", comment="#", skiprows=3, header=None, names=cols
    )
    for c in ["RAJ2000", "DEJ2000", "HRV", "e_HRV", "Stream"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["RAJ2000", "DEJ2000", "Stream"]).copy()


def radec_to_gd1_phi1(ra_deg, dec_deg):
    """Project (RA, Dec) [deg] onto Koposov et al. (2010) GD-1 phi1 [deg]."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    xyz = np.vstack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])
    g = R_KOPOSOV10 @ xyz
    return np.degrees(np.arctan2(g[1], g[0]))


def pca_phi1(ra_deg, dec_deg):
    """Wrap-free 3D unit-vector projection onto the stream's principal great circle."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    xyz = np.column_stack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])
    mean_v = xyz.mean(axis=0)
    mean_v /= np.linalg.norm(mean_v)
    centered = xyz - mean_v
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1 = vt[0]
    e1 -= np.dot(e1, mean_v) * mean_v
    n1 = np.linalg.norm(e1)
    if n1 < 1e-12:
        return np.zeros(len(ra_deg))
    e1 /= n1
    return np.degrees(np.arctan2(xyz @ e1, xyz @ mean_v))


# =============================================================================
# 3. TWO-GAUSSIAN MIXTURE MODEL + WEIGHTED REML (DOF-CORRECTED) ENGINE
# =============================================================================
def fit_two_gaussian_mixture_reml(phi1, hrv, err, poly_deg):
    """
    Fit a joint polynomial track + 2-Gaussian mixture model to ALL high-precision
    stars without hard sigma clipping:
      p(v_i | phi1_i) = (1 - f_bg) * N(v_i | poly(phi1_i), sigma_s^2 + e_i^2)
                      + f_bg       * N(v_i | mu_bg,        sigma_bg^2 + e_i^2)

    Then compute the DOF-corrected intrinsic core dispersion sigma_REML and its
    exact 1-sigma profile-likelihood confidence interval (Delta ln L_REML = 0.5)
    using posterior membership weights P_mem_i.
    """
    x_mean = float(np.mean(phi1))
    x_std = float(np.std(phi1)) + 1e-12
    xs = (phi1 - x_mean) / x_std
    X = np.vander(xs, N=poly_deg + 1)
    p_dof = poly_deg + 1

    # MAD-guided polynomial fit used ONLY as initial optimizer seed (zero stars dropped)
    seed_mask = np.ones(len(xs), dtype=bool)
    for _ in range(10):
        if seed_mask.sum() <= p_dof:
            break
        c_seed = np.polyfit(xs[seed_mask], hrv[seed_mask], poly_deg)
        r_seed = hrv - np.polyval(c_seed, xs)
        mad_s = 1.4826 * np.median(np.abs(r_seed[seed_mask] - np.median(r_seed[seed_mask])))
        new_mask = np.abs(r_seed) < 3.0 * max(mad_s, 2.5)
        if new_mask.sum() <= p_dof or np.array_equal(new_mask, seed_mask):
            break
        seed_mask = new_mask
    beta0 = np.polyfit(xs[seed_mask], hrv[seed_mask], poly_deg)

    def nll_mixture(theta):
        beta = theta[:p_dof]
        log_sig_s, logit_f, mu_bg, log_sig_bg = theta[p_dof:]
        sig_s = np.exp(log_sig_s)
        sig_bg = np.exp(log_sig_bg)
        f_bg = 1.0 / (1.0 + np.exp(-np.clip(logit_f, -20.0, 20.0)))

        # Physical identifiability: background/envelope broader than stream core
        if sig_bg < max(sig_s * 1.5, 5.0) or sig_s > 25.0 or sig_bg > 300.0:
            return 1e12

        mu_s = X @ beta
        v_s = sig_s ** 2 + err ** 2
        v_bg = sig_bg ** 2 + err ** 2

        ll_s = np.log(1.0 - f_bg + 1e-15) - 0.5 * (
            np.log(2.0 * np.pi * v_s) + ((hrv - mu_s) ** 2) / v_s
        )
        ll_bg = np.log(f_bg + 1e-15) - 0.5 * (
            np.log(2.0 * np.pi * v_bg) + ((hrv - mu_bg) ** 2) / v_bg
        )
        return -float(np.sum(np.logaddexp(ll_s, ll_bg)))

    # Multi-start deterministic optimization to guarantee global maximum
    best = None
    med_v = float(np.median(hrv))
    for s0 in [1.5, 3.0, 5.0]:
        for f0 in [0.15, 0.35, 0.55]:
            for sbg0 in [15.0, 60.0, 140.0]:
                th0 = np.concatenate([
                    beta0,
                    [np.log(s0), np.log(f0 / (1.0 - f0)), med_v, np.log(sbg0)],
                ])
                res = minimize(nll_mixture, th0, method="Nelder-Mead", options={"maxiter": 25000})
                res = minimize(nll_mixture, res.x, method="BFGS")
                if best is None or res.fun < best.fun:
                    best = res

    th = best.x
    beta = th[:p_dof]
    sig_mle = float(np.exp(th[p_dof]))
    f_bg = float(1.0 / (1.0 + np.exp(-np.clip(th[p_dof + 1], -20.0, 20.0))))
    mu_bg = float(th[p_dof + 2])
    sig_bg = float(np.exp(th[p_dof + 3]))

    # Exact posterior membership probabilities P(stream | star_i) for all N_HP stars
    mu_s = X @ beta
    v_s = sig_mle ** 2 + err ** 2
    v_bg = sig_bg ** 2 + err ** 2
    ll_s = np.log(1.0 - f_bg + 1e-15) - 0.5 * (
        np.log(2.0 * np.pi * v_s) + ((hrv - mu_s) ** 2) / v_s
    )
    ll_bg = np.log(f_bg + 1e-15) - 0.5 * (
        np.log(2.0 * np.pi * v_bg) + ((hrv - mu_bg) ** 2) / v_bg
    )
    p_mem = np.exp(ll_s - np.logaddexp(ll_s, ll_bg))
    n_eff = float(np.sum(p_mem))

    # Weighted Restricted Maximum Likelihood (REML) correcting for p = deg + 1 DOF
    def nll_reml(sigma_val):
        var = sigma_val ** 2 + err ** 2
        w = p_mem / var
        XtWX = X.T @ (w[:, None] * X)
        sign, logdet = np.linalg.slogdet(XtWX)
        if sign <= 0 or not np.isfinite(logdet):
            return 1e12
        b_w = np.linalg.solve(XtWX, X.T @ (w * hrv))
        res_w = hrv - X @ b_w
        return 0.5 * float(np.sum(p_mem * np.log(var) + w * (res_w ** 2)) + logdet)

    res_reml = minimize_scalar(nll_reml, bounds=(0.0, 30.0), method="bounded")
    sig_reml = float(res_reml.x)
    nll_min = float(res_reml.fun)
    target = nll_min + 0.5

    # Exact 1-sigma profile-likelihood confidence interval (Delta ln L_REML = 0.5)
    if sig_reml <= 1e-4 or nll_reml(0.0) <= target:
        sig_lo = 0.0
    else:
        sig_lo = float(brentq(lambda s: nll_reml(s) - target, 0.0, sig_reml))

    hi_bracket = max(sig_reml * 3.0, sig_reml + 5.0)
    while nll_reml(hi_bracket) < target and hi_bracket < 100.0:
        hi_bracket *= 1.5
    sig_hi = float(brentq(lambda s: nll_reml(s) - target, sig_reml, hi_bracket))

    # Final REML-weighted track residuals
    w_opt = p_mem / (sig_reml ** 2 + err ** 2)
    beta_reml = np.linalg.solve(X.T @ (w_opt[:, None] * X), X.T @ (w_opt * hrv))
    resid_reml = hrv - X @ beta_reml

    return {
        "phi1": phi1,
        "hrv": hrv,
        "err": err,
        "resid": resid_reml,
        "p_mem": p_mem,
        "n_eff": n_eff,
        "f_bg": f_bg,
        "mu_bg": mu_bg,
        "sigma_bg": sig_bg,
        "sigma_mix_mle": sig_mle,
        "sigma_reml": sig_reml,
        "err_lo": sig_reml - sig_lo,
        "err_hi": sig_hi - sig_reml,
    }


def audit_stream_kinematics(df, meta):
    """Run the unclipped 2-Gaussian + REML audit for a calibration stream."""
    sub_all = df[df["Stream"] == meta["id"]].dropna(subset=["HRV", "e_HRV"]).copy()
    n_hrv_total = len(sub_all)

    sub_hp = sub_all[
        (sub_all["HRV"].abs() < MAX_HRV_ABS_KMS)
        & (sub_all["e_HRV"] <= MAX_ERR_KMS)
    ].copy()

    if meta["frame"] == "koposov":
        sub_hp["phi1"] = radec_to_gd1_phi1(sub_hp["RAJ2000"].values, sub_hp["DEJ2000"].values)
    else:
        sub_hp["phi1"] = pca_phi1(sub_hp["RAJ2000"].values, sub_hp["DEJ2000"].values)

    sub_hp = sub_hp.sort_values("phi1").reset_index(drop=True)
    fit = fit_two_gaussian_mixture_reml(
        sub_hp["phi1"].values,
        sub_hp["HRV"].values,
        sub_hp["e_HRV"].values,
        meta["poly_deg"],
    )

    core_m = fit["p_mem"] >= 0.5
    med_err = float(np.median(fit["err"][core_m])) if np.any(core_m) else float(np.median(fit["err"]))

    fit["n_hrv_total"] = int(n_hrv_total)
    fit["n_hp_total"] = int(len(sub_hp))
    fit["n_pmem_ge05"] = int(np.sum(core_m))
    fit["median_e_hrv"] = med_err
    return fit


# =============================================================================
# 4. EXECUTION, AUDIT TABLES, CSV EXPORT, AND FIGURE 4 GENERATION
# =============================================================================
def main():
    print("=" * 116)
    print(" EMPIRICAL KINEMATIC AUDIT IN INTRINSIC phi1: 2-GAUSSIAN MIXTURE + DOF-CORRECTED REML (ZERO CLIPPING)")
    print(" Raw Gaia EDR3 STREAMFINDER Spectroscopy (Ibata et al. 2021, asu.tsv)")
    print("=" * 116)
    print(
        f"Selection cuts : |HRV| < {MAX_HRV_ABS_KMS:.0f} km/s, e_HRV <= {MAX_ERR_KMS:.1f} km/s | "
        f"No hard sigma-clipping; no artificial 5.0 km/s thermal threshold\n"
    )

    df = load_catalog("asu.tsv")
    results = {}
    summary_rows = []

    header = (
        f"{'Stream':<10} | {'ID':>2} | {'Deg':>3} | {'N_HRV':>5} | {'N_HP':>4} | {'N_eff':>5} | "
        f"{'Med e_v':>7} | {'Mix MLE':>7} | {'REML sigma_int (km/s)':>22} | {'f_bg':>5} | {'sig_bg':>7}"
    )
    print(header)
    print("-" * len(header))

    for meta in CALIBRATION_STREAMS:
        res = audit_stream_kinematics(df, meta)
        results[meta["name"]] = (res, meta)

        reml_str = f"{res['sigma_reml']:.2f} (+{res['err_hi']:.2f} / -{res['err_lo']:.2f})"
        print(
            f"{meta['name']:<10} | {meta['id']:2d} | {meta['poly_deg']:3d} | {res['n_hrv_total']:5d} | "
            f"{res['n_hp_total']:4d} | {res['n_eff']:5.1f} | {res['median_e_hrv']:7.2f} | "
            f"{res['sigma_mix_mle']:7.2f} | {reml_str:>22} | {res['f_bg']:5.2f} | {res['sigma_bg']:7.1f}"
        )

        summary_rows.append({
            "Stream": meta["name"],
            "Stream_ID": meta["id"],
            "Coord_Frame": meta["frame"],
            "Poly_Degree": meta["poly_deg"],
            "N_HRV_Total": res["n_hrv_total"],
            "N_HighPrec": res["n_hp_total"],
            "N_Eff_Stream": round(res["n_eff"], 2),
            "N_Pmem_ge05": res["n_pmem_ge05"],
            "Median_e_HRV_kms": round(res["median_e_hrv"], 3),
            "Mix_MLE_Sigma_kms": round(res["sigma_mix_mle"], 3),
            "REML_Sigma_Int_kms": round(res["sigma_reml"], 3),
            "REML_Err_Lo_kms": round(res["err_lo"], 3),
            "REML_Err_Hi_kms": round(res["err_hi"], 3),
            "Bg_Fraction": round(res["f_bg"], 3),
            "Bg_Sigma_kms": round(res["sigma_bg"], 2),
        })

    print("\nPreserved Intermediate-Tail Stars (4.0 <= |Delta v_r| <= 25.0 km/s; never hard-clipped):")
    for meta in CALIBRATION_STREAMS:
        res, _ = results[meta["name"]]
        idx_tail = np.where((np.abs(res["resid"]) >= 4.0) & (np.abs(res["resid"]) <= 25.0))[0]
        print(f"  {meta['name']} ({len(idx_tail)} stars):")
        for idx in idx_tail:
            print(
                f"    phi1={res['phi1'][idx]:+7.2f} deg | HRV={res['hrv'][idx]:+7.2f} +/- {res['err'][idx]:.2f} | "
                f"Delta_vr={res['resid'][idx]:+6.2f} km/s | P_mem={res['p_mem'][idx]:.3f}"
            )

    out_csv = "kinematics_calibration_audit.csv"
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"\n[OK] Exported empirical kinematic mixture/REML audit to '{out_csv}'.")

    # -------------------------------------------------------------------------
    # Publication Figure 4 (Synchronized 1-to-1 with Manuscript Figure 4)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "font.family": "serif",
        "axes.linewidth": 0.9,
    })
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.6))
    y_lim = 14.0
    cmap = plt.cm.viridis

    for ax, meta in zip(axes, CALIBRATION_STREAMS):
        name = meta["name"]
        res, _ = results[name]
        col = meta["color"]

        sig = res["sigma_reml"]
        ax.axhspan(
            -sig, sig, color=col, alpha=0.16,
            label=(
                rf"Core $\pm 1\sigma_{{\mathrm{{int,REML}}}} = {sig:.2f}"
                rf"^{{+{res['err_hi']:.2f}}}_{{-{res['err_lo']:.2f}}}$ km/s "
                rf"($N_{{\mathrm{{eff}}}}={res['n_eff']:.1f}/{res['n_hp_total']}$)"
            )
        )
        ax.axhline(2.0 * sig, color=col, linestyle="--", lw=1.2, alpha=0.75,
                   label=rf"Core $\pm 2\sigma_{{\mathrm{{int,REML}}}}$ ($\pm {2.0 * sig:.2f}$ km/s)")
        ax.axhline(-2.0 * sig, color=col, linestyle="--", lw=1.2, alpha=0.75)
        ax.axhline(0.0, color="black", linestyle="-", lw=0.8, alpha=0.65)

        in_win = np.abs(res["resid"]) <= y_lim
        n_far = int(np.sum(~in_win))

        ax.errorbar(
            res["phi1"][in_win], res["resid"][in_win], yerr=res["err"][in_win],
            fmt="none", ecolor="#424242", elinewidth=0.85, capsize=2.2, zorder=2
        )
        sc = ax.scatter(
            res["phi1"][in_win], res["resid"][in_win],
            c=res["p_mem"][in_win], cmap=cmap, vmin=0.0, vmax=1.0,
            s=44, edgecolor="black", linewidth=0.6, zorder=3
        )

        ax.text(
            0.015, 0.06,
            (
                f"2-Gaussian Mixture (unclipped): $f_{{\\mathrm{{bg}}}}={res['f_bg']:.2f}$, "
                f"$\\sigma_{{\\mathrm{{bg}}}}={res['sigma_bg']:.1f}$ km/s | "
                f"{n_far} far halo stars ($|\\Delta v_r| > {y_lim:.0f}$ km/s) retained in likelihood"
            ),
            transform=ax.transAxes, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BDBDBD", alpha=0.92)
        )

        ax.set_title(
            f"{name} (Stream ID={meta['id']}, poly deg={meta['poly_deg']}): "
            f"Unclipped Radial-Velocity Residuals Along Intrinsic $\\phi_1$",
            fontweight="bold"
        )
        ax.set_xlabel(meta["xlabel"])
        ax.set_ylabel(r"Velocity Residual $\Delta v_r$ (km/s)")
        ax.set_ylim(-y_lim, y_lim)
        ax.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.94)
        ax.grid(True, linestyle=":", alpha=0.6)

        cbar = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.032)
        cbar.set_label(r"Posterior $P_{\mathrm{mem}}$", fontsize=8.8)

    plt.tight_layout()
    out_pdf = "figure4_kinematics_mixture.pdf"
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved publication figure to '{out_pdf}'.")


if __name__ == "__main__":
    main()