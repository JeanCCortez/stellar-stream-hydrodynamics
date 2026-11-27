# -*- coding: utf-8 -*-
"""
7_dr3_stress_test_ibata2024.py

Independent out-of-sample stress test of the audited pipeline (Points 2, 4, 5)
on the Gaia DR3 STREAMFINDER Atlas (Ibata et al. 2024, ApJ 967, 89;
apjad382dt1_mrt.txt, N = 24,540 stars, 87 streams) cross-matched directly by
exact Gaia source ID against the primary Gaia EDR3 catalog (Ibata et al. 2021,
asu.tsv, N = 5,960 stars, 32 streams).

Zero hardcoded stream mappings, zero invented photometric distances, zero data
manipulation:
  Note: Table 1 of Ibata et al. (2024) does not publish a photometric distance
  column (dSF) and flags NULL radial velocities via e_VHel == 300.00. Therefore,
  this script audits strictly the distance-independent components of the pipeline:
    1. Exact Gaia-ID cross-match (2021 -> 2024) + Point 2 phi1-RANSAC stability.
    2. Point 4 stress test on GD-1 in DR3 (Koposov+2010 phi1, 2.0-deg bins,
       exact 2-sample Conditional Binomial + BH/Bonferroni + Epaulet audit).
    3. Point 5 stress test on GD-1 & Palomar 5 kinematics in DR3 (unclipped
       2-Gaussian mixture + DOF-corrected weighted REML with 1-sigma profile CI).

Outputs:
  - Console out-of-sample validation tables.
  - dr3_stress_crossmatch.csv
  - dr3_stress_gd1_density.csv
  - dr3_stress_gd1_epaulets.csv
  - dr3_stress_kinematics.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import binom
from scipy.optimize import minimize, minimize_scalar, brentq

# =============================================================================
# 1. CONSTANTS AND KOPOSOV+2010 ORTHOGONAL ROTATION MATRIX
# =============================================================================
MAX_RV_ABS_KMS = 600.0
MAX_E_RV_RANSAC = 5.0
MAX_E_RV_KIN = 2.0
RANSAC_THRESH_KMS = 20.0
MIN_RANSAC_INLIERS = 4
BIN_WIDTH_DEG = 2.0

R_KOPOSOV10 = np.array([
    [-0.4776303088, -0.1738432154,  0.8611897727],
    [ 0.5108445890, -0.8524449229,  0.1112450420],
    [ 0.7147776536,  0.4930681392,  0.4959603976],
])


# =============================================================================
# 2. CATALOG INGESTION (2021 asu.tsv & 2024 apjad382dt1_mrt.txt)
# =============================================================================
def load_2021_catalog(path="asu.tsv"):
    """Load the raw Gaia EDR3 STREAMFINDER catalog (Ibata et al. 2021)."""
    cols = [
        "Gaia", "RAJ2000", "DEJ2000", "plx", "pmRA", "pmDE",
        "Gmag0", "BP_RP0", "dSF", "HRV", "e_HRV", "r_HRV", "Stream", "Sloan"
    ]
    df = pd.read_csv(path, sep="|", comment="#", skiprows=3, header=None, names=cols)
    df["Gaia"] = pd.to_numeric(df["Gaia"], errors="coerce").astype("Int64")
    for c in ["RAJ2000", "DEJ2000", "plx", "pmRA", "pmDE", "dSF", "HRV", "e_HRV", "Stream"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["Gaia", "RAJ2000", "DEJ2000", "Stream"]).copy()


def load_2024_mrt(path="apjad382dt1_mrt.txt"):
    """
    Read the official AAS/CDS Machine-Readable Table (Ibata et al. 2024, Table 1)
    via astropy.io.ascii (format='cds'), with an exact byte-slice fallback.
    """
    try:
        from astropy.io import ascii as astro_ascii
        tbl = astro_ascii.read(path, format="cds")
        df = tbl.to_pandas()
    except Exception:
        colspecs = [
            (0, 19), (20, 30), (31, 41), (42, 48), (49, 56), (57, 64),
            (65, 70), (71, 76), (77, 84), (85, 91), (92, 94), (95, 97)
        ]
        names = [
            "Gaia", "RAdeg", "DEdeg", "plx", "pmRA", "pmDE",
            "Gmag", "(B-R)", "VHel", "e_VHel", "r_VHel", "Stream"
        ]
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        dash_lines = [i for i, ln in enumerate(lines) if ln.startswith("--------")]
        data_start = (dash_lines[-1] + 1) if dash_lines else 0
        df = pd.read_fwf(path, colspecs=colspecs, names=names, skiprows=data_start)

    df["Gaia"] = pd.to_numeric(df["Gaia"], errors="coerce").astype("Int64")
    for c in ["RAdeg", "DEdeg", "plx", "pmRA", "pmDE", "VHel", "e_VHel", "r_VHel", "Stream"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Note (1) of apjad382dt1_mrt.txt: e_VHel == 300.00 indicates a NULL VHel
    null_rv = df["e_VHel"].isna() | (df["e_VHel"] >= 299.0) | (df["r_VHel"] == 0)
    df.loc[null_rv, ["VHel", "e_VHel"]] = np.nan
    return df.dropna(subset=["Gaia", "RAdeg", "DEdeg", "Stream"]).copy()


# =============================================================================
# 3. COORDINATE PROJECTIONS & STATISTICAL ENGINES (MATCHING SCRIPTS 2, 3, 4, 5)
# =============================================================================
def radec_to_gd1_phi(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    xyz = np.vstack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    g = R_KOPOSOV10 @ xyz
    phi1 = np.degrees(np.arctan2(g[1], g[0]))
    phi2 = np.degrees(np.arcsin(np.clip(g[2], -1.0, 1.0)))
    return phi1, phi2


def pca_phi1(ra_deg, dec_deg):
    """Wrap-free 3D unit-vector projection onto the stream's principal great circle."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    xyz = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    mean_v = xyz.mean(axis=0)
    mean_v /= np.linalg.norm(mean_v)
    centered = xyz - mean_v
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1 = vt[0]
    e1 -= np.dot(e1, mean_v) * mean_v
    norm_e1 = np.linalg.norm(e1)
    if norm_e1 < 1e-12:
        return np.zeros(len(ra_deg))
    e1 /= norm_e1
    return np.degrees(np.arctan2(xyz @ e1, xyz @ mean_v))


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def ransac_rv_track(phi1, vr, resid_thresh=RANSAC_THRESH_KMS, min_inliers=MIN_RANSAC_INLIERS):
    """Deterministic 2-point RANSAC for linear vr(phi1) = intercept + slope * phi1."""
    n = len(phi1)
    if n < min_inliers:
        return None

    pairs = []
    if n <= 80:
        for i in range(n):
            for j in range(i + 1, n):
                if abs(phi1[j] - phi1[i]) > 0.2:
                    pairs.append((i, j))
    else:
        rng = np.random.default_rng(42)
        for _ in range(3000):
            i, j = rng.choice(n, size=2, replace=False)
            if abs(phi1[j] - phi1[i]) > 0.2:
                pairs.append((int(i), int(j)))

    best_inliers = None
    best_count = 0
    best_mad = np.inf

    if not pairs:
        for i in range(n):
            inl = np.abs(vr - vr[i]) <= resid_thresh
            cnt = int(inl.sum())
            if cnt > best_count:
                best_count = cnt
                best_inliers = inl
        if best_count < min_inliers:
            return None
        return best_inliers, 0.0, float(np.median(vr[best_inliers]))

    for i, j in pairs:
        slope = (vr[j] - vr[i]) / (phi1[j] - phi1[i])
        if abs(slope) > 40.0:
            continue
        intercept = vr[i] - slope * phi1[i]
        res = np.abs(vr - (intercept + slope * phi1))
        inl = res <= resid_thresh
        cnt = int(inl.sum())
        if cnt > best_count or (cnt == best_count and cnt > 0 and np.median(res[inl]) < best_mad):
            best_count = cnt
            best_inliers = inl
            best_mad = float(np.median(res[inl]))

    if best_inliers is None or best_count < min_inliers:
        return None

    slope, intercept = np.polyfit(phi1[best_inliers], vr[best_inliers], 1)
    res = np.abs(vr - (intercept + slope * phi1))
    inl = res <= resid_thresh
    if int(inl.sum()) < min_inliers:
        return None
    slope, intercept = np.polyfit(phi1[inl], vr[inl], 1)
    return inl, float(slope), float(intercept)


def two_gaussian_reml_with_ci(x, y, err, deg):
    """
    Identical statistical engine to Script 4: unclipped 2-Gaussian mixture +
    posterior-weighted REML (DOF-corrected) with exact 1-sigma profile CI.
    """
    xs = (x - x.mean()) / (x.std() + 1e-12)
    X = np.vander(xs, N=deg + 1)
    p_dof = deg + 1

    mask0 = np.ones(len(x), dtype=bool)
    for _ in range(10):
        if mask0.sum() <= p_dof:
            break
        c0 = np.polyfit(xs[mask0], y[mask0], deg)
        r0 = y - np.polyval(c0, xs)
        mad0 = 1.4826 * np.median(np.abs(r0[mask0] - np.median(r0[mask0])))
        nm = np.abs(r0) < 3.0 * max(mad0, 2.5)
        if nm.sum() <= p_dof or np.array_equal(nm, mask0):
            break
        mask0 = nm
    beta0 = np.polyfit(xs[mask0], y[mask0], deg)

    def nll(theta):
        beta = theta[:p_dof]
        log_sig_s, logit_f, mu_bg, log_sig_bg = theta[p_dof:]
        sig_s = np.exp(log_sig_s)
        sig_bg = np.exp(log_sig_bg)
        f_bg = 1.0 / (1.0 + np.exp(-np.clip(logit_f, -20.0, 20.0)))
        if sig_bg < max(sig_s * 1.5, 5.0) or sig_s > 25.0 or sig_bg > 300.0:
            return 1e12
        mu_s = X @ beta
        v_s = sig_s ** 2 + err ** 2
        v_bg = sig_bg ** 2 + err ** 2
        ll_s = np.log(1.0 - f_bg + 1e-15) - 0.5 * (np.log(2.0 * np.pi * v_s) + (y - mu_s) ** 2 / v_s)
        ll_bg = np.log(f_bg + 1e-15) - 0.5 * (np.log(2.0 * np.pi * v_bg) + (y - mu_bg) ** 2 / v_bg)
        return -float(np.sum(np.logaddexp(ll_s, ll_bg)))

    best = None
    med_y = float(np.median(y))
    for s0 in [1.5, 3.0, 5.0]:
        for f0 in [0.15, 0.35, 0.55]:
            for sbg0 in [15.0, 60.0, 140.0]:
                th0 = np.concatenate([
                    beta0,
                    [np.log(s0), np.log(f0 / (1.0 - f0)), med_y, np.log(sbg0)],
                ])
                res = minimize(nll, th0, method="Nelder-Mead", options={"maxiter": 25000})
                res = minimize(nll, res.x, method="BFGS")
                if best is None or res.fun < best.fun:
                    best = res

    th = best.x
    beta = th[:p_dof]
    sig_s = float(np.exp(th[p_dof]))
    f_bg = float(1.0 / (1.0 + np.exp(-np.clip(th[p_dof + 1], -20.0, 20.0))))
    mu_bg = float(th[p_dof + 2])
    sig_bg = float(np.exp(th[p_dof + 3]))

    mu_s = X @ beta
    v_s = sig_s ** 2 + err ** 2
    v_bg = sig_bg ** 2 + err ** 2
    ll_s = np.log(1.0 - f_bg + 1e-15) - 0.5 * (np.log(2.0 * np.pi * v_s) + (y - mu_s) ** 2 / v_s)
    ll_bg = np.log(f_bg + 1e-15) - 0.5 * (np.log(2.0 * np.pi * v_bg) + (y - mu_bg) ** 2 / v_bg)
    p_mem = np.exp(ll_s - np.logaddexp(ll_s, ll_bg))
    n_eff = float(np.sum(p_mem))

    def nll_reml(s):
        var = s ** 2 + err ** 2
        w = p_mem / var
        XtWX = X.T @ (w[:, None] * X)
        sign, logdet = np.linalg.slogdet(XtWX)
        if sign <= 0 or not np.isfinite(logdet):
            return 1e12
        b_w = np.linalg.solve(XtWX, X.T @ (w * y))
        res_w = y - X @ b_w
        return 0.5 * float(np.sum(p_mem * np.log(var) + w * (res_w ** 2)) + logdet)

    res_r = minimize_scalar(nll_reml, bounds=(0.0, 30.0), method="bounded")
    sig_reml = float(res_r.x)
    target = float(res_r.fun) + 0.5

    if sig_reml <= 1e-4 or nll_reml(0.0) <= target:
        sig_lo = 0.0
    else:
        sig_lo = float(brentq(lambda s: nll_reml(s) - target, 0.0, sig_reml))

    hi_b = max(sig_reml * 3.0, sig_reml + 5.0)
    while nll_reml(hi_b) < target and hi_b < 100.0:
        hi_b *= 1.5
    sig_hi = float(brentq(lambda s: nll_reml(s) - target, sig_reml, hi_b))

    return sig_s, sig_reml, sig_reml - sig_lo, sig_hi - sig_reml, n_eff, f_bg, sig_bg


# =============================================================================
# 4. EXECUTION AND AUDITABLE CSV EXPORTS
# =============================================================================
def main():
    df21 = load_2021_catalog("asu.tsv")
    df24 = load_2024_mrt("apjad382dt1_mrt.txt")

    print("=" * 116)
    print(" GAIA DR3 STREAMFINDER ATLAS STRESS TEST (IBATA+ 2024, apjad382dt1_mrt.txt vs. 2021 asu.tsv)")
    print("=" * 116)
    print(f"2021 Catalog (asu.tsv)            : N = {len(df21):5d} stars | Streams = {df21['Stream'].nunique():2d} | Valid HRV  = {df21['HRV'].notna().sum():4d}")
    print(f"2024 Catalog (apjad382dt1_mrt.txt): N = {len(df24):5d} stars | Streams = {df24['Stream'].nunique():2d} | Valid VHel = {df24['VHel'].notna().sum():4d}\n")

    # -------------------------------------------------------------------------
    # TEST 1: EXACT GAIA-ID CROSS-MATCH + POINT 2 phi1-RANSAC STABILITY
    # -------------------------------------------------------------------------
    merged = pd.merge(
        df21[["Gaia", "Stream"]].rename(columns={"Stream": "ID21"}),
        df24[["Gaia", "Stream"]].rename(columns={"Stream": "ID24"}),
        on="Gaia", how="inner"
    )
    print(f"Exact Gaia-ID overlap between 2021 and 2024 catalogs: {len(merged)} stars\n")

    print("--- TEST 1: EXACT STREAM MAPPING (2021 -> 2024) + POINT 2 phi1-RANSAC STABILITY ---")
    hdr = (
        f"{'ID21':>4} -> {'ID24':>4} | {'Ovlp':>4} | {'N21 -> N24':>11} | {'RV21 -> RV24':>12} | "
        f"{'Inl21 -> Inl24':>14} | {'v21 -> v24 (at med phi1)':>24} | {'Status'}"
    )
    print(hdr)
    print("-" * len(hdr))

    id21_to_id24 = {}
    cm_rows = []
    for id21 in sorted(df21["Stream"].dropna().astype(int).unique()):
        g21 = df21[df21["Stream"] == id21]
        ov = merged[merged["ID21"] == id21]
        if len(ov) > 0:
            vc = ov["ID24"].value_counts()
            id24 = int(vc.index[0])
            n_ov = int(vc.iloc[0])
            id21_to_id24[id21] = id24
            g24 = df24[df24["Stream"] == id24]
        else:
            id24, n_ov, g24 = -1, 0, pd.DataFrame()

        s21 = g21.dropna(subset=["HRV", "e_HRV"])
        s21 = s21[(s21["HRV"].abs() < MAX_RV_ABS_KMS) & (s21["e_HRV"] <= MAX_E_RV_RANSAC)]
        r21 = None
        if len(s21) >= MIN_RANSAC_INLIERS:
            p21 = pca_phi1(s21["RAJ2000"].values, s21["DEJ2000"].values)
            r21 = ransac_rv_track(p21, s21["HRV"].values)

        r24 = None
        n_rv24 = 0
        if len(g24) > 0:
            s24 = g24.dropna(subset=["VHel", "e_VHel"])
            n_rv24 = len(s24)
            s24 = s24[(s24["VHel"].abs() < MAX_RV_ABS_KMS) & (s24["e_VHel"] <= MAX_E_RV_RANSAC)]
            if len(s24) >= MIN_RANSAC_INLIERS:
                p24 = pca_phi1(s24["RAdeg"].values, s24["DEdeg"].values)
                r24 = ransac_rv_track(p24, s24["VHel"].values)

        inl21 = int(r21[0].sum()) if r21 is not None else 0
        inl24 = int(r24[0].sum()) if r24 is not None else 0
        v21 = (r21[2] + r21[1] * np.median(p21[r21[0]])) if r21 is not None else np.nan
        v24 = (r24[2] + r24[1] * np.median(p24[r24[0]])) if r24 is not None else np.nan

        f_v21 = f"{v21:7.1f}" if not np.isnan(v21) else "    nan"
        f_v24 = f"{v24:7.1f}" if not np.isnan(v24) else "    nan"
        id24_s = f"{id24:4d}" if id24 >= 0 else "None"
        status = "MATCH_6D" if (inl21 >= 4 and inl24 >= 4) else ("GAINED_6D_IN_DR3" if inl24 >= 4 else "NO_6D")

        print(
            f"{id21:4d} -> {id24_s} | {n_ov:4d} | {len(g21):4d} -> {len(g24):4d} | "
            f"{g21['HRV'].notna().sum():4d} -> {n_rv24:5d} | {inl21:5d} -> {inl24:5d}  | "
            f"   {f_v21} -> {f_v24}    | {status}"
        )

        cm_rows.append({
            "ID_2021": id21,
            "ID_2024": id24 if id24 >= 0 else np.nan,
            "GaiaID_Overlap": n_ov,
            "N_2021": int(len(g21)),
            "N_2024": int(len(g24)),
            "N_RV_2021": int(g21["HRV"].notna().sum()),
            "N_RV_2024": int(n_rv24),
            "RANSAC_Inliers_2021": inl21,
            "RANSAC_Inliers_2024": inl24,
            "v_med_phi1_2021_kms": round(float(v21), 2) if not np.isnan(v21) else np.nan,
            "v_med_phi1_2024_kms": round(float(v24), 2) if not np.isnan(v24) else np.nan,
            "Status": status,
        })

    pd.DataFrame(cm_rows).to_csv("dr3_stress_crossmatch.csv", index=False)

    # -------------------------------------------------------------------------
    # TEST 2: POINT 4 STRESS TEST ON GD-1 IN GAIA DR3 (KOPOSOV phi1, 2.0-DEG BINS)
    # -------------------------------------------------------------------------
    gd1_id24 = id21_to_id24.get(8, None)
    if gd1_id24 is not None:
        gd1_24 = df24[df24["Stream"] == gd1_id24].copy()
        phi1, phi2 = radec_to_gd1_phi(gd1_24["RAdeg"].values, gd1_24["DEdeg"].values)
        pmin = np.floor(phi1.min() / BIN_WIDTH_DEG) * BIN_WIDTH_DEG
        pmax = np.ceil(phi1.max() / BIN_WIDTH_DEG) * BIN_WIDTH_DEG
        edges = np.arange(pmin, pmax + BIN_WIDTH_DEG, BIN_WIDTH_DEG)
        counts, _ = np.histogram(phi1, bins=edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        n_bins = len(centers)

        rows = []
        for i in range(2, n_bins - 2):
            flank = [i - 2, i - 1, i + 1, i + 2]
            n_obs = int(counts[i])
            n_bg = int(np.sum(counts[flank]))
            p_raw = float(binom.cdf(n_obs, n_obs + n_bg, 1.0 / 5.0)) if (n_obs + n_bg) > 0 else 1.0
            rows.append({
                "phi1_center_deg": round(float(centers[i]), 2),
                "N_stars": n_obs,
                "Local_BG_mean": round(n_bg / 4.0, 3),
                "Density_Ratio": round(n_obs / (n_bg / 4.0), 4) if n_bg > 0 else np.nan,
                "p_CondBinom": p_raw,
            })
        res_gd1 = pd.DataFrame(rows)
        res_gd1["q_BH"] = benjamini_hochberg(res_gd1["p_CondBinom"].values)
        res_gd1["p_Bonferroni"] = np.minimum(1.0, res_gd1["p_CondBinom"].values * len(res_gd1))
        res_gd1.to_csv("dr3_stress_gd1_density.csv", index=False)

        print("\n" + "=" * 116)
        print(f" TEST 2 (POINT 4 STRESS): GD-1 IN GAIA DR3 (ID24={gd1_id24}, N={len(gd1_24)} stars | Koposov phi1, 2.0-deg bins)")
        print("=" * 116)
        print(f"phi1 range: [{phi1.min():.2f}, {phi1.max():.2f}] deg | median phi2 = {np.median(phi2):.2f} deg\n")
        print("All internal bins with raw Conditional Binomial p < 0.05:")
        sub_d = res_gd1[(res_gd1["p_CondBinom"] < 0.05) & (res_gd1["N_stars"] < res_gd1["Local_BG_mean"])]
        for _, r in sub_d.iterrows():
            print(
                f"  phi1={r['phi1_center_deg']:+6.2f} | N={int(r['N_stars']):3d} | BG={r['Local_BG_mean']:6.2f} | "
                f"Ratio={r['Density_Ratio']:.3f} | p_binom={r['p_CondBinom']:.4e} | q_BH={r['q_BH']:.4e} | p_Bonf={r['p_Bonferroni']:.4e}"
            )

        print("\nEpaulet Conditional Binomial Test around canonical GD-1 loci (phi1 ~ -40 deg and -20 deg):")
        ep_rows = []
        for target_p1 in [-41.0, -39.0, -21.0, -19.0]:
            j = int(np.argmin(np.abs(centers - target_p1)))
            if 3 <= j <= n_bins - 4:
                outer = int(np.sum(counts[[j - 3, j - 2, j + 2, j + 3]]))
                om = outer / 4.0
                nl, ng, nr = int(counts[j - 1]), int(counts[j]), int(counts[j + 1])
                pg = float(binom.cdf(ng, ng + outer, 1.0 / 5.0))
                pl = float(binom.sf(nl - 1, nl + outer, 1.0 / 5.0)) if nl > 0 else 1.0
                pr = float(binom.sf(nr - 1, nr + outer, 1.0 / 5.0)) if nr > 0 else 1.0
                pcomb = float(binom.sf((nl + nr) - 1, nl + nr + outer, 2.0 / 6.0)) if (nl + nr) > 0 else 1.0
                print(
                    f"  Bin phi1={centers[j]:+6.2f} | Gap N={ng:2d} (BG={om:5.2f}, rat={ng/om:.3f}, p_under={pg:.4e}) | "
                    f"Left N={nl:2d} (rat={nl/om:.3f}, p_over={pl:.4f}) | Right N={nr:2d} (rat={nr/om:.3f}, p_over={pr:.4f}) | "
                    f"p_comb={pcomb:.4f}"
                )
                ep_rows.append({
                    "phi1_center_deg": round(float(centers[j]), 2),
                    "N_gap": ng,
                    "Outer_Continuum": round(om, 3),
                    "Gap_Ratio": round(ng / om, 4),
                    "p_Gap_Under_Binom": pg,
                    "N_left": nl,
                    "Left_Ratio": round(nl / om, 4),
                    "p_Left_Over_Binom": pl,
                    "N_right": nr,
                    "Right_Ratio": round(nr / om, 4),
                    "p_Right_Over_Binom": pr,
                    "p_Combined_Shoulders_Binom": pcomb,
                })
        pd.DataFrame(ep_rows).to_csv("dr3_stress_gd1_epaulets.csv", index=False)

    # -------------------------------------------------------------------------
    # TEST 3: POINT 5 STRESS TEST ON GD-1 & PALOMAR 5 KINEMATICS IN GAIA DR3
    # -------------------------------------------------------------------------
    print("\n" + "=" * 116)
    print(" TEST 3 (POINT 5 STRESS): 2-GAUSSIAN MIXTURE + REML KINEMATICS IN phi1 (e_VHel <= 2.0 km/s, ZERO CLIPPING)")
    print("=" * 116)
    kin_rows = []
    for name, id21, deg, use_kop in [("GD-1", 8, 3, True), ("Palomar 5", 19, 1, False)]:
        id24 = id21_to_id24.get(id21, None)
        if id24 is None:
            continue
        g24 = df24[df24["Stream"] == id24].dropna(subset=["VHel", "e_VHel"]).copy()
        g24 = g24[(g24["VHel"].abs() < MAX_RV_ABS_KMS) & (g24["e_VHel"] <= MAX_E_RV_KIN)].copy()
        if len(g24) <= deg + 4:
            print(f"  {name} (ID24={id24}): insufficient high-precision RV stars (N={len(g24)})")
            continue
        x24 = radec_to_gd1_phi(g24["RAdeg"].values, g24["DEdeg"].values)[0] if use_kop else pca_phi1(g24["RAdeg"].values, g24["DEdeg"].values)
        sig_m, sig_r, err_lo, err_hi, neff, fbg, sbg = two_gaussian_reml_with_ci(
            x24, g24["VHel"].values, g24["e_VHel"].values, deg
        )
        print(
            f"  {name:<10} (DR3 ID24={id24:2d}, deg={deg}, N_HP={len(g24):3d}): "
            f"N_eff={neff:5.1f} | Mix MLE={sig_m:.2f} km/s | "
            f"REML={sig_r:.2f} (+{err_hi:.2f} / -{err_lo:.2f}) km/s | "
            f"f_bg={fbg:.2f}, sigma_bg={sbg:.1f} km/s"
        )
        kin_rows.append({
            "Stream": name,
            "ID_2021": id21,
            "ID_2024": id24,
            "Poly_Degree": deg,
            "N_HighPrec": int(len(g24)),
            "N_Eff_Stream": round(neff, 2),
            "Mix_MLE_Sigma_kms": round(sig_m, 3),
            "REML_Sigma_Int_kms": round(sig_r, 3),
            "REML_Err_Lo_kms": round(err_lo, 3),
            "REML_Err_Hi_kms": round(err_hi, 3),
            "Bg_Fraction": round(fbg, 3),
            "Bg_Sigma_kms": round(sbg, 2),
        })

    pd.DataFrame(kin_rows).to_csv("dr3_stress_kinematics.csv", index=False)
    print("\n[OK] Exported 'dr3_stress_crossmatch.csv', 'dr3_stress_gd1_density.csv', 'dr3_stress_gd1_epaulets.csv', and 'dr3_stress_kinematics.csv'.")


if __name__ == "__main__":
    main()