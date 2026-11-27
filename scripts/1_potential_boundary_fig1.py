# -*- coding: utf-8 -*-
"""
1_potential_boundary_fig1.py

Computes the exact 3D gravitational acceleration field |grad Phi(R_cyl, z)|
and solves the critical acceleration boundary |grad Phi| = a0 = 1.2001e-10 m/s^2
in the meridional plane (R_cyl, |z|) for two self-consistent, literature-native
Milky Way mass models:
  1. Primary Reference : McMillan17 (McMillan 2017; R0 = 8.21 kpc, V0 = 233.1 km/s)
  2. Sensitivity Model : MWPotential2014 (Bovy 2015; R0 = 8.00 kpc, V0 = 220.0 km/s)

Maps the observed 3D Galactocentric positions of stellar streams from the raw
Gaia EDR3 STREAMFINDER catalog (Ibata et al. 2021, asu.tsv) in each potential's
native Galactocentric frame without hardcoded parameters or data manipulation.

Outputs:
  - Console numerical audit for both native Milky Way potentials.
  - potential_boundary_audit.csv
  - figure1_potential_boundary.pdf (synchronized 1-to-1 with Manuscript Figure 1)
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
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
# 1. PHYSICAL CONSTANTS AND NATIVE POTENTIAL CONFIGURATIONS
# =============================================================================
A0_MS2 = 1.2001e-10            # Critical acceleration threshold [m/s^2]
Z_SUN_KPC = 0.0208             # Solar height above Galactic midplane [kpc] (Bennett & Bovy 2019)
KPC_TO_M = 3.08567758128e19    # Meters per kiloparsec [m/kpc]

POTENTIAL_CONFIGS = [
    {
        "key": "McMillan17",
        "label": "McMillan17 (Native)",
        "pot": McMillan17,
        "ro_kpc": 8.21,
        "vo_kms": 233.1,
        "primary": True,
    },
    {
        "key": "MWPotential2014",
        "label": "MWPotential2014 (Native)",
        "pot": gp.MWPotential2014,
        "ro_kpc": 8.00,
        "vo_kms": 220.0,
        "primary": False,
    },
]

REFERENCE_STREAMS = {
    "GD-1":       {"id": 8,  "color": "#1976D2", "marker": "o", "group": "Calibration"},
    "Palomar 5":  {"id": 19, "color": "#2E7D32", "marker": "s", "group": "Calibration"},
    "Gjöll":      {"id": 6,  "color": "#5D4037", "marker": "h", "group": "Forecast"},
    "Slidr":      {"id": 11, "color": "#7B1FA2", "marker": "D", "group": "Forecast"},
    "Sylgr":      {"id": 12, "color": "#C2185B", "marker": "P", "group": "Forecast"},
    "Ylgr":       {"id": 13, "color": "#00897B", "marker": "*", "group": "Forecast"},
    "Fjörm":      {"id": 22, "color": "#F57C00", "marker": "v", "group": "Forecast"},
    "Phlegethon": {"id": 30, "color": "#D32F2F", "marker": "^", "group": "Forecast"},
}


# =============================================================================
# 2. EXACT 3D GRAVITATIONAL ACCELERATION ENGINE
# =============================================================================
def eval_acceleration_ms2(pot, ro_kpc, vo_kms, R_kpc, z_kpc):
    """
    Evaluate |grad Phi(R_cyl, z)| in m/s^2 using dimensionless galpy forces
    scaled strictly by the potential's own native (ro_kpc, vo_kms).
    """
    acc_conv = ((vo_kms * 1000.0) ** 2) / (ro_kpc * KPC_TO_M)
    R_arr = np.maximum(np.atleast_1d(np.asarray(R_kpc, dtype=float)), 1e-6) / ro_kpc
    z_arr = np.atleast_1d(np.asarray(z_kpc, dtype=float)) / ro_kpc
    F_R = np.asarray(gp.evaluateRforces(pot, R_arr, z_arr, use_physical=False), dtype=float)
    F_z = np.asarray(gp.evaluatezforces(pot, R_arr, z_arr, use_physical=False), dtype=float)
    a_val = np.hypot(F_R, F_z) * acc_conv
    return float(a_val[0]) if np.ndim(R_kpc) == 0 and np.ndim(z_kpc) == 0 else a_val


def solve_meridional_boundary(pot, ro_kpc, vo_kms, n_angles=91):
    """
    Solve |grad Phi(R_cyl, z)| = A0_MS2 along meridional rays from theta = 0
    (midplane) to theta = pi/2 (Galactic pole) at 1-deg resolution via Brent's method.
    """
    thetas = np.linspace(0.0, 0.5 * np.pi, n_angles)
    r_crit = np.zeros_like(thetas)
    for i, th in enumerate(thetas):
        def residual(r_val):
            return eval_acceleration_ms2(
                pot, ro_kpc, vo_kms, r_val * np.cos(th), r_val * np.sin(th)
            ) - A0_MS2
        r_crit[i] = brentq(residual, 2.0, 40.0, xtol=1e-6)

    R_bound = r_crit * np.cos(thetas)
    z_bound = r_crit * np.sin(thetas)
    return R_bound, z_bound, r_crit


# =============================================================================
# 3. RAW CATALOG INGESTION AND NATIVE 3D GALACTOCENTRIC TRANSFORMATION
# =============================================================================
def load_streamfinder_catalog(filepath="asu.tsv"):
    """Load the raw Ibata et al. (2021) STREAMFINDER Gaia EDR3 catalog (5,960 stars)."""
    cols = [
        "Gaia", "RAJ2000", "DEJ2000", "plx", "pmRA", "pmDE",
        "Gmag0", "BP_RP0", "dSF", "HRV", "e_HRV", "r_HRV", "Stream", "Sloan"
    ]
    df = pd.read_csv(
        filepath, sep="|", comment="#", skiprows=3, header=None, names=cols
    )
    for c in ["RAJ2000", "DEJ2000", "dSF", "Stream"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["RAJ2000", "DEJ2000", "dSF", "Stream"]).copy()


def attach_galactocentric_coords(df, ro_kpc):
    """Compute exact 3D Galactocentric coordinates for a given native R0."""
    coords = SkyCoord(
        ra=df["RAJ2000"].values * u.deg,
        dec=df["DEJ2000"].values * u.deg,
        distance=df["dSF"].values * u.kpc,
        frame="icrs",
    )
    gc = coords.transform_to(
        Galactocentric(galcen_distance=ro_kpc * u.kpc, z_sun=Z_SUN_KPC * u.kpc)
    )
    out = df.copy()
    out["X_gc"] = gc.x.to_value(u.kpc)
    out["Y_gc"] = gc.y.to_value(u.kpc)
    out["Z_gc"] = gc.z.to_value(u.kpc)
    out["R_cyl"] = np.hypot(out["X_gc"], out["Y_gc"])
    out["abs_z"] = np.abs(out["Z_gc"])
    out["r_3D"] = np.sqrt(out["X_gc"] ** 2 + out["Y_gc"] ** 2 + out["Z_gc"] ** 2)
    return out


# =============================================================================
# 4. EXECUTION, MULTI-POTENTIAL AUDIT, CSV EXPORT, AND FIGURE 1 GENERATION
# =============================================================================
def main():
    print("=" * 98)
    print(" GALACTIC POTENTIAL & CRITICAL ACCELERATION BOUNDARY AUDIT (NATIVE MULTI-POTENTIAL)")
    print("=" * 98)
    print(f"Critical Acceleration Threshold : a0 = {A0_MS2:.4e} m/s^2\n")

    df_raw = load_streamfinder_catalog("asu.tsv")
    print(f"Loaded raw catalog 'asu.tsv'    : {len(df_raw)} valid stars across {df_raw['Stream'].nunique()} streams\n")

    boundaries = {}
    audit_rows = []
    primary_stream_data = {}

    for cfg in POTENTIAL_CONFIGS:
        key = cfg["key"]
        pot = cfg["pot"]
        ro = cfg["ro_kpc"]
        vo = cfg["vo_kms"]

        vc_check = float(gp.vcirc(pot, 1.0, use_physical=False)) * vo
        R_b, z_b, r_c = solve_meridional_boundary(pot, ro, vo, n_angles=91)
        R_eq = float(R_b[0])
        z_pol = float(z_b[-1])
        q_oblate = z_pol / R_eq

        boundaries[key] = {
            "R_bound": R_b,
            "z_bound": z_b,
            "r_crit": r_c,
            "R_eq": R_eq,
            "z_pol": z_pol,
            "q": q_oblate,
            "vc_R0": vc_check,
        }

        print("-" * 98)
        print(f"Potential Model                 : {cfg['label']} (R0={ro:.2f} kpc, V0={vo:.1f} km/s, Vc(R0)={vc_check:.2f} km/s)")
        print(f"Equatorial Boundary (z = 0 kpc) : R_cyl,crit = {R_eq:.4f} kpc")
        print(f"Polar Boundary (R_cyl = 0 kpc)  : |z|_crit   = {z_pol:.4f} kpc")
        print(f"Boundary Oblateness (z_c / R_c) : q          = {q_oblate:.4f}")
        print("-" * 98)

        df_gc = attach_galactocentric_coords(df_raw, ro)

        header = (
            f"{'Stream':<12} | {'ID':>2} | {'N':>4} | {'Med R_cyl':>9} | "
            f"{'Med |z|':>7} | {'Med r_3D':>8} | {'Med a [1e-10]':>13} | {'% a <= a0':>9}"
        )
        print(header)
        print("-" * len(header))

        for name, meta in REFERENCE_STREAMS.items():
            sub = df_gc[df_gc["Stream"] == meta["id"]].copy()
            acc_vals = eval_acceleration_ms2(pot, ro, vo, sub["R_cyl"].values, sub["Z_gc"].values)
            sub["a_ms2"] = acc_vals
            pct_sub = float(100.0 * np.mean(acc_vals <= A0_MS2))

            if cfg["primary"]:
                primary_stream_data[name] = sub

            print(
                f"{name:<12} | {meta['id']:2d} | {len(sub):4d} | "
                f"{sub['R_cyl'].median():9.2f} | {sub['abs_z'].median():7.2f} | "
                f"{sub['r_3D'].median():8.2f} | {np.median(acc_vals) * 1e10:13.4f} | "
                f"{pct_sub:8.1f}%"
            )

            audit_rows.append({
                "Potential": key,
                "R0_kpc": ro,
                "V0_kms": vo,
                "R_eq_crit_kpc": round(R_eq, 4),
                "z_pol_crit_kpc": round(z_pol, 4),
                "Oblateness_q": round(q_oblate, 4),
                "Stream": name,
                "Stream_ID": meta["id"],
                "Group": meta["group"],
                "N_stars": len(sub),
                "Med_Rcyl_kpc": round(float(sub["R_cyl"].median()), 3),
                "Med_absz_kpc": round(float(sub["abs_z"].median()), 3),
                "Med_r3D_kpc": round(float(sub["r_3D"].median()), 3),
                "Med_a_1e10_ms2": round(float(np.median(acc_vals) * 1e10), 4),
                "Pct_SubThreshold": round(pct_sub, 2),
            })
        print()

    out_csv = "potential_boundary_audit.csv"
    pd.DataFrame(audit_rows).to_csv(out_csv, index=False)
    print(f"[OK] Exported multi-potential boundary audit to '{out_csv}'.")

    # -------------------------------------------------------------------------
    # Publication Figure 1 (2 Panels: Radial Profiles & Meridional Boundary)
    # -------------------------------------------------------------------------
    print("[..] Computing smooth acceleration profiles and meridional contours for Figure 1...")
    plt.rcParams.update({
        "font.size": 10,
        "font.family": "serif",
        "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.5))

    r_grid = np.linspace(4.0, 26.0, 140)
    b_mcm = boundaries["McMillan17"]
    b_mw14 = boundaries["MWPotential2014"]

    a_mcm_eq = eval_acceleration_ms2(McMillan17, 8.21, 233.1, r_grid, np.zeros_like(r_grid)) * 1e10
    a_mcm_pol = eval_acceleration_ms2(McMillan17, 8.21, 233.1, np.full_like(r_grid, 1e-5), r_grid) * 1e10
    a_mw_eq = eval_acceleration_ms2(gp.MWPotential2014, 8.00, 220.0, r_grid, np.zeros_like(r_grid)) * 1e10
    a_mw_pol = eval_acceleration_ms2(gp.MWPotential2014, 8.00, 220.0, np.full_like(r_grid, 1e-5), r_grid) * 1e10

    # Panel A: 1D Radial Acceleration Profiles (Both Native Potentials)
    ax1.axhline(
        A0_MS2 * 1e10, color="black", linestyle="--", lw=1.6,
        label=r"Threshold $a_0 = 1.2001 \times 10^{-10}\,\mathrm{m\,s^{-2}}$"
    )
    ax1.plot(
        r_grid, a_mcm_eq, color="#1565C0", lw=2.2,
        label=rf"McMillan17 Midplane: $R_{{\mathrm{{crit}}}} = {b_mcm['R_eq']:.2f}$ kpc"
    )
    ax1.plot(
        r_grid, a_mcm_pol, color="#C62828", lw=2.2, linestyle="-.",
        label=rf"McMillan17 Polar: $|z|_{{\mathrm{{crit}}}} = {b_mcm['z_pol']:.2f}$ kpc"
    )
    ax1.plot(
        r_grid, a_mw_eq, color="#64B5F6", lw=1.6, linestyle="--",
        label=rf"MWPotential2014 Midplane: $R_{{\mathrm{{crit}}}} = {b_mw14['R_eq']:.2f}$ kpc"
    )
    ax1.plot(
        r_grid, a_mw_pol, color="#EF9A9A", lw=1.6, linestyle=":",
        label=rf"MWPotential2014 Polar: $|z|_{{\mathrm{{crit}}}} = {b_mw14['z_pol']:.2f}$ kpc"
    )

    ax1.axhspan(
        0.0, A0_MS2 * 1e10, color="#90CAF9", alpha=0.16,
        label=r"Sub-threshold Regime ($|\nabla\Phi| \leq a_0$)"
    )
    ax1.axvspan(
        b_mcm["z_pol"], b_mcm["R_eq"], color="#FFCC80", alpha=0.24,
        label=f"McMillan17 Oblate Shell ({b_mcm['z_pol']:.2f} - {b_mcm['R_eq']:.2f} kpc)"
    )

    ax1.set_title("Panel A: Native Milky Way Acceleration Profiles", fontweight="bold")
    ax1.set_xlabel(r"Galactocentric Spherical Distance $r_{\mathrm{3D}}$ (kpc)")
    ax1.set_ylabel(r"Gravitational Acceleration $|\nabla\Phi|$ [$10^{-10}\,\mathrm{m\,s^{-2}}$]")
    ax1.set_xlim(4.0, 25.0)
    ax1.set_ylim(0.3, 4.0)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Meridional (R_cyl, |z|) Field, Both Exact 3D Boundaries & Observed Streams
    # 35x35 grid (= 1,225 evaluations) avoids slow Python-level SCF loops while keeping contours smooth
    R_vec = np.linspace(0.4, 20.0, 35)
    z_vec = np.linspace(0.0, 22.0, 35)
    R_mesh, z_mesh = np.meshgrid(R_vec, z_vec)
    A_mesh = eval_acceleration_ms2(
        McMillan17, 8.21, 233.1, R_mesh.ravel(), z_mesh.ravel()
    ).reshape(R_mesh.shape) * 1e10

    ax2.contourf(
        R_mesh, z_mesh, A_mesh, levels=np.linspace(0.4, 3.4, 16),
        cmap="Greys", alpha=0.22, extend="both"
    )

    poly_R = np.concatenate([b_mcm["R_bound"], b_mw14["R_bound"][::-1]])
    poly_z = np.concatenate([b_mcm["z_bound"], b_mw14["z_bound"][::-1]])
    ax2.fill(
        poly_R, poly_z, color="#FFB74D", alpha=0.28,
        label=r"Multi-Potential Band (MW2014 $\leftrightarrow$ McMillan17)"
    )
    ax2.plot(
        b_mcm["R_bound"], b_mcm["z_bound"], color="black", linestyle="-", lw=2.2,
        label=r"McMillan17 Boundary $|\nabla\Phi| = a_0$ (Primary)"
    )
    ax2.plot(
        b_mw14["R_bound"], b_mw14["z_bound"], color="#455A64", linestyle="--", lw=1.7,
        label=r"MWPotential2014 Boundary $|\nabla\Phi| = a_0$"
    )

    for name, meta in REFERENCE_STREAMS.items():
        sub = primary_stream_data[name]
        ax2.scatter(
            sub["R_cyl"], sub["abs_z"], s=10, alpha=0.55,
            color=meta["color"], marker=meta["marker"], edgecolors="none",
            label=f"{name} (N={len(sub)})"
        )

    ax2.set_title("Panel B: Meridional Boundaries & Gaia EDR3 Streams", fontweight="bold")
    ax2.set_xlabel(r"Cylindrical Galactocentric Radius $R_{\mathrm{cyl}}$ (kpc)")
    ax2.set_ylabel(r"Vertical Height $|z|$ (kpc)")
    ax2.set_xlim(0.0, 20.0)
    ax2.set_ylim(0.0, 22.0)
    ax2.set_aspect("equal", adjustable="box")
    ax2.legend(loc="upper right", fontsize=7.6, markerscale=1.5, frameon=True, ncol=1)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    output_pdf = "figure1_potential_boundary.pdf"
    plt.savefig(output_pdf, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved publication figure to '{output_pdf}'.")


if __name__ == "__main__":
    main()