# Stellar Stream Hydrodynamics: Pre-Registered 3D Forecasts for Gaia DR4 and LSST (`v2.0-preDR4`)

This repository contains the fully reproducible, 1-to-1 synchronized Python audit pipeline, raw public catalog inputs, machine-readable CSV outputs, and publication figures supporting the pre-registered research article:

> **Deterministic Morphological Forecasts for Galactic Stellar Streams: A Universal Hydrodynamic Limit Signature for Upcoming LSST and Gaia Observations**  
> *Jean Coutinho Cortez (Independent Researcher; Rio de Janeiro, Brazil)*

---

## Overview

This framework establishes a parameter-free, falsifiable test of whether localized density ruptures (gaps) in cold Galactic halo stellar streams arise from a universal low-acceleration hydrodynamic shear transition below the fiducial threshold $a_0 = 1.2001 \times 10^{-10}\,\mathrm{m\,s^{-2}}$ (consistent with the empirical Radial Acceleration Relation scale $g_\dagger = (1.20 \pm 0.02 \pm 0.24) \times 10^{-10}\,\mathrm{m\,s^{-2}}$; McGaugh et al. 2016), rather than stochastic encounters with dark matter sub-halos.

Key methodological pillars of `v2.0-preDR4`:
- **Literature-Native Multi-Potential Sensitivity:** Evaluates the empirical 3D Galactic acceleration field $\vert{}\nabla\Phi_{\mathrm{obs}}(R_{\mathrm{cyl}}, z)\vert{}$ in native `McMillan17` ($R_0 = 8.21\,\mathrm{kpc}$, $V_0 = 233.1\,\mathrm{km\,s^{-1}}$; primary) and native `MWPotential2014` ($R_0 = 8.00\,\mathrm{kpc}$, $V_0 = 220.0\,\mathrm{km\,s^{-1}}$; sensitivity bound), mapping an exact oblate critical surface spanning $12.35$–$14.01\,\mathrm{kpc}$ (`McMillan17`, $q = 0.882$) and $10.30$–$11.92\,\mathrm{kpc}$ (`MWPotential2014`, $q = 0.864$).
- **Uniform 6D Anchor Extraction & *A Priori* Hygiene:** Applies a wrap-free 3D unit-vector $\phi_1$-RANSAC linear velocity-track extractor (`|HRV| < 600 km/s`, `e_HRV <= 5.0 km/s`, residual $\le 20\,\mathrm{km\,s^{-1}}$, $N_{\mathrm{inl}} \ge 4$) across all 32 Gaia EDR3 STREAMFINDER streams, deduplicating `ID 9` (`NGC 3201`) into `ID 6` (`Gjöll`) and flagging inner-bar-perturbed orbits ($r_{\mathrm{peri}} < 1.0\,\mathrm{kpc}$).
- **$T_{\mathrm{span}}$-Invariant Crossing Forecasts:** Extracts exact present-epoch threshold crossings via Brent root-finding (verified to $\max \vert{}a(r^*) - a_0\vert{}/a_0 = 3.47 \times 10^{-7}$), paired with realistic $\pm 10\%$ distance uncertainties, explicit survey horizons (Gaia DR4 $25\,\mathrm{kpc}$ vs. LSST full orbit), and look-elsewhere multiplicity $M \in \{1, 2, 3\}$.
- **Intrinsic $\phi_1$ Morphology & Unclipped Kinematics:** Audits GD-1 density and boundary pile-ups ("epaulets") in Koposov et al. (2010) $(\phi_1, \phi_2)$ coordinates ($2.0^\circ$ uniform bins) via exact two-sample Conditional Binomial tests with Benjamini–Hochberg and Bonferroni control, and measures core dispersions via an unclipped 2-Gaussian mixture model with DOF-corrected Restricted Maximum Likelihood (REML).
- **Out-of-Sample Gaia DR3 Stress Test:** Independently validates 6D track stability, GD-1 epaulet nullity, and unclipped REML core kinematics on the $4\times$ larger Gaia DR3 STREAMFINDER Atlas (Ibata et al. 2024; $N = 24{,}540$ stars, 87 streams).

---

## Repository Architecture (1-to-1 Synchronization)

| Order | Python Script | Inputs | Machine-Readable CSV Outputs | Synchronized Figure |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `1_potential_boundary_fig1.py` | `asu.tsv` | `potential_boundary_audit.csv` | `figure1_potential_boundary.pdf` |
| **2** | `2_gd1_density_phi1_fig2.py` | `asu.tsv` | `gd1_density_phi1_audit.csv` | `figure2_gd1_density_phi1.pdf` |
| **3** | `3_orbit_forecasts_table2_fig3.py` | `asu.tsv` | `table2_all_streams_audit.csv`<br>`table2_3d_forecasts.csv`<br>`table2_negative_controls.csv` | `figure3_orbit_forecasts.pdf` |
| **4** | `4_kinematics_mixture_fig4.py` | `asu.tsv` | `kinematics_calibration_audit.csv` | `figure4_kinematics_mixture.pdf` |
| **5** | `5_epaulet_morphology_fig5.py` | `asu.tsv` | `gd1_epaulet_audit.csv` | `figure5_epaulet_morphology.pdf` |
| **6** | `6_poisson_binomial_table3_fig6.py` | `table2_3d_forecasts.csv` | `table3_per_stream_probs.csv`<br>`table3_poisson_binomial_audit.csv` | `figure6_poisson_binomial.pdf` |
| **7** | `7_dr3_stress_test_ibata2024.py` | `asu.tsv`<br>`apjad382dt1_mrt.txt` | `dr3_stress_crossmatch.csv`<br>`dr3_stress_gd1_density.csv`<br>`dr3_stress_gd1_epaulets.csv`<br>`dr3_stress_kinematics.csv` | *(Out-of-sample audit tables)* |

### Raw Public Input Catalogs
- `asu.tsv`: Raw Gaia EDR3 STREAMFINDER catalog (Ibata et al. 2021, *ApJ*, 914, 123; VizieR `J/ApJ/914/123`; $N = 5{,}960$ stars across 32 streams). Serves as the primary 6D orbital integration dataset because it provides homogeneous photometric distances (`dSF`).
- `apjad382dt1_mrt.txt`: Official AAS/ApJ Machine-Readable Table 1 of the Gaia DR3 STREAMFINDER Atlas (Ibata et al. 2024, *ApJ*, 967, 89; $N = 24{,}540$ stars across 87 streams). Used strictly for distance-independent out-of-sample validation (`e_VHel == 300.00` masked as NULL; zero synthetic distances invented).

---

## Summary of Pre-Registered Audit Results

### 1. Empirical Benchmarks (Gaia EDR3, `asu.tsv`)
- **GD-1 (`ID 8`, $N = 811$):** $87.4\%$ sub-threshold in `McMillan17` ($100.0\%$ in `MWPotential2014`); unclipped REML core dispersion $\sigma_{\mathrm{int,REML}} = 1.87^{+0.35}_{-0.28}\,\mathrm{km\,s^{-1}}$ ($N_{\mathrm{eff}} = 28.7 / 41$); zero interior bins survive global BH-FDR at EDR3 depth ($M_{\mathrm{tests}} = 49$, $q_{\mathrm{BH}} \ge 0.584$); zero boundary epaulets around canonical loci $\phi_1 \approx -40^\circ, -20^\circ$ ($p_{\mathrm{over}} \ge 0.369$, combined $p_{\mathrm{comb}} \ge 0.373$).
- **Palomar 5 (`ID 19`, $N = 48$):** $91.7\%$ sub-threshold in `McMillan17` ($100.0\%$ in `MWPotential2014`, median $\vert{}z\vert{} = 15.33\,\mathrm{kpc}$); unclipped REML core dispersion $\sigma_{\mathrm{int,REML}} = 2.88^{+0.74}_{-0.55}\,\mathrm{km\,s^{-1}}$ ($N_{\mathrm{eff}} = 16.3 / 20$).

### 2. Complete-Catalog 32-Stream Partition (`McMillan17` Primary)
- **10 Blind Forecast Targets** ($r_{\mathrm{3D,crit}} \in [12.46, 14.00]\,\mathrm{kpc}$): **9 bar-free orbits** (`Stream_04`, `Stream_05`, `Gjöll`, `Slidr`, `Sylgr`, `Ylgr`, `Stream_14`, `Fjörm`, `Phlegethon`) + **1 bar-perturbed orbit** (`Hríd`, $r_{\mathrm{peri}} = 0.7\,\mathrm{kpc}$).
- **3 Internal Negative Controls** ($a > a_0$ everywhere): `Stream_16` (Fimbulthul/$\omega$ Cen, $[1.81, 7.38]\,\mathrm{kpc}$), `Stream_26` (NGC 6397, $[2.45, 6.41]\,\mathrm{kpc}$), and `Stream_24` (M 92, $[0.73, 11.54]\,\mathrm{kpc}$, inner-bar flagged).
- **Remaining 19 Streams:** 2 always sub-threshold (`GD-1`, `Stream_10`), 1 calibration crossing (`Palomar 5`), 1 *a priori* duplicate (`NGC 3201` $\to$ `Gjöll`), and 15 failing uniform $\phi_1$-RANSAC 6D coherence (`NO_COHERENT_6D`).

### 3. Exact Poisson-Binomial Falsifiability (Primary Bar-Free Sample, $N = 9$, $\pm 10\%$ Onset Window)

| Survey Horizon | Multiplicity $M$ | Mean $\bar{p}_i$ | $k_{3\sigma}$ | $p(k \ge 8/9)$ | $p(k = 9/9)$ | One-Sided $Z(9/9)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaia DR4 ($r_{\max} = 25\,\mathrm{kpc}$)** | 1 | 0.1798 | $7/9$ | $5.96 \times 10^{-6}$ | $1.29 \times 10^{-7}$ | **$5.15\sigma$** |
| **Gaia DR4 ($r_{\max} = 25\,\mathrm{kpc}$)** | 2 | 0.3232 | $8/9$ | $6.07 \times 10^{-4}$ | $2.80 \times 10^{-5}$ | **$4.03\sigma$** |
| **Gaia DR4 ($r_{\max} = 25\,\mathrm{kpc}$)** | 3 | 0.4387 | $9/9$ | $6.43 \times 10^{-3}$ | $4.75 \times 10^{-4}$ | **$3.31\sigma$** |
| **LSST Full Orbit** | 1 | 0.1251 | $6/9$ | $1.20 \times 10^{-7}$ ($5.17\sigma$) | $1.23 \times 10^{-9}$ | **$5.96\sigma$** |
| **LSST Full Orbit** | 2 | 0.2270 | $7/9$ | $1.64 \times 10^{-5}$ | $3.47 \times 10^{-7}$ | **$4.96\sigma$** |
| **LSST Full Orbit** | 3 | 0.3115 | $8/9$ | $2.31 \times 10^{-4}$ | $7.56 \times 10^{-6}$ | **$4.33\sigma$** |

### 4. Out-of-Sample Stress Test (Gaia DR3 Atlas, $N = 24{,}540$)
- Exact Gaia source-ID cross-match ($1{,}367$ stars) independently confirms the `Gjöll`/`NGC 3201` merge (`ID24 = 34`), the disappearance of `ID21 = 7`, and coherent track stability across all 10 blind targets and 3 negative controls.
- Expanding GD-1 to $N = 1{,}468$ stars (`ID24 = 53`) yields zero epaulets across all bracketing bins around $-40^\circ$ and $-20^\circ$ ($p_{\mathrm{over}} \in [0.6363, 0.9998]$).
- Unclipped REML core dispersions in DR3 remain cold: **GD-1** $\sigma_{\mathrm{int,REML}} = 2.58^{+0.33}_{-0.29}\,\mathrm{km\,s^{-1}}$ ($N_{\mathrm{HP}} = 65$) and **Palomar 5** $\sigma_{\mathrm{int,REML}} = 0.76^{+0.18}_{-0.14}\,\mathrm{km\,s^{-1}}$ ($N_{\mathrm{HP}} = 58$, separated from a $7.8\,\mathrm{km\,s^{-1}}$ envelope).

---

## Closed Pre-DR4 Validation Protocol

Locked prior to Gaia DR4 release to eliminate *a posteriori* freedom:
1. **Selection-Function Correction:** Longitudinal star counts must be corrected by the official Gaia DR4 photometric/astrometric selection function prior to binning.
2. **Objective Gap Detection:** Uniform $2.0^\circ$ bins in intrinsic $(\phi_1, \phi_2)$ passing the exact two-sample Conditional Binomial test after Benjamini–Hochberg control ($q_{\mathrm{BH}} < 0.05$), excluding footprint edges.
3. **Binary Spatial Hit & Multiplicity:** Hit $= 1$ iff $\vert{}r_{\mathrm{3D,gap}} - r_{\mathrm{3D,crit}, i}\vert{} \le 0.10\,r_{\mathrm{3D,crit}, i}$ in `McMillan17` (with parallel `MWPotential2014` and auxiliary DR4 acceleration-space $\vert{}\nabla\Phi_{\mathrm{DR4}}\vert{}/a_0 \in [0.80, 1.20]$ reporting); any observed $M_i > 1$ enters $p_{i, M_i}$ obligatorily.
4. **Joint Morphological & Kinematic Confirmation:** Zero significant flanking epaulets ($p_{\mathrm{over}} \ge 0.05$, evaluated outside the full contiguous underdensity width for wide $\ge 4^\circ$ gaps) and differential core dispersion $\Delta\sigma_{\mathrm{core}} = \sigma_{\mathrm{edge}} - \sigma_{\mathrm{cont}}$ consistent with zero within $2\sigma$ via unclipped 2-Gaussian mixture + REML.

---

## Reproducibility & Execution Order

### Dependencies
- Python 3.10+
- `numpy`, `pandas`, `scipy`, `matplotlib`, `astropy`, `galpy`

```bash
pip install numpy pandas scipy matplotlib astropy galpy
```

### Running the Full Pipeline
Place `asu.tsv` and `apjad382dt1_mrt.txt` in the working directory and run scripts `1` through `7` in order (note that **Script 6 reads `table2_3d_forecasts.csv` generated by Script 3**):

```bash
python 1_potential_boundary_fig1.py
python 2_gd1_density_phi1_fig2.py
python 3_orbit_forecasts_table2_fig3.py
python 4_kinematics_mixture_fig4.py
python 5_epaulet_morphology_fig5.py
python 6_poisson_binomial_table3_fig6.py
python 7_dr3_stress_test_ibata2024.py
```

> **Runtime Note:** Scripts `1`, `2`, `4`, `5`, `6`, and `7` execute in a few seconds each. Script `3` (`3_orbit_forecasts_table2_fig3.py`) integrates all coherent 6D orbits over $\pm 2.5\,\mathrm{Gyr}$ in the `galpy` `McMillan17` (`SCFPotential`) field alongside `MWPotential2014`, requiring ~45–70 minutes on a single CPU core; all pre-computed CSV outputs are included in this release for immediate inspection and execution of Script `6`.

---

## Data & Software Attribution

- **Gaia EDR3 STREAMFINDER Catalog:** Ibata, R., Malhan, K., Martin, N., et al. 2021, *ApJ*, 914, 123
- **Gaia DR3 STREAMFINDER Atlas:** Ibata, R., Malhan, K., Tenachi, W., et al. 2024, *ApJ*, 967, 89
- **Galactic Potentials & Orbital Integration:** McMillan, P. J. 2017, *MNRAS*, 465, 76; Bovy, J. 2015, *ApJS*, 216, 29 (`galpy`)
