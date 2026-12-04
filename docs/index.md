# SPYRES: Stellar Physics in pYthon and Rust for Evolution Simulations

**SPYRES** (*Stellar Physics in pYthon and Rust for Evolution Simulations*) is a port of MESA release `26.4.1` (Zenodo record `19722306`) to **Safe Rust** (`crates/`, enforcing `#![forbid(unsafe_code)]` across all crates except the sole vendored `crlibm` FFI wrapper `spyres-crlibm-sys`) with a **Python** front end exposed through zero-copy `PyO3` (`spyres._rust`) bindings, checked against stored [Modules for Experiments in Stellar Astrophysics (MESA)](https://docs.mesastar.org) `26.4.1` runs.

Stellar evolution couples microphysical processes in dense plasma interiors (equations of state, radiative and conductive opacities, screened thermonuclear reaction networks, thermal neutrino emission, and turbulent convective mixing) to macroscopic evolutionary tracks across the Hertzsprung-Russell diagram, binary orbital histories, and stellar oscillation spectra. Inside the Rust solver, `SPYRES` evaluates analytical microphysics and structure Jacobians using forward-mode dual numbers (`DualOrder1<N>`) in IEEE-754 double precision (`f64`), while its hardware-independent Rust `"strict"` mode (default) is evaluated against stored MESA `26.4.1` outputs across the three numerical fidelity levels defined in [`notes/SCOPE.md`](https://github.com/joshspeagle/SPYRES/blob/main/notes/SCOPE.md).

<!-- BEGIN GENERATED DASHBOARD SUMMARY -->
!!! info "Development Status Toward MESA `26.4.1` Targets (`v0.1.0`)"
    `SPYRES` is measured against **MESA release `26.4.1`** ([#140](https://github.com/joshspeagle/SPYRES/issues/140)). Current script-generated status: **31.1%** of `star`/`star_data`/`binary`/`astero` upstream lines ported (`1.1%` at `verified` status in `port_manifest.toml`; routine-level evidence is in `notes/audit/routine_table.md`), **106 / 106** end-to-end test-suite cases passing acceptance (`pass`, bit-identical in `notes/audit/case_table.md`; `0` tolerance pass, `0` declared gaps, `0` unmeasured pre-strict, `0` undeclared failures), **82.8%** Rust / **88.3%** Python line coverage, and **36 / 69** `#140` packages closed. See the [Live Progress & Verification Dashboard](benchmarks/progress-dashboard.md) for per-module, per-crate, and per-phase tables.
<!-- END GENERATED DASHBOARD SUMMARY -->

---

## Core Scientific Workflows

### 1. Single & Binary Stellar Evolution
Initialize Zero-Age Main Sequence (`ZAMS`) stars, convective pre-main-sequence (`pre-MS`) polytropes, or upstream MESA `.mod` models in [`spyres.star`](concepts/stellar-structure-and-hydro.md), and run coupled donor-accretor binary evolution in [`spyres.binary`](concepts/binaries.md). See the generated status summary above and the [Port Coverage Map](benchmarks/coverage-map.md) for current MESA `26.4.1` parity and declared gaps.

- **Getting Started**: [5-Minute Quickstart](getting-started/quickstart.md) | [Coming from Fortran MESA](getting-started/coming-from-mesa.md)
- **User Guides**: [Inlists & Models](guides/inlists-and-models.md) | [Custom Physics Hooks](guides/custom-physics-hooks.md) | [Which Instrument for Which Symptom](guides/divergence-and-oracle-instruments.md)
- **Domain Physics**: [Stellar Structure & Hydrodynamics](concepts/stellar-structure-and-hydro.md) | [Convection, Mixing & Rotation](concepts/convection-mixing-rotation.md) | [Interacting Binaries](concepts/binaries.md)

### 2. Microphysics Kernels & Analytical Jacobians
Evaluate the 7-component equation of state ([`spyres.eos`](concepts/eos.md)), radiative and conductive Rosseland mean opacities ([`spyres.kap`](concepts/opacity-and-atmospheres.md)), 5-channel thermal neutrino losses ([`spyres.neu`](concepts/nuclear-and-neutrinos.md)), Mixing-Length Theory and Time-Dependent Convection ([`spyres.turb`](concepts/convection-mixing-rotation.md)), and stiff thermonuclear reaction networks ([`spyres.net`](concepts/nuclear-and-neutrinos.md)) on CPU through Safe Rust (`backend="rust"`) in reproducible `"strict"` or platform `"fast"` numerics modes, alongside analytic thermodynamic and reaction derivatives.

- **User Guides**: [Numerics Modes & CPU Backends](guides/backends-and-performance.md)
- **Background & Numerics**: [Architecture & Solvers](concepts/architecture.md) | [Equations of State](concepts/eos.md) | [Nuclear Networks & Neutrinos](concepts/nuclear-and-neutrinos.md)

### 3. Asteroseismology & Pulsation Modeling
Compute cumulative acoustic transit integrals, asymptotic and solar-scaled global oscillation parameters ($\Delta\nu$, $\nu_{\max}$, $\nu_{\mathrm{ac}}$, and dipole gravity-mode period spacing $\Delta\Pi_1$), base-of-convection-zone and $\mathrm{He\,II}$ acoustic glitch depths, five empirical surface-effect frequency correction laws (`kjeldsen`, `cubic`, `combined`, `power_law`, `sonoi`), and Roxburgh & Vorontsov (2003) 5-point frequency separation ratios ($r_{01}, r_{10}, r_{02}$) in [`spyres.astero`](concepts/asteroseismology.md). Export interior profiles directly to `GYRE`, `FGONG`, and `OSC` formats and generate `matplotlib` diagnostic figures (`42` catalogued `PGSTAR`/`PGBINARY` panel families spanning `123` upstream windows: `31` approximate, `11` partial, `0` absent; see [PGSTAR & PGBINARY Coverage](benchmarks/pgstar-coverage.md)).

- **User Guides**: [Diagnostic Plotting](guides/diagnostic-plotting.md)
- **Domain Physics**: [Asteroseismology & Pulsation](concepts/asteroseismology.md) | [Opacity, Atmospheres & Synthetic Photometry](concepts/opacity-and-atmospheres.md)

---

## Conceptual Overview: How SPYRES Works

```mermaid
flowchart LR
    Step1["1. Configure or Load Model (StarModel, BinarySystem, schema, data)"] --> Step2["2. Evaluate Microphysics Kernels (eos, kap, net, neu, turb, atm)"]
    Step2 --> Step3["3. Solve Coupled Structure & Evolution (Henyey Thomas / bcyclic, H211 dt)"]
    Step3 --> Step4["4. Analyze, Plot & Verify (astero, colors, plotting, harness)"]
```

1. **Configure or Load Model**: Initialize a 1D Lagrangian stellar model (`StarModel.from_zams`, `from_pre_ms`, or `from_mod_file`) or validate Fortran namelists (`&star_job`, `&controls`, `&binary_controls`) against typed schemas (`spyres.schema`) backed by SHA-256 verified, zero-copy `.safetensors` physics tables (`spyres.data`).
2. **Evaluate Microphysics Kernels**: Compute thermodynamic states (`eos`), Rosseland opacities (`kap`), screened reaction rates and networks (`rates`, `net`), thermal neutrino losses (`neu`), and convective transport (`turb`) across radial shells using the Safe Rust CPU engine (`rayon` multi-threading, analytical dual-number derivatives).
3. **Solve Coupled Structure & Evolution**: Assemble the coupled 1D Lagrangian hydrostatic or hydrodynamic residuals and block-tridiagonal Henyey Jacobian, and solve the Newton-Raphson correction step using sequential block-Thomas or Hirshman et al. (2010) parallel odd-even cyclic reduction (`bcyclic`) on CPU.
4. **Analyze, Plot & Verify**: Extract evolutionary tracks (`HistoryRow`), synthetic Kurucz filter magnitudes (`spyres.colors`), pulsation structure files (`to_gyre_str`, `to_fgong_str`), asteroseismic surface corrections (`spyres.astero`), and `matplotlib` diagnostic plots (`spyres.plotting`), or compare trajectories against stored MESA `26.4.1` runs (`spyres harness` / `spyres trace`).

---

## 12-Line Python Quickstart

The self-contained CPU example below loads a $1\,M_\odot$, $Z = 0.02$ Zero-Age Main Sequence star, advances its coupled structure and nuclear burning across 10 evolutionary steps using the parallel `bcyclic` Henyey solver, inspects its central thermodynamic state, and solves one coupled Henyey linear step via `spyres.mtx`:

```python
from spyres import mtx, star

model = star.StarModel.from_zams(initial_mass=1.0, initial_z=0.02)
model.evolve(max_steps=10, use_bcyclic=True)
row = model.history_row()
print(
    f"Age={row.star_age:.2e} yr, log10(L/Lsun)={row.log_l:.4f}, "
    f"log10(Tc)={row.log_center_t:.4f}, X_c={row.center_h1:.6f}"
)
sys_eq = model.eval_equations(include_chem=False)
dx = mtx.solve_block_tridiagonal(
    sys_eq.lblk, sys_eq.dblk, sys_eq.ublk, sys_eq.equ, method="bcyclic"
)
print(
    f"Henyey residual norm = {float((sys_eq.equ**2).sum() ** 0.5):.3e}, step shape = {dx.shape}"
)
```

![Internal convective structure of a 4 Msun ZAMS star and 8-mass ZAMS Hertzsprung-Russell diagram](assets/figures/wave4_star_structure_evolution.png)

*Figure 1: The left panel displays the radiative ($\nabla_{\mathrm{rad}}$, green dashed), adiabatic ($\nabla_{\mathrm{ad}}$, orange dotted), and Mixing-Length Theory temperature gradients ($\nabla_T$, solid blue curve with red comparison markers in the pre-generated plot) across enclosed mass fraction $q = m/M_\star$ for a $4\,M_\odot$, $Z = 0.02$ Zero-Age Main Sequence model, highlighting the shaded convective core where $\nabla_{\mathrm{rad}} > \nabla_{\mathrm{ad}}$. The right panel shows `SPYRES`'s 8-mass $Z = 0.02$ Zero-Age Main Sequence locus ($M_\star \in [0.51, 15.0]\,M_\odot$) in the Hertzsprung-Russell diagram.*

---

## Subpackages by Scientific Domain

| Domain | Subpackage | Rust Crate | Primary Capabilities |
| :--- | :--- | :--- | :--- |
| **Stellar & Binary Evolution** | `spyres.star` | `spyres-star` | 1D Lagrangian hydrostatic/hydrodynamic structure, `ZAMS`/`pre-MS`/`.mod` initialization, coupled Henyey solver, overshooting, winds, diffusion, rotation, HLLC Riemann hydro, `RSP2` pulsation, and `GYRE`/`FGONG`/`OSC` exports |
| | `spyres.binary` | `spyres-binary` | Coupled `Donor + PointMass` and `Donor + Accretor` orbital evolution, Eggleton Roche-lobe geometry, implicit Ritter and Kolb-Ritter RLOF mass transfer, Kerr BH ISCO spin, $\dot{J}_{\mathrm{gr}}$, $\dot{J}_{\mathrm{mb}}$, and Hut tides |
| **Asteroseismology & Observables** | `spyres.astero` | `spyres-astero` | Acoustic transit integrals, $\Delta\nu$, $\nu_{\max}$, $\nu_{\mathrm{ac}}$, $\Delta\Pi_1$, acoustic glitch depths, 5 surface-effect corrections (`kjeldsen`, `cubic`, `combined`, `power_law`, `sonoi`), separation ratios ($r_{01}, r_{10}, r_{02}$), and $\chi^2$ optimizers |
| | `spyres.colors` | `spyres-colors` | Kurucz (2003) 3D cubic Hermite SED synthesis, bolometric corrections, and synthetic Johnson `UBVRIJM` filter photometry in Vega, AB, and ST systems |
| | `spyres.plotting` | Pure Python / `matplotlib` | Publication-styled `matplotlib` replacements for `PGSTAR`: HR, $\log T_c$ vs. $\log\rho_c$, Kippenhahn, propagation, echelle, separation-ratio, and binary evolution figures |
| **Equations of State, Opacity & Atmospheres** | `spyres.eos` | `spyres-eos` | Unified 7-component EOS (`Ideal`, `HELM`, `PC`, `Skye`, `FreeEOS`, `OPAL/SCVH`, `CMS`), $C^2$ polygonal quintic blending, $(\rho, T)$, $(P_{\mathrm{gas}}, T)$, and $(\gamma, e)$ root-finding inversions, and 26-slot thermodynamic state |
| | `spyres.kap` | `spyres-kap` | Fixed-metal (Type 1), C/O-enhanced (Type 2), and low-$T$ molecular radiative opacities, Poutanen (2017) Compton scattering, and Potekhin/Blouin degenerate electron conduction |
| | `spyres.atm` | `spyres-atm` | Grey $T(\tau)$ relations (Eddington, solar Hopf, Krishna-Swamy, Trampedach, Ball), Guillot (2010) irradiated atmospheres, and 7 tabulated photosphere/white-dwarf boundary tables |
| | `spyres.ionization` | `spyres-ionization` | 2D bicubic $\mathrm{Fe}^{56}$ charge in $\mathrm{He}^4$, 4D $(X, Z, \log_{10} Q, \log_{10} T)$ partial ionization tables, and Paquette/Dupuis continuum depression |
| **Nuclear Physics, Neutrinos & Convection** | `spyres.chem` | `spyres-chem` | 347 built-in reference nuclides (plus full `isotopes.data` parser), 286 solar isotopes, 10 solar abundance scales (`AG89` through `AAG21`), composition moments ($\bar{A}, \bar{Z}, Y_e$), and reaction $Q$-values |
| | `spyres.rates` | `spyres-rates` | 316 built-in REACLIB thermonuclear rates, detailed-balance reverse rates, Salpeter/Chugunov/extended plasma screening, and weak/electron-capture tables (`LMP`, `Oda`, `FFN`, `Suzuki`) |
| | `spyres.net` | `spyres-net` | Arbitrary nuclear reaction networks (`basic.net`, `approx21.net`, `cno_extras.net`), dual-number analytical Jacobians, and stiff `RODAS4`/Bader-Deuflhard 1-zone burners |
| | `spyres.neu` | `spyres-neu` | Itoh et al. (1996) 5-channel thermal neutrino losses (`pair`, `plas`, `phot`, `brem`, `reco`) with exact $(T, \rho, \bar{A}, \bar{Z})$ Jacobians |
| | `spyres.turb` | `spyres-turb` | Local Mixing-Length Theory (`Cox`, `Henyey`, `ML1`, `ML2`, `Mihalas`), Kuhfuss (1986) Time-Dependent Convection (`TDC`) with analytic sensitivities, semiconvection, and thermohaline mixing |
| **Linear Solvers, Splines & Autodiff** | `spyres.mtx` | `spyres-mtx` | Dense, banded, CSR sparse, sequential block-Thomas, and parallel Hirshman `bcyclic` block-tridiagonal solvers on CPU |
| | `spyres.num` | `spyres-num` | Bracketed/unbracketed scalar root-finders, Brent/Nelder-Mead optimizers, adaptive Simpson quadrature, explicit Runge-Kutta, and stiff L-stable Rosenbrock and damped Newton solvers |
| | `spyres.interp_1d`, `spyres.interp_2d` | `spyres-interp1d`, `spyres-interp2d` | 1D Steffen (1990) monotonic (`interp_pm`) and quartic-slope (`m3a`, `m3b`, `m3q`) piecewise cubics, conservative cell-average remapping, and 2D bicubic Hermite and Akima splines |
| | `spyres.auto_diff` | `spyres-autodiff` | Const-generic first-order (`DualOrder1<N>`) and multi-variable second/third-order hyperdual numbers (`AutoDiffReal2VarOrder2`, `AutoDiffReal2VarOrder3`) in Safe Rust and Python |
| **Configuration, Data & Verification** | `spyres.constants`, `spyres.math`, `spyres.utils` | `spyres-const`, `spyres-crlibm-sys`, `spyres-math`, `spyres-utils` | CODATA/IAU CGS physical constants, `strict` (`crlibm` `CRMATH`) and `fast` (`std` `f64`) elementary math intrinsics, string tokenizers, and persistent `rayon` worker pools |
| | `spyres.schema`, `spyres.data`, `spyres.testing` | `spyres-schema`, `spyres-data`, `spyres-testing` | Typed `.defaults` and Fortran `inlist` namelist parsers/validators, SHA-256 verified zero-copy `.safetensors` table loaders, and upstream `<pkg>/test/test_output` reference comparators |

---

## Citing SPYRES and MESA

`SPYRES` is distributed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**, because its scope includes ports of GPL-3.0 code bundled with MESA (GYRE and ForUM). Its physical formulations, numerical algorithms, reference test cases, and converted microphysical data tables derive from the upstream [MESA (Modules for Experiments in Stellar Astrophysics)](https://github.com/MESAHub/mesa) project. Any scientific publication using `SPYRES` should cite both the `SPYRES` software repository and the six MESA instrument papers:

1. **MESA I**: Paxton, B., Bildsten, L., Dotter, A., Herwig, F., Lesaffre, P., & Timmes, F. (2011), *"Modules for Experiments in Stellar Astrophysics (MESA)"*, ApJS, 192, 3, [doi:10.1088/0067-0049/192/1/3](https://doi.org/10.1088/0067-0049/192/1/3).
2. **MESA II**: Paxton, B., Cantiello, M., Arras, P., et al. (2013), *"Modules for Experiments in Stellar Astrophysics (MESA): Planets, Oscillations, Rotation, and Massive Stars"*, ApJS, 208, 4, [doi:10.1088/0067-0049/208/1/4](https://doi.org/10.1088/0067-0049/208/1/4).
3. **MESA III**: Paxton, B., Marchant, P., Schwab, J., et al. (2015), *"Modules for Experiments in Stellar Astrophysics (MESA): Binaries, Pulsations, and Explosions"*, ApJS, 220, 15, [doi:10.1088/0067-0049/220/1/15](https://doi.org/10.1088/0067-0049/220/1/15).
4. **MESA IV**: Paxton, B., Schwab, J., Bauer, E. B., et al. (2018), *"Modules for Experiments in Stellar Astrophysics (MESA): Convective Boundaries, Element Diffusion, and Massive Star Explosions"*, ApJS, 234, 34, [doi:10.3847/1538-4365/aaa5a8](https://doi.org/10.3847/1538-4365/aaa5a8).
5. **MESA V**: Paxton, B., Smolec, R., Schwab, J., et al. (2019), *"Modules for Experiments in Stellar Astrophysics (MESA): Pulsating Variable Stars, Rotation, Convective Boundaries, and Energy Conservation"*, ApJS, 243, 10, [doi:10.3847/1538-4365/ab2241](https://doi.org/10.3847/1538-4365/ab2241).
6. **MESA VI**: Jermyn, A. S., Bauer, E. B., Schwab, J., et al. (2023), *"Modules for Experiments in Stellar Astrophysics (MESA): Time-dependent Convection, Energy Conservation, Automatic Differentiation, and Infrastructure"*, ApJS, 265, 15, [doi:10.3847/1538-4365/acae8d](https://doi.org/10.3847/1538-4365/acae8d).
