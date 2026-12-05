# Python, PyO3 & JAX API Reference

`SPYRES` exposes a unified Python and JAX (`float64`) public interface backed by compiled Safe Rust workspace crates (`spyres._rust`, enforcing `#![forbid(unsafe_code)]` across all crates except the sole vendored `crlibm` FFI wrapper `spyres-crlibm-sys`) and XLA-compiled `@jax.jit` array kernels. Importing `spyres` automatically enables 64-bit IEEE-754 double precision in JAX (`jax_enable_x64=True`) so that spline interpolations, thermodynamic partials, nuclear networks, and block-tridiagonal Henyey solves maintain full floating-point precision by default.

Safe Rust crate documentation (`crates/spyres-*`) is built via `cargo doc --workspace --no-deps` and published at `/rustdoc/` in the documentation deployment.

---

## Domain API Reference Map

To keep each reference page fast to load and easy to navigate, the Python and JAX API is organized into eight domain-specific pages:

| Domain Reference Page | Python Subpackages | Primary Classes & Functions |
| :--- | :--- | :--- |
| **[1D Stellar Structure & Evolution](star.md)** | `spyres.star` | `StarModel`, `HenyeySolverReport`, `EvolveStepReport`, `HistoryRow`, `JaxStarState`, `parse_inlist_bundle`, `run_test_suite_case`, standalone atomic diffusion, shellular rotation, HLLC Riemann hydrodynamics, `RSP2` turbulent pulsation *(partial/unverified; `#153`, `#156`, `#158`)*, and `GYRE`/`FGONG`/`OSC` exporters (`GYRE`/`ADIPLS` runtime tracked in `#170`/`#171`) |
| **[Interacting Binaries & Accretors](binary.md)** | `spyres.binary` | `BinarySystem`, `eval_rlobe`, `eval_ritter_mdot_thin`, `eval_kolb_mdot_thick`, Eggleton Roche-lobe geometry, Kerr BH ISCO spin & Eddington accretion, orbital $\dot{J}$, and Hut tidal evolution |
| **[Asteroseismology & Optimization](astero.md)** | `spyres.astero` | Acoustic radius/depth profiles, $\Delta\nu$ and $\nu_{\max}$ scaling relations, $\Delta\Pi_1$ period spacing, He II/BCZ glitch depths, 5 surface corrections (`BG14`, `Kjeldsen2008`, `Sonoi2015`), separation ratios, $\chi^2$, and Nelder-Mead/Powell/grid optimizers |
| **[Equations of State](eos.md)** | `spyres.eos` | 7-component EOS (`Ideal`, `HELM`, `PC`, `Skye`, `FreeEOS`, `OPAL/SCVH`, `CMS`), $C^2$ quintic polygonal blending (`eos_dt_get`), and $(P_{\mathrm{gas}}, T)$ root-finding inversions (`eos_pt_get`) |
| **[Opacity, Atmospheres & Photometry](opacity-atm-colors.md)** | `spyres.kap`, `spyres.atm`, `spyres.colors` | Radiative (`OPAL`/`OP`/`AESOPUS`), conductive, and Compton opacities; Eddington/Krishna-Swamy/irradiated and tabulated model atmospheres; 3D cubic Hermite Kurucz SED synthesis and synthetic filter photometry |
| **[Nuclear Networks, Rates & Neutrinos](nuclear.md)** | `spyres.chem`, `spyres.ionization`, `spyres.neu`, `spyres.rates`, `spyres.net` | 347 built-in reference nuclides and 10 solar abundance scales; partial ionization and $\mathrm{Fe}^{56}$ in $\mathrm{He}^4$ charge states; Itoh 5-channel thermal neutrinos; 316 REACLIB rates and plasma screening; `basic.net`/`approx21.net` RHS, analytical Jacobians, and 1-zone stiff burners |
| **[Foundational Numerics & Convection](numerics.md)** | `spyres.constants`, `spyres.math`, `spyres.utils`, `spyres.auto_diff`, `spyres.interp_1d`, `spyres.interp_2d`, `spyres.mtx`, `spyres.num`, `spyres.turb` | Physical constants; IEEE-754 elementary intrinsics; dual and hyperdual automatic differentiation; 1D/2D monotonic and bicubic splines; dense, banded, `bcyclic`, and `PCR` block-tridiagonal solvers; root finders and Rosenbrock/RK integrators; `MLT`, `TDC`, semiconvection, and thermohaline mixing |
| **[I/O, Schemas, Plotting & Benchmarks](io-plotting-bench.md)** | `spyres.schema`, `spyres.data`, `spyres.testing`, `spyres.plotting`, `spyres.bench` | `.defaults` and `&namelist` parsers; `.safetensors` memory-mapped loaders and `SHA-256` manifest verification; upstream `test_output` reference comparators (`spyres.testing.compare.golden`) and MESA `26.4.1` history harness (`spyres.testing.compare.history_compare`); HR, Kippenhahn, échelle, and binary RLOF plotting; 4-stage benchmark harnesses |


## Python Subpackage Index

- **`_rust`**: Compiled Safe Rust PyO3 extension (`spyres._rust`), the canonical engine behind every Python wrapper.
- **`astero`**: Asteroseismology and optimization ([page](astero.md)).
- **`atm`**: Model atmospheres and T-tau relations ([page](opacity-atm-colors.md)).
- **`auto_diff`**: Forward-mode dual and hyperdual numbers ([page](numerics.md)).
- **`bench`**: Benchmark harnesses ([page](io-plotting-bench.md)).
- **`binary`**: Interacting binaries and accretors ([page](binary.md)).
- **`chem`**: Nuclide catalog, solar abundances and composition moments ([page](nuclear.md)).
- **`colors`**: Synthetic photometry and SED synthesis ([page](opacity-atm-colors.md)).
- **`constants`**: Physical constants ([page](numerics.md)).
- **`data`**: Safetensors loaders and manifest verification ([page](io-plotting-bench.md)).
- **`eos`**: Equations of state ([page](eos.md)).
- **`interp_1d`**: 1D monotonic and piecewise-cubic interpolation ([page](numerics.md)).
- **`interp_2d`**: 2D bicubic and Akima interpolation ([page](numerics.md)).
- **`ionization`**: Partial ionization and effective ionic charges ([page](nuclear.md)).
- **`kap`**: Radiative, conductive and Compton opacities ([page](opacity-atm-colors.md)).
- **`math`**: Run-level numerics modes and elementary intrinsics ([page](numerics.md)).
- **`mtx`**: Dense, banded and block-tridiagonal linear solvers ([page](numerics.md)).
- **`net`**: Nuclear reaction networks and 1-zone burners ([page](nuclear.md)).
- **`neu`**: Thermal neutrino loss rates ([page](nuclear.md)).
- **`num`**: Root finders, quadrature and stiff ODE integrators ([page](numerics.md)).
- **`plotting`**: Stellar and binary plotting ([page](io-plotting-bench.md)).
- **`rates`**: Thermonuclear rates and plasma screening ([page](nuclear.md)).
- **`schema`**: `.defaults` and `&namelist` parsers ([page](io-plotting-bench.md)).
- **`star`**: 1D stellar structure and evolution ([page](star.md)).
- **`testing`**: Reference comparators and the history harness ([page](io-plotting-bench.md)).
- **`turb`**: Turbulent convection and mixing ([page](numerics.md)).
- **`utils`**: Array helpers, finiteness guards and checkpoint codec ([page](numerics.md)).

---

## Top-Level Package Exports (`spyres`)

::: spyres
    options:
      members:
        - enable_float64
        - get_numerics_mode
        - set_numerics_mode
        - numerics_mode_context
        - __version__

---

## Backend Dispatch & Numerics Modes (`spyres._dispatch`)

Functions with both Safe Rust and derived JAX backends accept `backend="auto" | "rust" | "jax"`, while Rust arithmetic defaults to hardware-independent `"strict"` mode (`get_numerics_mode`, `set_numerics_mode`, `numerics_mode_context`). Under `backend="auto"` (the default), `resolve_backend` inspects all scalar, array, and nested tuple/list/dict numeric inputs: calls without JAX leaves route to canonical `spyres._rust`, whereas calls carrying any `jax.Array` or JAX tracer (`jax.grad`, `jax.vmap`, `jax.jit`) route to the derived `float64` JAX kernel (validated against Rust `"strict"` mode, `#166`; see the [Backends, JAX Contract & Custom Gradients guide](../guides/backends-and-performance.md) for per-module AD mode and device caveats).

```python
import jax.numpy as jnp
import numpy as np
import spyres

# NumPy inputs resolve to the zero-copy Safe Rust backend
print("NumPy dispatch:", spyres.resolve_backend("auto", np.array([1.0, 2.0])))

# JAX arrays resolve to the XLA-compiled JAX backend
print("JAX dispatch:  ", spyres.resolve_backend("auto", jnp.array([1.0, 2.0])))
```

::: spyres._dispatch

---

## Command-Line Interface (`spyres.cli`)

The installed `spyres` console script dispatches subcommands such as `spyres data fetch`, `spyres data verify`, `spyres data status`, `spyres data clean-cache`, `spyres trace`, `spyres harness` (`--numerics-mode {strict,fast}`, `--allow-unsupported-controls`), and `spyres --version`.

::: spyres.cli
