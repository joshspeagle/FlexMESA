# Architecture, Automatic Differentiation & Numerical Solvers

Evaluating stellar structure and evolution models requires coupling shell-local microphysics (equations of state, opacities, and nuclear reaction networks evaluated across thousands of radial shells) with global multi-zone linear algebra (block-tridiagonal Henyey matrix factorizations and stiff time integrators). Traditional Fortran stellar evolution codes face two structural bottlenecks when applied to parallel ensembles and numerical reproducibility:

1. **Redundant Tangent Propagation Inside Iterative Microphysics**: Propagating a fixed 33-component to 70-component stellar derivative vector through every intermediate bracket search and Newton-Raphson iteration of an internal microphysics solver multiplies arithmetic cost because only 2 to 6 local thermodynamic variables vary inside that root-finder.
2. **Global State and Non-Portable Table Caches**: Mutable Fortran module variables, untyped namelists, and compiler-specific unformatted binary caches complicate multi-core thread-safe execution and static verification.

`SPYRES` addresses these bottlenecks with a canonical **Safe Rust** engine (`crates/`, enforcing `#![forbid(unsafe_code)]` across all crates except the sole vendored `crlibm` FFI wrapper `spyres-crlibm-sys`) exposed to **Python** via zero-copy **`PyO3`** bindings (`spyres._rust`), paired with stack-allocated forward-mode dual numbers (`DualOrder1<N>`) and deterministic binary data tables.

---

## 1. Crate & Front-End Architecture

```mermaid
flowchart TD
    subgraph UserAPI["Python & Rust Interfaces"]
        PyCall["Python / NumPy Front End (spyres)"]
        RustCall["Native Rust Workspace Crates (crates/spyres-*)"]
    end

    subgraph Infra["Core Infrastructure & Data"]
        Utils["utils / schema / data / testing / auto_diff"]
        Mmap["Zero-Copy .safetensors mmap + SHA-256"]
        Rayon["Persistent rayon Thread Pool"]
    end

    subgraph Micro["Shell-Local Microphysics"]
        RustMicro["Safe Rust Monomorphized Kernels (f64 + DualOrder1<N>)"]
    end

    subgraph Solvers["Coupled Linear & Stiff Solvers (mtx, num, net)"]
        RustMtx["Safe Rust Block-Thomas & Hirshman bcyclic"]
    end

    PyCall -->|"Zero-copy PyO3 (spyres._rust)"| Infra
    PyCall -->|"backend='rust' / NumPy default"| RustMicro
    PyCall -->|"method='thomas' | 'bcyclic'"| RustMtx
    RustCall --> Infra
    RustCall --> RustMicro
    RustCall --> RustMtx
```

### Canonical Safe Rust Infrastructure (`schema`, `data`, `testing`, `utils`, `auto_diff`)
Modules that manage configuration schemas (`spyres.schema`), binary table caching and cryptographic verification (`spyres.data`), test output parsing (`spyres.testing`), string tokenizers and bounded worker pools (`spyres.utils`), and forward-mode hyperdual numbers (`spyres.auto_diff`) live in Safe Rust (`#![forbid(unsafe_code)]` across all workspace crates except `spyres-crlibm-sys`), with Python accessing them through the compiled `spyres._rust` (`PyO3`) extension.

### Shell-Local Microphysics, Solvers & Evolution (`crates/spyres-*`)
Microphysics, interpolation, linear solvers, and 1D evolution engines (`star`, `binary`, `astero`) execute on CPU inside Safe Rust (`backend="rust"`), parallelized across radial shells via a persistent `rayon` worker pool and exposed zero-copy through `rust-numpy` arrays. See [Numerics Modes & CPU Backends](../guides/backends-and-performance.md) for `"strict"` vs. `"fast"` numerics modes and thread-pool configuration.

---

## 2. Forward-Mode Dual & Hyperdual Automatic Differentiation (`spyres.auto_diff`)

Upstream MESA's `auto_diff` module uses preprocessor templates to generate fixed-size first- and higher-order forward-mode automatic differentiation types (`auto_diff_real_star_order1` with 33 fixed slots). `SPYRES` replaces preprocessor templates with stack-allocated generic algebraic types in `crates/spyres-autodiff` and Python bindings in `spyres.auto_diff`:

1. **Const-Generic First-Order Dual Numbers (`DualOrder1<N>`)**:
   For a scalar value $v \in \mathbb{R}$ and an $N$-component tangent vector $\nabla v \in \mathbb{R}^N$, any smooth unary function $\phi$ propagates derivatives via the chain rule:

   $$u = (v, \nabla v) \in \mathbb{R} \times \mathbb{R}^N, \qquad \phi(u) = \left(\phi(v),\, \phi'(v)\,\nabla v\right).$$

   Because `N` is parameterized via Rust const generics (`DualOrder1<1>` for 1D splines and scalar root-finders, `DualOrder1<4>` for thermal neutrinos, `DualOrder1<6>` and `DualOrder1<12>` for convective mixing, and `StarAdOrder1` for 3-shell stellar stencils), each routine propagates only its active local independent variables rather than a 33-element stellar tangent vector.

   The formula above gives the mathematical result. The rounding follows upstream: each operation evaluates the expression of the MESA routine of the same name (`auto_diff/private/auto_diff_real_star_order1_module.f90` and its siblings), in the same order. Upstream's two- and four-variable types factor common terms before multiplying by the tangent and the other types do not, so `DualOrder1<2>` and `DualOrder1<4>` use the factored form and every other `N` the left-to-right form. `log10` of a dual is `log(x)` times `1/ln(10)`, as upstream computes it, and `safe_sqrt`, `safe_log` and `safe_log10` guard the value only.
2. **Second-Order Dual Numbers (`AutoDiffReal2VarOrder2` / `DualOrder2`)**:
   Propagates the exact value $f$, gradient $(\partial_x f, \partial_y f)$, and symmetric Hessian $(\partial_{xx} f, \partial_{xy} f, \partial_{yy} f)$ in a single forward pass for 2D thermodynamic and opacity tables parameterized by $(\log_{10} T, \log_{10}\rho)$.
3. **Third-Order Two-Variable Hyperdual Numbers (`AutoDiffReal2VarOrder3` / `Hyperdual3`)**:
   Propagates all 10 partial derivatives up to third order ($\partial_\rho^{a} \partial_T^{b} F$ for $0 \le a + b \le 3$) of the specific Helmholtz free energy $F(\rho, T)$ in a single forward pass. Because pressure $P_{\mathrm{gas}} \propto \partial_\rho F$, entropy $s = -\partial_T F$, and specific heats/adiabatic indices ($c_V, c_P, \chi_\rho, \chi_T, \Gamma_1, \Gamma_3, \nabla_{\mathrm{ad}}$) depend on second derivatives of $F$, third-order hyperdual numbers yield exact first derivatives of all thermodynamic quantities ($\partial c_V / \partial T$, $\partial \Gamma_1 / \partial \rho$) with zero finite-difference truncation error.

   Both higher-order types evaluate each operation with the expression of the MESA routine of the same name. Those expressions are generated from `auto_diff/private/auto_diff_real_2var_order2_module.f90` and `_order3_module.f90` by `scripts/autodiff/translate_mesa_dual.py`, which keeps upstream's temporaries and order of operations.

---

## 3. Monotonic 1D & Bicubic 2D Spline Interpolation (`interp_1d`, `interp_2d`)

### 4.1 1D Piecewise Cubic Splines (`spyres.interp_1d`)
Given strictly monotonic knots $x_0 < x_1 < \dots < x_{n-1}$ and node values $y_i$, `interp_1d` stores 4 cubic coefficients per interval $i$ in C-contiguous shape `(n, 4)` such that for $\Delta x = x - x_i$:

$$P_i(x) = f_{i,0} + \Delta x \left(f_{i,1} + \Delta x \left(f_{i,2} + \Delta x\, f_{i,3}\right)\right), \qquad P_i'(x) = f_{i,1} + \Delta x \left(2 f_{i,2} + 3 \Delta x\, f_{i,3}\right).$$

Three slope-reconstruction stencils are provided in Safe Rust (`spyres._rust`) and Python:

- **Steffen (1990) Monotonic Cubic (`interp_pm`)**: Enforces strict piecewise monotonicity because it clamps node slopes $s_i$ to $\operatorname{sign}(d_{i-1/2}) \min(|d_{i-1/2}|, |d_{i+1/2}|, 0.5 |\tilde{s}_i|)$ whenever adjacent secants $d_{i-1/2}, d_{i+1/2}$ agree in sign, and sets $s_i = 0$ at local extrema. Monotonic clamping is required when interpolating sharp nuclear composition fronts during adaptive remeshing so that mass fractions never overshoot into unphysical negative values.
- **Quartic / Lagrange 4-Point Slope Stencils (`interp_m3a`, `interp_m3b`, `interp_m3q`)**: Reconstruct fourth-order interior slopes from a 4-point stencil with optional monotonicity limiting.
- **Conservative Cell-Average Reconstruction (`integrate_values`)**: Reconstructs point values from piecewise-integrated shell averages while preserving total mass and energy integrals.

### 4.2 2D Bicubic Hermite Splines (`spyres.interp_2d`)
For rectangular thermodynamic and opacity tables $(x_i, y_j)$ of size $(N_x, N_y)$ (such as $\log_{10}\rho$ vs. $\log_{10}T$ in `eos` and `kap`), `interp_mkbicub_db` solves tridiagonal spline systems along rows and columns to precompute $f$, $f_{xx}$, $f_{yy}$, and $f_{xxyy}$ at each grid node in shape `(nx, ny, 4, 4)`. `interp_evbicub_db` and the pre-validated fast path `interp_evbicub_prevalidated_db` evaluate the 6-tuple $(f, f_x, f_y, f_{xx}, f_{yy}, f_{xy})$ in $\mathcal{O}(\log N_x + \log N_y)$ time.

![1D monotonic vs. quartic step interpolation and 2D bicubic spline convergence](../assets/figures/interp_stencil_accuracy.png)

*Figure 1: The left panel compares Steffen (1990) piecewise monotonic cubic interpolation (`interp_pm`, blue solid curve) against unconstrained 4-point quartic-slope interpolation (`interp_m3b`, orange dash-dotted curve) across a sharp helium mass-fraction step at $m/M_\star = 0.45$, demonstrating how `interp_pm` eliminates Gibbs-type overshoots outside $[0, 1]$. The right panel shows the fourth-order $\mathcal{O}(h^4)$ function error and third-order $\mathcal{O}(h^3)$ gradient convergence of the 2D bicubic Hermite spline (`interp_evbicub_db`) on $f(x, y) = \sin(x)\cos(y)$ across grid resolutions $N \in \{16, 32, 64, 128\}$.*

!!! important "Upstream Fortran Precision Note (`bicub_db.f`)"
    In upstream Fortran MESA's `interp_2d/private/bicub_db.f`, the subroutine `fvbicub_db` omits `implicit none`, leaving its local Hermite basis variables (`xp`, `yp`, `cx`, `cy`, `hx2`, `hy2`, `z36th`) implicitly typed as 32-bit `REAL` (`f32`), differing from IEEE-754 `f64` by $\sim 7 \times 10^{-9}$. In Safe Rust, `"strict"` mode reproduces `fvbicub_db`'s implicit-`f32` basis scalars bit-for-bit against MESA `26.4.1`, whereas `"fast"` mode evaluates the Hermite basis in pure `f64` (`crates/spyres-interp2d/src/bicub_eval.rs`).

---

## 4. Block-Tridiagonal Henyey Solvers & Stiff Integrators (`mtx`, `num`)

### 4.1 Block-Tridiagonal Linear Solvers (`spyres.mtx`)
A 1D stellar evolution Newton step with $N_{\mathrm{zones}}$ radial shells and $N_{\mathrm{var}}$ structure plus composition equations per shell produces a coupled block-tridiagonal linear system:

$$L_k x_{k-1} + D_k x_k + U_k x_{k+1} = b_k, \qquad k \in \{0, \dots, N_{\mathrm{zones}} - 1\}, \quad L_0 = U_{N_{\mathrm{zones}}-1} = 0.$$

`SPYRES` provides two exact `float64` CPU solvers in Safe Rust:

1. **Sequential Block-Thomas (`method="thomas"`)**: Forward Gaussian elimination with partial pivoting on each $N_{\mathrm{var}} \times N_{\mathrm{var}}$ diagonal pivot block followed by backward substitution.
2. **Hirshman et al. (2010) Odd-Even Block Cyclic Reduction (`method="bcyclic"`)**: Parallelizes a single block-tridiagonal solve across `rayon` worker threads by normalizing odd multiples $j = (2m + 1)2^s$ in parallel and applying Schur-complement updates to even multiples $k = 2m \cdot 2^s$ across $\lceil \log_2 N_{\mathrm{zones}} \rceil$ levels.

### 4.2 Root-Finding, Optimization & Stiff ODE Integrators (`spyres.num`)
`spyres.num` (`crates/spyres-num`) implements MESA's scalar root-finders (`safe_root_with_brackets`, `safe_root_with_guess`, `safe_root_without_brackets`, `brent_safe_zero`, `eval_brent_safe_zero`, `find0`, `find0_quadratic`, `find_max_quadratic`), Nelder-Mead (`nm_simplex`) and Brent (`brent_local_min`, `brent_global_min`) optimizers, adaptive Simpson's 3/8 quadrature (`integrate`) and Ridders extrapolation differentiation (`dfridr`), explicit Runge-Kutta (`rk2`, `rk4`, `dopri5`, `dop853`), and stiff L-stable Rosenbrock (`rosenbrock_dense`, `rosenbrock_banded` across `RosenbrockVariant` `Ros2`, `Rose2`, `Ros3p`, `Ros3pl`, `Rodas3`, `Rodas4`, `Rodasp`) and damped Newton (`newton_solve_dense`, `newton_solve_banded`, `newton_solve_block_tridiagonal`) solvers.

---

## 5. Physical Constants, Schemas & Zero-Copy `.safetensors` Tables

- **CODATA / IAU Physical Constants (`spyres.constants` & `crates/spyres-const`)**: Exports IEEE-754 double-precision (`f64`) CGS constants matching `const/public/const_def.f90` (`STANDARD_CGRAV`, `PLANCK_H`, `CLIGHT`, `KERG`, `BOLTZ_SIGMA`, `CRAD`, `AMU`, `ME`, `MP`, `QE`, `MSUN`, `RSUN`, `LSUN`, `SECYER`), precomputed roots and logarithms (`LN10`, `ONE_THIRD`, `SQRT_2_DIV_3`), and the `MixingType` enumeration.
- **Single-Source Strict/Fast Numerics (`spyres.math`, `crates/spyres-math`, `crates/spyres-crlibm-sys`)**: All Rust physics crates route elementary functions and `fma` exclusively through `spyres-math` (enforced by workspace `clippy.toml` `disallowed-methods`). In `"strict"` mode (default), `spyres-math` calls vendored `crlibm 1.0beta4` (`CRMATH 1.2`) without fused multiply-add contraction (`a * b + c`) and in upstream's operation order (`pow2` through `pow8`, `pow_i_`, `pow_r_`, `exp10_`); `"strict"` is the sole mode judged against MESA `26.4.1` across Level 1 (`x86_64`/`aarch64` and `1`/`4`-thread bit-identity), Level 2 (hexadecimal kernel vectors), and Level 3 (uncapped full-history bit-identity across every column, row, part, and non-provenance header scalar plus byte-equal declared artifacts). In `"fast"` mode, the same physics source dispatches to `std` `f64` intrinsics and `mul_add`, validated against `"strict"`.
- **Typed Schemas & Zero-Copy `.safetensors` Data (`spyres.schema`, `spyres.data`, `spyres.testing`)**: `spyres.schema` validates `.defaults` and Fortran namelists; `spyres.data` verifies 64-character `SHA-256` digests (`manifest.toml`) and memory-maps C-contiguous `float64` and `int64` `.safetensors` tables directly into Safe Rust and Python; `spyres.testing` parses upstream `<pkg>/test/test_output` reference files and full trajectories.

=== "Python (Safe Rust CPU)"

    ```python
    import numpy as np
    from spyres import interp_1d, mtx

    # 1. Monotonic 1D Steffen cubic spline evaluation
    x_knots = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    y_knots = np.where(x_knots >= 0.5, 1.0, 0.0)
    coeffs = interp_1d.interp_pm(x_knots, y_knots)
    vals, slopes = interp_1d.interp_values_and_slopes(
        x_knots, coeffs, np.array([0.25, 0.50, 0.75])
    )

    # 2. Compare CPU sequential Thomas and parallel bcyclic block-tridiagonal solves
    rng = np.random.default_rng(0)
    lblk = rng.uniform(-0.1, 0.1, size=(128, 5, 5))
    dblk = np.broadcast_to(4.0 * np.eye(5), (128, 5, 5)).copy()
    ublk = rng.uniform(-0.1, 0.1, size=(128, 5, 5))
    rhs = rng.uniform(-1.0, 1.0, size=(128, 5))

    x_thomas = mtx.solve_block_tridiagonal(lblk, dblk, ublk, rhs, method="thomas")
    x_bcyclic = mtx.solve_block_tridiagonal(lblk, dblk, ublk, rhs, method="bcyclic")
    assert np.allclose(x_thomas, x_bcyclic)
    ```

=== "Safe Rust (`crates/spyres-autodiff`, `crates/spyres-mtx`)"

    ```rust
    use spyres_autodiff::DualOrder1;
    use spyres_mtx::solve_block_tridiag_bcyclic;

    fn main() {
        // Propagate exact first-order directional derivative via DualOrder1<2>
        let x = DualOrder1::<2>::independent(2.0, 0);
        let y = DualOrder1::<2>::independent(3.0, 1);
        let f = (x * y).sin() + x.powi(2);
        println!("f = {:.6}, df/dx = {:.6}, df/dy = {:.6}", f.val, f.d1[0], f.d1[1]);
    }
    ```
