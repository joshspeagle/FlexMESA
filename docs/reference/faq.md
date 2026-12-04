# Frequently Asked Questions (FAQ) & Troubleshooting

This page answers common questions regarding floating-point precision (`strict` vs. `fast` numerics modes), CPU block-tridiagonal Henyey solvers (`thomas` vs. `bcyclic`), legacy Fortran MESA file compatibility, and CPU thread configuration.

---

## 1. Precision & Numerics Modes

### What is the difference between `"strict"` and `"fast"` numerics modes?

All Rust physics crates call `spyres-math` (`#165`) and support two run-level arithmetic modes built from the same Rust physics source (`spyres.get_numerics_mode()`, `spyres.set_numerics_mode("fast")`, `spyres.numerics_mode_context("fast")`, or `--numerics-mode {strict,fast}`):

- **`"strict"` (Default)**: Calls vendored `crlibm 1.0beta4` (`CRMATH 1.2`) through `spyres-crlibm-sys` without fused multiply-add contraction (`a * b + c`) and preserves upstream operation order. `"strict"` is hardware- and thread-count-independent (`x86_64` and `aarch64`) and is the **only** mode judged against MESA `26.4.1`.
- **`"fast"`**: Uses platform `std` `f64` intrinsics and hardware `mul_add`. `"fast"` is hardware-dependent, is validated exclusively against `"strict"` (`notes/audit/fast_vs_strict.md`), and is never compared against MESA.

---

## 2. Linear Solvers & Analytical Derivatives

### When should I use `method="thomas"` versus `method="bcyclic"` in `spyres.mtx`?

When solving block-tridiagonal linear systems $A x = b$ of shape `(nz, m, m)` on CPU (`mtx.solve_block_tridiagonal`):

- **`method="thomas"`**: Sequential $\mathcal{O}(N_{\mathrm{zones}} m^3)$ Gaussian elimination with partial pivoting, lowest overhead for small grids ($N_{\mathrm{zones}} \lesssim 256$) or single-core runs.
- **`method="bcyclic"`**: Hirshman et al. (2010) parallel odd-even cyclic reduction across the `rayon` thread pool, scaling across multiple CPU cores for typical stellar grids ($N_{\mathrm{zones}} \ge 512$).

```python
import numpy as np
import spyres.mtx as mtx

# Solve a 4-zone, 2x2 block-tridiagonal system on CPU with parallel bcyclic
nz, m = 4, 2
sub = np.zeros((nz, m, m), dtype=np.float64)
diag = np.broadcast_to(np.eye(m, dtype=np.float64) * 2.0, (nz, m, m)).copy()
sup = np.zeros((nz, m, m), dtype=np.float64)
rhs = np.ones((nz, m), dtype=np.float64)

sol = mtx.solve_block_tridiagonal(sub, diag, sup, rhs, method="bcyclic")
print("bcyclic solution norm:", float(np.linalg.norm(sol)))
```

### How does `SPYRES` compute partial derivatives inside microphysics kernels?

Single-zone Safe Rust microphysics kernels propagate exact forward-mode dual and hyperdual derivatives (`DualOrder1<N>`, `AutoDiffReal2VarOrder2`, `AutoDiffReal2VarOrder3`) or analytical Implicit Function Theorem tangents at converged roots (for example `eos_pt_get`). In Kuhfuss (1986) Time-Dependent Convection (`set_tdc`), Safe Rust and Python carry nested dual derivatives (`AutoDiffRealTdc`) through the Newton iteration just as MESA `26.4.1` does.

---

## 3. Fortran MESA Compatibility & Data Tables

### Can I load existing Fortran MESA `.mod` files and `inlist` directories directly?

Yes. `StarModel.from_mod_file("path/to/model.mod")` parses upstream ASCII `.mod` files (converting 1-based Fortran zone indexing and `D` exponents into 0-based C-contiguous `SPYRES` arrays), and `star.parse_inlist_bundle("path/to/inlist")` recursively resolves `read_extra_star_job_inlist*`, `read_extra_controls_inlist*`, and `&pgstar` namelist chains (unrecognized or unsupported control keys fail loudly by default; pass `allow_unsupported_controls=True` only for diagnostic runs). See [Inlists, Models & Data Caches](../guides/inlists-and-models.md) for worked examples.

### Why does zone index `0` correspond to the stellar surface instead of the center?

Upstream Fortran MESA indexes stellar zones from `k = 1` at the outer photosphere (`q(1) = 1.0`) to `k = s% nz` at the stellar center (`q(nz) = dq(nz)`). Preserving the surface-to-center ordering (`k = 0` at the photosphere to `k = nz - 1` at the center) ensures that optical-depth integration ($\tau$ increasing inward from `k = 0`), atmospheric boundary conditions at the first block row (`k = 0`), and `GYRE`/`FGONG` reversal conventions map 1-to-1 with upstream MESA without reversing array strides during FFI calls.

---

## 4. Threading & CPU Environment Variables

### Which environment variables control CPU worker thread pools?

For reproducible multi-core runs or concurrent worker processes, cap Safe Rust `rayon` and BLAS/OpenMP worker threads before launching Python:

```bash
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
```
