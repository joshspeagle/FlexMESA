# Core Principles & Array Layout

Four design rules govern how `SPYRES` runs, stores stellar shells, and checks numerical results against MESA `26.4.1`.

## 1. Canonical Safe Rust Engine

All physics routines and evolution solvers live inside `crates/spyres-*`. Every crate enforces `#![forbid(unsafe_code)]` except the vendored `crlibm` C wrapper `spyres-crlibm-sys`. Python drives configuration, diagnostics, and plotting over `spyres._rust` without a Fortran compiler or `MESA_DIR` at runtime.

## 2. Strict Bit-Reproducible Mode vs. Fast Mode

One Rust physics source supports two runtime numerics modes:

- **`"strict"` (default)**: Calls vendored `crlibm` matching `CRMATH 1.2`, disables fused multiply-add contraction, and preserves MESA operation order. Only `"strict"` is judged against MESA `26.4.1`.
- **`"fast"`**: Uses standard `f64` math intrinsics and FMA for speed, validated against `"strict"`.

See [Performance & Numerics](../guides/performance-and-numerics.md) to switch modes per call or thread count.

## 3. Radial Indexing and C-Contiguous Array Layout

When porting formulas or `run_star_extras.f90` diagnostics from Fortran MESA, follow two structural rules:

1. **Radial ordering stays surface-to-center**:
   Both codes index outer photosphere first and stellar center last. Fortran starts at `1`, whereas Python and Rust start at `0`:
   - **Surface cell**: `k = 1` in Fortran matches `k = 0` (`arr[0]`) in `SPYRES`.
   - **Central cell**: `k = s% nz` in Fortran matches `k = model.nz - 1` (`arr[-1]`) in `SPYRES`.
   - **Interior face `k`**: separates outer cell `k - 1` from inner cell `k` (`1 <= k <= nz - 1`).
2. **Arrays are row-major (`C`) with zone index first**:
   Fortran stores zone indices last in column-major order. `SPYRES` places zone indices first so each shell stays contiguous in memory.

| Array | Upstream Fortran Shape | SPYRES Shape (`C`-Contiguous) |
| :--- | :--- | :--- |
| Species mass fractions `xa` | `(species, nz)` (`s% xa(j, k)`) | `(nz, species)` (`model.xa[k, j]`) |
| 1D cubic spline coefficients `f` | `(4, n)` (`f(1:4, i)`) | `(n, 4)` (`f[i, 0:4]`) |
| 2D bicubic spline coefficients | `(4, 4, nx, ny)` | `(nx, ny, 4, 4)` |
| Henyey blocks `lblk`, `dblk`, `ublk` | `(nvar, nvar, nz)` | `(nz, nvar, nvar)` (`lblk[0] = 0`, `ublk[nz-1] = 0`) |
| Henyey residual vector `equ` | `(nvar, nz)` | `(nz, nvar)` |

## 4. Loud Errors and Evidence Gating

Unsupported MESA controls, unported physics options, and missing checksummed tables fail loudly by default instead of falling back silently. Every numerical claim, test-case pass, and coverage table tracks directly to executable checks described in [Strict Validation & Harness](../how-it-works/validation.md).
