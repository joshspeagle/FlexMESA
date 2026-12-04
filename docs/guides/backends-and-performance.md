# User Guide: Numerics Modes & CPU Backends

`SPYRES` executes physics and evolution algorithms in its canonical **Safe Rust** engine (`crates/`), exposed to Python through zero-copy `PyO3` NumPy bindings (`spyres._rust`).

| Mode | Role | Validated against | Device scope |
| :--- | :--- | :--- | :--- |
| **Rust, `"strict"` mode** *(default)* | Bit-identical reference engine across `x86_64` / `aarch64` and `1` / `4` threads (`#165`) | Real MESA `26.4.1` | CPU |
| **Rust, `"fast"` mode** | Same Rust source compiled with hardware `std` math and `mul_add` (`#165`) | Rust `"strict"`, within tolerance | CPU |

Rust `"strict"` mode is the canonical reference mode compared against MESA `26.4.1`.

---

## 1. Numerics Modes: `"strict"` (Default) vs. `"fast"` (`#165`)

Every physics crate calls `spyres-math` and supports two run-level arithmetic modes compiled from the same Rust physics source. Public microphysics routines pass Python floats and C-contiguous `numpy.float64` views zero-copy into `spyres._rust` when called with `backend="rust"` (or default `backend="auto"` on NumPy inputs):

- **`"strict"` (Default)**: Calls vendored `crlibm 1.0beta4` (`CRMATH 1.2`) without fused multiply-add contraction (`a * b + c`) and preserves upstream operation order. `"strict"` produces bit-identical results across `x86_64` and `aarch64` hardware and across `1` and `4` `rayon` threads (Level 1), and is the **only** mode judged against MESA `26.4.1`: bit-identical kernels against exact hexadecimal MESA outputs wherever operation order matches (Level 2), and uncapped full-history bit-identity across every column, row, part, and non-provenance header scalar plus byte-equal declared artifacts (Level 3, with `"tolerance pass"` tracked separately).
- **`"fast"`**: Uses platform `std` `f64` intrinsics and hardware `mul_add`. `"fast"` is hardware-dependent, is validated exclusively against `"strict"` (`notes/audit/fast_vs_strict.md`), and is never compared against MESA. End-to-end per-step phase breakdowns, `"strict"` vs. `"fast"` trajectory comparisons, and multi-star worker-pool scaling curves are reported in [Stellar Evolution Profiling (`#168`)](../benchmarks/evolution-profiling.md).

You can inspect or switch the Rust numerics mode in Python (`spyres.get_numerics_mode()`, `spyres.set_numerics_mode("fast")`, `with spyres.numerics_mode_context("fast"): ...`) or on the CLI (`spyres trace ... --numerics-mode fast`), and the active mode is recorded in every emitted `LOGS/history.data`, `LOGS/profileN.data`, `binary_history.data`, `.mod`, and `.photo` file.

The numerics mode is a process-wide setting, so a process runs in one mode at a time. To compare `"strict"` and `"fast"`, run them sequentially or in separate processes:

```python
import spyres
from spyres import eos

# 1. Default "strict" mode (vendored crlibm, no FMA contraction)
assert spyres.get_numerics_mode() == "strict"
out_strict, _, _ = eos.eval_helm_eos(1.0e7, 1.0e2, 1.3, 1.1, backend="rust")

# 2. Switch transiently to "fast" mode (hardware std intrinsics + FMA)
with spyres.numerics_mode_context("fast"):
    out_fast, _, _ = eos.eval_helm_eos(1.0e7, 1.0e2, 1.3, 1.1, backend="rust")

print(
    f"Rust strict vs fast ln(P_gas) agreement: "
    f"|diff| = {abs(float(out_strict.res[0]) - float(out_fast.res[0])):.2e}"
)
```

---

## 2. Multi-Zone CPU Parallelism (`parallel=True` & `RAYON_NUM_THREADS`)

For multi-zone stellar profiles ($N_{\mathrm{zones}} \sim 10^3\text{ to }10^4$), calling scalar Python functions in a `for` loop incurs per-zone interpreter overhead. All `*_zones` evaluators in `SPYRES` (`eos.eval_helm_eos_zones`, `eos.eval_skye_eos_zones`, `eos.eval_pc_eos_zones`, `kap.kap_get_zones`, `chem.get_composition_info_zones`, `colors.eval_colors_zones`) accept 1D/2D NumPy arrays and a `parallel: bool = True` flag that distributes zones across the persistent Rust `rayon` thread pool with the Python GIL released.

Control CPU thread pools via environment variables prior to starting Python (cap BLAS/OpenMP threads when running concurrent worker processes):

```bash
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
```

```python
import numpy as np
from spyres import eos

nz = 2048
temps = np.geomspace(1.0e5, 5.0e7, nz, dtype=np.float64)
rhos = np.geomspace(1.0e-3, 1.0e3, nz, dtype=np.float64)
abars = np.full(nz, 1.30, dtype=np.float64)
zbars = np.full(nz, 1.10, dtype=np.float64)

# Evaluate all 2,048 radial shells in parallel across the Rust rayon pool
helm_zones = eos.eval_helm_eos_zones(
    temps, rhos, abars, zbars, parallel=True, backend="rust"
)
print(
    f"Evaluated {nz} HELM zones: res shape = {helm_zones.res.shape}, "
    f"surface ln(P_gas) = {helm_zones.res[0, 0]:.4f}, center ln(P_gas) = {helm_zones.res[-1, 0]:.4f}"
)
```

---

## 3. Choosing CPU Block-Tridiagonal Henyey Solvers (`thomas` vs. `bcyclic`)

Inverting the block-tridiagonal Henyey Jacobian ($N_{\mathrm{zones}}$ blocks of size $N_{\mathrm{var}} \times N_{\mathrm{var}}$) is the primary linear-algebra kernel in 1D stellar evolution. `spyres.mtx` and `spyres.star` provide two Safe Rust CPU solvers:

| Solver Option | Entry Point | Complexity / Parallelism | Recommended Use Case |
| :--- | :--- | :--- | :--- |
| **`method="thomas"`** | `mtx.solve_block_tridiagonal(..., method="thomas")` | Sequential $\mathcal{O}(N_{\mathrm{zones}} N_{\mathrm{var}}^3)$ forward/backward sweep | Small grids ($N_{\mathrm{zones}} \lesssim 256$) or single-core runs |
| **`method="bcyclic"`** | `mtx.solve_block_tridiagonal(..., method="bcyclic", parallel=True)` / `model.evolve(..., use_bcyclic=True)` | Hirshman et al. (2010) parallel odd-even cyclic reduction on `rayon` | Default multi-core CPU solver for $N_{\mathrm{zones}} \ge 512$ |

```python
import numpy as np
from spyres import mtx

nz, nb = 128, 5
lblk = np.broadcast_to(-0.25 * np.eye(nb), (nz, nb, nb)).copy()
dblk = np.broadcast_to(2.50 * np.eye(nb), (nz, nb, nb)).copy()
ublk = np.broadcast_to(-0.25 * np.eye(nb), (nz, nb, nb)).copy()
rhs = np.ones((nz, nb), dtype=np.float64)

x_thomas = mtx.solve_block_tridiagonal(lblk, dblk, ublk, rhs, method="thomas")
x_bcyclic = mtx.solve_block_tridiagonal(
    lblk, dblk, ublk, rhs, method="bcyclic", parallel=True
)
print(f"Max |Thomas - bcyclic| = {np.max(np.abs(x_thomas - x_bcyclic)):.2e}")
```
