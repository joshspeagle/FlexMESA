# MESA 26.4.1 Astero Kjeldsen Surface Correction and Ratio Sigma Oracle

Generates exact IEEE-754 binary64 hex values for MESA `26.4.1` (`astero/private/astero_support.f90`):

- `eval_kjeldsen_kernel`: transcribes `init_obs_data` (`astero_support.f90:655-687`) and `get_one_el_info` (`astero_support.f90:182-215`) on `example_astero` target frequencies (`inlist_astero_search_controls:72-86,326`) with `-1.75` uHz uniform shift, verifying the left-associative evaluation `b*avg_nu_model/avg_nu_obs` (`:209`) and non-zero `a_div_r` (`:211-213`).
- `eval_ratios_kernel`: transcribes `get_frequency_ratios` (`astero_support.f90:393-416`) on `fast_from_file` target frequencies (`inlist_astero_search_controls:62-93`, `l0_first=1`, `l1_first=2`, `n=4`), verifying `sd01`/`sd10`, `sdnu`, and `sigmas_r01`/`sigmas_r10` evaluation order.

Kernels live in `astero_surface_ratios_kernels.f90` (compiled as a separate object) so `gfortran -O2 -ffp-contract=off` preserves the module-call SSE2 operation sequence without compile-time constant folding.

## Regenerate

```bash
MESA_DIR=/path/to/mesa-26.04.1 MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/astero_surface_ratios_oracle run clean
```

Expected output is recorded in `expected.txt`.
