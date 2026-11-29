# `ierr` After the `other_eos_results` Hook in `star/other_physics_hooks`

`star/test_suite/other_physics_hooks` sets
`s% eos_rq% use_other_eos_results = .true.` and points the hook at
`my_other_eos_results` (`src/run_star_extras.f90:65-66`). That routine
declares `integer, intent(out) :: ierr` and never assigns it
(`src/run_star_extras.f90:275-305`). MESA calls it from
`Get_eosDT_Results` (`eos/private/eosdt_eval.f90:256-261`), only after
`if (ierr /= 0) return` (`:254`), so the caller's `ierr` holds `0` when
the hook is entered. This directory holds a measurement of the value
`ierr` holds immediately after the hook returns, over every call of a full
run of the case on MESA `26.4.1`.

## Result

| Quantity | Value |
| :--- | ---: |
| Hook calls in the run | 3,493,905 |
| Calls after which `ierr /= 0` | 0 |
| History models (run vs stored reference) | 156 vs 156 |
| Reference history cells compared (156 rows x 23 columns) | 3,588 |
| Cells that differ | 0 |
| Termination | `xa_central_lower_limit` (upstream's own) |
| `rn` wall time (`OMP_NUM_THREADS=2`) | 104 s |

On this build, `ierr` is `0` after every call: the hook leaves the
caller's `ierr` (passed by reference, already `0`) unchanged. The case
compiles `run_star_extras.f90` with the SDK flags, which include
`-finit-real=snan` but no `-finit-integer`, so nothing writes to the
`intent(out)` integer on entry.

## Files

| File | Role |
| :--- | :--- |
| `eos_ierr_tap.patch` | Unified diff against MESA `26.4.1` `eos/private/eosdt_eval.f90` and `eos/public/eos_lib.f90`. |
| `apply_tap.py` | Applies the same edits by exact string replacement (each anchor must match once). |
| `other_physics_hooks_eos_ierr_tap_mesa_26_4_1.txt` | Tap output of the run. |
| `compare_history.py` | Compares the run's `LOGS/history.data` with the stored reference, column by name, exact text. |
| `history_comparison.txt` | Its output for this run. |

## The tap

Right after the hook call, inside `if (rq% use_other_eos_results)`, an
`!$omp critical` section increments a module-level call counter and, if
`ierr /= 0`, increments a second counter and writes the first 50 such calls
(call index and `ierr`) as `NONZERO call=<n> ierr=<v>` lines. `eos_shutdown`
(called through `starlib_shutdown` at the end of `run_star`) writes one
`SUMMARY calls=<n> nonzero=<m>` line. The output goes to `eos_ierr_tap.txt`
in the case's working directory. The tap only reads `ierr`; it changes no
expression, branch or order of arithmetic of MESA. The eos routines do not
know the model number, so `NONZERO` records carry the call index only (none
were written in this run).

## Recipe

1. Build a private overlay of a compiled MESA `26.4.1` tree: real copies of
   `lib/`, `include/` and the source, `make/`, `defaults/` and `other/`
   parts of `eos/`; symbolic links for every other top-level entry and for
   the large `eos/` data, builder, test and plotter entries. The pristine
   tree is not written to (the SHA-256 of its `lib/libeos.a`,
   `eosdt_eval.f90` and `eos_lib.f90` were equal before and after the run).
2. Apply the patch to the overlay (`python apply_tap.py <overlay>/eos`).
3. With the SDK environment sourced and `MESA_DIR` set to the overlay, run
   `./mk && ./export` in `<overlay>/eos`. Only `eosdt_eval.f90`,
   `eospt_eval.f90` and `eos_lib.f90` recompile; `eos_lib.mod` is
   unchanged, so `libstar.a` is not rebuilt. The case's `star` executable,
   built by the runner, links the overlay's `libeos.a`.
4. Run the case with the repository's reference runner
   (`scripts/mesa_reference/run_mesa_case_26_4_1.sh star other_physics_hooks`,
   `MESA_SKIP_OPTIONAL=t`), upstream inlists unmodified, to termination,
   with `OMP_NUM_THREADS=2`.
5. `python compare_history.py benchmarks/history_harness/reference_histories/star/other_physics_hooks.data <case>/LOGS/history.data`.

## Provenance

- MESA `r26.4.1` (`data/version_number`), git tag `26.4.1`.
- MESA SDK `x86_64-linux-26.6.1`, `gfortran 15.2.0`, `CRMATH`.
- `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`; run 2026-11-29.
- Stored reference history
  `benchmarks/history_harness/reference_histories/star/other_physics_hooks.data`,
  SHA-256 `00ee041bf01160cc96b8b0ac2488e21628efc998d7c2520884fc542496ea2d44`
  (its header records `r26.4.1`, `gfortran 15.2.0`, SDK
  `x86_64-linux-26.6.1`, `CRMATH`).
- SHA-256 of the case inputs as run (unmodified upstream files):

| File | SHA-256 |
| :--- | :--- |
| `inlist` | `284e099c62168ecfcb48e791dd25fe46c621ae931ae380dcd68af794ecc26b9c` |
| `inlist_other_physics_hooks_header` | `284e099c62168ecfcb48e791dd25fe46c621ae931ae380dcd68af794ecc26b9c` |
| `inlist_other_physics_hooks` | `cbde1f84426b1b3ee8f0a709de0d1096f1f3278a201d8af5d4352e4bd978a611` |
| `inlist_other_timestep_limit` | `d9e48648b975f6c9f7c541a864e274be1bf795fceef151c6f06ff7e252abc79e` |
| `inlist_other_winds` | `c0e548077932c5297209e88e3179bfa9101f89bae1bdc6469526e662a50b184c` |
| `inlist_overshoot_dbl_exp` | `835f59c0f2f3f83d57d775e7fdf2a96bfda3c65856b83eb3dce5da33e9150be9` |
| `inlist_xtrans_mesh_factor` | `b0c7c9826e7b56d5bd8774729df1a3a60ff3645773d1fc3c100d9d3c52b842f5` |
| `src/run_star_extras.f90` | `6f089d0cbc14e036fff8aeedf25c44d728e7e2ea0659b69a4d026716f055dc8e` |
