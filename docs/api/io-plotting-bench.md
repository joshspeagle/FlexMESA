# I/O, Schemas, Plotting & Benchmarks (`schema`, `data`, `testing`, `plotting`, `bench`)

This reference page documents the configuration schema and Fortran `&namelist` parser (`spyres.schema`), the `.safetensors` memory-mapped data loader and `SHA-256` manifest verifier (`spyres.data`), the upstream `test_output` reference and MESA `26.4.1` trajectory comparators (`spyres.testing`), the publication-styled diagnostic plotting suite (`spyres.plotting`), and the 4-stage benchmark harness (`spyres.bench`).

For hands-on guides, see [Inlists, Models & Data Caches](../guides/inlists-and-models.md), [Diagnostic Plotting](../guides/diagnostic-plotting.md), [Backends & CPU/GPU Performance](../guides/backends-and-performance.md), and [Which Instrument for Which Symptom](../guides/divergence-and-oracle-instruments.md).

---

## Quick Usage Example

```python
from spyres.schema import namelist
from spyres.testing.compare import golden

# Parse an inline Fortran &namelist block into typed NamelistBlock structures
blocks = namelist.parse_namelist_text(
    """
&star_job
  create_pre_main_sequence_model = .false.
/
&controls
  initial_mass = 1.0d0
  initial_z = 0.02d0
  mixing_length_alpha = 2.0d0
/
"""
)
val = golden.parse_fortran_float("1.98840987D+33")
print(
    f"block={blocks[1].name}, {blocks[1].assignments[0].name}={blocks[1].assignments[0].value}, "
    f"parsed float={val:.6e}"
)
```

---

## Declarative `.defaults` & Fortran `inlist` Schemas (`spyres.schema`)

`spyres.schema` parses upstream MESA `<pkg>/defaults/*.defaults` and `*_columns.list` files into typed control registries and validates Fortran `&namelist` (`inlist`) files (including `1.0d0` exponents, `.true.`/`.false.` booleans, array subscripts `xa_central_lower_limit_species(1)`, and recursive `read_extra_*_inlist` chains).

::: spyres.schema.defaults

::: spyres.schema.namelist

---

## `.safetensors` Data Loader, Manifest, Release Bundles & Converters (`spyres.data`)

`spyres.data` validates archive and per-file `SHA-256` checksums against `manifest.toml`, `bundles.toml`, and `bundle_hashes/*.sha256.tsv` (`spyres data fetch`, `spyres data verify`, rejecting unexpected files inside read-only `$SPYRES_DATA_DIR`), isolates versioned runtime-derived caches under `$SPYRES_CACHE_DIR/v1` (`resolve_cache_dir`, `SPYRES_DISABLE_RUNTIME_CACHE`, `spyres data clean-cache`), memory-maps 64-byte-aligned `.safetensors` physics tables directly from the OS page cache, and converts built-in ASCII MESA tables (`lodders03.data`, `isotopes.data`, and `helm_table.dat`) into `.safetensors` (while full-grid `data-v1` binary bundles are built offline via `make data-bundles`).

::: spyres.data.manifest

::: spyres.data.fetch

::: spyres.data.verify

::: spyres.data.cli

::: spyres.data.loader

::: spyres.data.converters

---

## Upstream `test_output` Reference & Trajectory Harness (`spyres.testing`)

`spyres.testing` parses upstream MESA `<pkg>/test/test_output` reference files (including Fortran `1pe24.16` and missing-`E` three-digit exponents like `1.2345-102`), validates the 106-case MESA `26.4.1` trajectory manifest and declared known-gaps registry (`case_manifest.toml`, `known_gaps.toml`), compares `LOGS/history.data` and `binary_history.data` tracks on a shared `float64` coordinate grid, and drives `spyres trace` and `spyres harness` (supporting `--numerics-mode {strict,fast}`, with `--gate` restricted to `strict`, and defaulting to strict rejection of unsupported controls unless `--allow-unsupported-controls` is explicitly given).

::: spyres.testing.compare

::: spyres.testing.harness

::: spyres.testing.dashboard

::: spyres.testing.inventory

::: spyres.testing.probes

::: spyres.testing.compare.golden

::: spyres.testing.harness.case_manifest

Cases whose upstream starting model MESA `26.4.1` itself cannot complete from (`DECISIONS #93`) declare a replacement in `[[cases.regenerated_inputs]]`; the harness stages a copy of the case directory with that model in place and refuses a missing file or a SHA-256 mismatch:

::: spyres.testing.harness.regenerated_inputs

::: spyres.testing.compare.history_types

::: spyres.testing.compare.history_compare

The full-history bit-identity comparator compares parsed IEEE-754 `float64` values across every row, column, and part (`exact_row_match=True` by default, requiring identical row counts and `model_number` ordering with zero extra run files or asymmetric `stage_logs`), and checks every non-ignored MESA header scalar bit-for-bit (excluding only build/run provenance keys `date`, `compiler`, `build`, `MESA_SDK_version`, and `math_backend` unless `--strict-headers` is passed). Raw header text and column order are reported separately via `byte_identical`, and partial/subset modes (`--prefix-only`, `--no-exact-row-match`, `--no-astero-tracks`) exit with distinct code `3`:

::: spyres.testing.compare.history

::: spyres.testing.compare.history.types

::: spyres.testing.compare.history.loader

::: spyres.testing.compare.history.diff

::: spyres.testing.compare.history.case_diff

::: spyres.testing.compare.history.report

::: spyres.testing.compare.history.cli

::: spyres.testing.harness.runner_paths

::: spyres.testing.harness.harness_runner

::: spyres.testing.harness.report_sections

::: spyres.testing.harness.report_json

::: spyres.testing.harness.report_markdown

::: spyres.testing.harness.report_inventory

::: spyres.testing.harness.baseline_regression

`spyres.testing.harness.harness_shards` splits a harness campaign into disjoint shards (`spyres harness run --shard I/N`) and combines their reports for `spyres harness merge` (`#389`). Without `--case-budgets` the shards are packed by MESA `26.4.1`'s own wall time on each case, read by `spyres.testing.harness.case_timings` from `benchmarks/history_harness/case_timings.toml`, and a case over one hour gets a shard of its own. The cases of a shard that sent no report are reported as `untested` and the gate judges the rest (`DECISIONS #90`).

::: spyres.testing.harness.harness_shards

::: spyres.testing.harness.case_timings

`spyres.testing.harness.testhub_counters` pairs SPYRES's run counters at the end of each `star` stage with the block MESA `26.4.1` wrote to `testhub.yml` for the same inlist, and says for each counter whether the two definitions agree; `spyres.testing.harness.photo_restart` reads upstream's restart directives from `do1_test_source` and defines the restart comparison (`spyres harness run --photo-restart-check`); `spyres.testing.harness.case_status_history` reads each case's verdict at each rebaseline from the git history of the committed baseline (`DECISIONS #94`).

::: spyres.testing.harness.testhub_counters

::: spyres.testing.harness.photo_restart

::: spyres.testing.harness.case_status_history

`spyres.testing.harness.harness_budgets` derives per-case wall-time and step budgets for a campaign from recorded wall times and the MESA step counts (`spyres harness run --budget-from-baseline`, `--mesa-step-factor`), and `spyres.testing.harness.early_stop` stops a running `star` case once its partial history is out of an along-track tolerance (`--early-stop-on-divergence`, `#554`, `DECISIONS #69`). `spyres.testing.harness.stage_steps` pairs SPYRES's per-stage step counts with those of the stored MESA runs (`--enforce-step-counts`, `--stop-on-excess-steps`) and gives the step cap of `--step-cap-factor`, which stops a case as `fail (step overrun)` once the history it is writing records more than that multiple of MESA's steps over the case, counted from MESA's own `testhub.yml` counters (`DECISIONS #90`).

::: spyres.testing.harness.harness_budgets

`spyres.testing.harness.case_budgets` reads the committed per-case wall-time budgets, generated from measured campaign and MESA wall times by `scripts/audit/case_budgets.py` (`spyres harness run --case-budgets`, `#640`).

::: spyres.testing.harness.case_budgets

::: spyres.testing.harness.early_stop

::: spyres.testing.harness.stage_steps

::: spyres.testing.inventory.port_manifest

::: spyres.testing.dashboard.dashboard

::: spyres.testing.harness.cli

::: spyres.testing.harness.cli.common

::: spyres.testing.harness.cli.trace

::: spyres.testing.harness.cli.harness

::: spyres.testing.harness.cli.merge

`spyres.testing.compare.stepdump_compare` compares a SPYRES step dump with a MESA `26.4.1` step dump record by record for both the Henyey solver (`star_solver`, `#372`) and the nonlinear radial pulsation solver (`RSP` `HYD`, covering `RSPAUX`, `RSP_TRY`, `RSP_RESID`, `RSP_SOLVE`, and `RSP_CORR`, `#963`), and reports the first difference: the step, solver record, zone and variable, with its ULP distance (`spyres trace <suite> <case> --compare <dump>`).

::: spyres.testing.compare.stepdump_compare

`spyres.testing.compare.phase_tap_compare` parses and compares structured `SPYRES_PHASE_TAP` captures from stellar relaxations, standard remeshing, and split-merge AMR against a matching MESA `26.4.1` overlay (`phase_tap_patch.py`), aligning stage sequences and checking scalar and array digest bit patterns. Exit codes distinguish full `bit-identical` streams (`0`), `--prefix-only` matches (`3`, `prefix_identical`), value or digest mismatches (`2`), and I/O or CLI errors (`1`). Fortran emits `REMESH_ENTER` before planning (including planner error paths), whereas Rust emits `REMESH_ENTER` after planning succeeds; XOR digests summarize active arrays without localizing individual zones and can collide, and solver iterations, error paths without `*_EXIT`, intermediate state between taps, and unhashed solver/microphysics caches are outside tap visibility.

::: spyres.testing.compare.phase_tap_compare

`spyres.testing.harness.trace_bisect` finds the first model whose step dump differs from MESA's below the harness's first diverging history row, comparing windows of step dumps and making at most the MESA windows the dumps on disk do not cover (`spyres trace bisect <suite>/<case> --work-dir <dir>`).

::: spyres.testing.harness.trace_bisect

`spyres.testing.compare.mod` compares two MESA or SPYRES ASCII `.mod` files at exact file-byte level (`byte_identical`, exit `0`) and IEEE-754 binary64 bit precision (`values_bit_identical`), reporting value/structural diffs, inline `!` computed core values, swapped column orders, and text/formatting differences (`text_differences`, exit `2`; usage/parse/I/O errors exit `1`) via `spyres diff mod <a.mod> <b.mod>`.

::: spyres.testing.compare.mod

::: spyres.testing.compare.mod.types

::: spyres.testing.compare.mod.parser

::: spyres.testing.compare.mod.diff

::: spyres.testing.compare.mod.report

::: spyres.testing.compare.mod.cli

::: spyres.testing.harness.gap_markers

::: spyres.testing.harness.known_gaps_gate

::: spyres.testing.probes.module_hex_gate

::: spyres.testing.inventory.taxonomy_types

::: spyres.testing.inventory.taxonomy_scan

::: spyres.testing.inventory.test_taxonomy

---

## Publication-Styled Diagnostic Plotting (`spyres.plotting`)

`spyres.plotting` replaces Fortran MESA's legacy X11/PGPLOT `PGSTAR` and `PGBINARY` subsystems with composable, colorblind-safe (Okabe-Ito) Matplotlib figure builders for Hertzsprung-Russell (`plot_hr_diagram`), $T_c$ versus $\rho_c$ (`plot_tc_rhoc_diagram`), Kippenhahn convective/burning history (`plot_kippenhahn`), asteroseismic propagation diagrams (`plot_propagation_diagram`), binary RLOF evolution (`plot_binary_evolution`), and asteroseismic échelle and separation-ratio diagrams (`plot_echelle_diagram`, `plot_separation_ratios`).

::: spyres.plotting.style

::: spyres.plotting.stellar_plots

::: spyres.plotting.astero_binary_plots

::: spyres.plotting.kippenhahn

::: spyres.plotting.live

::: spyres.plotting.cli

::: spyres.plotting.compare

::: spyres.plotting.compare.case

::: spyres.plotting.pgstar

::: spyres.plotting.pgstar.trho_power

::: spyres.plotting.pgstar.abundance_mixing

::: spyres.plotting.pgstar.summary

::: spyres.plotting.pgstar.text

::: spyres.plotting.pgstar.dynamo_astero

::: spyres.plotting.pgstar.rti

::: spyres.plotting.pgstar.cmd

::: spyres.plotting.pgstar.nucleosyn

::: spyres.plotting.pgstar.tracks

::: spyres.plotting.pgstar.grid

::: spyres.plotting.pgstar.case

::: spyres.plotting.pgstar.coverage

::: spyres.plotting.pgbinary

::: spyres.plotting.pgbinary.orbit_summary

::: spyres.plotting.pgbinary.panels

---

## Four-Stage Performance Benchmark Harness (`spyres.bench`)

`spyres.bench` executes the 4-stage optimization staircase (`Stage 0 Sequential Baseline`, `Stage 1 Multi-Core FFI / SoA`, `Stage 2 @jax.jit`, `Stage 3 @jax.jit(vmap)`) and reports regression summary checksums across standalone kernels (post-audit MESA `26.4.1` comparator re-runs and timing provenance are tracked under `#146`).

::: spyres.bench.harness

::: spyres.bench.kernels_micro

::: spyres.bench.kernels_solver

::: spyres.bench.kernels_wave2

::: spyres.bench.kernels_wave3a

::: spyres.bench.kernels_wave3b

::: spyres.bench.kernels_wave4

::: spyres.bench.kernels_wave5

`spyres.testing.inventory.routine_inventory` reads the committed list of every subroutine and function in the upstream MESA `26.4.1` Fortran files with its line span (`benchmarks/dashboard/routine_inventory.json`, generated from the MESA source by `scripts/dashboard/build_routine_inventory.py`, `#611`). `spyres.testing.inventory.routine_gate` checks that every `routine_map` key in the port manifest is a routine of that upstream file and that every mapped target is an existing Rust `fn` item. `spyres.testing.inventory.routine_table` derives the per-module and per-file counts of routines and own lines mapped in full, mapped in part (`routine_map_partial` in the port manifest), declared not applicable (`spyres.testing.inventory.routine_na`, `benchmarks/dashboard/port_status_na.toml`), and unmapped (`notes/audit/routine_table.md`). `spyres.testing.inventory.routine_backlog` attributes unmapped routines to the declared-gap cases whose reasons name them. `spyres.testing.inventory.merge_registries` splits, validates, and merges the per-module and `star__*` registry fragments back into the committed canonical TOML ledgers, sharing byte-check helpers via `spyres.testing.inventory.check_generated_outputs`.

::: spyres.testing.inventory

::: spyres.testing.inventory.routine_inventory

::: spyres.testing.inventory.routine_gate

::: spyres.testing.inventory.routine_backlog

::: spyres.testing.inventory.routine_table

::: spyres.testing.inventory.routine_na

::: spyres.testing.inventory.merge_registries

`spyres.testing.compare.artifact_compare` judges a case that takes zero steps and writes a result file (`star/rsp_check_2nd_crossing`): it parses the file and compares every field with the committed MESA `26.4.1` copy at the precision of the upstream format statement (`DECISIONS #76`, `#606`).

::: spyres.testing.compare.artifact_compare

---

## Compiled Rust Extension Bridge (`spyres._rust`)

Low-level Safe Rust PyO3 bindings exposed via `spyres._rust` for tracing, log reading, and benchmark kernels (`_ArrF64` denotes a `float64` NumPy `ndarray`).

### `trace_py`

- **`mesa_read_log_file`** (`(path: str) -> dict[str, Any]`): Reads a 6-line-header MESA ASCII table (`history.data`, `profileN.data`, or `binary_history.data`) into a dictionary of headers and 1D `float64` arrays.
- **`trace_astero_case`** (`(case_dir: str, out_target: str, max_steps_per_stage: int | None = None, skip_optional: bool = True, respect_intervals: bool = False, write_profiles: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None) -> dict[str, Any]`): Runs an upstream `astero/test_suite/<case>` directory while streaming incremental MESA-format `LOGS/history.data` and asteroseismic tables.
- **`trace_binary_case`** (`(case_dir: str, out_target: str, max_steps: int | None = None, respect_intervals: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None) -> dict[str, Any]`): Runs an upstream `binary/test_suite/<case>` directory while streaming incremental MESA-format `binary_history.data` and component `LOGS1/`/`LOGS2/`.
- **`trace_star_case`** (`(case_dir: str, out_target: str, max_steps_per_stage: int | None = None, skip_optional: bool = True, respect_intervals: bool = False, write_profiles: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None) -> dict[str, Any]`): Runs an upstream `star/test_suite/<case>` directory while streaming incremental MESA-format `LOGS/history.data` (and optional profiles).

### `wave5_bench_py`

- **`w5_eval_astero_seism`** (`(nz: int) -> float`): Evaluates the `w5_astero_seism` benchmark scalar digest for `nz` zones.
- **`w5_eval_binary_rlof_batch`** (`(nz: int, parallel: bool = False) -> _ArrF64`): Evaluates the `w5_binary_rlof` benchmark profile across `nz` binary configurations (shape `(nz,)`), dispatching across the persistent 4-thread worker team when `parallel` is `True`.
- **`w5_eval_diff_rot_batch`** (`(nz: int, parallel: bool = False) -> _ArrF64`): Evaluates the `w5_diff_rot` benchmark profile across `nz` zones (shape `(nz,)`), dispatching across the persistent 4-thread worker team when `parallel` is `True`.
- **`w5_eval_riemann_rsp2_batch`** (`(nz: int, parallel: bool = False) -> _ArrF64`): Evaluates the `w5_riemann_rsp2` benchmark profile across `nz` zones (shape `(nz,)`), dispatching across the persistent 4-thread worker team when `parallel` is `True`.
