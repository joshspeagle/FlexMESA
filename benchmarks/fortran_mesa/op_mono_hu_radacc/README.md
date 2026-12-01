# MESA 26.4.1 `'hu'` OP Mono Radiative-Acceleration References (`#286`)

With `op_mono_method = 'hu'` and `diffusion_max_T_for_radaccel > 0`, element diffusion adds radiative accelerations computed from the OP4STARS 1.3 monochromatic cross sections (Hu et al. 2011, MNRAS 418). This directory records what MESA's own compiled routines return for calls built on `star/radiative_levitation`, so that the FlexMESA port can be checked bit for bit:

- the radiative accelerations in `kap` (`crates/flexmesa-kap/src/op_mono/radacc.rs`), ported from `kap/public/kap_lib.f90:482-514`, `kap/private/op_eval.f90:67-242` and `kap/private/op_radacc.f90`;
- their use in element diffusion in `star` (`crates/flexmesa-star/src/diffusion_procs.rs`), ported from `star/private/diffusion_procs.f90:1042-1211` (`setup_struct_info`), `:1464-1591` (`calc_g_rad_hu`), `:1594-1685` (`set1_g_rad_hu`) and `:1687-1713` (`update_rad_accel_face`).

- **Release:** MESA `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, Zenodo record `19722306`).
- **Build:** MESA SDK `x86_64-linux-26.6.1` (`gfortran 15.2.0`). The driver is compiled and linked with MESA's own flags and link line from `utils/makefile_header`, so it uses the built tree's `libkap.a` and `libstar.a`.
- **Data:** OP4STARS 1.3 (Zenodo record `4390522`), `mono` directory, and `star/test_suite/radiative_levitation/sdb.mod`; the header records the SHA-256 of both.

## Files

| File | Role |
| :--- | :--- |
| `make_calls.py`, `calls.tsv` | The call sequence. `rcall` rows evaluate `op_mono_get_radacc` for the case's nine diffusion classes with Fe and Ni selected, at every fourth cell of `sdb.mod`, at 500 points from `np.random.default_rng(286)` over and past the OP domain (with an iron factor of 1.75 on about a third), and at 100 Fe- and Ni-enriched envelope points. `srun` rows run `setup_struct_info` and `update_rad_accel_face` on `sdb.mod` with its densities multiplied by 1, 30 and `1e-3`, the second with an iron factor of 1.75. |
| `gen_hu_radacc_oracle.f90` | Runs the sequence through `kap_lib::op_mono_get_radacc`, `diffusion_procs::setup_struct_info` (on a bare `star_info` with the case's net) and `diffusion_procs::update_rad_accel_face`. |
| `Makefile` | Builds the driver and writes the reference. |
| `mesa_26_4_1_hu_radacc_reference.tsv` | Per `rcall`: `ierr`, `g1` and `grl1` for Fe and Ni. Per `srun`: `kmax_rad_accel`, then for each face up to `kmax + 1` the face temperature and density, the Fe and Ni entries of `log10_g_rad`, `g_rad`, `rad_accel_face` and the updated `rad_accel_face`, and a digest of every entry of those four arrays at the face; then a digest of the whole arrays. |

Reals are IEEE-754 bit patterns in hexadecimal. Each digest takes every double as four 16-bit chunks, `poly = mod(poly*65599 + chunk, 2147483647)`.

## Recipe

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
cd benchmarks/fortran_mesa/op_mono_hu_radacc
make MESA_DIR=/path/to/mesa-26.04.1 calls
make MESA_DIR=/path/to/mesa-26.04.1 BUILD_DIR=<build> \
     MONO_DIR=/path/to/OP4STARS_1.3/mono ARCHIVE=/path/to/OP4STARS_1.3.tar.xz generate
```

The driver loads the text data (the default `CACHE` lies in a directory that does not exist), holds about 1.4 GB and runs in about 12 s on two OpenMP threads. Its standard output (`<build>/stdout.txt`) holds the lines MESA prints where an evaluation fails.

The FlexMESA checks are `#[ignore]` (declared in `benchmarks/history_harness/known_gaps.toml` under `#286`), hold about 1.3 GB, and fail when the variable is unset; the `star` check also reads `sdb.mod` from the bundled test inputs:

```bash
export MESA_OP_MONO_DATA_PATH=/path/to/OP4STARS_1.3/mono
cargo test --release -p flexmesa-kap --test op_mono_hu_radacc_286_test -- --ignored --nocapture
cargo test --release -p flexmesa-star --test op_mono_hu_radacc_286_test -- --ignored --nocapture
```

## Notes on the reference

- Where `op_mono_get_radacc` returns a nonzero `ierr`, its outputs are unset; the driver writes the zeros it stored before the call and the test compares only the `ierr`. The sequence reaches `ierr = 101` (`findne`: density out of range, 288 calls), `102` (`xindex`, 13), and `10` (`solve` not converged, 1).
- `set1_g_rad_hu` tolerates `ierr = 101`: the face keeps `log10_g_rad = 1`, `g_rad = 0` for every class and prints `op_mono_get_radacc bad logT logRho` (10 faces in the second `srun`). Any other `ierr` is a `mesa_error` upstream and an explicit error in FlexMESA.
- `update_rad_accel_face` sets `rad_accel_face = pow(10d0, log10_g_rad)`, so every class outside `min_Z..max_Z_for_radaccel`, and every class at a face with `ierr = 101`, gets `rad_accel_face = 10` from the second diffusion substep on, where `calc_g_rad_hu` had set 0. FlexMESA reproduces this (deferred bug `#928`).
- The 10 `bad logT logRho` lines and the 517 distinct `findne`/`xindex` lines FlexMESA prints for this sequence match MESA's byte for byte.
- Face 1 has no face values upstream (`setup_struct_info` sets them for `k > nzlo` only), so its `T_face` and `rho_face` are not compared.
