# MESA 26.4.1 OP4STARS Loader Reference (`#286`)

`op_mono_method = 'hu'` evaluates the OP4STARS 1.3 monochromatic opacity data (the `mono` directory of `OP4STARS_1.3.tar.xz`, Zenodo record `4390522`, the on-demand `op_mono_op4stars` bundle). MESA loads them with `op_dload` (`kap/private/op_load.f:33-394`), through `load_op_mono_data` (`kap/public/kap_lib.f90:420-430`). This directory records what that loader puts in memory, so that the FlexMESA loader (`crates/flexmesa-kap/src/op_mono/op4stars.rs`) can be checked bit for bit.

- **Release:** MESA `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, Zenodo record `19722306`).
- **Build:** MESA SDK `x86_64-linux-26.6.1` (`gfortran 15.2.0`), linked against the built tree's `libkap.a`, `libmath.a`, `libutils.a` and `libconst.a` and the SDK's crmath. The driver is compiled with MESA's flags (`utils/makefile_header`).
- **Data:** `OP4STARS_1.3.tar.xz`, SHA-256 `aeae2b31e62c7cebc100be2813e9b976de0681a31faa5fa2716c766cc1a6e809` (recorded in the reference header).

## Files

| File | Role |
| :--- | :--- |
| `gen_op4stars_oracle.f90`, `Makefile` | Calls MESA's compiled `op_load::op_dload` and `op_load::msh` and writes the module arrays of `op_def` and the common blocks `/mesh/` and `/cimesh/` as IEEE-754 bit patterns. Also reads `synthetic_list.txt` list-directed, as `op_dload` reads the `.index` files. |
| `make_points.py`, `points.tsv` | The 779 points: corners, block edges, the ends of the filled parts of `yy2` and `nx`/`yx`, and points from `np.random.default_rng(286)`. |
| `synthetic_list.txt` | 38 list-directed values in forms the data do not hold: single-rounding cases of `REAL(4)`, overflow and subnormals, `d`/`q` and sign-only exponents, separators, malformed values and integer overflow. |
| `mesa_26_4_1_op4stars_reference.tsv` | The reference. The header records the MESA version, SDK, compiler and the SHA-256 of the data archive. |

## Reference rows

- Scalars of `op_def`, `/mesh/` and `/cimesh/`, and what `msh` returns; `jn1`, `jn2`, `int`, `/cimesh/`'s `U` and `msh`'s `uf` in full.
- `epatom`, `oplnck`, `ne1p`, `ne2p`, `np`, `kp1`, `kp2`, `kp3`, `npp` at `(n, itt, jnn)` points; `fionp` at `(ne, n, itt, jnn)`; `yy2`, `nx`, `yx`, the mesh arrays and `AA`, `BB`, `IN` at flat 1-based points.
- `digest_<array>`: the whole array in Fortran memory order (column-major), and `digest_yy2_block` per block of 10,000,000 values of `yy2`. For each 32-bit pattern `x` (a `REAL`'s bits or an `INTEGER`), `poly = (poly*65599 + limb) mod 2147483647` over the two 16-bit limbs of `x`, low first, and `sum_lo`, `sum_hi` are the exact sums of the low and high limbs. This is the scheme of `op_mono_master_grid/` applied to 32-bit values.
- `synth_real`, `synth_int`, `synth_err`: the result of each synthetic value, by line.

## Recipe

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/op_mono_op4stars \
     MESA_DIR=/path/to/mesa-26.04.1 BUILD_DIR=<build> \
     MONO_DIR=/path/to/OP4STARS_1.3/mono \
     ARCHIVE=/path/to/OP4STARS_1.3.tar.xz generate
```

The default `CACHE` names a file in a directory that does not exist, so `op_dload` loads the data files and neither reads nor writes its cache. The load took 2.5 s and the driver peaked at 1.32 GB resident.

The FlexMESA checks:

- `synth_*` rows: `cargo test -p flexmesa-kap --lib synthetic_list_values`. These need no data and always run.
- Everything else: `MESA_OP_MONO_DATA_PATH=/path/to/OP4STARS_1.3/mono cargo test --release -p flexmesa-kap --test op_mono_op4stars_286_test -- --ignored --nocapture`. The test is `#[ignore]` (declared in `benchmarks/history_harness/known_gaps.toml` under `#286`), fails when the variable is unset, and holds about 1.3 GB.

## Evidence against MESA's own cache

MESA can also hold these arrays in its OP cache file, which `op_dload` writes after a text load and reads instead of the data files when it exists (`op_load.f:96-118,353-361`). FlexMESA neither reads nor writes that file; it was used once, for this package, as a second independent check, and is not a committed test.

- **Reference file:** the cache MESA 26.4.1 wrote during its reference run of `star/radiative_levitation` with the OP4STARS 1.3 data. It is one gfortran unformatted record of 1,363,517,148 bytes (1,363,517,156 with its two record markers).
- **Procedure:** the file was streamed in the order of upstream's write list (`op_load.f:357-359`: `op_cache_version`, `ntotv`, `dv`, `dv1`, `umesh`, ..., `yy2`, `nx`, `yx`), and every 32-bit item was compared with the corresponding value of the FlexMESA load of the text data (`load_op_mono_data`, strict mode), checking that the record ended where the list did.
- **Result:** all 340,879,287 values are bit-identical.
- **Same check on the Fortran side:** the driver above, run with `CACHE` naming a new file, makes MESA's `op_dload` load the text data and write its cache. That file is byte-identical (`cmp`) to the reference-run cache. Run again with `CACHE` naming the reference-run cache, `op_dload` reads the cache instead of the text (0.6 s), and the driver's output is identical to the committed reference.

## What the data hold

These counts come from a scan of every record the loader reads.

- The `.index` files are formatted; each READ takes its values from the start of a line and the trailing comments (`: IZ, AMAMU`) are never read. The `.mesh` and per-temperature files are gfortran sequential unformatted, little endian, with 4-byte record markers; no record is split into subrecords.
- All 17 elements give the same density range `jne1..jne2` at every temperature, and every density record carries the `JNE` the loop expects, so the loader's unchecked alignment of records with densities (`op_load.f:290-297`, `#911`) has no effect for these data.
- Every file is read to its last record. `np` is never 1; when it is positive the points run from 1 to 10,000 and increase strictly. The last cross section ends at `yy2(295630000)` of 300,000,000 and the last radiative-acceleration table at `nx(19304643)` of 19,305,000.
- `IMESH` leaves the uniform mesh at point 9,995 of the frequency mesh (`NN = 9995`, `ITOT = 83`), inside the 100 points of `U`, so neither unset-read path of `#914` is reached.
