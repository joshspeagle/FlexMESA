# MESA 26.4.1 Mombarg Master-Grid Loader Reference (`#286`)

`op_mono_method = 'mombarg'` reads the Mombarg OP monochromatic master grid (`OP_mono_master_grid_MESA_emesh.txt`, 7,565,468,656 bytes, the on-demand `op_mono_master_grid` bundle) with `load_op_master` (`kap/private/op_load_master.f90:33-78`), through `call_load_op_master` (`kap/public/kap_lib.f90:432-440`). This directory records what that loader puts in memory, so that the FlexMESA loader (`crates/flexmesa-kap/src/op_mono/master_grid.rs`) can be checked bit for bit.

- **Release:** MESA `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, Zenodo record `19722306`).
- **Build:** MESA SDK `x86_64-linux-26.6.1` (`gfortran 15.2.0`), linked against the built tree's `libkap.a` and `libconst.a`. The driver is compiled with MESA's flags (`utils/makefile_header`).

## Files

| File | Role |
| :--- | :--- |
| `gen_master_grid_oracle.f90`, `Makefile` | Calls MESA's compiled `op_load_master::load_op_master` and writes the loaded arrays as IEEE-754 bit patterns. Also reads `synthetic_fields.txt` with the loader's edit descriptors on a unit opened as the loader opens its file. |
| `make_points.py`, `points.tsv` | The 302 `(ke, n, m)` points: corners, edges and middles, the 23 element-1 records whose `epatom` field carries a minus sign, and 240 points from `np.random.default_rng(286)`. |
| `synthetic_fields.txt` | 44 fields in forms the grid does not hold: blanks inside fields, no decimal point (the `d` of `Ew.d` scales), `d`/`q` and sign-only exponents, 3-digit exponents, subnormals, overflow, all-blank and sign-only fields. |
| `mesa_26_4_1_master_grid_reference.tsv` | The reference. The header records the MESA version, SDK, compiler and the SHA-256 of the grid file. |

## Reference rows

- `iz`, `ite`, `jne`, `amamu`: every value.
- `epatom`, `sig`, `eumesh`: the value at each point.
- `digest_<array>`: the whole array (`a = 0`) and each element `ke` (`a = ke`), visiting values in Fortran memory order, column-major `(ke, n, m)`. For each 64-bit pattern `x`, `poly = (poly*65599 + limb) mod 2147483647` over the four 16-bit limbs of `x` from low to high, and `b`, `c` are the exact sums of the low and high 32 bits. Every intermediate fits in a signed 64-bit integer.
- `synth_real`, `synth_int`, `synth_err`: the result of each synthetic field, by line.

## Recipe

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/op_mono_master_grid \
     MESA_DIR=/path/to/mesa-26.04.1 BUILD_DIR=<build> \
     MASTER_GRID=/path/to/OP_mono_master_grid_MESA_emesh.txt generate
```

The driver holds `sig` and `eumesh` (2.24 GB each); it peaked at 4.38 GB resident and loaded in 75-87 s.

The FlexMESA checks:

- `synth_*` rows: `cargo test -p flexmesa-kap --lib synthetic_fields`. These need no data and always run.
- Everything else: `MESA_OP_MONO_MASTER_GRID=/path/to/OP_mono_master_grid_MESA_emesh.txt cargo test --release -p flexmesa-kap --test op_mono_master_grid_286_test -- --ignored --nocapture`. The test is `#[ignore]` (declared in `benchmarks/history_harness/known_gaps.toml` under `#286`), fails when the variable is unset, and holds about 4.5 GB.

## What the grid holds

These counts come from a byte scan of every record.

- 28,016 records of exactly 270,040 characters plus a newline. The fields hold no blanks, every real has a decimal point, and every exponent is `e`, a sign and two digits. `E12.6E3` and `E13.6E3` therefore act only as field widths.
- `sig` is never negative; 485 fields read `0.000000e+00`.
- `eumesh` carries explicit signs (`+` or `-`); 32,960,000 fields are the sentinel `-1.000000e+99`.
- 23 `epatom` fields of element 1 carry a minus sign, for example `-00.0000000000`. gfortran reads that one as negative zero (`0x8000000000000000`), and so does FlexMESA.
- `ite` and `jne` are identical across all 17 elements. Upstream's overwrite of these arrays by every element (`op_load_master.f90:63`) therefore leaves the same values whichever element comes last. `iz` and `amamu` are constant within each element.
