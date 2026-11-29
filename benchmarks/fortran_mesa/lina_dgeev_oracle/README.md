# LINA DGEEV Reference Calls for MESA 26.4.1 (`#807`)

RSP builds its initial model with a linear nonadiabatic analysis (LINA). LINA hands a `4*NZN x 4*NZN` real nonsymmetric matrix to LAPACK `DGEEV` (`star/private/rsp_lina.f90:935-936`):

```fortran
call DGEEV('n','v',NZN3,LLL,LD_LLL,WRx,WIx,VLx,LD_VL,VRx,LD_VR, &
           WORKx,4*NZN3,INFO)
```

The pulsation periods and growth rates of the starting model come from these eigenvalues. This directory records the calls exactly as MESA makes them, with the MESA SDK library's outputs, so that a FlexMESA port of `DGEEV` can be checked bit for bit on real LINA matrices.

- **Reference library:** the MESA SDK `x86_64-linux-26.6.1` `crmath` math-slot `liblapack.a`/`libblas.a`. That is Reference LAPACK 3.12.0 built with `gfortran -O2 -fPIC`, with `dlanv2` and `iparmq` CRMATH-patched; see `../gyre_g2_vectors/README.md`.
- **Release:** MESA release `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, Zenodo record `19722306`).

## Files

| File | Role |
| :--- | :--- |
| `dgeev_tap_wrap.c` | Linker wrapper for `dgeev_` (`-Wl,--wrap=dgeev_`). It writes the scalar arguments and every nonzero entry of `A` before the real call, then `INFO`, `WORK(1)`, `WR`, `WI`, the XOR of every column of `VR`, and the full `VR` columns of the 8 complex pairs with the smallest `WI > 1e-9`. It changes no MESA source and no arithmetic. |
| `replay_dgeev.f90`, `Makefile` | Replays a recorded call through the SDK library, linked as MESA links it (`$(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)`), and writes every output in full. |
| `compare_replay.py` | Checks that a replay reproduces every recorded output bit for bit. |
| `bundle.py` | Copies a recorded call into `data/` with a provenance header. |
| `data/<case>.dgeev_call_0001.txt` | The first `DGEEV` call (the initial model's LINA) of `star/rsp_Type_II_Cepheid` (`N = 800`) and `star/rsp_Cepheid` (`N = 600`). |

## Recipe

```bash
export MESASDK_ROOT=/path/to/mesasdk         # x86_64-linux-26.6.1
export MESA_DIR=/path/to/mesa-26.04.1        # built
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/lina_dgeev_oracle OUT_DIR=<build> all
for c in rsp_Type_II_Cepheid rsp_Cepheid; do
  OUT=<scratch> DGEEV_TAP_OBJ=<build>/dgeev_tap_wrap.o \
      bash scripts/mesa_reference/run_mesa_case_26_4_1.sh star $c
  python3 benchmarks/fortran_mesa/lina_dgeev_oracle/bundle.py $c <scratch>/$c
  <build>/replay_dgeev benchmarks/fortran_mesa/lina_dgeev_oracle/data/$c.dgeev_call_0001.txt <build>/$c.replay
  python3 benchmarks/fortran_mesa/lina_dgeev_oracle/compare_replay.py \
      benchmarks/fortran_mesa/lina_dgeev_oracle/data/$c.dgeev_call_0001.txt <build>/$c.replay
done
```

## Evidence

- **The tap does not perturb the run.** With the wrapper linked, each run's `LOGS/history.data` rows are identical to the stored `mesa-histories` run of the same case (both cases).
- **The recorded matrix is LINA's matrix.** The XOR of the recorded `A` entries, by row type (row index mod 4), equals a direct tap of `LLL` inside `rsp_lina.f90` in an overlay build:
  - `rsp_Type_II_Cepheid`: `0 BF1F231615390AB9 3DA66B51DD97394B 80E8A10C4EBF7F26`.
  - `rsp_Cepheid`: `0 801CBAE6B6BF91D4 FDAF8FD73F2B17D9 81654602C5BD0D09`.
- **The library is deterministic outside MESA.** Replaying each recorded call through `replay_dgeev` reproduces every recorded output bit for bit: 15,202 of 15,202 values for `rsp_Type_II_Cepheid` and 11,402 of 11,402 for `rsp_Cepheid`. More vectors can therefore be generated with the driver alone.
- **Arguments a port must reproduce:**
  - `JOBVL = 'n'`, `JOBVR = 'v'` (lowercase).
  - `LDA = LDVL = LDVR = LD_LLL = 6004`, not `N`.
  - `LWORK = 4*N`. `LWORK` selects blocked against unblocked code paths in `DGEHRD`, `DORGHR`, `DHSEQR` and `DTREVC3`.
  - `N = 800` (and 600) is above `DHSEQR`'s `NMIN = 75`, so the multishift `DLAQR0` path runs.

## Not covered

- Calls after the first (none in these two cases' single build).
- Other RSP cases. The same recipe applies to `rsp_BEP`, `rsp_BLAP`, `rsp_RR_Lyrae`, `rsp_Delta_Scuti`, `rsp_save_and_load_file` and `rsp_check_2nd_crossing`.
- Which LAPACK source lines these calls execute (a gcov build of netlib 3.12.0, as in `../gyre_g2_vectors/`, would list them for the port).
