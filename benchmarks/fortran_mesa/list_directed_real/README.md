# GNU Fortran List-Directed `real(dp)` Reference Oracle (`#1022`)

Standalone Fortran 2008 oracle reproducing GNU Fortran list-directed `write(*,*)` formatting of IEEE-754 `binary64` (`real(real64)`) scalars and the `call star_do1_rsp_build model Teff L` stdout call line emitted by `star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:193-194`.

## Files

- `gen_list_directed_real.f90`: compiles and prints the 20 boundary and special-value IEEE-754 bit patterns plus the first crossing call line (`modnum = 2138`) using unmodified `write(*,*)`.
- `Makefile`: compiles with MESASDK `gfortran` and the MESA 26.4.1 reference floating-point flags (`-march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -std=f2008`).
- `expected.txt`: verbatim stdout captured from compiling and running `gen_list_directed_real.f90` with `GNU Fortran (GCC) 15.2.0` (`mesasdk x86_64-linux-26.6.1`), prefixed by provenance metadata lines (`#`).

## Regenerating

```bash
make -C benchmarks/fortran_mesa/list_directed_real MESASDK_ROOT=/path/to/mesasdk run clean
```

`tests/harness/test_case_extras_relocation.py` (`test_rsp_extras_list_directed_real_matches_gfortran_oracle`) parses `expected.txt` to verify `tests/case_extras/rsp_extras.py::_fmt_list_real` byte-for-byte.
