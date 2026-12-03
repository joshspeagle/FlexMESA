# MESA 26.4.1 `center_omega_div_omega_crit` Reference Oracle (`#1031`)

Standalone Fortran 2008 oracle reproducing `center_omega_div_omega_crit` (`star/private/report.f90:573-592`, specifically `dx = dq(k) * omega(k) / omega_crit(s, k)`) against MESA `26.4.1` `const_def`.

## Regenerating

```bash
make -C benchmarks/fortran_mesa/center_omega_oracle MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run clean
```

The emitted IEEE-754 binary64 bit pattern verifies `eval_center_omega_div_omega_crit` in `crates/flexmesa-star/src/report_utils.rs`.
