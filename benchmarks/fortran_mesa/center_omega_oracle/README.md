# MESA 26.4.1 `center_omega_div_omega_crit` Evaluation-Order Oracle (`#1031`)

Standalone Fortran 2008 oracle reproducing the `center_omega_div_omega_crit` left-to-right `dx = dq(k) * omega(k) / wc` evaluation order, `sum_dq >= target_dq` accumulation loop, and `min(1.0_dp, sum_x / sum_dq)` clamp (`star/private/report.f90:573-592`) using hard-coded `wc = 3.0_dp` and only `dp` from MESA `26.4.1` `const_def`. It does **not** evaluate `omega_crit` or `get_Lrad_div_Ledd`.

## Regenerating

```bash
make -C benchmarks/fortran_mesa/center_omega_oracle MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run clean
```

The committed output in `expected.txt` records the emitted IEEE-754 binary64 bit pattern verified by `eval_center_omega_div_omega_crit` in `crates/flexmesa-star/src/report_utils.rs`.
