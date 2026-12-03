# MESA 26.4.1 `conv_time_scale` Operand-Order Reference Oracle (`#1030`)

Standalone Fortran 2008 oracle reproducing `conv_time_scale` (`star/private/star_utils.f90:3700-3727`, specifically `pow2(grav) * rho_face / Peos_face * chiT_face / chiRho_face` at `:3717`) against MESA `26.4.1` `const_def` and `math_lib`.

## Regenerating

```bash
make -C benchmarks/fortran_mesa/conv_time_scale_oracle MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run clean
```

The emitted IEEE-754 binary64 bit pattern (recorded in `expected.txt`) verifies `eval_conv_time_scale_zone` in `crates/flexmesa-star/src/report_utils.rs`.
