# MESA 26.4.1 Binary Eddington Accretion Reference Oracle (`#1009`)

Standalone Fortran 2008 oracle reproducing `eval_mdot_edd` and `adjust_mdots` (`binary/private/binary_mdot.f90:460-474, 581-592`) against MESA `26.4.1` `const_def` and `math_lib` (`pi4`, `standard_cgrav`, `clight`, `Msun`, `secyer`, `pow2`).

## Regenerating

```bash
make -C benchmarks/fortran_mesa/binary_edd_oracle MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run clean
```

The emitted IEEE-754 binary64 bit patterns verify left-to-right denominator associativity (`clight * 0.2d0 * (1d0 + surface_h1) * mdot_edd_eta`) in `crates/flexmesa-binary/src/edd_wind.rs`.
