# MESA 26.4.1 Colors History Reference Oracle (`#1036`)

Standalone Fortran program reproducing `get_XYZ` (`star/private/star_utils.f90:2029-2043`) and `do_history_info` colors column evaluation (`star/private/history.f90:280-294`, `data_for_colors_history_columns` linked against MESA `26.4.1` `libcolors.a` and `math_lib` `log10`).

## Regenerating

```bash
make -C benchmarks/fortran_mesa/colors_history_oracle MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk run clean
```

The emitted IEEE-754 binary64 hex values verify `crates/flexmesa-star/tests/colors_solar_oracle_test.rs`.
