# MESA 26.4.1 Drag Energy & Momentum Autodiff Oracle

Generates exact IEEE-754 binary64 hex values for MESA `26.4.1`:

- `star/private/hydro_energy.f90:281-302` (`drag_force = c * v / dt`, `0.5d0 * v * drag_force`)
- `star/private/hydro_momentum.f90:400,424-428` (`drag = -c * v / dt`)
- `auto_diff/private/auto_diff_real_star_order1_module.f90:1041-1047,1077-1085`
  (`div_self_real` using `math/private/math_pown.f90:69` `powm1(dt) = 1.0_dp / dt`)
- `crmath` `log10` for `log_total_drag_energy`

## Regenerate

```bash
MESA_DIR=/path/to/mesa-26.04.1 MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/drag_oracle run clean
```

Expected output is recorded in `expected.txt`.
