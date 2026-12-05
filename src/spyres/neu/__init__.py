# SPDX-License-Identifier: GPL-3.0-or-later
"""Public interface for `spyres.neu` (`neu` thermal neutrino loss module).

Re-exports the top-level driver `neu_get`, JAX `float64` kernels
(`neu_get_jax`, `neu_channels_jax`, `neu_pair_plas_jax`, `ifermi12_jax`,
`zfermim12_jax`), configuration/output dataclasses (`NeuChannel`, `NeuFlags`,
`NeuRate`, `NeuResult`), and temperature cutoffs (`LOG10_TMIN_NEU`,
`TMIN_NEU`).

Index and Memory-Order Contract:
    - 0-based `NeuChannel` (`PAIR=0 .. RECO=4`) maps upstream 1-based channel
      indices `1..5`.
    - `sources` has row-major shape `(5, 5)` indexed by `[channel, deriv]`.
"""

from __future__ import annotations

from spyres.neu import driver, inputs

LOG10_TMIN_NEU = inputs.LOG10_TMIN_NEU
TMIN_NEU = inputs.TMIN_NEU
NeuRate = inputs.NeuRate

NeuChannel = driver.NeuChannel
NeuFlags = driver.NeuFlags
NeuResult = driver.NeuResult
neu_get = driver.neu_get
neu_get_jax = driver.neu_get_jax
neu_channels_jax = driver.neu_channels_jax
neu_pair_plas_jax = driver.neu_pair_plas_jax
ifermi12_jax = driver.ifermi12_jax
zfermim12_jax = driver.zfermim12_jax

__all__ = [
    "LOG10_TMIN_NEU",
    "TMIN_NEU",
    "NeuChannel",
    "NeuFlags",
    "NeuRate",
    "NeuResult",
    "ifermi12_jax",
    "neu_channels_jax",
    "neu_get",
    "neu_get_jax",
    "neu_pair_plas_jax",
    "zfermim12_jax",
]
