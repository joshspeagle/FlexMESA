# SPDX-License-Identifier: GPL-3.0-or-later
"""Precomputed weak-coupling invariants, thresholds, and rate container (`neu`).

Ports the electroweak coupling constants (`c_v`, `c_a`, `tfac1..tfac6`),
low-temperature cutoff thresholds (`LOG10_TMIN_NEU`, `TMIN_NEU`), and the
shared `NeuRate` value/derivative container from `neu/private/mod_neu.f90`
and `neu/public/neu_def.f90`.
"""

from __future__ import annotations

import dataclasses

from spyres import constants as _const

# Low-temperature hard cutoff in log10(T / K) (`log10Tmin_neu` in
# `neu_def.f90`).
LOG10_TMIN_NEU: float = 7.0

# Low-temperature hard cutoff in Kelvin (`Tmin_neu = 1e7` in `neu_def.f90`).
TMIN_NEU: float = 1.0e7

# Dimensionless relativistic electron temperature scale factor 1 / 5.9302
# (`con1` in `mod_neu.f90`).
CON1: float = 1.0 / 5.9302

# Number of additional neutrino families (`num_neu_fam - 1.0`).
SNEUT_Z: float = _const.NUM_NEU_FAM - 1.0

# Vector weak coupling C_V = 1/2 + 2 sin^2(theta_W).
C_V: float = 0.5 + 2.0 * _const.WEINBERG_THETA

# Axial-vector weak coupling C_A = 1/2.
C_A: float = 0.5

# Neutral-current vector weak coupling C_V' = 1 - C_V.
C_VP: float = 1.0 - C_V

# Neutral-current axial-vector weak coupling C_A' = 1 - C_A.
C_AP: float = 1.0 - C_A

# Hardcoded plasma-neutrino Weinberg prefactor (`neu/private/mod_neu.f90:1582`
# at tag 26.4.1; reproduced verbatim for parity, see #193).
PLAS_WEINBERG_PREF: float = 0.93153

# Sum of squared electron weak couplings (`tfac1` in `mod_neu.f90`).
TFAC1: float = C_V * C_V + C_A * C_A + SNEUT_Z * (C_VP * C_VP + C_AP * C_AP)

# Difference of squared electron weak couplings (`tfac2` in `mod_neu.f90`).
TFAC2: float = C_V * C_V - C_A * C_A + SNEUT_Z * (C_VP * C_VP - C_AP * C_AP)

# Ratio TFAC2 / TFAC1 (`tfac3` in `mod_neu.f90`).
TFAC3: float = TFAC2 / TFAC1

# Half-sum of squared weak couplings 0.5 * TFAC1 (`tfac4` in `mod_neu.f90`).
TFAC4: float = 0.5 * TFAC1

# Half-difference of squared weak couplings 0.5 * TFAC2 (`tfac5` in
# `mod_neu.f90`).
TFAC5: float = 0.5 * TFAC2

# Recombination weak-coupling combination (`tfac6` in `mod_neu.f90`).
TFAC6: float = (
    C_V * C_V + 1.5 * C_A * C_A + SNEUT_Z * (C_VP * C_VP + 1.5 * C_AP * C_AP)
)


@dataclasses.dataclass(frozen=True)
class NeuRate:
    """Specific or volumetric neutrino energy loss rate and partial derivatives.

    Attributes:
        val: Energy loss rate $\\epsilon_\\nu$
            ($\\mathrm{erg\\,g^{-1}\\,s^{-1}}$) or volumetric rate $Q_\\nu$
            ($\\mathrm{erg\\,cm^{-3}\\,s^{-1}}$).
        d_t: Partial derivative $\\partial / \\partial T$
            ($\\mathrm{erg\\,g^{-1}\\,s^{-1}\\,K^{-1}}$).
        d_rho: Partial derivative $\\partial / \\partial \\rho$
            ($\\mathrm{erg\\,g^{-1}\\,s^{-1}\\,cm^3\\,g^{-1}}$).
        d_abar: Partial derivative $\\partial / \\partial \\bar{A}$
            ($\\mathrm{erg\\,g^{-1}\\,s^{-1}}$).
        d_zbar: Partial derivative $\\partial / \\partial \\bar{Z}$
            ($\\mathrm{erg\\,g^{-1}\\,s^{-1}}$).
    """

    val: float = 0.0
    d_t: float = 0.0
    d_rho: float = 0.0
    d_abar: float = 0.0
    d_zbar: float = 0.0

    def to_specific(self, deni: float) -> NeuRate:
        """Converts volumetric rate $Q$ to specific rate $Q / \\rho$.

        Args:
            deni: Reciprocal mass density $1 / \\rho$
                ($\\mathrm{cm^3\\,g^{-1}}$).

        Returns:
            Specific energy loss rate `NeuRate`
            ($\\mathrm{erg\\,g^{-1}\\,s^{-1}}$).
        """
        val = self.val * deni
        return NeuRate(
            val=val,
            d_t=self.d_t * deni,
            d_rho=self.d_rho * deni - val * deni,
            d_abar=self.d_abar * deni,
            d_zbar=self.d_zbar * deni,
        )

    def with_cutoff(self, f_cut: float, df_dt: float) -> NeuRate:
        """Applies smooth low-temperature cosine cutoff factor $f(T)$.

        Args:
            f_cut: Dimensionless cutoff multiplier $f(T) \\in [0, 1]$.
            df_dt: Temperature derivative $df / dT$ ($\\mathrm{K^{-1}}$).

        Returns:
            Cutoff-attenuated `NeuRate` with product-rule derivative.
        """
        return NeuRate(
            val=f_cut * self.val,
            d_t=f_cut * self.d_t + df_dt * self.val,
            d_rho=f_cut * self.d_rho,
            d_abar=f_cut * self.d_abar,
            d_zbar=f_cut * self.d_zbar,
        )

    def to_tuple(self) -> tuple[float, float, float, float, float]:
        """Returns `(val, d_t, d_rho, d_abar, d_zbar)` as a 5-tuple.

        Returns:
            Tuple `(val, d_t, d_rho, d_abar, d_zbar)` in `float64`.
        """
        return (self.val, self.d_t, self.d_rho, self.d_abar, self.d_zbar)
