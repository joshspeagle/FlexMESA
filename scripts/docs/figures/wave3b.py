# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates publication-styled Wave 3b microphysics figures for SPYRES.

Produces two 300 dpi PNG figures in `docs/assets/figures/` styled from
`docs/assets/brand/spyres.mplstyle`:
1. `wave3b_microphysics_diagnostics.png`: Rosseland opacity $\\log_{10}\\kappa$
   across low-$T$ molecular (`lowT_fa05_gs98`), OPAL Type 1 (`gs98`), and
   Compton regimes at $\\log_{10} R = -3.0$ (left), paired with `basic.net`
   nuclear energy generation $\\log_{10}\\epsilon_{\\mathrm{nuc}}$ and
   ${}^{12}\\mathrm{C}(\\alpha,\\gamma){}^{16}\\mathrm{O}$ reaction rate across
   temperature in Safe Rust (right).
2. `wave3b_benchmark_staircase.png`: MESA `26.4.1` Wave 3b runtime comparison
   at $N_{\\mathrm{zones}} = 4096$ loaded from `benchmarks/raw/26.4.1/` across
   MESA `26.4.1` Fortran, Safe Rust, Python/PyO3 (`spyres._rust`), and
   Python/JAX (`@jax.jit(vmap)`) (left), paired with `ATM_TABLE_PHOTOSPHERE`
   vs. Eddington grey $T(\\tau)$ surface pressure boundary conditions across
   $T_{\\mathrm{eff}}$ (right).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

try:
    import _brand_style as _style
    import raw_benchmarks as _raw_bench
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import _brand_style as _style
    import raw_benchmarks as _raw_bench

from spyres import atm, chem, constants, kap, net, rates


def plot_wave3b_microphysics_diagnostics(out_dir: pathlib.Path) -> None:
    """Plot Wave 3b opacity regimes and `basic.net` nuclear burning curves."""
    _style.configure_brand_style(legend_fontsize=8.0)
    fig, ax = _style.two_panel_fig(wspace=0.40)

    log_t_kap = np.linspace(3.55, 8.2, 48, dtype=np.float64)
    log_r_fixed = -3.0
    log_rho_kap = log_r_fixed + 3.0 * log_t_kap - 18.0
    kap_r = np.zeros_like(log_t_kap)
    for k in range(log_t_kap.size):
        res = kap.kap_get_results(
            z=0.02,
            x=0.70,
            zbase=0.02,
            log_rho=float(log_rho_kap[k]),
            log_t=float(log_t_kap[k]),
            lnfree_e=-0.16,
            d_lnfree_e_dln_rho=0.0,
            d_lnfree_e_dln_t=0.0,
            eta=-10.0,
            d_eta_dln_rho=1.0,
            d_eta_dln_t=-1.5,
            zbar=1.28,
        )
        kap_r[k] = res.log10_kap

    ax[0].plot(
        log_t_kap,
        kap_r,
        color=_style.BRAND,
        lw=1.8,
        label=r"$\log_{10}\kappa$ (Safe Rust)",
    )
    ax[0].axvspan(
        3.80,
        3.88,
        color=_style.TIP,
        alpha=0.18,
        label="Low/High-$T$ Blend",
    )
    ax[0].set_xlim(3.55, 8.2)
    ax[0].set_xlabel(r"Temperature [$\log_{10}(T/\mathrm{K})$]")
    ax[0].set_ylabel(r"Opacity [$\log_{10}(\kappa/\mathrm{cm^2\,g^{-1}})$]")
    ax[0].legend(loc="lower right")

    info = net.get_net_info("basic.net")
    xa = np.array(
        [
            0.70,
            2.98e-5,
            0.28,
            0.0034,
            0.001,
            0.0096,
            0.002,
            1.0 - (0.70 + 2.98e-5 + 0.28 + 0.0034 + 0.001 + 0.0096 + 0.002),
        ],
        dtype=np.float64,
    )
    comp = chem.get_composition_info(info.chem_id, xa, backend="rust")
    log_t_net = np.linspace(7.1, 8.1, 40, dtype=np.float64)
    eps_r = np.zeros_like(log_t_net)
    for k in range(log_t_net.size):
        t_v = float(10.0 ** log_t_net[k])
        out = net.eval_net(
            "basic.net",
            xa,
            t_v,
            100.0,
            float(comp.abar),
            float(comp.zbar),
            float(comp.z2bar),
            float(comp.ye),
        )
        eps_r[k] = np.log10(max(out.eps_nuc, 1.0e-30))

    log_fw = np.array(
        [
            np.log10(
                max(
                    float(
                        rates.eval_reaclib_handle(
                            "r_c12_ag_o16",
                            float(10.0 ** (lt - 9.0)),
                            backend="rust",
                        )[0]
                    ),
                    1.0e-99,
                )
            )
            for lt in log_t_net
        ],
        dtype=np.float64,
    )

    ax[1].plot(
        log_t_net,
        eps_r,
        color=_style.BRAND,
        lw=1.8,
        label=r"$\log_{10}\epsilon_{\mathrm{nuc}}$ (Safe Rust)",
    )
    ax[1].plot(
        log_t_net,
        log_fw + 22.0,
        color=_style.COOL,
        lw=1.5,
        ls="--",
        label=r"$\log_{10}\lambda_{{}^{12}\mathrm{C}(\alpha,\gamma)} + 22$",
    )
    ax[1].set_xlim(7.1, 8.1)
    ax[1].set_xlabel(r"Temperature [$\log_{10}(T/\mathrm{K})$]")
    ax[1].set_ylabel(r"Log Rate / Energy [$\mathrm{dex}$]")
    ax[1].legend(loc="lower right")
    _style.save_fig(fig, out_dir / "wave3b_microphysics_diagnostics.png")


def plot_wave3b_benchmark_staircase(out_dir: pathlib.Path) -> None:
    """Plot 4-way Wave 3b runtime comparison and atmosphere profiles."""
    _style.configure_brand_style(legend_fontsize=8.0)
    raw = _raw_bench.load_raw_benchmarks()
    labels = ["eos_4d", "kap", "rates", "net", "atm"]
    keys = ["eos_4d", "kap_fixed", "rates_screen", "net_eval", "atm_table"]
    x_pos = np.arange(len(labels), dtype=np.float64)
    w_bar = 0.18
    fortran_4t = np.array(
        [raw.get("fortran", w, 4096).stage3.median_us for w in keys]
    )
    rust_4t = np.array(
        [raw.get("rust", w, 4096).stage3.median_us for w in keys]
    )
    pyo3_4t = np.array(
        [raw.get("python", w, 4096).stage1.median_us for w in keys]
    )
    jax_vmap = np.array(
        [raw.get("python", w, 4096).stage3.median_us for w in keys]
    )

    fig, ax = _style.two_panel_fig(wspace=0.40)
    bars = (
        (-1.5, fortran_4t, _style.INK, 0.85, "MESA 26.4.1 Fortran (4t)"),
        (-0.5, rust_4t, _style.BRAND, 0.95, "Safe Rust (4t rayon)"),
        (0.5, pyo3_4t, _style.COOL, 0.90, "PyO3 (4t rayon)"),
        (1.5, jax_vmap, _style.TIP, 0.85, "JAX (vmap)"),
    )
    for mult, arr, col, alp, lbl in bars:
        ax[0].bar(
            x_pos + mult * w_bar,
            np.log10(arr),
            width=w_bar,
            color=col,
            alpha=alp,
            label=lbl,
        )
    ax[0].set_xticks(x_pos)
    ax[0].set_xticklabels(labels, fontsize=8.0)
    ax[0].set_ylim(1.4, 5.15)
    ax[0].set_xlabel(r"Wave 3b Workload ($N_{\mathrm{zones}} = 4096$)")
    ax[0].set_ylabel(r"Latency [$\log_{10}(t / \mu\mathrm{s})$]")
    ax[0].legend(loc="upper left")

    teffs = np.linspace(4800.0, 6600.0, 36, dtype=np.float64)
    lnp_tbl = np.zeros_like(teffs)
    lnp_edd = np.zeros_like(teffs)
    r_val = constants.RSUN
    m_val = constants.MSUN
    for k, teff in enumerate(teffs):
        l_val = (
            constants.PI
            * constants.CRAD
            * constants.CLIGHT
            * (r_val**2)
            * (float(teff) ** 4)
        )
        res_tbl = atm.eval_table(
            l_val,
            r_val,
            m_val,
            constants.STANDARD_CGRAV,
            atm.ATM_TABLE_PHOTOSPHERE,
            0.0179,
            False,
            float(teff),
        )
        res_edd = atm.eval_t_tau_uniform(
            2.0 / 3.0,
            l_val,
            r_val,
            m_val,
            constants.STANDARD_CGRAV,
            0.3,
            1.0,
            atm.ATM_T_TAU_EDDINGTON,
            1.0e-6,
            0,
            True,
            float(teff),
        )
        lnp_tbl[k] = res_tbl.ln_p
        lnp_edd[k] = res_edd.ln_p

    ax[1].plot(
        teffs,
        lnp_tbl,
        color=_style.BRAND,
        lw=1.8,
        label=r"Photosphere Table ($\tau = 2/3$)",
    )
    ax[1].plot(
        teffs,
        lnp_edd,
        color=_style.COOL,
        lw=1.6,
        ls="--",
        label=r"Eddington Grey ($\kappa = 0.3$)",
    )
    ax[1].set_xlim(4800.0, 6600.0)
    ax[1].set_xlabel(r"Effective Temperature [$T_{\mathrm{eff}} / \mathrm{K}$]")
    ax[1].set_ylabel(r"Surface Pressure [$\ln(P / \mathrm{dyn\,cm^{-2}})$]")
    ax[1].legend(loc="upper right")
    _style.save_fig(fig, out_dir / "wave3b_benchmark_staircase.png")


def main() -> None:
    """Build all Wave 3b documentation figures."""
    root = pathlib.Path(__file__).resolve().parents[3]
    out_dir = root / "docs" / "assets" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_wave3b_microphysics_diagnostics(out_dir)
    plot_wave3b_benchmark_staircase(out_dir)


if __name__ == "__main__":
    main()
