---
paths:
  - "crates/**/*.rs"
  - "src/spyres/**/*.py"
  - "src/spyres/_rust.pyi"
  - "docs/**/*.md"
  - "mkdocs.yml"
---

# Mandatory Documentation Upkeep Rule (`docs-upkeep`)

Whenever you add, rename, or modify any public Rust item (`crates/spyres-*`), Python/PyO3/JAX module (`src/spyres/*` or `src/spyres/_rust.pyi`), namelist control, benchmark kernel, or numerical tolerance, you **must** update the corresponding public documentation pages in `docs/` in the **same pull request** and verify that `pytest tests/test_docs_snippets.py` and `mkdocs build --strict` pass with zero warnings.

---

## 1. Code-to-Documentation Mapping Table

Every Cargo crate and Python subpackage maps to specific concept explainers, runnable tutorials, user guides, domain API reference pages, and benchmark/reference ledgers:

| Rust Crates (`crates/`) | Python Subpackages (`src/spyres/`) | Background & Physics (`docs/concepts/`) | Tutorials (`docs/tutorials/`) & Guides (`docs/guides/`) | API Reference (`docs/api/`) | Benchmarks & Reference (`docs/benchmarks/`, `docs/reference/`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `spyres-py` (dispatch) | `spyres`, `spyres._dispatch` | `concepts/architecture.md` | `tutorials/06-differentiable-jax-workflows.md`, `guides/backends-and-performance.md` | `api/index.md` | `reference/faq.md` |
| `spyres-schema`, `spyres-data`, `spyres-testing` | `schema`, `data`, `testing` | `concepts/architecture.md` | `guides/inlists-and-models.md` | `api/io-plotting-bench.md` | `benchmarks/tolerance-and-discrepancy-ledger.md`, `reference/faq.md` |
| `spyres-const`, `spyres-crlibm-sys`, `spyres-math`, `spyres-utils`, `spyres-autodiff` | `constants`, `math`, `utils`, `auto_diff` | `concepts/architecture.md` | `tutorials/06-differentiable-jax-workflows.md`, `guides/backends-and-performance.md` | `api/numerics.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/glossary-and-units.md` |
| `spyres-interp1d`, `spyres-interp2d`, `spyres-mtx`, `spyres-num` | `interp_1d`, `interp_2d`, `mtx`, `num` | `concepts/architecture.md` | `tutorials/06-differentiable-jax-workflows.md`, `guides/backends-and-performance.md` | `api/numerics.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `benchmarks/tolerance-and-discrepancy-ledger.md` |
| `spyres-turb` | `turb` | `concepts/convection-mixing-rotation.md` | `tutorials/01-single-star-evolution.md`, `tutorials/06-differentiable-jax-workflows.md` | `api/numerics.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/references.md` |
| `spyres-chem`, `spyres-ionization`, `spyres-neu`, `spyres-rates`, `spyres-net` | `chem`, `ionization`, `neu`, `rates`, `net` | `concepts/nuclear-and-neutrinos.md` | `tutorials/03-white-dwarfs-and-diffusion.md`, `tutorials/06-differentiable-jax-workflows.md` | `api/nuclear.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/references.md` |
| `spyres-eos` | `eos` | `concepts/eos.md` | `tutorials/03-white-dwarfs-and-diffusion.md`, `tutorials/06-differentiable-jax-workflows.md` | `api/eos.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `benchmarks/tolerance-and-discrepancy-ledger.md` |
| `spyres-kap`, `spyres-atm`, `spyres-colors` | `kap`, `atm`, `colors` | `concepts/opacity-and-atmospheres.md` | `tutorials/01-single-star-evolution.md`, `guides/diagnostic-plotting.md` | `api/opacity-atm-colors.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/references.md` |
| `spyres-star` | `star` | `concepts/stellar-structure-and-hydro.md`, `concepts/convection-mixing-rotation.md`, `concepts/asteroseismology.md` | `tutorials/01-single-star-evolution.md`, `tutorials/02-massive-stars-and-hydro.md`, `tutorials/03-white-dwarfs-and-diffusion.md`, `guides/inlists-and-models.md`, `guides/custom-physics-hooks.md` | `api/star.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/glossary-and-units.md` |
| `spyres-binary` | `binary` | `concepts/binaries.md` | `tutorials/04-interacting-binaries.md`, `guides/custom-physics-hooks.md` | `api/binary.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/references.md` |
| `spyres-astero` | `astero` | `concepts/asteroseismology.md` | `tutorials/05-asteroseismology-and-pulsations.md`, `tutorials/06-differentiable-jax-workflows.md` | `api/astero.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md`, `reference/references.md` |
| `spyres-gyre` | (none yet; wired through `astero` in G3, `#170`) | `concepts/asteroseismology.md` | `tutorials/05-asteroseismology-and-pulsations.md` | `api/astero.md` | `benchmarks/overview.md`, `reference/references.md` |
| `spyres-adipls` | (none yet; wired through `astero` in A3, `#171`) | `concepts/asteroseismology.md` | `tutorials/05-asteroseismology-and-pulsations.md` | `api/astero.md` | `benchmarks/overview.md`, `reference/references.md` |
| `spyres-bench` | `plotting`, `bench` | `concepts/architecture.md` | `guides/diagnostic-plotting.md`, `guides/backends-and-performance.md` | `api/io-plotting-bench.md` | `benchmarks/overview.md`, `benchmarks/kernel-scorecards.md` |

---

## 2. Mandatory Pre-Merge Documentation Upkeep Checklist

Before opening or merging any pull request that touches code or documentation:

1. **Synchronize Concept, Tutorial, Guide & API Pages**:
   - Any pull request adding, renaming, or modifying a public class, function, method, control parameter, return tuple, array shape, CGS/solar unit, or physical formula in `crates/spyres-*` or `src/spyres/*` must update the mapped `docs/concepts/*.md`, `docs/tutorials/*.md`, `docs/guides/*.md`, `docs/api/*.md`, and `docs/reference/glossary-and-units.md` pages in the **same pull request**.
2. **Register New Python Submodules in `docs/api/*.md`**:
   - Because `src/spyres/<pkg>/__init__.py` uses Google-style attribute re-exports (`Symbol = submod.Symbol`), `mkdocstrings` (`griffe`) renders classes and functions from explicit submodule directives (`::: spyres.<pkg>.<submod>`). Any pull request adding a new public submodule `src/spyres/<pkg>/<submod>.py` must add `::: spyres.<pkg>.<submod>` to its mapped `docs/api/*.md` page.
3. **Record Numerical Tolerances, Known Gaps & Upstream Discrepancies Accurately**:
   - Any pull request documenting a numerical tolerance ruling or an upstream Fortran MESA convention discrepancy must cite an upstream `<module>/private/<file>.f90:<line>` that resolves at the pinned release and update `notes/DECISIONS.md` (`#145`).
   - Never write `"verified"`, `"parity"`, `"golden"`, `"green"`, or `"complete"` in `docs/` about anything not measured against real MESA `26.4.1`, and never hand-type status scorecards (all progress and case tables are script-generated under `#143` and `#174`). Self-generated `SPYRES` benchmark numbers must be labelled `"regression snapshots"`, never `"golden"` or `"Fortran MESA"` (`#146`).
   - Any validation figure in `docs/` must be produced by running the `SPYRES` code under test and overplotting an independent reference; conceptual illustrations must carry `"schematic"` in the caption and must never appear in a verified-values table (`#142`, `#173`).
4. **Preserve De-Waved User Framing & Public-Facing Prose Hygiene**:
   - User-facing documentation (`docs/index.md`, `docs/getting-started/`, `docs/concepts/`, `docs/tutorials/`, `docs/guides/`, `docs/api/`, `docs/benchmarks/`, `docs/reference/`) must organize content by astrophysical and numerical domain rather than internal porting waves (`Wave 1` through `Wave 5`), and must contain zero prose em-dashes and zero machine-specific filesystem paths.
5. **Pass the Automated Snippet & Strict MkDocs Gates**:
   - Run and pass both the automated documentation test suite and the strict MkDocs site build before merging:
     ```bash
     pytest tests/test_docs_snippets.py -v
     mkdocs build --strict
     ```
