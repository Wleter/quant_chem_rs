<!-- synced: 57ab6c9 -->
# Workspace overview

Rust workspace for quantum-chemistry electronic-structure calculations: Gaussian-basis molecular
integrals, Hartree–Fock, coupled cluster (CCSD, CCSD(T)), and potential energy curves/surfaces
built from single-point energies. The project has just started (crates `qc_utils`, `qc_integral`
with the Boys function only). The plan, all open decisions and the feature catalogue are in
`roadmap.md`.

Edition 2024, resolver 3. `faer` 0.24 is the only workspace dependency so far (built at
`opt-level = 3` in dev profile). Formatting: `cargo +nightly fmt --all` with `rustfmt.toml`
(`max_width = 125`, `comment_width = 100`, module-granularity vertical imports, wrapped comments,
formatted doc-comment code), same as `coupled_chan_rs`. No `.cargo/config.toml` yet (roadmap D25).

## Principles (decided)

Full text in `roadmap.md` "Principles":
1. Pure Rust; no bindings to quantum-chemistry libraries. Small pure-Rust crates only after
   evaluation and agreement.
2. Modern user interaction: library-first, declarative modern input with schema, structured
   output, clear errors, resolved input and version recorded with every result.
3. Performance in hot spots designed in and benchmarked (`references/performance.md`),
   always tested against a simple reference path.

## Crates

| Crate | Path | Purpose |
|-------|------|---------|
| `qc_utils` | `crates/qc_utils` | Shared helpers: `approx_eq!`, `assert_approx_eq!` |
| `qc_integral` | `crates/qc_integral` | McMurchie–Davidson integrals; so far Boys function (reference + `BoysTable`) |

## Dependency layers

`qc_utils` and `qc_integral` are independent leaf crates (`qc_integral` uses `qc_utils` only as
a dev-dependency). Workspace dependencies: `faer`, `criterion`, `qc_utils` (path).

## Decided conventions

- Integral engine: own McMurchie–Davidson in crate `qc_integral` (D1).
- Crate names: prefix `qc_`. `qc_integral` owns `Shell`/`PointCharge` (pure atomic units), `qc_utils` holds shared helpers (D23, rest open).
- Boys function: series/asymptotic reference path + tabulated Taylor fast path tested against it (D2).
- Basis functions: Cartesian and spherical supported; integrals computed in Cartesian, then transformed (D3).
- Ordering/normalisation: PySCF/libcint — Cartesian lexicographic (`xx, xy, xz, yy, yz, zz`), spherical `m = −l..l` but p as `x, y, z`, Cartesian components with axial `x^l` normalisation (D4).
- Test helper: `assert_approx_eq!` copied from `cc_math_utils` into `qc_utils` (D22).
- Benchmarks: `criterion`.

Each further decision from `roadmap.md` (D3–D10, D14, D16–D17, …) is recorded here as one
line once the author makes it, e.g. `ERI notation: chemists' (ij|kl), 8-fold packed (D7)`.
See `skills/rust-dev-workflow/references/quantum-chemistry.md` for what each convention means.

## Error handling (decided 2026-12-14, roadmap D21)

Same rules as proposed for `coupled_chan_rs`:
1. **Panic** for programmer errors and broken invariants: violated API preconditions,
   dimension/shape mismatches, impossible internal states. Document each with `# Panics`.
2. **Return `Result`** for failures caused by external data: input files, basis-set files,
   geometry parsing, unknown elements/basis names. The error says what in the input was wrong.
3. **Return `Result`/`Option`** for numerical outcomes a caller may handle: SCF
   non-convergence, linear dependence beyond the threshold, iterative solver failure. This matters
   for PES scans, where one failing point must not abort the scan.
4. Library crates use small typed errors (`enum` derived with `thiserror`). Application crates
   (CLI, drivers) use `anyhow` with `.context(...)`.

## Per-crate context status

| Crate | File |
|-------|------|
| `qc_utils` | `qc_utils.md` |
| `qc_integral` | `qc_integral.md` |

## Build and test notes

- Rust toolchain comes from the author's nix flake, not from `PATH`:
  `nix develop ~/Documents/nixos#rust --command cargo ...` (same flake as `coupled_chan_rs/.envrc`).
- Python reference scripts live in `reference_scripts/`; dependencies (mpmath, pyscf) in
  `pyproject.toml`, pinned by `uv.lock`, env in gitignored `.venv`: `uv run reference_scripts/<script>.py`.
- Benchmarks: `cargo bench -p <crate> --bench <name>` (criterion 0.8, workspace dependency).
