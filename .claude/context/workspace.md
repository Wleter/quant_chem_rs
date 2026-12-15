<!-- synced: 400296b -->
# Workspace overview

Rust workspace for quantum-chemistry electronic-structure calculations: Gaussian-basis molecular
integrals, Hartree–Fock, coupled cluster (CCSD, CCSD(T)), and potential energy curves/surfaces
built from single-point energies. Early stage: crates `qc_utils`, `qc_integral` (Boys function,
shells, one-electron integrals S/T/V, Cartesian and spherical), `qc_molecule` (molecules,
nuclear repulsion), `qc_basis` (BSE basis-set files, shells for a molecule). M1 and M2 are
done, M3 (ERIs) is in progress. The plan, all open decisions and the
feature catalogue are in `roadmap.md`.

Edition 2024, resolver 3. `faer` 0.24 is built at `opt-level = 3` in the dev profile. Formatting: `cargo +nightly fmt --all` with `rustfmt.toml`
(`max_width = 125`, `comment_width = 100`, module-granularity vertical imports, wrapped comments,
formatted doc-comment code), same as `coupled_chan_rs`. `.cargo/config.toml` sets
`-C target-cpu=native`; extra profile `release-lto` (D25).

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
| `qc_utils` | `crates/qc_utils` | Shared helpers: `approx_eq!`, `assert_approx_eq!`; feature `input`: schema-checked deserialisation; feature `memory`: `MemoryBudget` |
| `qc_matrix` | `crates/qc_matrix` | Own dense `f64` matrix types (`Matrix`, `MatrixRef`, `MatrixMut`), column-major; the only crate that uses faer (D26) |
| `qc_integral` | `crates/qc_integral` | McMurchie–Davidson integrals; Boys function (reference + `BoysTable`), `Shell`, `PointCharge`, S, T, V (Cartesian and spherical), in-core `EriTensor` (8-fold packed, Schwarz screening) |
| `qc_molecule` | `crates/qc_molecule` | Elements, atoms (ghosts), validated `Molecule`, nuclear repulsion, `molecule` input section, `.xyz` |
| `qc_basis` | `crates/qc_basis` | BSE "complete" JSON basis sets → `ContractedShell`s per element; ECP/STO elements rejected on lookup; inline shells; `molecule_shells` in AO order |

## Dependency layers

`qc_utils`, `qc_matrix` and `qc_molecule` are independent leaf crates. `qc_integral` depends on
`qc_matrix` and `qc_utils` (feature `memory`; elsewhere `qc_utils` is a dev-dependency); `qc_basis` on `qc_integral` and
`qc_molecule`. Workspace dependencies: `faer` (only in `qc_matrix`), `thiserror` 2, `serde` (derive), `serde_json`, `schemars` 1.2,
`jsonschema` 0.66 (no default features, `resolve-file`; no HTTP), `json5` 1.3, `criterion`,
`qc_utils`, `qc_matrix`, `qc_integral`, `qc_molecule` (path), `unit_systems` (git, `coupled_chan_rs` rev
`448834e`, feature `au`; used by `qc_molecule`). Python (`pyproject.toml`): `mpmath`, `pyscf`,
`basis-set-exchange` (fixture generation, later the format converter; added 2026-12-15).

Input sections are validated against their generated schema with
`qc_utils::input::deserialize_validated` before conversion, so errors carry dotted paths
(`atoms.1.element`). `anyOf`/`oneOf` violations (enums with data, untagged enums, optional
structs) are skipped and left to serde, as in `coupled_chan_rs` `cc_calculations::problems`;
serde's error then has no path. Prefer input shapes that avoid `anyOf`/`oneOf` where a flat
struct with a checked combination works (as `MoleculeInput` does). Exceptions handled: unit
enums with documented variants (`oneOf` of `const`s) are reported like `enum`; optional enum
fields use `#[serde(default)]` + `#[schemars(with = "T")]` to avoid `anyOf [T, null]`. A value
that may be a number or a string is a newtype over `serde_json::Value` with
`#[schemars(extend("type" = ["number", "string"]))]` (`qc_basis::input::InlineNumber`).

## Decided conventions

- Integral engine: own McMurchie–Davidson in crate `qc_integral` (D1).
- Crate names: prefix `qc_`. `qc_integral` owns `Shell`/`PointCharge` (pure atomic units), `qc_utils` holds shared helpers (D23, rest open).
- Boys function: series/asymptotic reference path + tabulated Taylor fast path tested against it (D2).
- Basis functions: Cartesian and spherical supported; integrals computed in Cartesian, then transformed (D3). Kind per shell, required in `Shell::new(center, l, kind, …)` (`ShellKind`, author 2026-12-15).
- Ordering/normalisation: PySCF/libcint — Cartesian lexicographic (`xx, xy, xz, yy, yz, zz`), spherical `m = −l..l` but p as `x, y, z`, Cartesian components with axial `x^l` normalisation for every `l` (`⟨x^l|x^l⟩ = 1`, dxy norm 1/3). This differs from PySCF for `l ≥ 2` (PySCF: `⟨x^l|x^l⟩ = 4π/(2l+1)`); compare Cartesian matrices with PySCF after scaling by `√((2l+1)/(4π))` per `l ≥ 2` index (D4, confirmed 2026-12-15).
- Test helper: `assert_approx_eq!` copied from `cc_math_utils` into `qc_utils` (D22).
- Units: Hartree atomic units internally (bohr, Eₕ). Conversions and constants only through
  `unit_systems` (CODATA 2022) from `coupled_chan_rs`, git dependency pinned by `rev` to a
  commit of its `experimental` branch, currently `448834e` (bumped by the author 2026-12-14;
  D6, D22). Bump the `rev` only
  deliberately. Geometry input: explicit required `unit` for the whole geometry (`bohr`,
  `Angstrom`, `nm`, `pm`); `.xyz` files in Å. PySCF uses CODATA 2010 bohr, so PySCF reference
  geometries are given in bohr.
- serde and schemars: always derive `Serialize`/`Deserialize`/`JsonSchema` (author's
  preference, 2026-12-14). Custom behaviour through attributes (`#[serde(try_from/into)]`,
  `#[schemars(extend(...), description = ...)]`), not hand-written impls or `schema_with`.
- Input files (D18): JSON5 main, also TOML/JSON/JSONC by extension; schemas generated with
  `schemars`, referenced via `$schema`; style as `coupled_chan_rs/inputs/` and
  `coupled_chan_cli`. Single quantities as `[value, "unit"]` (`unit_systems::Scalar`).
- Molecule: kept as given (no recentring); ghost atoms have basis functions, no charge.
- AO order: atoms in input order, per atom shells by `l` ascending, file order within equal `l`
  (matches PySCF).
- Benchmarks: `criterion`.
- ERIs: chemists' notation `(ij|kl)`; in-core 8-fold packed first, used through an abstraction
  (Fock/J-K build) that direct SCF and density fitting can implement later (D7, 2026-12-15).
- Build: `-C target-cpu=native` for every build (`.cargo/config.toml`); profile `release-lto`
  (fat LTO, 1 codegen unit) beside `release`, benefit to be measured (D25, 2026-12-15).
- Parallelism direction: shared-memory and distributed CPU plus GPU wanted eventually (D15
  still open).
- Dense matrices (D26, 2026-12-15): own types in `qc_matrix` — `Matrix` owns a column-major
  `Vec<f64>`, borrowed views `MatrixRef` (column- or row-major strides) and `MatrixMut`
  (column-major blocks); `f64` only for now (generic element type tracked in the todo list).
  faer is the backend, used only inside `qc_matrix` through zero-copy views; no other crate
  names faer types. New matrix operations are added to `qc_matrix` when first needed.
- Memory (author, 2026-12-15): every allocation that grows faster than `N²` (ERI tensor, later
  transformed integrals, amplitudes) reserves its bytes from one shared
  `qc_utils::memory::MemoryBudget` per calculation before allocating, gets a `MemoryError`
  (purpose and sizes in the message) when it doesn't fit, and holds a `MemoryReservation`
  (released on drop) as long as the data lives; such types are not `Clone`. The limit will
  come from a `memory` input entry (M6). `N²` matrices and scratch are not tracked.
- In-core ERIs and J/K (M3.2, 2026-12-15): 8-fold packed ERI tensor in `qc_integral`; Schwarz
  screening with default threshold `1e-12`, configurable (tests compare with `τ = 0`); the J/K
  abstraction is a trait (`JkBuilder`-like, several symmetric densities in, J and/or K per
  density out, J and K separate, used as `&mut dyn`) in a new crate `qc_scf` with the in-core
  implementation; its matrices are `qc_matrix` types.
- Basis sets: user-provided Basis Set Exchange "complete" JSON files following the BSE JSON
  Schema (numbers as strings, sp shells fused as `[0, 1]`); no bundled basis library, only test
  fixtures; strict serde validation; shells can also be given inline in the input.
  Cartesian/spherical per the file's `function_type`, optional input override, error for plain
  `gto` with `l ≥ 2` without override. Other formats are converted to this JSON with a Python
  tool based on the `basis_set_exchange` library (D5). An element with ECP or `sto` data
  lets the file parse but is an error when used (per element, 2026-12-15). Inline shells
  accept BSE style (Z keys, string numbers) and symbol keys / JSON numbers; an element given
  inline replaces the file's entry (2026-12-15).
- Approved dependencies (add when first used): `serde`, `serde_json`, `schemars` 1.x,
  `thiserror`, `unit_systems` features `serde` + `schemars`; dev `json5`. `jsonschema` 0.66 (bumped by the author 2026-12-15) for
  validating input against generated schemas, always with
  `default-features = false, features = ["resolve-file"]` (no web dependency; author's
  instruction 2026-12-14).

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
| `qc_molecule` | `qc_molecule.md` |
| `qc_basis` | `qc_basis.md` |
| `qc_matrix` | `qc_matrix.md` |

## Build and test notes

- Rust toolchain comes from the author's nix flake, not from `PATH`:
  `nix develop ~/Documents/nixos#rust --command cargo ...` (same flake as `coupled_chan_rs/.envrc`).
- Python reference scripts live in `reference_scripts/`; dependencies (mpmath, pyscf) in
  `pyproject.toml`, pinned by `uv.lock`, env in gitignored `.venv`: `uv run reference_scripts/<script>.py`.
  Scripts may import helpers from each other (`molecule_shells.py` uses `rust_floats` and
  `to_axial_normalisation` from `one_electron_integrals.py`). Type check:
  `uvx pyright --pythonpath .venv/bin/python reference_scripts/` (0 errors). Generated Rust
  files are included as `#[rustfmt::skip] mod reference_values;`.
- Benchmarks: `cargo bench -p <crate> --bench <name>` (criterion 0.8, workspace dependency).
