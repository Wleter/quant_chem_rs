<!-- synced: f7cbe45 -->
# Workspace overview

Rust workspace for quantum-chemistry electronic-structure calculations: Gaussian-basis molecular
integrals, Hartree–Fock, coupled cluster (CCSD, CCSD(T)), and potential energy curves/surfaces
built from single-point energies. M1–M7 are done: RHF single points
and scans through `qc_cli`. Principles, decisions, features and milestones are in
`roadmap.md`.

Edition 2024, resolver 3. The whole dev profile has `opt-level = 3` (author, 2026-12-23): generic `faer` code is compiled
in the crate that instantiates it, at that crate's level, so optimising only the package `faer` had little effect.
`rustfmt.toml` needs nightly (`max_width = 125`, `comment_width = 100`, module-granularity
vertical imports, wrapped comments), same as `coupled_chan_rs`.

## Crates

| Crate | Purpose |
|-------|---------|
| `qc_utils` | `approx_eq!`, `assert_approx_eq!`; feature `input`: schema-checked deserialisation; feature `memory`: `MemoryBudget` |
| `qc_matrix` | Own dense `f64` matrix types, column-major; the only crate that uses faer (D26) |
| `qc_shell` | Basis functions: `Shell`, `AoBasis`, component order, spherical transformation |
| `qc_integral` | McMurchie–Davidson integrals: Boys function, V, `EriTensor` |
| `qc_operator` | One-electron operators as local rules and potentials, `basis.matrix(&op)` |
| `qc_molecule` | Elements, atoms (ghosts), validated `Molecule`, nuclear repulsion, `molecule` input, `.xyz` |
| `qc_basis` | BSE JSON basis sets, inline shells, the `AoBasis` of a molecule |
| `qc_symmetry` | Point-group symmetry: detection, symmetry-adapted functions in labelled blocks (linear and planar Cs so far) |
| `qc_jk` | Coulomb and exchange matrices: `JkBuilder` trait, in-core `InCoreJk` |
| `qc_iteration` | Iterative numerical methods: `Diis`, Davidson's `lowest_eigenpairs` |
| `qc_scf` | The SCF procedure independent of the Hamiltonian: `ScfSystem`, `Orbitals`, `Density`, guesses, settings |
| `qc_hartree_fock` | Hartree–Fock methods: `rhf`, `uhf`, `rohf`, stability analysis |
| `qc_properties` | Properties from a density: dipole moment, Mulliken and Löwdin charges |
| `qc_cli` | The command line program: `run`, `check`, `schema` |
| `qc_scan` | Which geometries a potential energy scan computes: grids of named variables and coordinates (diatomic, Jacobi, formulas, geometry lists) |
| `qc_calculation` | A calculation as a whole: `CalculationInput` → `ResolvedInput`, `SystemSummary`, `run` → `CalculationOutput` |

All under `crates/<name>`, each with a context file `<name>.md` here.

## Dependency layers

`qc_utils` and `qc_matrix` are leaf crates; `qc_molecule` depends on `qc_utils` (`file-hash`). `qc_shell` depends on `qc_matrix`;
`qc_integral` on `qc_shell`, `qc_matrix` and `qc_utils` (`memory`); `qc_basis` on `qc_shell` and
`qc_molecule` (`qc_operator` only for tests); `qc_operator` on `qc_shell`, `qc_integral`, `qc_matrix`
and `qc_molecule`; `qc_symmetry` on `qc_matrix`, `qc_molecule`, `qc_shell`; `qc_jk` on `qc_integral`, `qc_matrix` and `qc_shell`; `qc_iteration` on
`qc_matrix`; `qc_scf` on `qc_basis`, `qc_iteration`, `qc_operator`, `qc_matrix`, `qc_molecule`, `qc_shell`, `qc_symmetry`;
`qc_hartree_fock` on `qc_scf`, `qc_iteration`, `qc_jk`, `qc_matrix`, `qc_symmetry`; `qc_properties` on `qc_scf`, `qc_operator`, `qc_symmetry`, `qc_matrix`, `qc_molecule`, `qc_shell`. `qc_calculation` on `qc_scan`, `qc_basis`, `qc_hartree_fock`, `qc_integral`, `qc_iteration`, `qc_jk`, `qc_matrix`, `qc_molecule`, `qc_operator`, `qc_properties`, `qc_scf`, `qc_shell`, `qc_symmetry`, `qc_utils`; `qc_cli` on `qc_calculation`, `qc_scan` and `qc_utils`.
`qc_scan` on `qc_molecule`, `qc_symmetry` and `qc_utils` (`input`, `file-hash`). Elsewhere `qc_utils` is a
dev-dependency. Workspace dependencies: `faer` (only `qc_matrix`), `thiserror` 2, `serde`,
`serde_json`, `schemars` 1.2, `jsonschema` 0.66, `json5` 1.3, `criterion` 0.8, `sha2` 0.10 (`qc_utils` feature `file-hash`), `gauss-quad` 0.3 (`qc_scan`, pure Rust, brings in `nalgebra`; author, 2026-12-23), `sysinfo` 0.39 (feature `system` only), `log` 0.4, `clap` 4.6, `jiff` 1, `toml` 1.2 (parsing only) and `anyhow` (`qc_cli`), `unit_systems`
(git, `coupled_chan_rs` rev `448834e`, feature `au`), the `qc_*` path crates. Python
(`pyproject.toml`, `uv.lock`): `mpmath`, `pyscf`, `basis-set-exchange`; group `analysis` (not installed by default):
`matplotlib`, `scipy`, `ipykernel`, for plots of results.

## Decided conventions

- Units: Hartree atomic units internally (bohr, Eₕ). Conversions and constants only through
  `unit_systems` (CODATA 2022); bump its pinned `rev` only deliberately. Geometry input has an
  explicit required `unit`; `.xyz` files are in Å. PySCF uses CODATA 2010 bohr, so PySCF
  reference geometries are given in bohr (D6).
- Integrals: own McMurchie–Davidson in `qc_integral`, Boys reference + tabulated fast path
  (D1, D2). Neither `qc_shell` nor `qc_integral` (owns `PointCharge`) knows a molecule type.
- Basis functions: Cartesian and spherical, kind required per shell (`ShellKind`); computed in
  Cartesian, then transformed (D3).
- Ordering/normalisation (D4): PySCF/libcint order (Cartesian lexicographic, spherical
  `m = −l..l`, p as `x, y, z`); Cartesian components with axial `⟨x^l|x^l⟩ = 1` for every `l`.
  Compare Cartesian matrices with PySCF after scaling by `√((2l+1)/(4π))` per `l ≥ 2` index.
- AO order: atoms in input order, per atom shells by `l` ascending, file order within equal `l`
  (PySCF). Molecules kept as given; ghost atoms have basis functions, no charge.
- Basis sets (D5): user-provided BSE "complete" JSON, strict serde types, no bundled library;
  inline shells in the input; ECP/`sto` elements are an error only when used. Details in
  `qc_basis.md`.
- ERIs (D7, M3.2): chemists' `(ij|kl)`; in-core 8-fold packed `EriTensor` with Schwarz
  screening (default `τ = 1e-12`, tests use `τ = 0`). SCF reaches the integrals only through the
  J/K trait in crate `qc_jk` (several symmetric densities in, J and/or K out, used as
  `&mut dyn`), so direct SCF and density fitting can be added later.
- Data computed for a basis (`EriTensor`, J/K builders, `ScfSystem`) borrows its `AoBasis` and
  exposes it (author, R3), so consumers check they use the same basis, not only the same size.
- HF variants (D9): RHF → UHF → ROHF, all through the loop `qc_scf::iterate` and its trait `ScfMethod`.
- ROHF (author, 2026-12-23, roadmap M8): high spin; `(F^α + F^β)/2` in all diagonal blocks of the effective Fock matrix (as PySCF);
  `occupation: { alpha, beta }` as UHF; stability only against ROHF determinants, eigenvalues normalised over electrons (author, 2026-12-24).
- UHF (author, 2026-12-23, roadmap M8): Π states of linear molecules use only a plane as symmetry, a half-filled pair with
  full linear symmetry is an error; `occupation: { alpha, beta }`; one orbital list with `spin`.
- Stability analysis (author, 2026-12-23, roadmap M8): Davidson on the real orbital Hessian; `scf.stability: "none" | "check" |
  "follow"`, default none; following keeps the given symmetry and fixed occupations, a warning otherwise;
  if the SCF after a rotation fails, the unstable solution is kept with a warning.
- Orthogonalisation (D10): canonical, dropping overlap eigenvalues below ~1e-8; symmetric
  (`S^{-1/2}`) when none is dropped. Cartesian shells are orthogonalised in their normalised
  `r^{2k}Y` functions, with or without symmetry (author, 2026-12-18).
- Density matrices (D8) count electrons: `P^σ = C^σ_occ C^σ_occᵀ`, `P = P^α + P^β`. They are held
  in a `Density` struct in `qc_scf` and taken by name (`alpha()`, `total()`), never as a bare `D`.
- SCF start and convergence (D11, D12): SAP guess by default (data bundled, HelFEM fit), the previous point's density in scans; DIIS, then damping and level shifting.
- SCF settings: parameters that are generally the same may have overridable defaults (e.g. DIIS
  history); convergence thresholds are always given explicitly.
- Symmetry (D13): for orbital labels and occupations first. Linear molecules (atoms included) by
  `|Λ|` and g/u, planar ones by `A′`/`A″`. Labels are an own type (`Ω` later, with spin-orbit
  coupling). The user's frame is kept (no reorientation); symmetry is explicit
  (`Symmetry::detect`, `Symmetry::None`), default in input: detect (author, 2026-12-18); a fixed plane
  `{ plane: "xz" }` keeps labels along scans (2026-12-23).
- Crates (author, 2026-12-18): each crate has one precise intent its name states; generic
  numerical methods get their own crates (e.g. `qc_iteration`), not a home in a physics crate.
- Basis (author, 2026-12-17): public functions take an `AoBasis` (crate `qc_shell`), not `&[Shell]`.
- Operators (author, 2026-12-17; roadmap R2): one-electron matrices come from operators in
  `qc_operator`: the caller writes the matrix element (a local rule or a sum of potentials), the
  computation is hidden. New one-electron integrals are added there.
- Dense matrices (D26): `qc_matrix` types only; no other crate names faer. New matrix
  operations are added to `qc_matrix` when first needed.
- Memory (author, 2026-12-15): every allocation growing faster than `N²` (ERI tensor, later
  transformed integrals, amplitudes) reserves its bytes from the calculation's shared
  `qc_utils::memory::MemoryBudget` before allocating, returns `MemoryError` when it doesn't fit,
  and holds the reservation while the data lives (such types are not `Clone`). The limit
  comes from the `memory` input entry. `N²` matrices and scratch are not tracked.
- Input (D18): JSON5 main, also TOML/JSON/JSONC; schemas generated with `schemars`, input
  sections validated with `qc_utils::input::deserialize_validated` before conversion (dotted
  error paths). Prefer flat structs with checked combinations over `anyOf`/`oneOf` shapes, whose
  errors lose their path. Single quantities as `[value, "unit"]`: `unit_systems` `Scalar<Q>`
  (features `serde`, `schemars`), sign bounds with `qc_utils::input::positive_quantity` (author,
  2026-12-21; memory has its own `MemoryInput`, `unit_systems` has no byte units).
- serde and schemars: always derive `Serialize`/`Deserialize`/`JsonSchema` (author,
  2026-12-14); custom behaviour through attributes, not hand-written impls or `schema_with`.
- Licences: the project has none for now (author, 2026-12-17). Third-party data gets its licence
  text in the same directory; data from the Basis Set Exchange is written by
  `reference_scripts/bse_data.py`, which adds it.
- Dependencies: `jsonschema` always with `default-features = false, features =
  ["resolve-file"]` (no web stack, author 2026-12-14). New dependencies only after agreement.
- Build (D25): `-C target-cpu=native`; profile `release-lto` beside `release`, benefit to be
  measured. Benchmarks with `criterion`.
- Output (D19, 2026-12-21): single points as one JSON file with a generated schema, atomic units
  declared once (`units`), written also on failure (`status`); content selected by flags with
  defaults, overridable in the input; log on stderr only (`-v`/`-q`).
- Interface (D20, 2026-12-21): library-first, CLI (`clap`) main for now, Python later; crates
  `qc_calculation` (input → calculation → result) and `qc_cli`. Input has sensible defaults
  (thresholds included) recorded in the resolved input; `charge`/`multiplicity` in `molecule`;
  `memory` as `[8, "GiB"]` (binary units only), default half of total physical memory (`sysinfo`).
  Progress via the `log` facade in libraries, own stderr logger in `qc_cli`; existing output
  needs `--force`.
- Files named in inputs (author, 2026-12-21): paths stay as written in the resolved input, each
  with its SHA-256 beside it (`xyz_file_sha256`, `file_sha256`); a given hash must match the file.
- Scans (D24, 2026-12-23): grids are trees of `cartesian`, `line`, `sum` over ranges, quadrature nodes and
  given values; points are named by 1-based index. Jacobi: `r` first → second diatom atom, `R` from its
  centre of mass to the atom, `θ = 0` on the second one's side. A point starts from the previous converged one, or
  from the first of the current line if that is closer. Results: a directory per scan, shared by processes through
  file locks; densities in `safetensors`, everything else in JSON; tables by `qc_cli collect` (bohr, degrees, Eₕ).
- Properties (author, 2026-12-23): own crate `qc_properties`, from any `Density`. Dipole in e a₀ about the origin of the
  input coordinates (centre of mass maybe later), from − to +. Löwdin charges in the normalised `r^{2k}Y` functions of
  Cartesian shells (as D10), so they don't depend on the orientation.
- Parallelism (D15 open): shared-memory and distributed CPU plus GPU wanted eventually.

Each further decision from `roadmap.md` is recorded here as one line once the author makes it.
See `skills/rust-dev-workflow/references/quantum-chemistry.md` for what each convention means.

## Error handling (decided 2026-12-14, roadmap D21)

1. **Panic** for programmer errors and broken invariants: violated API preconditions,
   dimension/shape mismatches, impossible internal states. Document each with `# Panics`.
2. **Return `Result`** for failures caused by external data: input files, basis-set files,
   geometry parsing, unknown elements/basis names. The error says what in the input was wrong.
3. **Return `Result`/`Option`** for numerical outcomes a caller may handle: SCF
   non-convergence, linear dependence beyond the threshold, iterative solver failure, memory
   budget exceeded. This matters for PES scans, where one failing point must not abort the scan.
4. Library crates use small typed errors (`thiserror` enums). Application crates (CLI, drivers)
   use `anyhow` with `.context(...)`.

## Build and test notes

- The toolchain comes from the author's nix flake. Use `.claude/scripts/check.sh` (fmt, tests,
  clippy, rustdoc, pyright; `--help`) and `.claude/scripts/cargo.sh <args>` for anything else
  (single tests, `bench -p <crate> --bench <name>`). Profiling: `.claude/scripts/profile.sh`, see
  "Profiling" in the skill's `references/performance.md`.
- Input files: small ones with PySCF references in `test_inputs/` (run by `qc_cli/tests/input_files.rs`), full
  problems in `example_inputs/`, plotted by `example_analysis/` (uv group `analysis`), basis sets in `basis_files/`.
- Python reference scripts in `reference_scripts/`, run with `uv run reference_scripts/<name>.py`;
  env in the gitignored `.venv`. Scripts import shared helpers from `one_electron_integrals.py`.
  Generated Rust files are included as `#[rustfmt::skip] mod reference_values;`.
- Tests needing H/O molecules in STO-3G or cc-pVDZ use `qc_basis::test_utils` (dev-dependency
  `qc_basis = { workspace = true, features = ["test-utils"] }`); don't copy the helpers.
