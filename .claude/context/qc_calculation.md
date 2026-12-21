<!-- synced: ee84fda -->
# qc_calculation

A calculation as a whole (D20, M6): the input file (`CalculationInput`), its resolution into the
data a method needs (`ResolvedInput`), the system summary for `check` and the `system` output.
Run and output types come in M6.3. Entry points: `CalculationInput::resolve`, `ResolvedInput`,
`SystemSummary`.

**Depends on (internal):** `qc_basis`, `qc_matrix`, `qc_molecule`, `qc_operator`, `qc_scf`,
`qc_shell`, `qc_symmetry`, `qc_utils` (`input`, `memory`, `file-hash`); `sysinfo` (feature
`system` only) (dev: `json5`) · **Used by:** none yet (`qc_cli` in M6.4)

## Modules

- `input` — `CalculationInput` (`molecule`, `basis` required; `symmetry`, `memory`, `integrals`
  defaulted; `MethodInput` flattened, tag `method`, `sections_by_tag`, top level
  `unevaluatedProperties: false`), `IntegralsInput { schwarz_threshold: 1e-12 }` (≥ 0, not yet
  used), `MethodInput::Rhf { scf: ScfInput }`, `Method::Rhf { settings, overlap_threshold }`,
  `CalculationInputError` (message prefixed with the section). `resolve(self, base_dir)`: fills
  missing file hashes first (so `to_molecule`/`to_basis_set` check the same content), memory
  default `total_memory / 2` via `MemoryInput::from_bytes` (0 = `UnknownPhysicalMemory`), builds
  `Molecule`, `BasisSet`, `AoBasis`, `Symmetry`, `MemoryBudget`, `Method`. Accessors `input()`
  (resolved, re-resolves to itself), `molecule()`, `basis_set()`, `ao_basis()`, `symmetry()`,
  `memory()`, `method()`.
- `summary` — `ResolvedInput::summary() -> Result<SystemSummary, EigenError>`: basis name/version,
  `function_type` of `l ≥ 2` shells (`spherical`/`cartesian`/`mixed`, absent without them), per
  element `primitives` (distinct exponents per `l`) and `contracted` (`9s4p1d`, `3s2p1d`), per atom
  functions (shells taken from the `AoBasis` in groups of the element's shell count), α/β,
  `point_group`, per adapted block functions and orbitals (overlap computed and orthogonalised with
  the method's threshold), `n_orbitals`.

## Conventions and invariants

- Paths in the resolved input stay as written (relative to the input's directory), with SHA-256
  beside them (author, 2026-12-21); a given hash must match.
- `symmetry: "detect"` stays as written; the detected group is in the summary.
- The resolved memory is written in the largest binary unit ≥ 1 (exact below 2⁵³ B).
- Physical memory ignores cgroup limits (todo).

## Verification

- Resolution: H2O cc-pVDZ from files, every default and both hashes filled (hashes from
  `sha256sum`), memory = half of `sysinfo` total, method settings = `ScfInput::default()`.
  Resolved input serialised, validated and resolved again gives equal input, molecule, basis,
  method, memory.
- Schema paths: `(root)` for unknown keys and missing `method`, `method` for unknown methods,
  `memory.1`, `integrals.schwarz_threshold`, `scf.convergence.energy.0`, `molecule.multiplicity`.
- Errors: hash mismatch, missing basis file, element without basis, two damping conditions,
  zero memory.
- Summary: H2O cc-pVDZ against hand counts (Cs: 18 a′, 6 a″; O 14, H 5; `9s4p1d → 3s2p1d`,
  `4s1p → 2s1p`), Cartesian without symmetry (25, C1); H2 + central ghost with a doubled s shell
  (D∞h, σg 4 → 2, σu 2 → 1).
