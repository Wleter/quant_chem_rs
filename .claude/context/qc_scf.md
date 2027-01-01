<!-- synced: 26cf0cd -->
# qc_scf

The self-consistent-field procedure, independent of the Hamiltonian (R5, option A): what a molecule
in a basis gives, orbitals and densities, guesses and settings. Hartree–Fock lives in
`qc_hartree_fock`, DIIS in `qc_iteration`. Entry points: `ScfSystem`, `Orthogonalization`,
`Orbitals`, `Density`, `ScfSettings`, `Guess`, `Convergence`, `Acceleration`, `iterate`, `ScfMethod`.

**Depends on (internal):** `qc_basis` (parses the SAP data), `qc_iteration`, `qc_operator`, `qc_matrix`, `qc_parallel`,
`qc_molecule`, `qc_shell`, `qc_symmetry`, `qc_utils` (`input`) (dev: `qc_basis` with `test-utils`) ·
**Used by:** `qc_hartree_fock`, `qc_properties`, `qc_orbital_integrals`, `qc_calculation`

## Modules

- `orthogonalization` — `Orthogonalization`: `X = U diag(X_b)` with `XᵀSX = 1`, D10 rule per symmetry block.
- `system` — `ScfSystem` (`commutator` keeps only elements within symmetry blocks, see qc_hartree_fock.md, Cholesky): S, h = T + V, `X`, nuclear repulsion, electron counts, the borrowed `AoBasis`; method-independent.
- `density` — `Density` (D8); a closed shell stores one matrix. Equality compares both spins, not the storage.
- `iterate` — the loop of all SCF methods over the trait `ScfMethod` (one or two sets of orbitals), `ScfSolution`, `ScfError`.
  `ScfMethod::threads` (default serial) are used by DIIS (M9.2).
  `FilledOrbitals { full, half }`: `half` holds one electron of two (open shell of ROHF), empty for RHF and UHF.
- `orbitals` — `Orbitals`: diagonalisation per block, merged in ascending energy, labels such as `1σg`.
- `convergence` — `Convergence` (no `Default`, author's choice), `ScfIteration`, the record of one iteration.
- `settings` — `ScfSettings<O>` (`O` = `SpinOccupation` for methods with orbitals per spin), `Guess`, `Acceleration`, `Damping`,
  `LevelShift`, `Active` (when an aid is on, decided per iteration).
- `occupation` — `Occupation`, `SpinOccupation`: counts of occupied orbitals of one spin per species, a pair counted once.
- `sap` — crate-private `screening_potential(atoms)` (without the core's charges for atoms with ECPs), parses the bundled HelFEM data once.
- `data/sap/` — SAP potentials for Z = 1–118 in BSE JSON and their licence, written by `reference_scripts/bse_data.py`. Only
  HelFEM is compiled in; GRASP (relativistic) waits for D27.
- `input` — the `scf` input section, `ScfInput<O>` with `to_settings`. `overlap_threshold` and `stability` are read by the caller;
  species and electron counts are checked by the SCF method.

## Conventions and invariants

- `ScfSystem::new` takes `&CorePotentials` (default: none), adds them to h and panics if they don't fit `Atom::core_electrons` of the molecule.
- Orbitals with angular momentum (M15.10b): nothing in the loop changes, matrices are blocks as before. `Guess::Density` goes through `ScfSystem::without_mixing` then, because orbitals with `m` can only come from a density without elements between
  different `m` (density with πx/πy mixing, or of a molecule in another direction in a scan). `ScfSystem::symmetry()` tells the form.
- `OccupationError::NotSpecies` names a species the orbitals have (`π+` for `π`, and the other way round).
- `ScfSystem` borrows its `AoBasis` like `EriTensor` (R3). It panics if `UᵀhU` couples blocks above 1e-8 relative (symmetry
  of another molecule).
- `Orthogonalization`: the overlap threshold is absolute and an explicit argument (no default).
  `X` is `N × n_orbitals`, so MO counts come from it, never from `N`. The error of `XᵀSX = 1`
  grows as 1/(smallest kept eigenvalue), up to about 1e-8 at the threshold 1e-8.
- `ScfError::HalfFilledPair` whenever the iterations end (converged or not) with one orbital of a `Λ > 0` pair occupied by the
  electrons of one spin, for every method (author, M8). `Orbitals::occupation` counts such a pair as full.
- The two orbitals of a `Λ > 0` pair have matching signs; the stability analysis of real orbitals relies on it.
- SAP with ECPs (D34): charges sorted by exponent, the tightest are dropped until their sum first reaches `−N_core`, the last one in part. The charges alternate in sign, so
  later crossings exist: cutting at the last one was equal or worse for all 8 molecules of the D34 probe (AgH starts 4.2 instead of 0.26 Eₕ too high).
- SAP: `sap_hamiltonian` = core Hamiltonian + attraction to the screening charges, computed on demand. Ghosts have none.
- `iterate`: order per iteration is DIIS on the raw Fock matrices, damping with the previous unshifted ones, then level shift.
  DIIS sees the matrices of all sets joined by columns. `iterate` ignores `ScfSettings::occupation`; `ScfMethod::occupy` applies it.
- Level shift `b(S − S Q S)`, `Q` = `P^σ`, or `P/2` for shared orbitals, so half-filled ones are raised by `b/2`; removed from the
  final energies. A strong shift that stays active can hold the SCF in the configuration of its first orbitals (H2O model:
  shift 1 Eₕ ends 0.07 Eₕ higher).
- `ScfMethod::evaluate` must accept a density of another method (`Guess::Density`).

## Verification

- `iterate`: two coupled sets over H2 and a set with half-filled orbitals over H2O, orbital energies vs. newly built Fock matrices
  (1e-8), equal energy with and without DIIS, damping, shift (1e-10). One set also by the RHF tests.
- Input: defaults, unit conversion vs. CODATA 2022 (1e-11), round trip, every schema violation with its path.
- Orthogonalisation: 2 × 2 closed forms on both sides of the threshold; H2O cc-pVDZ `XᵀSX = 1` (1e-13); duplicated and nearly
  equal shells drop the expected number, the same with and without symmetry, spherical and Cartesian (D10).
- Occupations: N2 ground and πu→πg configurations, round trip, every error.
- `Orbitals`: H2 STO-3G closed form (1e-14); `CᵀSC = 1`, `FC = SCε` (1e-12); tilted N2 with D∞h: energies as without symmetry (1e-11).
- SAP orbital energies are tested in `qc_hartree_fock` (with the RHF references, and with ECPs in `tests/core_potentials`).
