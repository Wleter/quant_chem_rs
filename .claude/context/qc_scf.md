<!-- synced: ecc1052 -->
# qc_scf

The self-consistent-field procedure, independent of the Hamiltonian (R5, option A): what a molecule
in a basis gives, orbitals and densities, guesses and settings. Hartree–Fock lives in
`qc_hartree_fock`, DIIS in `qc_iteration`. Entry points: `ScfSystem`, `Orthogonalization`,
`Orbitals`, `Density`, `ScfSettings`, `Guess`, `Convergence`, `Acceleration`, `iterate`, `ScfMethod`.

**Depends on (internal):** `qc_basis` (parses the SAP data), `qc_iteration`, `qc_operator`, `qc_matrix`,
`qc_molecule`, `qc_shell`, `qc_symmetry` (dev: `qc_basis` with `test-utils`, `qc_utils`) ·
**Used by:** `qc_hartree_fock`, `qc_calculation`

## Modules

- `orthogonalization` — `Orthogonalization::new(&S, &SymmetryAdaptedBasis, threshold)`:
  `X = U diag(X_b)` with `XᵀSX = 1`, D10 rule per block (symmetric if the block drops nothing),
  `blocks()` = orbital columns per symmetry (empty blocks left out).
- `system` — `ScfSystem<'a>`: `new(molecule, basis, &Symmetry, threshold)`; S, h = T + V, `X`,
  nuclear repulsion, electron counts, the borrowed `AoBasis`; method-independent. Panics if
  `UᵀhU` couples blocks above 1e-8 relative (symmetry of another molecule).
- `density` — `Density` (D8): `alpha()`, `beta()`, `total()`, `spin()`, `s_squared(S)`; a closed shell stores one matrix. Equality compares
  both spins, not the storage.
- `iterate` — the loop of all SCF methods: `iterate(system, &mut dyn ScfMethod, settings)` → `ScfSolution`, `ScfError`. A
  method has one or two sets of orbitals and supplies `occupy` and `evaluate`. The occupied orbitals of a set are `FilledOrbitals { full, half }`:
  `half` holds one electron of two (the open shell of ROHF), empty for RHF and UHF. `ScfError::HalfFilledPair` whenever the
  iterations end (converged or not) with one orbital of a `Λ > 0` pair occupied by the electrons of one spin (`full`, or `full` + `half`),
  for every method (author, M8).
- `ScfSettings<O = Occupation>`: `O` = `SpinOccupation` for methods with orbitals per spin.
- `orbitals` — `Orbitals::of(system, fock)`: diagonalisation per block of `XᵀFX`, merged in
  ascending energy (stable), `N × n_orbitals` coefficients, `labels()` = `OrbitalLabel`
  (number per symmetry + `SymmetryLabel`, `1σg`); the two orbitals of a pair have matching signs; `occupied(&Occupation, n)` = indices (validates
  per-symmetry counts each call), `occupation(indices)` = counts back (a half-filled pair counts as
  full), `coefficients_of(indices)`, `remove_level_shift(occupied, b)` (empty orbitals − b, half-filled − b/2,
  re-sorted and renumbered, indices mapped).
- `convergence` — `Convergence` (no `Default`, author's choice); `ScfIteration` (total energy, change,
  commutator), the record of one iteration for every SCF method.
- `settings` — `ScfSettings` (`new(convergence)` fills in defaults), `Guess::{Core, Sap, Density}`,
  `Acceleration::{None, Diis}`, field `occupation` (default aufbau).
  `Damping { factor, active }` (`mix` of Fock matrices), `LevelShift { shift, active }` (`matrix` =
  `b(S − S Q S)`, `Q` = `P^σ`, or `P/2` for shared orbitals, so half-filled ones are raised by `b/2`), `Active::{Always, Iterations(n), CommutatorAbove(x)}`, decided per iteration;
  fields `damping`, `level_shift`, `None` by default (M5.5). Invalid factors/shifts panic.
- `occupation` — `Occupation::{Aufbau, PerSymmetry(BTreeMap<species, count>)}` (M5.4), counts of
  occupied orbitals of one spin per species, a pair counted once; `OccupationError`.
  `MoreBetaThanAlpha` is only returned by ROHF.
- `sap` — crate-private `screening_potential(atoms)`, parses the bundled HelFEM data once.
- `data/sap/` — SAP potentials for Z = 1–118 in BSE JSON (HelFEM non-relativistic, GRASP
  relativistic) and their licence, written by `reference_scripts/bse_data.py`. Only HelFEM is
  compiled in; GRASP waits for D27.
- `input` — the `scf` input section (M6.1): `ScfInput<O>` (`O` = form of `occupation`: flat map by default, `SpinOccupationInput`
  `{ alpha, beta }` for methods with orbitals per spin; `to_settings` for each; all entries defaulted, container
  `serde(default)`; `overlap_threshold` 1e-8 is read by the caller for `ScfSystem::new`),
  `ConvergenceInput` (defaults `[1e-10, "Hartree"]`, `[1e-7, "Hartree"]`, 100; partial overrides;
  energies are `unit_systems` `Scalar<Energy>`, converted to Eₕ in `to_settings`, `ScfInputError::Unit`
  for units the schema didn't check), `GuessInput::{Sap, Core}`,
  `AccelerationInput::{Diis, None}` + `diis_history` (8), `stability` (`StabilityInput::{None, Check, Follow}`, read by the caller), `occupation` as label → count map,
  `DampingInput`/`LevelShiftInput` with optional `until_iteration` / `while_commutator_above`
  (both = `ScfInputError::TwoConditions`, none = always); `to_settings()`. The resolved section
  serialises back to an equal input. Species/electron-count checks stay with the SCF method.

## Conventions and invariants

- `ScfSystem<'a>` borrows its `AoBasis` like `EriTensor` (R3), exposed by `basis()`.
- `Orthogonalization`: the overlap threshold is absolute and an explicit argument (no default).
  `X` is `N × n_orbitals`, so MO counts come from it, never from `N`. The error of `XᵀSX = 1`
  grows as 1/(smallest kept eigenvalue), up to about 1e-8 at the threshold 1e-8.
- SAP: `ScfSystem::sap_hamiltonian` = core Hamiltonian + attraction to the screening charges
  `(c_k, α_k)`. Computed on demand, so `ScfSystem` keeps the atoms and the `AoBasis`. Ghosts have none.
- A strong shift that stays active can hold the SCF in the configuration of its first orbitals (H2O model: shift 1 Eₕ ends 0.07 Eₕ higher).
- `iterate`: order per iteration is DIIS on the raw Fock matrices, damping with the previous unshifted ones, then level shift.
  DIIS sees the matrices of all sets joined by columns, so with one set nothing changes. It ignores
  `ScfSettings::occupation`; `ScfMethod::occupy` applies it.
- `ScfMethod::evaluate` must accept a density of another method (`Guess::Density`).

## Verification

- `iterate` with two sets: coupled one-electron model over H2, orbital energies vs. newly built Fock matrices (1e-8), equal
  energy with and without DIIS, damping, shift (1e-10). One set: by the RHF tests.
- Half-filled orbitals: one-set model over H2O with 2 full and 3 half-filled orbitals, with and without DIIS and shift (energy
  1e-10, orbital energies vs. the unshifted Fock matrix 1e-8); shift and its removal for a mixed filling (1e-12); pairs filled by
  one or both spins in N2. RHF and UHF runs bit-identical to 86e36bd (H2O, O2, OH, following singlet O2; with and without aids).
- Input (M6.1): empty section = `ScfSettings::new(suggested)`, partial convergence, full section
  (Hartree and au), eV converted vs. CODATA 2022 `Eₕ = 27.211386245981 eV` (1e-11), wrong or
  non-energy units at `….1`, non-positive values at `….0`,
  incl. occupation/damping/level shift and serialisation round trip, every schema violation with
  its path, label and two-condition errors.
- Orthogonalisation: 2 × 2 closed forms for both forms of `X` and both sides of the threshold;
  H2O cc-pVDZ `XᵀSX = 1` (1e-13) and `X = Xᵀ`; with a duplicated p shell and a nearly equal pair
  of s shells exactly 4 functions are dropped and `S X Xᵀ S = S` within the threshold.
- Occupations: N2 SAP orbitals in cc-pVDZ, ground and πu→πg configurations select the expected
  labels, round trip through `occupation()`, zero counts, `A` without symmetry, every error.
- `Orbitals`: H2 STO-3G core Hamiltonian vs. the 2 × 2 closed form `(h₁₁ ± h₁₂)/(1 ± S₁₂)`
  (1e-14, labels `1σg`, `1σu`); `CᵀSC = 1`, `FC = SCε` (1e-12) for core and SAP Hamiltonians of
  H2O (Cs: 6 a′, 1 a″), also with 3 dropped functions; tilted N2 cc-pVDZ with D∞h: same energies as without
  symmetry (1e-11), numbering per block. The core Hamiltonian of N2 puts 1σu below 1σg (tiny
  splitting), SAP and RHF the other way.
- Orthogonalisation with symmetry: N2 blocks equal the adapted blocks, `XᵀSX = 1` (1e-13); N2 with
  copied p, d shells and near-equal s shells on both atoms drops the same number with and without
  symmetry, spherical and Cartesian (D10), and still spans the basis.
- `ScfSystem` panics for the N2 symmetry with a ghost in place of one nucleus.
- SAP orbital energies are tested in `qc_hartree_fock` (with the RHF references).
