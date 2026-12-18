<!-- synced: c852df0 -->
# qc_scf

The self-consistent-field procedure, independent of the Hamiltonian (R5, option A): what a molecule
in a basis gives, orbitals and densities, guesses and settings. Hartree–Fock lives in
`qc_hartree_fock`, DIIS in `qc_iteration`. Entry points: `ScfSystem`, `Orthogonalization`,
`Orbitals`, `Density`, `ScfSettings`, `Guess`, `Convergence`, `Acceleration`.

**Depends on (internal):** `qc_basis` (parses the SAP data), `qc_operator`, `qc_matrix`,
`qc_molecule`, `qc_shell` (dev: `qc_utils`) · **Used by:** `qc_hartree_fock`

## Modules

- `orthogonalization` — `Orthogonalization`, `X` with `XᵀSX = 1` (D10).
- `system` — `ScfSystem<'a>`: S, h = T + V, `X`, nuclear repulsion, electron counts, the borrowed
  `AoBasis`; method-independent.
- `density` — `Density` (D8), closed shells only so far.
- `orbitals` — `Orbitals::of(system, fock)`: diagonalisation in the orthonormal basis `X`,
  ascending energies, `N × n_orbitals` coefficients; `lowest(n)` is the aufbau occupation (R4).
- `convergence` — `Convergence` (no `Default`, author's choice).
- `settings` — `ScfSettings` (`new(convergence)` fills in defaults), `Guess::{Core, Sap, Density}`,
  `Acceleration::{None, Diis}`.
- `sap` — crate-private `screening_potential(atoms)`, parses the bundled HelFEM data once.
- `data/sap/` — SAP potentials for Z = 1–118 in BSE JSON (HelFEM non-relativistic, GRASP
  relativistic) and their licence, written by `reference_scripts/bse_data.py`. Only HelFEM is
  compiled in; GRASP waits for D27.
- `test_utils` — test molecules and basis-set files (copied in `qc_hartree_fock`, see todo).

## Conventions and invariants

- `ScfSystem<'a>` borrows its `AoBasis` like `EriTensor` (R3), exposed by `basis()`.
- `Orthogonalization`: the overlap threshold is absolute and an explicit argument (no default).
  `X` is `N × n_orbitals`, so MO counts come from it, never from `N`. The error of `XᵀSX = 1`
  grows as 1/(smallest kept eigenvalue), up to about 1e-8 at the threshold 1e-8.
- SAP: `ScfSystem::sap_hamiltonian` = core Hamiltonian + attraction to the screening charges
  `(c_k, α_k)`. Computed on demand, so `ScfSystem` keeps the atoms and the `AoBasis`. Ghosts have none.
- The iteration loop itself is still in `qc_hartree_fock::rhf`; it moves here when it becomes
  generic over spin (UHF, M8).

## Verification

- Orthogonalisation: 2 × 2 closed forms for both forms of `X` and both sides of the threshold;
  H2O cc-pVDZ `XᵀSX = 1` (1e-13) and `X = Xᵀ`; with a duplicated p shell and a nearly equal pair
  of s shells exactly 4 functions are dropped and `S X Xᵀ S = S` within the threshold.
- `Orbitals`: H2 STO-3G core Hamiltonian vs. the 2 × 2 closed form `(h₁₁ ± h₁₂)/(1 ± S₁₂)`
  (1e-14); `CᵀSC = 1`, `FC = SCε` (1e-12) for core and SAP Hamiltonians of H2O, also with 3
  dropped functions.
- SAP orbital energies are tested in `qc_hartree_fock` (with the RHF references).
