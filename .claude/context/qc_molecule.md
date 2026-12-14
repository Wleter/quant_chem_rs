<!-- synced: 7c45e56 -->
# qc_molecule

Elements, atoms (including ghost atoms) and validated molecules with charge, multiplicity and
nuclear repulsion energy, in atomic units (bohr, Eₕ). Input types (serde/schemars, units, `.xyz`)
come in M1 increment 2.

**Depends on (internal):** none (dev: `qc_utils`) · **Used by:** none yet (`qc_basis` planned)

## Files

### `src/lib.rs`
Re-exports `Element`, `UnknownElementError`, `Atom`, `Molecule`, `MoleculeError`.

### `src/element.rs`
- `SYMBOLS: [&str; 118]` (private) — index `Z − 1`; checked against PySCF `ELEMENTS` (2026-12-14).
- `Element` (struct, `atomic_number: u8` in `1..=118`) — `from_atomic_number` (const, `Option`),
  `from_symbol` (ASCII case-insensitive, `Option`), `atomic_number`, `symbol`; `Display` = symbol;
  `FromStr` with `UnknownElementError(String)`.

### `src/molecule.rs`
- `Atom` (struct, pub fields `element`, `position: [f64; 3]` bohr, `ghost`) — `new`, `ghost`,
  `nuclear_charge() -> u32` (0 for ghosts).
- `Molecule` (struct, private fields, `n_electrons` cached) — `new(atoms, charge: i32,
  multiplicity: u32) -> Result<_, MoleculeError>`; getters `atoms`, `charge`, `multiplicity`,
  `n_electrons`, `n_alpha`/`n_beta` (`M_S = S`), `nuclear_repulsion()` (ghosts skipped).
- `MoleculeError` (thiserror enum) — `NoAtoms`, `NonFinitePosition`, `CoincidentNuclei` (exactly
  equal positions of two non-ghost atoms), `ChargeTooLarge`, `ZeroMultiplicity`,
  `InconsistentMultiplicity` (too many unpaired or parity mismatch). Indices 0-based.
- `distance` (private helper).

## Conventions and invariants

- Positions in bohr, atoms kept in input order and orientation. Ghost atoms: no charge, no
  electrons, may coincide with nuclei.
- `Molecule` invariants are established in `new` only; there is no mutable access to atoms.

## Verification

- Nuclear repulsion vs. PySCF 2.15.1 (`reference_scripts/nuclear_repulsion.py`, bohr
  geometries): H2O, H2O with ghost He/O, a C/N/Cl/Na/I molecule, all to 1e-14 relative.
- Closed forms (single atom, HeH⁺), translation/rotation invariance, electron counts (OH, O2
  triplet, H⁺, OH⁻), every error variant, ghosts coinciding with nuclei.
