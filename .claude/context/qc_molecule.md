<!-- synced: 7c45e56 -->
# qc_molecule

Elements, atoms (including ghost atoms) and validated molecules with charge, multiplicity and
nuclear repulsion energy, in atomic units (bohr, Eₕ). The `molecule` input section (serde +
schemars, explicit length unit or `.xyz` file) and its conversion to `Molecule`.

**Depends on (internal):** none; external `unit_systems`, `serde`, `schemars`, `thiserror`
(dev: `qc_utils` with `input`, `json5`, `serde_json`) · **Used by:** none yet (`qc_basis` planned)

## Files

### `src/lib.rs`
Re-exports `Element`, `UnknownElementError`, `Atom`, `Molecule`, `MoleculeError`; public
modules `input`, `xyz`.

### `src/element.rs`
- `SYMBOLS: [&str; 118]` (private) — index `Z − 1`; checked against PySCF `ELEMENTS` (2026-12-14).
- `Element` (struct, `atomic_number: u8` in `1..=118`) — `from_atomic_number` (const, `Option`),
  `from_symbol` (ASCII case-insensitive, `Option`), `atomic_number`, `symbol`; `Display` = symbol;
  `FromStr` with `UnknownElementError(String)`.
- serde/schemars derived: `#[serde(try_from = "String", into = "String")]` (via `TryFrom<String>`,
  `From<Element> for String`), so serialised as symbol and deserialised case-insensitively;
  `#[schemars(extend("enum" = SYMBOLS))]` adds the 118 canonical symbols (`$defs/Element`), i.e.
  the schema is stricter than deserialisation.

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

### `src/input.rs`
- `MoleculeInput` (struct, `deny_unknown_fields`) — `charge`, `multiplicity` (schema min 1),
  optional `unit` (schema enum of `unit_systems` length names via `#[schemars(extend("enum" =
  length_unit_names()))]`), `atoms:
  Option<Vec<AtomInput>>`, `xyz_file: Option<PathBuf>`. Only `charge`, `multiplicity` required
  in the schema; the geometry combination is checked in `to_molecule(base_dir)`, which converts
  to bohr and resolves `xyz_file` against `base_dir`.
- `AtomInput` (struct) — `element`, `position: [f64; 3]`, `ghost` (default false, omitted when
  false on serialisation).
- `MoleculeInputError` (thiserror enum) — `NoGeometry`, `AtomsAndXyzFile`, `MissingUnit`,
  `UnitWithXyzFile`, `Unit(UnitError)`, `Xyz(XyzError)`, `Molecule(MoleculeError)`.
- `length_unit_to_bohr(unit)` (pub(crate)) — `unit_systems` conversion of `1 unit` to bohr.
- cfg(test) `BOHR_IN_ANGSTROM` (CODATA 2022 recommended) and `CONVERSION_TOLERANCE` (1e-12,
  see todo on the `unit_systems` bohr), shared with `xyz` tests.

### `src/xyz.rs`
- `parse_xyz(text) -> Result<Vec<Atom>, XyzParseError>` — count line, comment line, exactly
  `symbol x y z` per atom (Å → bohr), only blank lines after (multi-frame rejected).
- `read_xyz(path) -> Result<Vec<Atom>, XyzError>`; `XyzParseError { line (1-based), reason }`;
  `XyzError::{Io { path, source }, Parse { path, error }}` (parse error in the message, not as
  `source`, to avoid duplicate printing in chains).

### `test_data/`
`h2o_ghost.json5` (H2O + ghost He, Å) and `h2o.xyz` (same H2O).

## Conventions and invariants

- Positions in bohr, atoms kept in input order and orientation. Ghost atoms: no charge, no
  electrons, may coincide with nuclei.
- `Molecule` invariants are established in `new` only; there is no mutable access to atoms.
- Input is meant to go through `qc_utils::input::deserialize_validated` (schema check with JSON
  paths) before `to_molecule`.

## Verification

- Nuclear repulsion vs. PySCF 2.15.1 (`reference_scripts/nuclear_repulsion.py`, bohr
  geometries): H2O, H2O with ghost He/O, a C/N/Cl/Na/I molecule, all to 1e-14 relative.
- Closed forms (single atom, HeH⁺), translation/rotation invariance, electron counts (OH, O2
  triplet, H⁺, OH⁻), every error variant, ghosts coinciding with nuclei.
- Units bohr/Angstrom/nm/pm vs. CODATA 2022 recommended a0 to 1e-12 (actual offset 6.5e-13);
  JSON5 fixture; `.xyz` equals explicit atoms exactly; schema violations with paths
  (`atoms.1.element`, `atoms.1.position`, `unit`, `multiplicity`, `(root)` for unknown fields);
  every `MoleculeInputError` geometry variant; serialisation round trip validates; schema lists
  units and 118 elements; xyz parse errors with line numbers for each failure kind.
