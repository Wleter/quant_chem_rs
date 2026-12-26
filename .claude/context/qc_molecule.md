<!-- synced: e682dfa -->
# qc_molecule

Elements, atoms (including ghost atoms) and validated molecules with charge, multiplicity and
nuclear repulsion energy, in atomic units. The `molecule` input section (explicit length unit
or `.xyz` file) and its conversion to `Molecule`. Entry points: `Molecule::new`,
`input::MoleculeInput::to_molecule`, `xyz::read_xyz`, `Element`.

**Depends on (internal):** `qc_utils` (`file-hash`) · external `unit_systems`, `serde`, `schemars`,
`thiserror` (dev: `qc_utils` with `input`, `json5`, `serde_json`) · **Used by:** `qc_basis`, `qc_operator`, `qc_symmetry`, `qc_scf`,
`qc_properties`, `qc_scan`, `qc_calculation` (dev: `qc_hartree_fock`)

## Modules

- `element` — `Element` (Z in `1..=118`, symbol table checked against PySCF), serde as symbol. `most_abundant_isotope_mass` (u, 6
  decimals; `None` without natural abundance), table generated from PySCF by
  `reference_scripts/isotope_masses.py` (M7.2).
- `molecule` — `Atom`, `Molecule`, `MoleculeError`.
- `input` — `MoleculeInput`, `AtomInput`, `MoleculeInputError`, unit conversion. `length_unit_to_bohr` and `length_unit_names` are public for `qc_scan`. Optional `xyz_file_sha256` (M6.2): checked before the file is read (`FileHashError` from `qc_utils` feature `file-hash`), an error without `xyz_file`.
- `xyz` — strict `.xyz` parser (Å → bohr): one geometry (`read_xyz`) or several (`read_xyz_frames`).
- `test_data/` — `h2o_ghost.json5`, `h2o.xyz`.

## Conventions and invariants

- Positions in bohr; atoms kept in input order and orientation (no recentring). Ghost atoms: no
  charge, no electrons, may coincide with nuclei; two real nuclei at exactly equal positions are
  an error.
- Electrons replaced by an ECP (D32): `Atom::core_electrons`, set by `Molecule::with_core_electrons(|element| …)` once the basis set is known. `Atom::effective_charge` is
  the only nuclear charge offered; electron counts, repulsion, attraction, dipole and atomic charges use it. The bare `Z` is `element.atomic_number()`.
- `Molecule` invariants are established in `new` only (no mutable access). `n_alpha`/`n_beta`
  use `M_S = S`.
- Element deserialisation is ASCII case-insensitive, but the schema lists the 118 canonical
  symbols (schema stricter than serde).
- Input geometry: `unit` + `atoms` or `xyz_file`, checked in `to_molecule(base_dir)` rather than
  in the schema (avoids `anyOf`); `xyz_file` resolved against `base_dir`. Input is meant to go
  through `qc_utils::input::deserialize_validated` first.
- `XyzError::Parse` puts the parse error in the message, not as `source`, to avoid duplicate
  printing in error chains.

## Verification

- Nuclear repulsion vs. PySCF 2.15.1 (`reference_scripts/nuclear_repulsion.py`, bohr): H2O, with
  ghost He/O, a C/N/Cl/Na/I molecule, 1e-14 relative. Closed forms, translation/rotation
  invariance, electron counts, every error variant.
- Units vs. CODATA 2022 recommended a0 to 1e-12 (actual offset 6.5e-13, see todo on the
  `unit_systems` bohr); `.xyz` equals explicit atoms exactly; schema violations with dotted
  paths; schema lists units and elements; xyz errors with line numbers.
