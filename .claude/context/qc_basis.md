<!-- synced: 0a70140 (+ uncommitted M1.5) -->
# qc_basis

Gaussian basis sets per element, read from user-provided Basis Set Exchange "complete" JSON
files (roadmap D5, M1.3) and/or written inline in the `basis` input section (M1.4), and placed
on a molecule as `qc_integral::Shell`s (M1.5). Entry points: `BasisSet::from_bse_json`,
`BasisSet::read_bse_json`, `input::BasisInput::to_basis_set`, `BasisSet::shells(element)`,
`BasisSet::molecule_shells(&Molecule)`.

**Depends on (internal):** `qc_integral` (`ShellKind`), `qc_molecule` (`Element`); external
`schemars`, `serde`, `serde_json`, `thiserror` (dev: `json5`, `qc_utils` with `input`; tests
also use `qc_integral::overlap`) ·
**Used by:** none yet

## Files

### `src/lib.rs`
Crate docs; `pub mod input`; re-exports `BasisSet`, `ContractedShell`, `BseParseError`,
`ShellDataError`, `BasisFileError`, `ElementLookupError`, `FunctionType`.

### `src/bse.rs` (private)
Serde types following the BSE schema 0.1 (`complete-schema.json`, `common-definitions.json`):
`BseFile` (all 13 top-level fields required, `deny_unknown_fields`), `SchemaInfo` (`schema_type`
must be `complete`), `Auxiliary` (untagged string | list), `BseElement` (`references`, optional
`electron_shells`, `ecp_electrons`, `ecp_potentials` as `Vec<IgnoredAny>`), `Reference`,
`BseShell` (number strings). Public `FunctionType::{Gto, GtoSpherical, GtoCartesian, Sto}`
(snake_case, Serialize + JsonSchema, shared with inline shells). Unused metadata fields carry
`#[allow(dead_code, reason)]`; metadata enums (role, region, tags) are plain strings.

### `src/basis_set.rs`
- `BasisSet { name, version, elements: BTreeMap<Element, ElementEntry> }` — `from_bse_json`,
  `read_bse_json`, `name`, `version`, `elements()` (incl. unsupported), `shells(element) ->
  Result<&[ContractedShell], ElementLookupError>`, public `set_kind(ShellKind)` (sets `kind` of
  every shell; the input override uses it); crate-private `empty(name, version)`, `set_element`
  (replaces).
- `ElementEntry::{Shells, EffectiveCorePotential, SlaterFunctions}` (`pub(crate)`). Unsupported
  per element (author, 2026-12-15): their shell data is not converted or checked. File elements
  with only `references` are dropped (lookup gives `Missing`).
- `ContractedShell { l, kind: Option<ShellKind>, exponents, coefficients }` (getters) — one
  contracted function; coefficients for normalised primitives as in the file; primitives with
  coefficient exactly 0 omitted; `kind` `None` = plain `gto`.
- Shared conversion of file and inline shells: `ShellNumber` trait (`to_f64`; impl for
  `String` via `parse_number`, for `InlineNumber`), `ShellEntry<'a, N>` (borrowed BSE-layout
  fields), `convert_shells(&[ShellEntry]) -> Result<ElementEntry, (index, ShellDataError)>`
  (`sto` anywhere → `SlaterFunctions`), `split_shell` — one `l` → one shell per coefficient
  row (general contraction); several `l` → row `i` for `l_i` (fused sp), else `RowCount`. File
  order kept (no sorting by `l`; AO order is M1.5's job).
- Errors: `BseParseError::{Json(serde_json::Error), ElementKey { key }, Shell { element, shell
  (0-based entry), error }}`, `ShellDataError::{Empty, InvalidNumber, NonPositiveExponent,
  RowLength, RowCount, ZeroRow}`, `BasisFileError::{Io, Parse}` (as `qc_molecule::XyzError`),
  `ElementLookupError::{Missing, EffectiveCorePotential, SlaterFunctions}` (with basis name).

### `src/input.rs`
- `BasisInput { file: Option<PathBuf>, function_type: Option<ShellKindInput>, elements:
  Option<BTreeMap<String, InlineElement>> }` (`deny_unknown_fields`; `function_type` has
  `schemars(with)` so its errors keep a path). `to_basis_set(base_dir)`: file resolved against
  `base_dir`; no file → name `inline`, version `""`; inline elements replace file entries
  (author, 2026-12-15); then the override sets every shell's kind.
- `ShellKindInput::{Cartesian, Spherical}` → `ShellKind`.
- `InlineElement { references: Option<Value> (ignored), electron_shells }`, `InlineShell {
  function_type: FunctionType (required, as in BSE), region: Option<String> (ignored),
  angular_momentum, exponents, coefficients }` — a BSE element block pastes unchanged.
- `InlineNumber(pub Value)` — schema `{"type": ["number", "string"]}`; numbers via `as_f64`,
  strings via `parse_number`, other values → `InvalidNumber { value: JSON text }`.
- Keys: symbol (ASCII case ignored) or atomic number (`element_from_key`).
- `BasisInputError::{NoBasis, File(BasisFileError), ElementKey, DuplicateElement { first,
  second } (keys in string order), NoShells { key }, Shell { key, shell, error }}`; messages
  name the input path (`elements.H.electron_shells.0`).

### `src/molecule_shells.rs`
- `impl BasisSet { molecule_shells(&Molecule) -> Result<Vec<Shell>, MoleculeShellsError> }` —
  PySCF AO order: atoms in molecule order (ghosts included), per atom stable sort by `l` (file
  order within equal `l`). Kind: declared/overridden kind; plain `gto` with `l ≤ 1` →
  `Cartesian` (same functions); `l ≥ 2` → `UndeclaredKind`. Primitives as stored (zeros
  dropped); `Shell::new` renormalises.
- `MoleculeShellsError::{Element { atom, error: ElementLookupError }, UndeclaredKind { basis,
  element, l }, Shell { atom, element, l, error: ShellError }}` (atom 0-based; re-exported).
- `molecule_shells/reference_values.rs` (`#[rustfmt::skip]`, generated by
  `uv run reference_scripts/molecule_shells.py`): `H2O_ATOMS`, `{SPHERICAL,CARTESIAN}_SHELLS`
  (`(atom, l)` per contracted function), `{SPHERICAL,CARTESIAN}_OVERLAP` (24/25 functions,
  Cartesian rescaled to axial normalisation). PySCF basis built from the fixture JSON.

### `test_data/` (generated by `uv run reference_scripts/basis_fixtures.py`, bse 0.12)
`sto-3g_h_o.json`, `cc-pvdz_h_o.json`, `def2-svp_h_i.json` (I with ECP).

## Conventions and invariants

- Numbers parsed with `str::parse::<f64>` (correctly rounded) and must be finite; exponents > 0.
- Exponents in bohr⁻² (BSE files are in atomic units).

## Verification

- STO-3G: H 1s values equal the file; O fused sp split into s and p with shared exponents.
- cc-pVDZ: layout [2s1p] H, [3s2p1d] O, uncontracted last rows reduced to one primitive, d
  `gto_spherical`.
- def2-SVP: I → `EffectiveCorePotential`, H usable; an `sto` shell → `SlaterFunctions` for that
  element only; missing element.
- Every `ShellDataError` variant, error message with element and shell index, schema
  violations (schema type, unknown/missing fields, number not a string, unknown function type),
  invalid element keys, file I/O and parse errors.
- Input: file + inline H (mixed number styles, fused sp) + Cartesian override (also applied to
  the file's `gto_spherical` d); cc-pVDZ O block pasted as `elements["8"]` equals the file's
  O shells; every `BasisInputError` variant; non-number value without schema validation;
  schema violations with paths and enum messages; serialisation round trip keeps number
  styles.
- Molecule shells: H2O cc-pVDZ `(atom, l)` order and full overlap matrix vs. PySCF, spherical
  (file kinds, `S_μμ = 1`) and with the Cartesian override, absolute 1e-13; ghost atom and
  atom order (STO-3G); sorting by `l` with file order kept; ECP/missing element, undeclared
  `gto` d (and fixed by `set_kind`), cancelling primitives → `ShellError::ZeroNorm`.
