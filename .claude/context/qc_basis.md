<!-- synced: 1aa4f0a -->
# qc_basis

Gaussian basis sets per element, read from user-provided Basis Set Exchange "complete" JSON
files (roadmap D5) and/or written inline in the `basis` input section, and placed on a molecule
as a `qc_shell::AoBasis`. Entry points: `BasisSet::read_bse_json` / `from_bse_json`,
`input::BasisInput::to_basis_set`, `BasisSet::shells(element)`, `BasisSet::set_kind`,
`BasisSet::ao_basis(&Molecule)`, `BasisSet::autoaux` (auxiliary basis set for density fitting).

**Depends on (internal):** `qc_shell`, `qc_molecule`, `qc_core_potential` · external `schemars`, `serde`,
`serde_json`, `thiserror`, `qc_utils` (`file-hash`) (dev: `json5`, `qc_operator`, `qc_utils` with `input`) · **Used by:** `qc_scf`, `qc_calculation`
(dev: `qc_scf`, `qc_jk`, `qc_hartree_fock`, `qc_symmetry`, `qc_operator`, `qc_properties`). `qc_scf` reads the SAP
data with it, whose "shells" are charges, so it relies on coefficients kept as in the file.

## Modules

- `bse` (private) — strict serde types for the BSE schema 0.1; public `FunctionType` (shared
  with inline shells).
- `core_potential` — `BasisSet::core_potential`, `core_electrons`; conversion of `ecp_electrons`/`ecp_potentials` shared by file and inline input, errors.
- `basis_set` — `BasisSet`, `ContractedShell`, per-element entries (usable, Slater), the
  shell conversion shared by file and inline shells, errors.
- `input` — `BasisInput` (`file`, `function_type` override, inline `elements`), `InlineNumber`. Optional `file_sha256` (M6.2): checked before the file is read, an error without `file`.
- `ao_basis` — `BasisSet::ao_basis` and `AoBasisError`; generated
  `reference_values.rs` (`reference_scripts/ao_basis.py`).
- `autoaux` — `BasisSet::autoaux` → `BasisSet` (D30, F19); generated `reference_values.rs` (`reference_scripts/autoaux.py`). Other rules (F37) would be
  further methods returning a `BasisSet`.
- `test_utils` (feature `test-utils`, also under `cfg(test)`) — `STO_3G`, `CC_PVDZ`,
  `CC_PVDZ_HCNO` fixture strings, `molecule(atoms, charge, multiplicity)`, `ao_basis(molecule, json, kind)`: the single
  copy of the test helpers; other crates enable the feature in `dev-dependencies` only.
- `test_data/` — STO-3G and cc-pVDZ for H, O, cc-pVDZ for H, C, N, O (linear molecules) and for H, He
  (scans of `qc_calculation`), def2-universal-JKFIT for H, O (`DEF2_UNIVERSAL_JKFIT`), def2-SVP for H, I and for He, Rb (I, Rb with ECP), x2c-SVPall for K, Fe, Yb (all-electron), from
  `reference_scripts/bse_data.py` (bse 0.12), with the library's licence.

## Conventions and invariants

- BSE format facts relied on (checked 2026-12-14/15): all 13 top-level fields required,
  `schema_type` must be `complete`; `elements` keyed by Z as a string; exponents and
  coefficients are strings; a shell with several `l` (`[0, 1]`) is fused (row `i` belongs to
  `l_i`); a single-`l` shell with several coefficient rows is a general contraction, one
  contracted function per row over all exponents. `deny_unknown_fields` throughout.
- Numbers parsed with `str::parse::<f64>` (correctly rounded), must be finite, exponents > 0, in
  bohr⁻². Coefficients are for normalised primitives; primitives with coefficient exactly 0 are
  dropped.
- `sto` data make only that element unsupported (error on lookup), not the file (author, 2026-12-15). File elements with only `references` count as missing.
- ECPs (D33): read with the shells; the entry with the highest `l` is the local part; terms with coefficient 0 are dropped; only `scalar_ecp`. An inline element over one
  with an ECP must state its own or `ecp_electrons: 0`. An element may have an ECP and no shells (files with ECPs only); `elements()` leaves it out.
- `ao_basis` is an error if an atom's `core_electrons` differ from those of the basis set's ECP. That keeps ECP shells from being used without the ECP. A molecule with replaced electrons
  and a basis without ECP is accepted there, because of auxiliary basis sets; the orbital basis has to be checked where the potentials are used (increment 4).
- Inline shells: BSE layout, numbers as JSON numbers or strings, keys as symbols (case ignored)
  or atomic numbers; an inline element replaces the file's shells entirely (author,
  2026-12-15). Errors name the input path (`elements.H.electron_shells.0`).
- AO order (PySCF): atoms in molecule order (ghosts included), per atom stable sort by `l`,
  file order within equal `l`. Kind: declared or overridden; plain `gto` with `l ≤ 1` →
  Cartesian (same functions); plain `gto` with `l ≥ 2` and no override → `UndeclaredKind`.
- AutoAux: per element, from the contracted shells; constants as in PySCF and the BSE library, which correct typos of the paper (`⟨r⟩` squared in eq. 9, factor 7
  for p, min instead of max). `α_eff` is written as the exponent of the primitive with the same `⟨r⟩`, without the paper's gamma functions, and limited to the
  largest exponent (cancelling primitives). Equal exponents are compared with 1e-10 tolerance: BSE adds a function by rounding there (H cc-pVDZ, d). `Z` is the atomic number also with an ECP, as in both codes.

## Verification

- AutoAux: exponents of 14 element/basis pairs (H to O, K, Fe, I with ECP, Yb; every branch in Z) vs. PySCF to 1e-13 rel., and PySCF vs. BSE in the script.
  RHF/UHF/ROHF energies fitted with it vs. PySCF: `qc_hartree_fock/tests/compressed_integrals`.

- Parsing: STO-3G fused sp split; cc-pVDZ layout [2s1p] H, [3s2p1d] O with general contractions
  split; every error variant with element and shell index;
  schema violations.
- ECPs: def2-SVP I vs. the numbers of the file, every error. One-off (2026-12-26): all 3093 potentials of BSE 0.12 (90 different sets) equal PySCF's conversion exactly.
- Input: file + inline (mixed number styles, fused sp) + Cartesian override; a pasted cc-pVDZ O
  block equals the file's shells; every `BasisInputError` variant; serialisation round trip.
- Molecule shells: H2O cc-pVDZ `(atom, l)` order and full overlap matrix vs. PySCF (fed the
  fixture data), spherical and Cartesian override, 1e-13 absolute; ghost atoms, atom order,
  sorting, cancelling primitives → `ShellError::ZeroNorm`.
