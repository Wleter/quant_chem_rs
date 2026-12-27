<!-- synced: 992eba5 -->
# qc_mp2

MP2 correlation energies (F14, M10) of Hartree–Fock solutions. Entry points: `rhf_mp2`, `uhf_mp2`, both return `Mp2Energy` (same-spin and
opposite-spin parts).

**Depends on (internal):** `qc_hartree_fock`, `qc_orbital_integrals`, `qc_scf`, `qc_integral`, `qc_tensor`, `qc_matrix`, `qc_utils` (dev: `qc_basis`, `qc_jk`,
`qc_molecule`, `qc_operator`, `qc_shell`, `qc_symmetry`, `criterion`) · **Used by:** none yet (`qc_calculation` in M10.5)

## Modules

- `energy` — everything. Private `CorrelatedOrbitals` (occupied and empty orbitals of one spin with energies) is where the frozen core will enter.
- `tests/energies` — all tests; `reference_values.rs` from `uv run reference_scripts/mp2.py`.
- `benches/mp2.rs` — criterion, water and three waters in cc-pVDZ.

## Conventions and invariants

- The functions take `RhfResult` / `UhfResult`, so an ROHF solution can't be passed (D37).
- Orbital energies are those of the SCF result, not of a Fock matrix rebuilt from the final density (see the pitfall in `qc_hartree_fock.md`): the tests
  converge the commutator to 1e-11. How tight it must be in practice is checked in M10.5.
- No check for a small gap: near-degenerate orbitals give a huge energy, exactly degenerate ones a non-finite one (documented).
- Only the number of functions is checked against the `EriTensor`, because the SCF results don't hold a basis.

## Verification

- vs. PySCF 2.15.1, both spin parts (tested 1e-9 Eₕ): H2O STO-3G and cc-pVDZ; Li cc-pVTZ, CH2, O2, OH cc-pVDZ. O2 also with D∞h.
- Crawford project 4 (H2O STO-3G, −0.049149636120): checked in the script with PySCF's basis copy, 1e-10; the fixture has more digits.
- UHF = RHF for H2O, He2 at 100 bohr = 2 He, one electron, no empty orbitals, memory budget.

## Performance

RHF / UHF: H2O (N = 24) 0.62 / 1.8 ms, (H2O)3 (N = 72, 15 occupied) 87 / 255 ms; 1 thread, i7-9750H, 2026-12-27 with other load (~8), so only the ratios
count. Not profiled, not compared with PySCF.
