<!-- synced: 27f2c54 -->
# qc_shell

Gaussian basis functions: contracted shells and the basis they form. Split from `qc_integral`
(roadmap R1), so that code needing only basis functions (basis sets, symmetry, later properties)
doesn't depend on integrals. Entry points: `Shell::new`, `ShellKind`, `AoBasis`.

**Depends on (internal):** `qc_matrix` (dev: `qc_utils`) · external `thiserror` · **Used by:**
`qc_integral`, `qc_operator`, `qc_basis`, `qc_symmetry`, `qc_jk`, `qc_scf`, `qc_properties`, `qc_calculation` (dev: `qc_hartree_fock`)

## Modules

- `ao_basis` — `AoBasis` (shells, function ranges, distinct centres), `function_offsets` (also used
  for the shell groups of the ERIs).
- `pair_matrix` — `AoBasis::matrix_from_shell_pairs`: the loop over shell pairs, spherical
  transformation and (anti)symmetry shared by all one-electron matrices.
- `shell` — `Shell`, `ShellKind`, `ShellError`, Cartesian component order.
- `spherical` — `cartesian_to_spherical(l)`, rows of normalised real solid harmonics (p as
  identity), `solid_harmonics(l)` (always `m = −l..l`, p as `y, z, x`; for symmetry),
  `cartesian_overlaps(l)` (component metric), and `transform_axis` for one index of a four-index
  block.

## Conventions and invariants

- No molecule type here. `AoBasis` finds its centres by exact equality of the shell positions, so for
  a molecule they are the atoms with basis functions, in order of their first shell. An atom without
  shells has no centre: don't use `center_index` as an atom index without checking.
- The other crates don't re-export these types; import them from `qc_shell`.
- `Shell::new` takes coefficients for normalised primitives (BSE convention) and stores them
  multiplied by primitive norm and contraction renormalisation, so `⟨x^l|x^l⟩ = 1` (axial
  convention, D4) independent of `kind`. Cartesian components:
  `⟨x^i y^j z^k|·⟩ = (2i−1)!!(2j−1)!!(2k−1)!!/(2l−1)!!`; differs from PySCF by `√(4π/(2l+1))`
  per function for `l ≥ 2`.
- Component order: Cartesian descending `i` then `j` (PySCF), spherical `m = −l..l`, p stays
  `x, y, z` (identity transform for `l ≤ 1`). Spherical rows: HJO 6.4 polynomial for the signs,
  normalised numerically.

## Verification

- Single-primitive norm for `l ≤ 4` (closed form, 1e-14), component order and index for `l ≤ 6`,
  every `ShellError`.
- Spherical: explicit d rows, `C G Cᵀ = 1` for `l ≤ 6` (1e-14). Order and signs are checked against
  PySCF by the tests of `qc_integral` and `qc_operator`.
- `AoBasis`: numbering with mixed kinds, a centre that comes back later, empty basis.
