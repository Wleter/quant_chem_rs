<!-- synced: 5b29eb9 -->
# qc_symmetry

Point-group symmetry for orbital labels and per-block diagonalisation (D13, M5 increment 3).
Linear molecules (3a) and planar ones, Cs (3c). `qc_scf` orthogonalises and diagonalises per
block (3b). Entry points: `Symmetry::detect`, `LinearSymmetry`, `PlanarSymmetry`,
`SymmetryAdaptedBasis`, `Block`, `SymmetryLabel`, `Irrep`.

**Depends on (internal):** `qc_matrix`, `qc_molecule`, `qc_shell`, `qc_utils` (`input`) (dev: `qc_basis` with
`test-utils`, `qc_operator`) · **Used by:** `qc_tensor`, `qc_integral`, `qc_jk`, `qc_scf`, `qc_hartree_fock`, `qc_orbital_integrals`, `qc_properties`, `qc_scan`, `qc_calculation`

## Modules

- `symmetry` — `Symmetry::{None, Linear, Planar}`, `point_group()` (`D∞h`, `C∞v`, `Cs`, `C1`), `LinearSymmetry` (origin, axis, perpendicular,
  optional inversion centre, `without_inversion`), `PlanarSymmetry::new(point, normal)` (public, so
  a scan can keep its plane at collinear points), detection, `inverted_shell` pairing.
- `label` — `SymmetryLabel::{A, Linear(LinearLabel), Planar(Reflection)}`, `Parity`, `Component`,
  `Reflection::{Even, Odd}`; `Ord` = block order (Λ, then g/u, then x/y; a′ before a″); `Display`
  as `σg`, `πux`, `a`, `a′` (U+2032), `a″` (U+2033).
  `species()` drops the component (`πu`, the key of occupations), `components()` lists the labels
  of a species (`[πux, πuy]`). `FromStr` inverts `Display` (Greek letters, `a′`/`a″` as U+2032/U+2033, `Λ7` from 7 on) and
  accepts ASCII aliases (`a'`, `a''`, `sigma_g`, `pi_ux`, `lambda7`; name, then `_` and the rest), `ParseSymmetryLabelError`; used for the
  occupation keys of the input.
- `irrep` — `Irrep`, the sign changes of real functions (`Λ` odd, y component, u; or a″) as bits, `SymmetryLabel::irrep`, product `*` and `inverse` (D57). Fewer than labels: σg and δgx are the same.
  `Irrep::axial(m, parity)` for functions `exp(imφ)` (M15.1, D64), from labels by `SymmetryLabel::axial_irrep` (x → `+Λ`, y → `−Λ`, others as `irrep`), used by `EriBlocks::compute_axial`; order `|m|`, g/u, `m` before `−m`. Irreps of the two kinds must not be mixed (not checked). `real_irrep` goes back from the irrep with `m` to that of the real function; `SymmetryLabel::irrep` is defined by it.
  `inverse` negates `m`, so it is the identity map for real functions only: always use it. Only this type may know that the product is an xor.
- `input` — `SymmetryInput::{Detect (default), None, Plane(PlaneInput)}`; `{ plane: "xz" }` is the plane
  through atom 1 parallel to a coordinate plane, an error (`NotInPlane`) if another atom is off it.
  `choice_by_type` keeps the paths of schema violations (text or object).
- `adapted_basis` — `SymmetryAdaptedBasis<'a>` (borrows the `AoBasis`, keeps its `symmetry()`, by which users of two bases compare them): square transform `U`
  (columns = adapted functions), sorted blocks; `shell_functions(shell)` and `contributions(function)` give `U` in two steps, combinations within a shell and then the
  inversion pairs, for `qc_integral`; `inverse_transform()` = `Uᵀ G` with the shell metric `G`, for densities (`U⁻¹ D U⁻ᵀ`); `Block::new` is public so that `qc_scf` labels its
  orbital columns with it.
- `shell_functions` (private) — `axial_functions(l, kind, frame)`: a shell's functions with definite
  `m` about `e₃` of a frame.
- `polynomial` (private) — homogeneous polynomials over Cartesian components; substitution of
  frame coordinates, `· r²`.

## Conventions and invariants

- Orbitals with angular momentum (M15.10b, D68–D71): `LinearSymmetry::with_axial_orbitals`, `Symmetry::has_axial_orbitals`, input `"angular_momentum"`. The adapted functions stay the same real ones, only the labels change to
  `Component::{Plus, Minus}` (`πu+`, `πu−` with U+2212; ASCII `pi+`, `pi_u-`), in the places of x and y. Each is its own species, so occupations, scans and the check for half-filled pairs need no special case.
  `species()` therefore doesn't join them; where the pair is meant (shared `X`, matching signs) use `without_component()`. `conjugate()` exchanges them.
- `SymmetryAdaptedBasis::exchange_pairs` swaps the functions of cos and sin in coefficients over the basis functions, shell by shell (block-diagonal), so without products with `U`.

- No reorientation (author): frames are built in the input coordinates. Rotation is done by
  substituting `x′ = e₁·r, …` into `qc_shell::solid_harmonics` (no Wigner recursion needed).
- Detection tolerance 1e-10 bohr (points equal, point on axis). Axis from the first atom to the
  farthest point; a single centre is linear about z. Perpendicular `e₁`: the coordinate axis with
  the smallest component along the axis, projected; jumps only where that choice switches.
- Planar (only if not linear): normal = axis × (point farthest from the axis); every point within
  1e-10 bohr of the plane. Three atoms are always planar.
- Planar functions: `axial_functions` about the normal; even (a′) iff `l − 2k + |m|` is even (the
  power of the normal coordinate in `S_{l−2k,m}` is `l − 2k − |m|` minus an even number).
- Inversion centre = centroid of the atoms; requires mirrored atoms of equal element and ghost
  flag, and mirrored centres with equal shell lists (paired in order; `l`, kind, exponents,
  coefficients compared exactly).
- `U` per shell: spherical → the frame harmonics projected on the shell's functions (orthogonal);
  Cartesian → `r^{2k} S_{l−2k,m}` normalised in `qc_shell::cartesian_overlaps` (orthonormal in the
  shell metric). Inversion pairs `(φ_A ± (−1)^l φ_B)/√2`; shells on the centre get parity `(−1)^l`.
  `Symmetry::None` keeps spherical shells as identity and still splits Cartesian ones (D10).
- `m > 0` ↔ `Component::X` (cos, even under reflection in the axis–`e₁` plane), `m < 0` ↔ `Y`.
- Mismatched symmetry and basis panic (off-axis or off-plane shell, missing inversion partner).

## Verification

- `axial_irrep`: labels of all kinds by hand.
- `Irrep::axial`: selection rule against sums over angles for three functions, `|m| ≤ 3`, g/u; inverse, order.
- `Irrep`: products of `cos mφ`, `sin mφ` against the labels of their sums, `m ≤ 5`, all parities; zero integrals are tested in `qc_orbital_integrals`.
- Labels: parse ∘ display = id for all label kinds up to Λ = 12; ASCII aliases for every letter;
  rejected forms (`σx`, `Λ1`, `Λ07`, `σ_g`, `sigmag`, `pix`, `Sigma_g`, trailing text). `SymmetryInput`: water STO-3G detect → planar, none; enum error.
- Polynomial substitution (identity, 45° frame), `r²` product; d split closed form (`r²/√5`).
- Per shell, `l ≤ 5`, both kinds, tilted frame: orthonormal (1e-13); turning the frame by θ about
  `e₃` mixes `f_m`, `f_−m` exactly by `cos/sin(mθ)` (1e-13), which checks `m` and the x/y pairing.
  Flipping `e₃` changes each function by its reflection parity (1e-13).
- Detection: atom, N2, CO, HCN, CO2, tilted N2 (closed-form perpendicular), H2O → planar (normal
  x), HCN off-axis 1e-8 → planar and 1e-12 → linear, tilted formaldehyde → planar (H off-plane
  1e-12 still planar, 1e-8 None), NH3 → None, ghost partner and different basis remove the
  inversion.
- Blocks: N2 (aligned, tilted, Cartesian), CO, HCN, CO2, O atom, H2O `None`, H2O (aligned, tilted)
  and tilted HNO Cs in both kinds, tilted N2 with a plane through its axis: block sizes by hand
  count; `Uᵀ S U` and `Uᵀ h U` between blocks ≤ 1e-14 × largest element, x and y blocks equal to
  the same tolerance; `U` orthonormal in the shell metric (1e-13).
