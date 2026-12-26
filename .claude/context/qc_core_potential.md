<!-- synced: 1aa4f0a -->
# qc_core_potential

Effective core potentials (roadmap F20): the type `CorePotential` of one element, made of `RadialTerm`s `c r^power exp(−ζ r²)`, and
`CorePotential::semilocal_matrix(center, basis)`. The local part comes with increment 3.

**Depends on (internal):** `qc_shell`, `qc_matrix` (dev: `qc_basis`, `qc_molecule`, `qc_utils`) · **Used by:** `qc_basis`

## Modules

- `semilocal` — the matrix: `ProjectedShell` (angular integrals, analytical, once per shell), `PairIntegrator` (radial integral per pair of shells, D31).
- `quadrature` (private) — `AdaptiveQuadrature`: Gauss–Kronrod 10/21 on panels, for many components at once.
- `bessel` (private) — `exp(−x) i_λ(x)`.

## Conventions and invariants

- `power` is the actual power of `r`: BSE and PySCF store `n = power + 2`.
- `semilocal()[l]` is what is added to the local part for angular momentum `l`, as in BSE files. Empty parts are zero (dhf, Stuttgart and cc-pVnZ-PP
  have an empty local part). The attraction `−(Z − N_core)/r` is not included.
- All `l` of the potential are integrated together, since the projections share the Bessel functions.
- The first panels end at the distance of each shell and 5 widths of its tightest Gaussian around it (the same for the potential at 0). Without
  that, the quadrature can miss tight functions of a neighbour.
- Orders `λ` of a term: Cartesian functions with `l ≥ 2` contain lower angular momenta, so they need more orders than spherical ones.
- Screening by Cauchy–Schwarz with the absolute values of the coefficients, threshold 1e-15 Eₕ.
- Tests with `qc_basis` are in `tests/`: in unit tests its `CorePotential` would be a different type.
- Panics on invalid numbers; data from files are checked by `qc_basis` first.

## Verification

- `reference_scripts/core_potential_integrals.py`: brute force on spheres around the ECP (no shared formulas), agreeing with PySCF `type2_by_shell` to 1e-9.
  Shells s to g on three centres, powers −2 to 2, `l ≤ 4`, both kinds: 1e-13 abs. (largest element 40 Eₕ); HI def2-SVP (largest 28 Eₕ): 1e-13.
- s functions with exponents up to 1e6 at 2 bohr vs. mpmath (1e-13). One centre: closed form up to h. Translation, rotation (norms of blocks), distant shells.
- Bessel functions vs. their power series (1e-13), orders ≤ 12.

## Performance

`cargo.sh bench -p qc_core_potential --bench semilocal` (2026-12-26, i7-9750H, 1 thread), semi-local part, def2-SVP: HI (N = 31) 9.1 ms, Rb2 at 8 bohr (N = 48) 33 ms; PySCF
15 and 66 ms. Not profiled. Shells of a general contraction are integrated separately.
