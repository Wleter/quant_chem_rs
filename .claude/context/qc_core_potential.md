<!-- synced: 8c0cf80 -->
# qc_core_potential

Effective core potentials (roadmap F20): the type `CorePotential` of one element, made of `RadialTerm`s `c r^power exp(−ζ r²)`, and
the matrices
`CorePotential::local_matrix(center, basis)` and `semilocal_matrix(center, basis)`, which the caller adds.

**Depends on (internal):** `qc_shell`, `qc_matrix`, `qc_integral` (dev: `qc_basis`, `qc_molecule`, `qc_utils`) · **Used by:** `qc_basis`, `qc_operator`, `qc_hartree_fock`, `qc_orbital_integrals`

## Modules

- `local` — wraps `qc_integral::gaussian_potential`; `UnsupportedLocalPower` for positive powers (`check_local_powers` tells beforehand), which no
  ECP of the BSE has in its local part (all 100+ basis sets surveyed 2026-12-27, version 0.12).
- `semilocal` — the matrix: `ProjectedShell` (angular integrals, analytical, once per shell), `PairIntegrator` (radial integral per pair of shells, D31).
- `shells` — `replaced_shells`: s, p, d, f shells of a core with N electrons; `None` for unknown numbers, e.g. potentials with an open 4f shell in the core.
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

- Local part (`LOCAL_*`), same shells and script: overlaps of three Gaussians in mpmath (`exact_integrals.py`), agreeing with PySCF `type1_by_shell` to 1e-9. Shells s to g,
  exponents 0.05 to 150: below 1e-15 abs.; HI def2-SVP (largest 2.7 Eₕ): between 6e-15 and 1e-14 (tested 2e-14). Equal to a semi-local potential acting on all `l`, one centre.
- Local part with `r^-2`, `r^-1` (`SINGULAR_*`): the same shells, exponents 0.05 to 200, elements up to 6.1, vs. mpmath (tested 2e-14), PySCF agrees to 1e-9.
- The script takes 5 min (brute-force part); its last digits vary with the machine, so the committed semi-local values were kept when the local ones were added.
- `reference_scripts/core_potential_integrals.py`: brute force on spheres around the ECP (no shared formulas), agreeing with PySCF `type2_by_shell` to 1e-9.
  Shells s to g on three centres, powers −2 to 2, `l ≤ 4`, both kinds: 1e-13 abs. (largest element 40 Eₕ); HI def2-SVP (largest 28 Eₕ): 1e-13.
- s functions with exponents up to 1e6 at 2 bohr vs. mpmath (1e-13). One centre: closed form up to h. Translation, rotation (norms of blocks), distant shells.
- Bessel functions vs. their power series (1e-13), orders ≤ 12.

## Performance

`cargo.sh bench -p qc_core_potential --bench matrices` (2026-12-26, i7-9750H, 1 thread), semi-local part, def2-SVP: HI (N = 31) 9.1 ms, Rb2 at 8 bohr (N = 48) 33 ms; PySCF
15 and 66 ms. Local part (2026-12-27, same benchmark): HI 0.68 ms, Rb2 0.78 ms; PySCF `type1_by_shell` 6.5 and 20 ms. Rb2 LANL2DZ (`r^-2`, `r^-1`): local 0.95 ms, semi-local 18 ms. Not profiled. Shells of a general contraction are integrated separately.
