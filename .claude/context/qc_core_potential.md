<!-- synced: e682dfa -->
# qc_core_potential

Effective core potentials (roadmap F20): the type `CorePotential` of one element, made of `RadialTerm`s `c r^power exp(−ζ r²)`. Its integrals come
here with the next increments.

**Depends on (internal):** nothing yet · **Used by:** `qc_basis`

## Conventions and invariants

- `power` is the actual power of `r`: BSE and PySCF store `n = power + 2`.
- `semilocal()[l]` is what is added to the local part for angular momentum `l`, as in BSE files. Empty parts are zero (dhf, Stuttgart and cc-pVnZ-PP
  have an empty local part). The attraction `−(Z − N_core)/r` is not included.
- Panics on invalid numbers; data from files are checked by `qc_basis` first.
