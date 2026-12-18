<!-- synced: c852df0 -->
# qc_iteration

Methods that make iterations converge faster, independent of what is iterated (R5; name chosen
over `qc_minimize` because DIIS extrapolates a fixed-point iteration, it minimises no objective).
Entry point: `Diis`.

**Depends on (internal):** `qc_matrix` (dev: `qc_utils`) · **Used by:** `qc_hartree_fock`

## Modules

- `diis` — `Diis::new(history)`, `extrapolate(iterate, error) -> iterate`. Iterates and errors are
  `Matrix` values of fixed shapes (they may differ from each other). Generalise to other vector
  types when CCSD amplitudes need it (M11).

## Conventions and invariants

- Minimises over `e_last + Σ c_i (e_i − e_last)`, without a Lagrange multiplier, with the
  differences scaled to unit length (errors span many orders of magnitude) and eigenvalues of the
  normal matrix below 1e-12 dropped. So dependent histories fall back towards the last iterate,
  and one-dimensional errors give the secant method. A history of 0 or 1 returns iterates
  unchanged.

## Verification

- Linear 3-dimensional error solved exactly in four iterations with errors over six orders of
  magnitude (1e-9); closed forms for two orthogonal and two parallel errors; dependent iterations;
  history eviction; NaN error → `EigenError::NotFinite`; shape change panics.
