<!-- synced: 25e80a0 -->
# qc_iteration

Iterative numerical methods, independent of what is iterated (R5; name chosen
over `qc_minimize` because DIIS extrapolates a fixed-point iteration, it minimises no objective).
Entry points: `Diis`, `lowest_eigenpairs`.

**Depends on (internal):** `qc_matrix` (dev: `qc_utils`) · **Used by:** `qc_scf`, `qc_coupled_cluster`, `qc_hartree_fock`, `qc_calculation`

## Modules

- `diis` — `Diis::new(history)`, `extrapolate(iterate, error) -> iterate`, for any `DiisVector`: `Matrix`, and the CCSD amplitudes, whose copies come from
  the memory budget (fallible `try_clone`) and whose stored blocks have weights in scalar products.

- `davidson` — `lowest_eigenpairs(diagonal, apply, &DavidsonSettings)`: block Davidson with Olsen's correction; `apply` multiplies
  several columns at once (one J/K call).

## Conventions and invariants

- Davidson's start vectors are unit vectors plus a fixed irregular part (length 0.1). With exact unit vectors a symmetry the
  caller doesn't know of would hide the lowest eigenvalue (checked: the test fails without it). Still, search known
  symmetry classes one by one.

- Minimises over `e_last + Σ c_i (e_i − e_last)`, without a Lagrange multiplier, with the
  differences (taken element by element, without storing them) scaled to unit length (errors span many orders of magnitude) and eigenvalues of the
  normal matrix below 1e-12 dropped. So dependent histories fall back towards the last iterate,
  and one-dimensional errors give the secant method. A history of 0 or 1 returns iterates
  unchanged.

## Verification

- Davidson vs. complete diagonalisation (values 1e-12, residual 1e-8): n = 200, k = 1, 2, 5, negative and positive; hidden block;
  degenerate pairs; diagonal matrices; second differences (closed form, needs the subspace reduction); n = 1–4; errors.

- Linear 3-dimensional error solved exactly in four iterations with errors over six orders of
  magnitude (1e-9); closed forms for two orthogonal and two parallel errors; dependent iterations;
  history eviction; NaN error → `EigenError::NotFinite`; shape change panics.
