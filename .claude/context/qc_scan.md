<!-- synced: 1b18dc7 -->
# qc_scan

Which geometries a potential energy scan computes (D24, M7). So far the grids of named variables; the
coordinates that turn them into molecules follow. Entry points: `input::GridInput::to_grid`, `Grid`.

**Depends on (internal):** `qc_molecule` (length units), `qc_utils` (`input`); `gauss-quad` · **Used by:** none

## Modules

- `grid` — `Grid` (variables, points), `Variable`, `Quantity::{Length, Angle, Number}`, `GridValue`.
- `input` — `GridInput`, a recursive enum tagged by `type`; `GridInputError` with the path of the
  invalid component.

## Conventions and invariants

- Values are computed in the input's unit, then converted to bohr or radians; the ends of ranges are
  exact, so that ranges of a `sum` meet in one point.
- The last component of a `cartesian` varies fastest. Points equal to an earlier one (weights included)
  are removed once, from the finished grid, so lengths in a `line` count them.
- Weights belong to the variable, not the point. `gauss_legendre_cos` weights integrate over `cos θ`.
- `sections_by_tag` keeps the paths of schema violations through the recursion.

## Verification

- Closed forms for ranges and the 2-point rule; exactness up to degree `2n − 1` (n ≤ 20, 1e-13);
  orthogonality of Legendre polynomials in `cos θ` (1e-14); both directions; order of products; every
  error and the paths of schema violations two levels down.
