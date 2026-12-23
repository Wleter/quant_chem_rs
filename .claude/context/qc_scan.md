<!-- synced: d34c373 -->
# qc_scan

Which geometries a potential energy scan computes (D24, M7): grids of named variables, and coordinates
that place the atoms by them (`diatomic`, `jacobi`; formulas and geometry lists follow in M7.3). Entry
points: `input::ScanInput::to_scan`, `Scan::geometry`.

**Depends on (internal):** `qc_molecule`, `qc_symmetry` (`PlanarSymmetry`), `qc_utils` (`input`); `gauss-quad` · **Used by:** none

## Modules

- `grid` — `Grid` (variables, points), `Variable`, `Quantity::{Length, Angle, Number}`, `GridValue`.
- `scan` — `Scan` (grid + private `Coordinates`), `Geometry { atoms, plane }`.
- `input` — `input::grid`: `GridInput`, a recursive enum tagged by `type`; `GridInputError` with the
  path of the invalid component. `input::scan`: `ScanInput` (`grid` + flattened `CoordinatesInput`,
  tag `coordinates`), `ScanInputError`. The Jacobi convention is in the doc comment of its variant,
  so in the schema (author's request).

## Conventions and invariants

- Values are computed in the input's unit, then converted to bohr or radians; the ends of ranges are
  exact, so that ranges of a `sum` meet in one point.
- The last component of a `cartesian` varies fastest. Points equal to an earlier one (weights included)
  are removed once, from the finished grid, so lengths in a `line` count them.
- Weights belong to the variable, not the point. `gauss_legendre_cos` weights integrate over `cos θ`.
- `sections_by_tag` keeps the paths of schema violations through the recursion.
- The variables must be exactly `R`, or `r`, `R`, `theta`, in any order; distances > 0, `θ` in 0–180°,
  checked at every point in `to_scan`, so `geometry` can't fail.
- Diatomic: z axis, atoms at ∓R/2, `plane: None` (symmetry is detected). Jacobi: centre of mass at the
  origin, atom on +z, diatom in the xz plane, atom order atom, first, second; the plane is given at
  every point (collinear too).
- Equal atoms in the diatom need no known mass; others without one need `diatom_masses` (u).

## Verification

- Closed forms for ranges and the 2-point rule; exactness up to degree `2n − 1` (n ≤ 20, 1e-13);
  orthogonality of Legendre polynomials in `cos θ` (1e-14); both directions; order of products; every
  error and the paths of schema violations two levels down.
- Jacobi: `r`, `R`, `θ` and the centre of mass recomputed from the positions (HD-like masses, 1e-14),
  hand-computed distances at 0 and 180°, all atoms exactly in the plane.
