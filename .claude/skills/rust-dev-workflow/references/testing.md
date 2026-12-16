# Test policy

Tests exist to catch wrong numbers, not to raise a coverage figure. A test is worth adding if a
plausible bug would make it fail: a sign, a factor of 2, swapped indices, wrong normalisation,
an off-by-one in an angular-momentum loop, a wrong branch, lost precision.

Tests are written in the same increment as the code they test. An increment without them is
not done.

## Layout

- Unit tests live in `#[cfg(test)] mod tests` at the bottom of the file they test
  (`use super::*` or explicit imports, `test_<item>` names).
- End-to-end checks of a whole method (an SCF energy, a PES point) go to the crate's `tests/`
  directory as integration tests.
- Test the public API. Test a private helper directly only when its logic is tricky enough that a
  failure through the public API would be hard to diagnose (e.g. Boys function branches,
  recurrence relations).
- Shared fixtures (molecules, small basis sets, reference geometries) go into a
  `#[cfg(test)] pub(crate) mod test_utils` of the crate, or a dedicated dev-dependency crate if
  several crates need them. Don't copy them between test modules.
- Tests must compile and pass both with no features and with `--all-features`. Gate tests that
  need a feature with `#[cfg(feature = "...")]`.
- Keep the default suite fast and deterministic: no randomness without a fixed seed, no network.
  Reading bundled basis-set files from the repo is fine. Tests that take more than about a second
  in debug mode get `#[ignore = "slow: <what>"]` and are run with
  `.claude/scripts/cargo.sh test --release -p <crate> -- --ignored` when their area changes. Say in the summary that you ran them.

## What to check

1. **Reference values.** Every public computational function gets at least one comparison against
   an independent reference: a closed form, a published value, or an established code (PySCF,
   Psi4). Name the source next to the values: code and version, geometry (bohr), basis,
   Cartesian/spherical, and where the generating script is (see `quantum-chemistry.md`,
   "Reference values"). Never use the function's own output as the reference.
2. **Closed forms first.** Where an analytic result exists, prefer it over generated numbers:
   s-type overlap/kinetic/nuclear-attraction/ERI integrals, the Boys function `F_0(T) =
   ½√(π/T) erf(√T)` and `F_m(0) = 1/(2m+1)`, hydrogen-like energies, H2⁺/H2 minimal-basis
   values from Szabo–Ostlund.
3. **Identities over samples.** Where an identity holds, check it across the domain. This covers
   far more than a few hand-picked values:
   - integrals: permutational symmetry of ERIs, symmetry of `S`/`T`/`V`, positive definiteness of
     `S`, positive semi-definiteness of the ERI matrix `(ij|kl)` as `[ij, kl]`, translational invariance, recurrence
     results vs. explicit formulas, derivatives vs. finite differences;
   - normalisation: `S_μμ = 1` for contracted functions, in the declared Cartesian convention;
   - SCF: `Cᵀ S C = 1`, `FPS = SPF` at convergence, electron count `tr(PS) = N`, idempotency
     of the density (`P S P = 2P` for the closed-shell `P` that includes the factor 2), energy invariance under rigid rotation/translation
     of the molecule and under permutation of equivalent atoms;
   - variational bounds: a larger basis must not raise the HF energy; correlation energy is
     negative;
   - size consistency: two non-interacting fragments far apart give the sum of fragment
     energies (for methods that are size-consistent);
   - PES: smoothness (no jumps between neighbouring points), correct asymptote, symmetric
     coordinates give symmetric energies.
4. **Every branch.** For piecewise implementations (Boys function regimes, angular-momentum
   special cases, shell-pair screening thresholds, DIIS on/off), test each branch and both sides
   of every switch point, including continuity across it.
5. **Edges and errors.** Highest supported angular momentum, single atom, one electron,
   open-shell cases, ghost atoms, coincident centres (`A = B`, where many formulas simplify or
   divide by zero), very diffuse/tight exponents, documented preconditions
   (`#[should_panic(expected = "...")]` for intended panics), and every error variant a function
   can return (e.g. SCF non-convergence with a too-small iteration limit).
6. **Regressions.** Every bug fix comes with a test that fails without the fix. Check that it
   does (temporarily revert, or reason it through explicitly in the summary).

## Comparing results

- Compare invariants, not raw eigenvectors or MO-basis matrices: orbital signs and degenerate
  rotations are arbitrary (see `quantum-chemistry.md`). Energies, densities in the AO basis,
  orbital-energy lists and projectors are safe.
- When comparing AO matrices with another code, both must use the same component ordering and
  normalisation. Otherwise compare traces/eigenvalues, or transform explicitly with a tested
  helper.

## Tolerances

- Use the workspace's approximate-equality macro (location recorded in `workspace.md`; the
  pattern is `cc_math_utils::assert_approx_eq!` from `coupled_chan_rs`: relative error against
  the *first* argument, absolute when either side is exactly zero). Put the computed value first
  and the trusted reference second, consistently within a test, with a message in loops
  (`"shell {i}, {j}"`). Don't write ad hoc comparison helpers. For an absolute tolerance (total
  energies, whole integral matrices with small cancelling elements) put `abs` in front:
  `assert_approx_eq!(abs mat => x, y, err)`.
- Total energies: compare absolutely in Eₕ, since a relative tolerance on −76 Eₕ hides mEₕ
  errors. Typical targets: integrals 1e-12, converged SCF energies ~1e-9 Eₕ (limited by the
  convergence threshold, which the test must set tighter), correlation energies ~1e-8 Eₕ.
- Near (but not at) a zero of the compared quantity, a relative check is too strict. Compare a
  quantity that stays away from zero (e.g. an identity) instead of loosening the tolerance.
- Choose the tolerance from the method's accuracy (stated or measured), not by loosening it until
  the test passes. If the measured error is much larger than expected, that is a finding: record
  it in the todo list instead of hiding it in the tolerance.

## Known, unfixed bugs

Don't add failing tests to the suite. Either fix the bug (if in scope) together with its test, or
leave it in the todo list. A test documenting a known bug may be added with
`#[ignore = "todo: <short description>"]` when it is useful to keep.
