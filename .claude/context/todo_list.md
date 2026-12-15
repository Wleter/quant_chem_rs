# Todo list

Possible logic/numerical errors, unsoundness and style issues found while working on the code,
and planned work the author asked to track (last section). Missing documentation is not
tracked here (for now).

Entry format: `- [ ] **crate** `file:line` — issue. Failing case / why it matters. (found: <commit>)`
Remove an entry once it is fixed (mention the fix in the change summary).

## Logic / numerical / soundness

- [ ] **unit_systems** (`coupled_chan_rs`, rev `448834e`) `crates/unit_systems/src/lib.rs:297` — the
  bohr is derived as `4πε₀ħ²/(mₑe²)` from constants rounded to 11 digits and comes out as
  `0.52917721054435` Å, 6.5e-13 relative above the CODATA 2022 recommended `0.529177210544` Å.
  Within CODATA's 1.6e-10 uncertainty, but a systematic offset vs. codes using the recommended
  value (Å geometries differ at ~1e-12, energies likewise). Possible fix: take `a0` (and `Eₕ`)
  directly from CODATA recommended values. `qc_molecule` tests use tolerance 1e-12 for this.
  (found: 7c45e56)

## Style / structure

- [ ] **qc_integral** `src/one_electron.rs:151` — whole-matrix comparisons with PySCF use an
  absolute tolerance (`MATRIX_TOLERANCE = 1e-13`, via the macro's zero-reference branch on the
  difference matrix) instead of the workspace's relative check, because small off-diagonal
  elements carry cancellation (1.6e-12 relative on an element of 2e-5, 3e-17 absolute). V uses
  a separate `POTENTIAL_TOLERANCE = 1e-12` (worst deviation from PySCF 2.2e-13 on an f–f
  diagonal of −16.9 Eₕ, not caused by the Boys table; which code carries the error is
  unchecked, an mpmath evaluation of that element would settle it). To be revisited: possibly
  a matrix-scale-relative tolerance or an absolute form of `assert_approx_eq!` in `qc_utils`
  instead of the local helper. The same absolute 1e-13 check is repeated in
  `qc_basis/src/molecule_shells.rs` (`assert_overlap`, elementwise). (found: d4884a2)

- [ ] **qc_basis** `src/basis_set.rs:25` — a doc-comment paragraph is not formatted as
  `cargo +nightly fmt --all` wants (line over `comment_width`), so every fmt run rewraps it.
  Fix by committing the formatted version. (found: 2c6308c)

## Planned work (author's requests)

- [ ] **workspace** — parallel shared-memory and distributed CPU calculations, and GPU
  acceleration (author, 2026-12-15; roadmap D15). Prerequisite: abstract the dense linear-algebra
  backend so that the numerical crates don't depend directly on faer, and so that matrices can
  later be distributed or live on a GPU. faer is used today in `qc_integral` (`one_electron.rs`
  returns `faer::Mat`, block transforms with `MatRef`; `spherical.rs`; `test_utils.rs`) and in
  `qc_utils` (`assert_approx_eq!` `mat =>` form, generic over indexing). Needs a design (which
  operations the abstraction covers, how the ERI/J-K abstraction of D7 fits in) before the
  SCF code (M4) grows on top of faer types. (added: 0a70140)
- [ ] **workspace** — measure `--profile release-lto` (fat LTO, 1 codegen unit) against
  `--release` once there are real calculations (e.g. RHF/CCSD benchmarks), and decide whether
  it becomes the default for production builds (author, 2026-12-15; roadmap D25). (added:
  0a70140)

