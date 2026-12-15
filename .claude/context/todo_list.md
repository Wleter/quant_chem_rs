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
- [ ] **qc_integral** `src/eri_tensor.rs:74` — `EriTensor::compute` allocates `~N⁴/8` doubles up
  front without a size check, so a basis too large for memory (62 GB at N = 500) aborts the
  process on allocation failure instead of returning an error. With an in-core run chosen by
  the user this is a failure caused by input, which the error policy (D21) handles with
  `Result`. Possible fix: estimate the size first and return an error (or let the caller pick
  direct SCF, once it exists). (found: 400296b)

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
  `qc_basis/src/molecule_shells.rs` (`assert_overlap`, elementwise) and in
  `qc_integral/src/two_electron.rs` (`assert_close`, slices, 1e-14) and
  `qc_integral/src/eri_tensor.rs` (`check_against_reference`, 2e-14). (found: d4884a2)

## Planned work (author's requests)

- [ ] **workspace** — parallel shared-memory and distributed CPU calculations, and GPU
  acceleration (author, 2026-12-15; roadmap D15). The prerequisite is done: faer is hidden
  behind the `qc_matrix` types (D26, all crates migrated). Still open: how distributed or GPU
  matrices fit in (separate types beside `Matrix`, or a backend trait that `qc_matrix`
  operations dispatch on), and the parallelism model itself. (added: 0a70140)
- [ ] **qc_matrix** — generic element type (`Matrix<T>` over f32/f64/complex, e.g. for mixed
  precision on GPU or complex orbitals), extending today's `f64`-only types (author's
  request with D26, 2026-12-15). (added: 9917bee)
- [ ] **workspace** — measure `--profile release-lto` (fat LTO, 1 codegen unit) against
  `--release` once there are real calculations (e.g. RHF/CCSD benchmarks), and decide whether
  it becomes the default for production builds (author, 2026-12-15; roadmap D25). (added:
  0a70140)

