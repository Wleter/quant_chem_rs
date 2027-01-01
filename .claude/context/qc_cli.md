<!-- synced: c3f185e -->
# qc_cli

The command line program (binary `qc_cli`, D20): reads an input file, calls `qc_calculation`, writes
the output. Holds only what belongs to a program: file formats, paths, clock, git commit, logger.

**Depends on (internal):** `qc_calculation`, `qc_scan` (`Grid`), `qc_utils` (`input`); `clap`, `anyhow`, `jiff` 1, `toml`, `json5`, `log` · **Used by:** none

## Modules

- `main` — `clap` types; `run <input> [-o] [--force] [-i POINTS] [--retry-failed] [-t N]`, `check <input>`, `collect <dir> [-o DIR] [--columns VAR | --flat]`, `extrapolate <smaller> <larger> -c X Y -o OUT [--force] [--columns VAR | --flat]`, `schema --out <dir>`; global `-v`/`-q`.
- `input_file` — `InputFile::read` (format from the extension: `.json5`, `.jsonc`, `.json`, `.toml`), `parse`.
- `output_file` — `OutputFile::create`/`write`, `write_json`.
- `scan` — the loop over the lines of a scan (`Job`), one runner per thread: claim, check for a result, run or pass on to the runner. `LineStarts`: a line waits for the first converged SCF of the line before; `LineStart` gives one on drop too, so nobody waits in vain. Results to be
  replaced (`--force`, `--retry-failed`) are noted at the start with their modification times, so that one
  written later by another process counts as done.
- `scan_directory` — `ScanDirectory`: `open` (input must agree), `claim`, `record`, `write` (temporary file, sync, rename;
  density before output), `read_density`. File systems without locks: a warning, no claims.
- `collect` — reads `grid.json` and `points/`, writes `surface.json` (`Surface`, schema `surface.schema.json`),
  `surface.csv` (energies only), `points.csv`. Dipole components in `surface.json` (`dipole.{x,y,z}`, like `energy`) and
  `points.csv`, absent if no point has one, the same for `correlation_energy`, `triples_energy`, `interaction_energy`, `interaction_correlation_energy`, `interaction_triples_energy` and `t1_diagnostic`. `surface.csv` has the interaction energies if there are any, otherwise the total ones (author, 2026-12-31). Axes ascending, order of the grid with the column variable last. Angles in degrees,
  with the fewest digits that give the same radians. Exit status 0 also with gaps (warnings).
- `extrapolate` — two output files → one file (`ExtrapolationOutput`, `extrapolation.schema.json`), or two scan directories → the tables of `collect` (`collect::write_tables`), with
  `extrapolated_from` in `surface.json`. `--output` is required and never one of the calculations, so tables of a single basis set are not replaced. A point without an energy in either scan is a gap with that status;
  dipole, T₁ and iterations are absent (column `iterations` empty).
- `selection` — `PointSelection`, `-i 1-5,8`.
- `logger` — stderr logger, messages of runners at the same time begin with `[number]`, targets `qc_*` only; `warning: `/`error: ` marks.
- `build.rs` — `QC_GIT_COMMIT`: full hash, `-modified` when `crates/` or the cargo files differ from it.

## Conventions and invariants

- Exit status: 0 converged/valid, 1 any failure (`not_converged` included), 2 bad command line (clap).
- Default output `<input stem>.out.json` beside the input (a plain `.json` would be the input itself).
- The output file is created (or emptied with `--force`) before the calculation: early error for an
  existing or unwritable file, no two runs on one file. A killed run leaves it empty. The input file
  is never overwritten, not even with `--force`.
- An input that can't be read, or has an unknown extension, gives no output file; one that doesn't
  parse does (`input: null`).
- `run` prints nothing on stdout; `check` prints `{ input, n_points (scans), system }` as JSON there.
- `--threads` is written into the input before it is resolved, so the output records the number that was used. Several processes on one scan each have that many threads.
- Scans: exit status 1 if any chosen point with a result is not converged, also if it failed in an earlier run.
  An invalid scan input gives only a message, no directory. Lock files are never removed (a removed one could be locked).
- Levels: `-q` warnings, default start of each part and result, `-v` SCF iterations and part times.

## Verification

- `tests/input_files.rs`: `run` and `collect` on `test_inputs/` vs. PySCF (≤ 1.7e-13 Eₕ, tested 1e-9; dipole of He–H2
  7.7e-7 e bohr at the default commutator 1e-7, tested 1e-6, and 2.7e-9 at 1e-10); `check` on every
  file in `example_inputs/`. UHF and ROHF inputs: energy ≤ 4.4e-13, dipole ≤ 7.3e-7, `⟨S²⟩` ≤ 2.2e-8 (tested 1e-6). `⟨S²⟩` of
  broken-symmetry Li2 is off by 1.6e-6 at commutator 1e-7 (2.3e-9 at 1e-9), so `li2_uhf` uses 1e-9. The dipole of He2⁺ is
  compared up to its sign: the charge may localise on either atom. `tests/common/` has the helpers of both test files.
- `rbhe_cation`: def2-QZVPPD with an ECP. The example curve agrees with PySCF to 1e-13 Eₕ. Its tail needs the counterpoise correction (`interaction`; equal to separate ghost scans within 8e-14): without it
  `-2 R⁴ V` goes to 1.4–1.5 bohr³ instead of 1.32, because He uses the diffuse functions of Rb.
- `he_h2_density_fitting`: the points of `he_h2` with AutoAux vs. PySCF, same tolerances. `test_inputs.py` rewrites all references with noise in the last
  digits: keep only the new ones.
- `he_h2_mp2`: the points of `he_h2` with MP2, total and correlation energy vs. PySCF (1e-9). `h_h2_rohf_mp2`: the same for `h_h2_rohf` (≤ 5e-11).
- `he_h2_interaction`: the points of `he_h2_mp2` with interaction energies of Hartree–Fock and MP2 vs. PySCF (1e-9).
- `he2_avtz`, `he2_avqz`: MP2 interaction energies, extrapolated vs. PySCF with the equations solved numerically (`he2_extrapolated.json`, 1e-9). CCSD example `he2_interaction` + `_avqz`: 6.416 − 12.326 = −5.910 cm⁻¹, as the probe in D79.
  Curve `example_analysis/he2.py` (CCSD, T / Q / limit): minimum 5.808 / 5.756 / 5.716 bohr, 5.22 / 5.66 / 6.02 cm⁻¹ deep; nearly all of the change is correlation.
- `he2_ccsd_t`: He2 aug-cc-pVTZ with the CCSD(T) interaction energy at 5.6 and 8 bohr vs. PySCF (1e-9), also extrapolated with aug-cc-pVQZ (the part (T) against the formula). Example scans `he2_scan_*_ccsd_t`: T 2 s, Q 16 s; results in M12 of `roadmap_done.md`.
- Example `he_h2_ccsd_t` (156 points, 72 s of computing; `he_h2_ccsd` 68 s), aug-cc-pVTZ without counterpoise, lowest point HF / MP2 / CCSD / CCSD(T): −0.33 / −9.52 / −10.65 / −12.33 cm⁻¹. CCSD from the (T) scan equals a CCSD scan within 6e-10 Eₕ;
  scans from before the symmetry blocks (2026-12-28) differ by 4e-7, from Cholesky vectors without symmetry.
- `he_h2_ccsd`, `h_h2_rohf_ccsd`: CCSD at the two shorter distances, also T₁ (1e-8). Together about 25 s of the tests, 1.5–4.5 s per point; hence not all distances.
- `h_h2_rohf_ccsd_t`: the points of `h_h2_rohf_ccsd` with ROHF-UCCSD(T) and the interaction energy, vs. PySCF (1e-9).
- Example `h_h2_ccsd_t` (104 points, 3.0 min of computing in 4 processes; `h_h2_ccsd` 1.7 min), aug-cc-pVTZ without counterpoise, lowest point HF / MP2 / CCSD / CCSD(T): −0.29 / −9.49 / −14.88 / −16.51 cm⁻¹ (6.5 bohr, 21.5°).
- `h_h2_rohf_rccsd`: as `h_h2_rohf_ccsd` with `variant: "rohf_rccsd"`, vs. the projection of `rccsd.py` (its four points take about 5 min of `test_inputs.py`).
- `tests/cli.rs` runs the binary in `target/tmp`: H2O cc-pVDZ from JSON5 vs. PySCF (3e-13 Eₕ, tested
  1e-9); recorded input re-run gives identical energy; H2 STO-3G from TOML vs. Szabo–Ostlund; paths
  relative to the input; `--force`; output for every kind of failure; levels; `check`; files against
  the written schemas.
- Points at the same time (M9.6): He–H2, 2 and 3 runners, same start points and energies (1e-12) as in order; lines without a converged point.
- Scans (M7.5a): H2 point by point in any order vs. PySCF (1e-9); 3 processes compute 18 He–H2 points once each; a scan killed
  after 8 or more points continues with identical energies and start points; a locked point is left out; retry, force, other input.
- `collect` (M7.5b): He–H2 3 × 3 grid, array and CSV vs. PySCF (1e-9); a missing and an unconverged point leave a gap that
  `--retry-failed` fills; axis order, weights (`∫cos²θ dcosθ`, 1e-14), non-product grid; files against the schema.
