<!-- synced: d337fbf -->
# qc_cli

The command line program (binary `qc_cli`, D20): reads an input file, calls `qc_calculation`, writes
the output. Holds only what belongs to a program: file formats, paths, clock, git commit, logger.

**Depends on (internal):** `qc_calculation`, `qc_utils` (`input`); `clap`, `anyhow`, `jiff` 1, `toml`, `json5`, `log` · **Used by:** none

## Modules

- `main` — `clap` types; `run <input> [-o] [--force]`, `check <input>`, `schema --out <dir>`; global `-v`/`-q`.
- `input_file` — `InputFile::read` (format from the extension: `.json5`, `.jsonc`, `.json`, `.toml`), `parse`.
- `output_file` — `OutputFile::create`/`write`, `write_json`.
- `logger` — stderr logger, targets `qc_*` only; `warning: `/`error: ` marks.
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
- `run` of an input with a `scan` fails until M7.5.
- Levels: `-q` warnings, default start of each part and result, `-v` SCF iterations and part times.

## Verification

- `tests/cli.rs` runs the binary in `target/tmp`: H2O cc-pVDZ from JSON5 vs. PySCF (3e-13 Eₕ, tested
  1e-9); recorded input re-run gives identical energy; H2 STO-3G from TOML vs. Szabo–Ostlund; paths
  relative to the input; `--force`; output for every kind of failure; levels; `check`; files against
  the written schemas.
