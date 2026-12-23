# Examples

Potential energy scans to run and plot. The inputs are in `example_inputs/`, their basis sets in
`basis_files/`; the results go to `example_analysis/outputs/`, which git ignores.

| Input | Calculation | Plots |
|-------|-------------|-------|
| `li2.json5` | Li2 at 5.051 bohr, RHF/cc-pVTZ | none |
| `li2_scan.json5` | Li2 curve, 31 distances, RHF/cc-pVTZ | `li2.py` |
| `he_h2.json5` | He + H2 surface, 6 angles × 26 distances, RHF/aug-cc-pVTZ | `he_h2.py` |

Run all commands from the root of the repository.

## 1. Build the program

```sh
cargo build --release -p qc_cli
target/release/qc_cli schema --out example_analysis/outputs/schemas
```

The second command writes the JSON Schema that the inputs name in `$schema`, with which editors
complete and check them. It also creates `outputs/`.

## 2. Compute the data

```sh
target/release/qc_cli run example_inputs/li2.json5 -o example_analysis/outputs/li2.out.json

target/release/qc_cli run example_inputs/li2_scan.json5 -o example_analysis/outputs/li2_scan
target/release/qc_cli collect example_analysis/outputs/li2_scan

target/release/qc_cli run example_inputs/he_h2.json5 -o example_analysis/outputs/he_h2
target/release/qc_cli collect example_analysis/outputs/he_h2
```

`run` writes one file per point and skips the points that have a result, so the same command
continues an interrupted scan. Started in several terminals at once, it shares the points between
them. `collect` writes the energies and dipole moments as tables: `surface.json`, read by the
scripts, and a CSV file (with `--flat` it always has the dipole moments too).

## 3. Plot

```sh
uv run --group analysis example_analysis/li2.py
uv run --group analysis example_analysis/he_h2.py
```

The scripts are divided into cells (`# %%`), which editors with Jupyter support run one by one. The
kernel has to be the one in `.venv`, with `example_analysis/` as its working directory, so that it
finds `common.py`.
