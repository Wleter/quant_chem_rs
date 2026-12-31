# Examples

Potential energy scans to run and plot. The inputs are in `example_inputs/`, their basis sets in
`basis_files/`; the results go to `example_analysis/outputs/`, which git ignores.

| Input | Calculation | Plots |
|-------|-------------|-------|
| `li2.json5` | Li2 at 5.051 bohr, RHF/cc-pVTZ | none |
| `he2_interaction.json5` | Interaction energy of He2 at 5.6 bohr, CCSD/aug-cc-pVTZ | none |
| `he2_interaction_avqz.json5` | The same in aug-cc-pVQZ, for the extrapolation to the basis-set limit | none |
| `he2_scan_avtz.json5`, `he2_scan_avqz.json5` | Interaction energy of He2, 22 distances, CCSD in aug-cc-pVTZ and aug-cc-pVQZ, for the extrapolation to the basis-set limit | `he2.py` |
| `he2_scan_avtz_ccsd_t.json5`, `he2_scan_avqz_ccsd_t.json5` | The same with CCSD(T) | `he2.py` |
| `li2_scan.json5` | Li2 curve, 31 distances, RHF/cc-pVTZ | `li2.py` |
| `li2_scan_uhf.json5` | The same curve with UHF, which dissociates correctly | `li2.py` |
| `li2_triplet_scan.json5` | Lowest triplet state of Li2, the same distances, ROHF/cc-pVTZ | `li2.py` |
| `li2_scan_uhf_mp2.json5`, `li2_scan_uhf_ccsd_t.json5` | Interaction energy of singlet Li2, 21 distances, MP2 and CCSD(T) from UHF in aug-cc-pCVTZ, a few minutes | `li2.py` |
| `li2_triplet_scan_mp2.json5`, `li2_triplet_scan_ccsd_t.json5` | The same for the triplet, 18 distances, from ROHF | `li2.py` |
| `he2_cation_scan.json5` | He2+ curve, 25 distances, UHF/aug-cc-pVTZ | `he2_cation.py` |
| `rbhe_cation_scan.json5` | RbHe+ curve and its interaction energy, 29 distances, RHF/def2-QZVPPD with an effective core potential for Rb | `rbhe_cation.py` |
| `he_h2.json5` | He + H2 surface, 6 angles × 26 distances, RHF/aug-cc-pVTZ | `he_h2.py`, `he_h2_integrals.py` |
| `he_h2_cholesky.json5` | The same surface with a Cholesky decomposition of the integrals | `he_h2_integrals.py` |
| `he_h2_autoaux.json5` | The same with density fitting, generated auxiliary basis set | `he_h2_integrals.py` |
| `he_h2_jkfit.json5` | The same with density fitting in def2-universal-JKFIT | `he_h2_integrals.py` |
| `he_h2_mp2.json5` | The same surface with MP2, from a Cholesky decomposition | `he_h2.py` |
| `he_h2_ccsd.json5` | The same with CCSD, about a minute | `he_h2.py` |
| `he_h2_ccsd_t.json5` | The same with CCSD(T), about a minute | `he_h2.py` |
| `h_h2.json5` | H + H2 surface, 4 angles × 16 distances, ROHF/aug-cc-pVTZ | `h_h2.py` |
| `h_h2_mp2.json5` | H + H2 surface with MP2 from ROHF, 4 angles × 26 distances, from a Cholesky decomposition | `h_h2.py` |
| `h_h2_ccsd.json5` | The same with CCSD, about 2 minutes | `h_h2.py` |
| `h_h2_ccsd_t.json5` | The same with CCSD(T), about 3 minutes | `h_h2.py` |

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
target/release/qc_cli run example_inputs/he2_interaction.json5 -o example_analysis/outputs/he2_interaction.out.json
target/release/qc_cli run example_inputs/he2_interaction_avqz.json5 -o example_analysis/outputs/he2_interaction_avqz.out.json
target/release/qc_cli extrapolate example_analysis/outputs/he2_interaction.out.json \
    example_analysis/outputs/he2_interaction_avqz.out.json --cardinal-numbers 3 4 -o example_analysis/outputs/he2_limit.json

target/release/qc_cli run example_inputs/he2_scan_avtz.json5 -o example_analysis/outputs/he2_scan_avtz
target/release/qc_cli collect example_analysis/outputs/he2_scan_avtz
target/release/qc_cli run example_inputs/he2_scan_avqz.json5 -o example_analysis/outputs/he2_scan_avqz
target/release/qc_cli collect example_analysis/outputs/he2_scan_avqz
target/release/qc_cli extrapolate example_analysis/outputs/he2_scan_avtz example_analysis/outputs/he2_scan_avqz \
    --cardinal-numbers 3 4 -o example_analysis/outputs/he2_scan_limit

target/release/qc_cli run example_inputs/he2_scan_avtz_ccsd_t.json5 -o example_analysis/outputs/he2_scan_avtz_ccsd_t
target/release/qc_cli collect example_analysis/outputs/he2_scan_avtz_ccsd_t
target/release/qc_cli run example_inputs/he2_scan_avqz_ccsd_t.json5 -o example_analysis/outputs/he2_scan_avqz_ccsd_t
target/release/qc_cli collect example_analysis/outputs/he2_scan_avqz_ccsd_t
target/release/qc_cli extrapolate example_analysis/outputs/he2_scan_avtz_ccsd_t \
    example_analysis/outputs/he2_scan_avqz_ccsd_t --cardinal-numbers 3 4 -o example_analysis/outputs/he2_scan_limit_ccsd_t

target/release/qc_cli run example_inputs/li2_scan.json5 -o example_analysis/outputs/li2_scan
target/release/qc_cli collect example_analysis/outputs/li2_scan

target/release/qc_cli run example_inputs/li2_scan_uhf.json5 -o example_analysis/outputs/li2_scan_uhf
target/release/qc_cli collect example_analysis/outputs/li2_scan_uhf

target/release/qc_cli run example_inputs/li2_triplet_scan.json5 -o example_analysis/outputs/li2_triplet_scan
target/release/qc_cli collect example_analysis/outputs/li2_triplet_scan

target/release/qc_cli run example_inputs/li2_scan_uhf_mp2.json5 -o example_analysis/outputs/li2_scan_uhf_mp2
target/release/qc_cli collect example_analysis/outputs/li2_scan_uhf_mp2

target/release/qc_cli run example_inputs/li2_scan_uhf_ccsd_t.json5 -o example_analysis/outputs/li2_scan_uhf_ccsd_t
target/release/qc_cli collect example_analysis/outputs/li2_scan_uhf_ccsd_t

target/release/qc_cli run example_inputs/li2_triplet_scan_mp2.json5 -o example_analysis/outputs/li2_triplet_scan_mp2
target/release/qc_cli collect example_analysis/outputs/li2_triplet_scan_mp2

target/release/qc_cli run example_inputs/li2_triplet_scan_ccsd_t.json5 -o example_analysis/outputs/li2_triplet_scan_ccsd_t
target/release/qc_cli collect example_analysis/outputs/li2_triplet_scan_ccsd_t

target/release/qc_cli run example_inputs/he2_cation_scan.json5 -o example_analysis/outputs/he2_cation_scan
target/release/qc_cli collect example_analysis/outputs/he2_cation_scan

target/release/qc_cli run example_inputs/rbhe_cation_scan.json5 -o example_analysis/outputs/rbhe_cation_scan
target/release/qc_cli collect example_analysis/outputs/rbhe_cation_scan

target/release/qc_cli run example_inputs/he_h2.json5 -o example_analysis/outputs/he_h2
target/release/qc_cli collect example_analysis/outputs/he_h2

target/release/qc_cli run example_inputs/he_h2_cholesky.json5 -o example_analysis/outputs/he_h2_cholesky
target/release/qc_cli collect example_analysis/outputs/he_h2_cholesky

target/release/qc_cli run example_inputs/he_h2_autoaux.json5 -o example_analysis/outputs/he_h2_autoaux
target/release/qc_cli collect example_analysis/outputs/he_h2_autoaux

target/release/qc_cli run example_inputs/he_h2_jkfit.json5 -o example_analysis/outputs/he_h2_jkfit
target/release/qc_cli collect example_analysis/outputs/he_h2_jkfit

target/release/qc_cli run example_inputs/he_h2_mp2.json5 -o example_analysis/outputs/he_h2_mp2
target/release/qc_cli collect example_analysis/outputs/he_h2_mp2

target/release/qc_cli run example_inputs/he_h2_ccsd.json5 -o example_analysis/outputs/he_h2_ccsd
target/release/qc_cli collect example_analysis/outputs/he_h2_ccsd

target/release/qc_cli run example_inputs/he_h2_ccsd_t.json5 -o example_analysis/outputs/he_h2_ccsd_t
target/release/qc_cli collect example_analysis/outputs/he_h2_ccsd_t

target/release/qc_cli run example_inputs/h_h2.json5 -o example_analysis/outputs/h_h2
target/release/qc_cli collect example_analysis/outputs/h_h2

target/release/qc_cli run example_inputs/h_h2_mp2.json5 -o example_analysis/outputs/h_h2_mp2
target/release/qc_cli collect example_analysis/outputs/h_h2_mp2

target/release/qc_cli run example_inputs/h_h2_ccsd.json5 -o example_analysis/outputs/h_h2_ccsd
target/release/qc_cli collect example_analysis/outputs/h_h2_ccsd

target/release/qc_cli run example_inputs/h_h2_ccsd_t.json5 -o example_analysis/outputs/h_h2_ccsd_t
target/release/qc_cli collect example_analysis/outputs/h_h2_ccsd_t
```

`run` writes one file per point and skips the points that have a result, so the same command
continues an interrupted scan. Each scan takes up to about half a minute,
those with CCSD several minutes. Started in several terminals at once, it shares the points between them. `collect` writes the energies,
interaction energies and dipole moments as tables: `surface.json`, read by the scripts, and a CSV file (with
`--flat` it always has all of them). `extrapolate` estimates the energies in the limit of a complete basis set from
those in two of one family, here aug-cc-pVTZ and aug-cc-pVQZ with the cardinal numbers 3 and 4. It also takes the
directories of two scans, and then writes the same tables as `collect`.

## 3. Plot

`h_h2.py` and `he_h2.py` compare Hartree–Fock, MP2, CCSD and CCSD(T), so they need the scans of all these methods. `he2.py` compares CCSD and
CCSD(T), and needs both basis sets and the limit of each.

```sh
uv run --group analysis example_analysis/li2.py
uv run --group analysis example_analysis/he2.py
uv run --group analysis example_analysis/he2_cation.py
uv run --group analysis example_analysis/rbhe_cation.py
uv run --group analysis example_analysis/he_h2.py
uv run --group analysis example_analysis/he_h2_integrals.py
uv run --group analysis example_analysis/h_h2.py
```

The scripts are divided into cells (`# %%`), which editors with Jupyter support run one by one. The
kernel has to be the one in `.venv`, with `example_analysis/` as its working directory, so that it
finds `common.py`.
