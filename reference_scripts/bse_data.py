"""Data files from the Basis Set Exchange (BSE), in its "complete" JSON format.

The data comes from the files bundled with the `basis_set_exchange` library, so no network is
needed.

Basis sets for the `qc_basis` tests, restricted to a few elements, in `crates/qc_basis/test_data/`:

- `sto-3g_h_o.json`: STO-3G for H and O (O has a fused sp shell, `angular_momentum: [0, 1]`).
- `cc-pvdz_h_o.json`: cc-pVDZ for H and O (general contractions, `gto_spherical` d).
- `cc-pvdz_h_c_n_o.json`: cc-pVDZ for H, C, N and O (linear molecules such as N2, CO, HCN).
- `cc-pvdz_h_he.json`: cc-pVDZ for H and He (scans of H2 and He-H2).
- `def2-svp_h_i.json`: def2-SVP for H and I (I carries an effective core potential).
- `def2-svp_he_rb.json`: def2-SVP for He and Rb (Rb carries an effective core potential).
- `def2-svp_sr.json`: def2-SVP for Sr (which carries an effective core potential).
- `lanl2dz_h_rb.json`: LANL2DZ for H and Rb (whose effective core potential has 1/r and 1/r^2 in its
  local part).
- `sbkjc-vdz_h_i.json`: SBKJC-VDZ for H and I (whose effective core potential has 1/r in its local part).
- `x2c-svpall_k_fe_yb.json`: x2c-SVPall for K, Fe and Yb (all-electron, occupied d and f shells).
- `def2-universal-jkfit_h_o.json`: def2-universal-JKFIT for H and O, an auxiliary basis for density
  fitting of Coulomb and exchange matrices.

Basis sets for the input files in `example_inputs/` and `test_inputs/`, in `basis_files/`:

- `cc-pvtz_li.json`: cc-pVTZ for Li.
- `aug-cc-pcvtz_li.json`: aug-cc-pCVTZ for Li, with tight functions for correlated 1s electrons.
- `aug-cc-pvtz_h_he.json`, `aug-cc-pvqz_h_he.json`: aug-cc-pVTZ and aug-cc-pVQZ for H and He, also for
  extrapolations to the basis-set limit.
- `aug-cc-pvtz_n.json`: aug-cc-pVTZ for N (benchmarks of N2).
- `def2-qzvppd_he_rb.json`: def2-QZVPPD for He and Rb (Rb carries an effective core potential).
- `def2-universal-jkfit_h_he.json`: def2-universal-JKFIT for H and He, an auxiliary basis for density
  fitting of Coulomb and exchange matrices.

Atomic potentials for the superposition-of-atomic-potentials (SAP) initial guess, for the elements
1 to 118, in `crates/qc_scf/data/sap/` (Lehtola, Visscher, Engel,
<https://doi.org/10.1063/5.0004046>):

- `sap_helfem_large.json`: from non-relativistic atomic calculations with HelFEM.
- `sap_grasp_large.json`: from four-component relativistic ones with GRASP, with finite nuclei.

The potential of an atom with nuclear charge Z is `-Z_eff(r) / r` with
`Z_eff(r) = Z + sum_k c_k erf(sqrt(a_k) r)`. The files store the exponents `a_k` and the coefficients
`c_k` as one s shell per element. The coefficients sum to -Z, which is checked here.

JSON has no comments, so every directory gets the licence of the library in a separate file,
`LICENSE-basis-set-exchange`.

Usage (from the repository root):
    uv run reference_scripts/bse_data.py
"""

import json
from importlib.metadata import distribution
from pathlib import Path

import basis_set_exchange as bse

FIXTURE_DIR = Path("crates/qc_basis/test_data")
FIXTURES = {
    "sto-3g_h_o.json": ("sto-3g", [1, 8]),
    "cc-pvdz_h_o.json": ("cc-pvdz", [1, 8]),
    "cc-pvdz_h_c_n_o.json": ("cc-pvdz", [1, 6, 7, 8]),
    "cc-pvdz_h_he.json": ("cc-pvdz", [1, 2]),
    "def2-svp_h_i.json": ("def2-svp", [1, 53]),
    "def2-svp_he_rb.json": ("def2-svp", [2, 37]),
    "def2-svp_sr.json": ("def2-svp", [38]),
    "lanl2dz_h_rb.json": ("lanl2dz", [1, 37]),
    "sbkjc-vdz_h_i.json": ("sbkjc-vdz", [1, 53]),
    "x2c-svpall_k_fe_yb.json": ("x2c-svpall", [19, 26, 70]),
    "def2-universal-jkfit_h_o.json": ("def2-universal-jkfit", [1, 8]),
}

BASIS_FILE_DIR = Path("basis_files")
BASIS_FILES = {
    "cc-pvtz_li.json": ("cc-pvtz", [3]),
    "aug-cc-pcvtz_li.json": ("aug-cc-pcvtz", [3]),
    "aug-cc-pvtz_h_he.json": ("aug-cc-pvtz", [1, 2]),
    "aug-cc-pvqz_h_he.json": ("aug-cc-pvqz", [1, 2]),
    "aug-cc-pvtz_n.json": ("aug-cc-pvtz", [7]),
    "def2-qzvppd_he_rb.json": ("def2-qzvppd", [2, 37]),
    "def2-universal-jkfit_h_he.json": ("def2-universal-jkfit", [1, 2]),
}

SAP_DIR = Path("crates/qc_scf/data/sap")
SAP_NAMES = ["sap_helfem_large", "sap_grasp_large"]
SAP_ELEMENTS = list(range(1, 119))


def bse_json(name: str, elements: list[int]) -> str:
    """Returns the BSE JSON text of the basis set `name` for the given atomic numbers."""
    # `get_basis` is untyped: it returns a dict without `fmt` and a str with it.
    text = bse.get_basis(name, elements=elements, fmt="json")
    if not isinstance(text, str):
        raise TypeError(f"expected JSON text from basis_set_exchange, got {type(text).__name__}")
    return text if text.endswith("\n") else text + "\n"


def check_sap(text: str) -> None:
    """Checks that every element has one s shell whose coefficients sum to minus its charge."""
    elements = json.loads(text)["elements"]
    assert [int(z) for z in elements] == SAP_ELEMENTS
    for z, element in elements.items():
        (shell,) = element["electron_shells"]
        (coefficients,) = shell["coefficients"]
        assert shell["angular_momentum"] == [0], z
        assert len(coefficients) == len(shell["exponents"]), z
        assert abs(sum(float(c) for c in coefficients) + int(z)) < 1e-10, z


def write_license(directory: Path) -> None:
    """Writes the licence of the library, with a line saying what it covers, into `directory`."""
    library = distribution("basis_set_exchange")
    (path,) = (file for file in library.files or [] if file.name == "LICENSE")
    header = (
        f"The JSON files with basis sets and atomic potentials in this directory were written by\n"
        f"basis_set_exchange {library.version} (https://github.com/MolSSI-BSE/basis_set_exchange), which has the\n"
        f"following licence.\n\n"
    )
    (directory / "LICENSE-basis-set-exchange").write_text(header + path.read_text().rstrip() + "\n")


def main() -> None:
    for directory in (FIXTURE_DIR, BASIS_FILE_DIR, SAP_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        write_license(directory)
    for directory, files in ((FIXTURE_DIR, FIXTURES), (BASIS_FILE_DIR, BASIS_FILES)):
        for file_name, (name, elements) in files.items():
            (directory / file_name).write_text(bse_json(name, elements))
            print(f"{directory / file_name}: {name} for Z = {elements}")
    for name in SAP_NAMES:
        text = bse_json(name, SAP_ELEMENTS)
        check_sap(text)
        (SAP_DIR / f"{name}.json").write_text(text)
        print(f"{name}.json: Z = {SAP_ELEMENTS[0]} to {SAP_ELEMENTS[-1]}")


if __name__ == "__main__":
    main()
