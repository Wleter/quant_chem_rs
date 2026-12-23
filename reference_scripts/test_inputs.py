"""Reference total energies and dipole moments for the scans in `test_inputs/`, from PySCF.

Restricted Hartree-Fock in spherical basis functions with the data in `basis_files/`. The geometries
are set up here, independently of the input files, in bohr:

- Li2 in cc-pVTZ at several distances `R`;
- He and H2 (`r` = 1.4) in aug-cc-pVTZ, in Jacobi coordinates: the distance `R` from the middle of H2
  to He, and the angle `theta` between the directions to He and to the second H, at the nodes of the
  Gauss-Legendre rule in `cos(theta)` between 0 and 90 degrees.

Each file has the points in the order of the scan: the values of the variables (bohr, degrees), the
energy in hartree and the dipole moment about the origin in e bohr.

Usage (from the repository root):
    uv run reference_scripts/test_inputs.py
"""

import json
from pathlib import Path

import numpy as np
import pyscf
from rhf import Atoms
from scan import HE_H2_BOND, he_h2, solve

BASIS_FILES = Path("basis_files")
OUTPUT_DIR = Path("test_inputs/reference_output")
LI2_DISTANCES = [4.0, 5.25, 8.0]
HE_H2_DISTANCES = [3.0, 9.0, 20.0]
HE_H2_N_ANGLES = 2

Point = dict[str, dict[str, float] | float | list[float]]


def point(variables: dict[str, float], atoms: Atoms, basis: Path) -> Point:
    """Returns the entry of one point of a scan."""
    mf = solve(atoms, basis)
    dipole = np.asarray(mf.dip_moment(unit="AU", verbose=0))
    return {"variables": variables, "energy": float(mf.e_tot), "dipole": dipole.tolist()}


def li2_points() -> list[Point]:
    """Returns the points of `test_inputs/li2_scan.json5`."""
    basis = BASIS_FILES / "cc-pvtz_li.json"
    return [
        point({"R": r}, [("Li", (0.0, 0.0, -r / 2)), ("Li", (0.0, 0.0, r / 2))], basis)
        for r in LI2_DISTANCES
    ]


def he_h2_points() -> list[Point]:
    """Returns the points of `test_inputs/he_h2.json5`."""
    basis = BASIS_FILES / "aug-cc-pvtz_h_he.json"
    nodes, _ = np.polynomial.legendre.leggauss(HE_H2_N_ANGLES)
    # From [-1, 1] to cosines in [0, 1], in the order of ascending angles.
    angles = sorted(float(angle) for angle in np.degrees(np.arccos((nodes + 1) / 2)))
    return [
        point({"r": HE_H2_BOND, "theta": theta, "R": distance}, he_h2(distance, theta), basis)
        for theta in angles
        for distance in HE_H2_DISTANCES
    ]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, points in (("li2_scan", li2_points()), ("he_h2", he_h2_points())):
        source = f"reference_scripts/test_inputs.py (PySCF {pyscf.__version__})"
        text = json.dumps({"generated_by": source, "points": points}, indent=2)
        (OUTPUT_DIR / f"{name}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
