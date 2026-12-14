"""Nuclear repulsion energies for `qc_molecule` tests, from PySCF.

Geometries are in bohr, so the result does not depend on the bohr-angstrom factor (PySCF uses
CODATA 2010, `qc_molecule` CODATA 2022). Ghost atoms (`ghost-<symbol>` in PySCF) carry no
nuclear charge.

Usage (from the repository root):
    uv run reference_scripts/nuclear_repulsion.py
"""

import pyscf
from pyscf import gto

MOLECULES = {
    "h2o": "O 0.0 0.0 0.2217; H 0.0 1.4309 -0.8867; H 0.0 -1.4309 -0.8867",
    # H2O with a ghost He and a ghost O (counterpoise-like setup).
    "h2o_with_ghosts": (
        "O 0.0 0.0 0.2217; H 0.0 1.4309 -0.8867; H 0.0 -1.4309 -0.8867;"
        " ghost-He 3.0 0.5 -0.2; ghost-O -2.5 1.0 4.0"
    ),
    # Several heavier elements at arbitrary positions.
    "mixed": "C 0.1 -0.2 0.3; N 2.4 0.7 -1.1; Cl -3.2 1.9 0.8; Na 0.5 4.1 -2.6; I -1.7 -3.3 2.2",
}


def main() -> None:
    print(f"# PySCF {pyscf.__version__}, energies in hartree")
    for name, atoms in MOLECULES.items():
        mol = gto.M(atom=atoms, unit="Bohr", basis="sto-3g", spin=None, verbose=0)
        print(f"{name}: {float(mol.energy_nuc())!r}")


if __name__ == "__main__":
    main()
