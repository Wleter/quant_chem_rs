"""Reference dipole moments and atomic charges for the `qc_properties` tests, from PySCF densities.

Systems, RHF in cc-pVDZ, if not said otherwise, with the basis data of the `qc_basis` test fixtures and geometries in bohr:

- water (spherical and Cartesian functions), CO and HNO as in `rhf.py`;
- `H2O_GHOST`: water with the basis functions of a hydrogen atom at a point without a nucleus;
- `OH_MINUS`: OH- away from the origin, an ion, whose dipole moment depends on the origin;
- `RBHE_CATION`: RbHe+ away from the origin in def2-SVP, with an effective core potential for Rb.

Printed for each:

- the dipole moment about the origin of the coordinates, in atomic units. PySCF's value is checked
  against `sum_A Z_A R_A - tr(P r)` from its position integrals;
- the Mulliken charges from PySCF;
- the Löwdin charges `Z_A - sum_(mu in A) (S^1/2 P S^1/2)_(mu mu)` over functions that are
  orthonormal within each shell. Spherical functions are. Cartesian ones are orthonormalised here
  with the inverse square root of the overlap within the shell; the charges are the same for every
  choice of orthonormal functions of a shell.

Usage (from the repository root):
    uv run reference_scripts/properties.py > crates/qc_properties/src/reference_values.rs
"""

import itertools
from pathlib import Path

import numpy as np
import pyscf
from ao_basis import read_basis
from one_electron_integrals import rust_floats
from core_potential_integrals import read_core_potentials
from pyscf import gto, scf
from rhf import CC_PVDZ_HCNO, CO, H2O, HNO, Atoms

H2O_GHOST: Atoms = [*H2O, ("ghost-H", (1.0, -3.0, 0.5))]
DEF2_SVP = Path("crates/qc_basis/test_data/def2-svp_he_rb.json")
RBHE_CATION: Atoms = [("Rb", (0.5, -0.4, 0.3)), ("He", (0.5, 2.6, 4.3))]
OH_MINUS: Atoms = [("O", (0.5, -0.4, 0.3)), ("H", (0.5, 0.7, 1.7))]


def solve(atoms: Atoms, charge: int, cart: bool, basis_file: Path) -> tuple[scf.hf.RHF, gto.Mole, np.ndarray]:
    """Returns the tightly converged RHF solution, the molecule and the density matrix."""
    data, core_potentials = read_basis(basis_file), read_core_potentials(basis_file)
    basis = {symbol: data[symbol.removeprefix("ghost-")] for symbol, _ in atoms}
    ecp = {symbol: core_potentials[symbol] for symbol, _ in atoms if symbol in core_potentials}
    mol = gto.M(atom=atoms, unit="Bohr", basis=basis, ecp=ecp, charge=charge, cart=cart, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    # The errors of the properties are linear in the gradient.
    mf.conv_tol_grad = 1e-10
    # The last digits of the gradient take many iterations with a ghost atom.
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    density = mf.make_rdm1()
    assert isinstance(density, np.ndarray)
    return mf, mol, density


def dipole_moment(mf: scf.hf.RHF, mol: gto.Mole, density: np.ndarray) -> np.ndarray:
    """Returns the dipole moment about the origin of the coordinates."""
    dipole = np.asarray(mf.dip_moment(mol, density, unit="AU", verbose=0))
    nuclei = mol.atom_charges() @ mol.atom_coords()
    electrons = np.einsum("xij,ji->x", mol.intor("int1e_r"), density)
    assert np.abs(dipole - (nuclei - electrons)).max() < 1e-12
    return dipole


def matrix_power(matrix: np.ndarray, power: float) -> np.ndarray:
    """Returns a power of a symmetric positive definite matrix."""
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * values**power) @ vectors.T


def lowdin_charges(mol: gto.Mole, density: np.ndarray) -> np.ndarray:
    """Returns the Löwdin charges over functions orthonormal within each shell."""
    overlap = mol.intor("int1e_ovlp")
    # A PySCF shell holds several contractions, each of which is a shell here.
    sizes = [
        (end - start) // mol.bas_nctr(shell)
        for shell, (start, end) in enumerate(itertools.pairwise(mol.ao_loc_nr()))
        for _ in range(mol.bas_nctr(shell))
    ]
    to_orthonormal, from_orthonormal = np.zeros_like(overlap), np.zeros_like(overlap)
    for start, end in itertools.pairwise(itertools.accumulate(sizes, initial=0)):
        shell = slice(start, end)
        to_orthonormal[shell, shell] = matrix_power(overlap[shell, shell], -0.5)
        from_orthonormal[shell, shell] = matrix_power(overlap[shell, shell], 0.5)
    root = matrix_power(to_orthonormal @ overlap @ to_orthonormal, 0.5)
    populations = np.diag(root @ from_orthonormal @ density @ from_orthonormal @ root)
    if not mol.cart:
        plain_root = matrix_power(overlap, 0.5)
        assert np.abs(populations - np.diag(plain_root @ density @ plain_root)).max() < 1e-12
    charges = mol.atom_charges().astype(float)
    for atom, (_, _, start, end) in enumerate(mol.aoslice_by_atom()):
        charges[atom] -= populations[start:end].sum()
    return charges


def print_system(
    name: str,
    description: str,
    atoms: Atoms,
    charge: int = 0,
    cart: bool = False,
    basis_file: Path = CC_PVDZ_HCNO,
) -> None:
    """Prints the geometry of one system and its properties."""
    mf, mol, density = solve(atoms, charge, cart, basis_file)
    _, mulliken = mf.mulliken_pop(mol, density, mol.intor("int1e_ovlp"), verbose=0)
    lowdin = lowdin_charges(mol, density)
    for charges in (mulliken, lowdin):
        assert abs(sum(charges) - charge) < 1e-10
    print()
    print(f"/// {description}")
    print(f"pub(crate) const {name}: PropertyReference = PropertyReference {{")
    print("    atoms: &[")
    for symbol, position in atoms:
        print(f'        ("{symbol}", [{rust_floats(position)}]),')
    print("    ],")
    print(f"    charge: {charge},")
    print(f"    dipole: [{rust_floats(dipole_moment(mf, mol, density))}],")
    print(f"    mulliken: &[{rust_floats(mulliken)}],")
    print(f"    lowdin: &[{rust_floats(lowdin)}],")
    print("};")


def main() -> None:
    print("//! RHF dipole moments and atomic charges in atomic units from PySCF densities.")
    print("//!")
    print(f"//! Generated by `reference_scripts/properties.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print()
    print("use crate::test_utils::PropertyReference;")
    print_system("H2O", "Water in cc-pVDZ, spherical functions.", H2O)
    print_system("H2O_CARTESIAN", "Water in cc-pVDZ, Cartesian functions.", H2O, cart=True)
    print_system("H2O_GHOST", "Water and a ghost hydrogen atom in cc-pVDZ, spherical functions.", H2O_GHOST)
    print_system("CO", "CO at R = 2.132 bohr in cc-pVDZ, spherical functions.", CO)
    print_system("HNO", "HNO in cc-pVDZ, spherical functions.", HNO)
    print_system("OH_MINUS", "OH⁻ away from the origin in cc-pVDZ, spherical functions.", OH_MINUS, charge=-1)
    description = "RbHe⁺ away from the origin in def2-SVP, spherical functions."
    print_system("RBHE_CATION", description, RBHE_CATION, charge=1, basis_file=DEF2_SVP)


if __name__ == "__main__":
    main()
