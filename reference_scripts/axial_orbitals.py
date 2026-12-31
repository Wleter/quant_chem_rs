"""Reference energies for the `qc_hartree_fock` tests of orbitals with a definite angular momentum about the axis
(`tests/axial_orbitals`), from PySCF.

The systems are linear molecules with one electron or one hole in a pair of pi orbitals, in cc-pVDZ with spherical
functions and geometries in bohr:

- `OH`, `CH`: at the geometries of `uhf.py`, there solved with a real orbital such as pi_x;
- `O2_CATION`: O2+ at R = 2.11.

PySCF's UHF and ROHF run with complex densities. Its orbitals are replaced by those that go as `exp(i m phi)` with the
azimuth `phi`, from a Fock matrix diagonalised for every `m` on its own, and the electrons with `m = 1` are one more than
those with `m = -1`. So all matrix elements are over the complex functions themselves.

Each system is printed with the total and the orbital energies of UHF and ROHF, the expectation value of the squared
total spin of UHF, and the dipole moments along the axis about the origin in e bohr.

Usage (from the repository root):
    uv run reference_scripts/axial_orbitals.py > \\
        crates/qc_hartree_fock/tests/axial_orbitals/reference_values.rs
"""

from typing import Any

import numpy as np
import pyscf
import scipy.linalg
from ao_basis import read_basis
from pyscf import gto, scf
from pyscf.scf import hf
from rhf import CC_PVDZ_HCNO, Atoms, print_energies
from uhf import CH, OH, build_molecule, converge, print_atoms

O2_CATION: Atoms = [("O", (0.0, 0.0, -1.055)), ("O", (0.0, 0.0, 1.055))]

# The number of occupied orbitals of one spin for each m.
Counts = dict[int, int]


def axial_functions(mol: gto.Mole) -> dict[int, np.ndarray]:
    """Returns for each `m` the coefficients of the functions that go as `exp(i m phi)` about the z axis, a column for
    each, in the spherical functions of `mol`."""
    columns: dict[int, list[np.ndarray]] = {}
    start = 0
    for shell in range(mol.nbas):
        l = int(mol.bas_angular(shell))
        # PySCF orders p functions as x, y, z and all others by m; m < 0 is the sine.
        order = [1, -1, 0] if l == 1 else list(range(-l, l + 1))
        for _ in range(int(mol.bas_nctr(shell))):
            for m in order:
                column = np.zeros(int(mol.nao), dtype=complex)
                if m == 0:
                    column[start + order.index(0)] = 1.0
                else:
                    column[start + order.index(abs(m))] = np.sqrt(0.5)
                    column[start + order.index(-abs(m))] = 1j * np.sign(m) * np.sqrt(0.5)
                columns.setdefault(m, []).append(column)
            start += len(order)
    return {m: np.stack(functions, axis=1) for m, functions in columns.items()}


class AxialOrbitals(hf.SCF):
    """Replaces the orbitals of a PySCF method by those with a definite `m`, block after block, and fills the lowest ones
    of each `m`."""

    functions: dict[int, np.ndarray]
    counts: tuple[Counts, Counts]

    def _eigh(self, h: np.ndarray, s: np.ndarray, *_: Any, **__: Any) -> tuple[np.ndarray, np.ndarray]:
        energies, coefficients = [], []
        for functions in self.functions.values():
            bra = functions.conj().T
            e, c = scipy.linalg.eigh(bra @ h @ functions, bra @ s @ functions)
            energies.append(e)
            coefficients.append(functions @ c)
        return np.concatenate(energies), np.concatenate(coefficients, axis=1)

    def filled(self) -> np.ndarray:
        """Returns the number of electrons, 0 or 1, of each spin in every orbital."""
        return np.array(
            [
                [
                    float(k < counts.get(m, 0))
                    for m, functions in self.functions.items()
                    for k in range(functions.shape[1])
                ]
                for counts in self.counts
            ]
        )


class AxialUHF(AxialOrbitals, scf.uhf.UHF):
    """UHF with orbitals of definite `m`."""

    def get_occ(self, mo_energy: object = None, mo_coeff: object = None) -> np.ndarray:
        return self.filled()


class AxialROHF(AxialOrbitals, scf.rohf.ROHF):
    """ROHF with orbitals of definite `m`."""

    def get_occ(self, mo_energy: object = None, mo_coeff: object = None) -> np.ndarray:
        return self.filled().sum(axis=0)


def solve(name: str, mol: gto.Mole, method: type[AxialOrbitals], counts: tuple[Counts, Counts]) -> AxialOrbitals:
    """Returns the converged solution of `method` with the occupied orbitals `counts` of spin up and spin down."""
    mf = method(mol)
    mf.functions = axial_functions(mol)
    mf.counts = counts
    mf.init_guess = "1e"
    converge(name, mf)
    return mf


def dipole_z(mf: hf.SCF) -> float:
    """Returns the dipole moment along z about the origin, without the digits beyond the convergence, after checking that
    it has no other component."""
    dipole = np.asarray(mf.dip_moment(unit="AU", origin=(0.0, 0.0, 0.0), verbose=0))
    assert np.abs(dipole[:2]).max() < 1e-10
    # Adding zero turns -0.0 into 0.0.
    return round(float(dipole[2]), 9) + 0.0


def print_system(name: str, description: str, atoms: Atoms, charge: int, counts: tuple[Counts, Counts]) -> None:
    """Prints one doublet with the occupied orbitals `counts` of spin up and spin down."""
    mol = build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), 2, charge=charge)
    assert tuple(sum(of_spin.values()) for of_spin in counts) == mol.nelec
    unrestricted = solve(name, mol, AxialUHF, counts)
    restricted = solve(name, mol, AxialROHF, counts)
    assert isinstance(unrestricted, scf.uhf.UHF)
    alpha, beta = (np.sort(energies) for energies in np.asarray(unrestricted.mo_energy))
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: AxialReference = AxialReference {{")
    print_atoms(atoms)
    print(f"    charge: {charge},")
    print(f"    uhf_energy: {float(unrestricted.e_tot)!r},")
    print(f"    s_squared: {float(unrestricted.spin_square()[0])!r},")
    print(f"    uhf_dipole: {dipole_z(unrestricted)!r},")
    print_energies("alpha_energies", alpha)
    print_energies("beta_energies", beta)
    print(f"    rohf_energy: {float(restricted.e_tot)!r},")
    print(f"    rohf_dipole: {dipole_z(restricted)!r},")
    print_energies("rohf_energies", np.sort(np.asarray(restricted.mo_energy)))
    print("};")


def main() -> None:
    print("//! Energies in hartree, dipole moments in e bohr and ⟨S²⟩ of ²Π states with m = 1 from PySCF.")
    print("//!")
    print(f"//! Generated by `reference_scripts/axial_orbitals.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! Geometries in bohr.")
    print()
    print("use super::AxialReference;")
    print_system("OH", "OH (²Π) in cc-pVDZ.", OH, 0, ({0: 3, 1: 1, -1: 1}, {0: 3, 1: 1}))
    print_system("CH", "CH (²Π) in cc-pVDZ.", CH, 0, ({0: 3, 1: 1}, {0: 3}))
    description = "O2⁺ (²Πg) in cc-pVDZ."
    print_system("O2_CATION", description, O2_CATION, 1, ({0: 5, 1: 2, -1: 1}, {0: 5, 1: 1, -1: 1}))


if __name__ == "__main__":
    main()
