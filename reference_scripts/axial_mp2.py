"""Reference energies for the `qc_mp2` tests of orbitals with a definite angular momentum about the axis
(`tests/axial_orbitals`), from PySCF's integrals.

The systems and their UHF and ROHF solutions with one electron or one hole in the pi orbital with `m = 1` are those of
`axial_orbitals.py`, in cc-pVDZ with spherical functions. PySCF's MP2 takes only real orbitals, so the energies come from
the textbook formulas of `mp2.py` with complex orbitals. With real orbitals `mp2.py` checks these formulas against PySCF,
and here they are checked for solutions whose pi orbitals are equally occupied, triplet O2 and singlet CO, where real and
complex orbitals give the same energies.

Each system is printed with the contributions of pairs with equal and with opposite spins for UHF, and for ROHF with
semi-canonical orbitals also with that of single excitations: with all electrons correlated, and with the 1s shells of C
and O frozen in both ways of `mp2.py`.

Usage (from the repository root):
    uv run reference_scripts/axial_mp2.py > crates/qc_mp2/tests/axial_orbitals/reference_values.rs
"""

import numpy as np
import pyscf
from ao_basis import read_basis
from axial_orbitals import O2_CATION, AxialOrbitals, AxialROHF, AxialUHF, Counts, solve
from mp2 import (
    SpinOrbitals,
    closed_without_core,
    core_orbitals,
    correlation_parts,
    fock_matrices,
    semicanonical,
    singles,
    without_core,
)
from pyscf import gto, scf
from pyscf.scf import hf
from rhf import CC_PVDZ_HCNO, Atoms
from uhf import CH, O2, OH, build_molecule, converge, print_atoms

CO: Atoms = [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 2.132))]
FROZEN = {"C": 1, "O": 1}


def unrestricted_orbitals(mf: hf.SCF) -> dict[str, list[SpinOrbitals]]:
    """Returns the correlated orbitals of both spins of the converged UHF solution `mf`, with all electrons and with a
    core frozen in both ways."""
    overlap, core = scf.hf.get_ovlp(mf.mol), core_orbitals(mf.mol, FROZEN)
    all_electrons, canonical, rotated = [], [], []
    for c, energies, occupations in zip(
        np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy), np.asarray(mf.mo_occ), strict=True
    ):
        # The occupied orbitals first, each set in ascending energy.
        order = np.lexsort((energies, -occupations))
        c, energies, n = c[:, order], energies[order], int(occupations.sum())
        all_electrons.append(SpinOrbitals(c[:, :n], energies[:n], c[:, n:], energies[n:]))
        _, whole, rest = without_core(c[:, :n].conj().T @ overlap @ core, c, energies)
        canonical.append(whole)
        rotated.append(rest)
    return {"all_electrons": all_electrons, "canonical": canonical, "rotated": rotated}


def unrestricted_parts(mf: hf.SCF) -> dict[str, tuple[float, float]]:
    """Returns the MP2 energies of the converged UHF solution `mf` with all electrons and with a frozen core."""
    return {name: correlation_parts(mf.mol, spins) for name, spins in unrestricted_orbitals(mf).items()}


def closed_orbitals(mf: scf.rohf.ROHF) -> dict[str, np.ndarray]:
    """Returns the correlated closed orbitals of the converged ROHF solution `mf`, with all electrons and with a core
    frozen in both ways. Sorts the orbitals of `mf`: first the closed, then the open and then the empty ones."""
    order = np.lexsort((np.asarray(mf.mo_energy), -np.asarray(mf.mo_occ)))
    mf.mo_coeff = np.asarray(mf.mo_coeff)[:, order]
    mf.mo_energy = np.asarray(mf.mo_energy)[order]
    mf.mo_occ = np.asarray(mf.mo_occ)[order]
    closed = {"all_electrons": mf.mo_coeff[:, mf.mo_occ == 2]}
    return closed | {way: rest for way, (_, rest) in closed_without_core(mf, FROZEN).items()}


def restricted_open_parts(mf: scf.rohf.ROHF) -> dict[str, tuple[float, float, float]]:
    """Returns the MP2 energies of the converged ROHF solution `mf` like `unrestricted_parts`, with the energy of
    single excitations."""
    closed, focks = closed_orbitals(mf), fock_matrices(mf)
    parts = {}
    for name, orbitals in closed.items():
        spins = semicanonical(mf, orbitals)
        parts[name] = (*correlation_parts(mf.mol, spins), singles(focks, spins))
    return parts


def solve_restricted_open(name: str, mol: gto.Mole, counts: tuple[Counts, Counts]) -> scf.rohf.ROHF:
    """Returns the converged ROHF solution with the occupied orbitals `counts` of spin up and spin down."""
    mf = solve(name, mol, AxialROHF, counts)
    assert isinstance(mf, scf.rohf.ROHF)
    return mf


def check_equal_occupations() -> None:
    """Checks that real and complex orbitals give the same energies if those of `m` and `-m` are equally occupied."""
    for name, atoms, multiplicity, counts in [
        ("CO", CO, 1, ({0: 5, 1: 1, -1: 1}, {0: 5, 1: 1, -1: 1})),
        ("O2", O2, 3, ({0: 5, 1: 2, -1: 2}, {0: 5, 1: 1, -1: 1})),
    ]:
        mol = build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), multiplicity)
        real = [scf.uhf.UHF(mol), scf.rohf.ROHF(mol)]
        for mf in real:
            converge(name, mf)
        axial: AxialOrbitals = solve(name, mol, AxialUHF, counts)
        assert abs(axial.e_tot - real[0].e_tot) < 1e-10, name
        pairs = [
            (unrestricted_parts(axial), unrestricted_parts(real[0])),
            (restricted_open_parts(solve_restricted_open(name, mol, counts)), restricted_open_parts(real[1])),
        ]
        for computed, expected in pairs:
            for way, parts in expected.items():
                assert np.allclose(computed[way], parts, rtol=0, atol=1e-9), (name, way)


def print_system(name: str, description: str, atoms: Atoms, charge: int, counts: tuple[Counts, Counts]) -> None:
    """Prints one doublet with the occupied orbitals `counts` of spin up and spin down."""
    mol = build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), 2, charge=charge)
    unrestricted = unrestricted_parts(solve(name, mol, AxialUHF, counts))
    restricted_open = restricted_open_parts(solve_restricted_open(name, mol, counts))
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: AxialReference = AxialReference {{")
    print_atoms(atoms)
    print(f"    charge: {charge},")
    for method, energies in (("uhf", unrestricted), ("rohf", restricted_open)):
        print(f"    {method}: [")
        for parts in energies.values():
            # The energies of UHF have no contribution of single excitations.
            print(f"        {[*parts, 0.0][:3]},")
        print("    ],")
    print("};")


def main() -> None:
    check_equal_occupations()
    print("//! MP2 energies in hartree of ²Π states with m = 1, with integrals from PySCF.")
    print("//!")
    print(f"//! Generated by `reference_scripts/axial_mp2.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! Geometries in bohr.")
    print()
    print("use super::AxialReference;")
    print_system("OH", "OH (²Π) in cc-pVDZ.", OH, 0, ({0: 3, 1: 1, -1: 1}, {0: 3, 1: 1}))
    print_system("CH", "CH (²Π) in cc-pVDZ.", CH, 0, ({0: 3, 1: 1}, {0: 3}))
    description = "O2⁺ (²Πg) in cc-pVDZ."
    print_system("O2_CATION", description, O2_CATION, 1, ({0: 5, 1: 2, -1: 1}, {0: 5, 1: 1, -1: 1}))


if __name__ == "__main__":
    main()
