"""Reference energies for the `qc_coupled_cluster` tests (`tests/energies`), from PySCF.

Geometries in bohr, spherical functions:

- `H2O_STO_3G`, `H2O_CC_PVDZ`: RHF-CCSD of water at the geometry of `rhf.py`, with the basis data of
  the `qc_basis` test fixtures.
- `OH_CC_PVDZ`, `CH2_CC_PVDZ`, `O2_CC_PVDZ`: UHF-CCSD of the systems of `uhf.py`.
- `H2_CC_PVDZ`: H2 at R = 1.4 in cc-pVDZ. For two electrons CCSD is exact, so the energy comes from
  full configuration interaction, another method and another program of PySCF.

- `ROHF_...`: OH, CH2 and O2 with ROHF and separate amplitudes for each spin.
- `FROZEN_..._CANONICAL`, `FROZEN_..._ROTATED`: with the 1s orbital of O or C frozen in the two ways of `mp2.py`.
- `..._FITTED`: with integrals fitted in def2-universal-JKFIT for Hartree–Fock and CCSD.

All electrons are correlated unless a core is frozen. Each system is printed with its Hartree–Fock energy, its
correlation energy and the T₁ diagnostic. For N correlated electrons that is

- `sqrt(sum(t1**2) / (2 N))` over spin orbitals for RHF and UHF. For closed shells this is PySCF's definition; PySCF has
  none for open shells.
- `sqrt(S / N) / 2` for ROHF, the formula of Psi4 (`ccenergy/diagnostic.cc`), where S sums `(t_alpha + t_beta)**2` over
  closed and empty orbitals, `2 t_beta**2` over closed and open and `2 t_alpha**2` over open and empty ones.

The published CCSD energy of water in STO-3G, from the Crawford group's programming project 5
(<https://github.com/CrawfordGroup/ProgrammingProjects>, `Project#05/output/h2o/STO-3G/output.txt`), is
checked with PySCF's own copy of the basis set, because the fixture has more digits in its contraction
coefficients (see `rhf.py`).

Usage (from the repository root):
    OMP_NUM_THREADS=4 uv run reference_scripts/ccsd.py > crates/qc_coupled_cluster/tests/energies/reference_values.rs
"""

import numpy as np
import pyscf
from ao_basis import FIXTURE as CC_PVDZ
from ao_basis import read_basis
from mp2 import core_orbitals, with_fitted_integrals, without_core
from pyscf import cc, fci, gto, scf
from pyscf.cc import ccsd
from pyscf.mp.romp2 import semi_canonicalize
from pyscf.scf import hf
from rhf import CC_PVDZ_HCNO, H2, H2O, STO_3G, Atoms
from uhf import CH2, O2, OH, build_molecule, converge, print_atoms

CRAWFORD_H2O_STO_3G_CCSD = -0.070680088376


def spin_blocks(solver: ccsd.CCSDBase) -> tuple[np.ndarray, np.ndarray]:
    """Returns the singles amplitudes of both spins, the same ones twice for a closed shell."""
    t1 = solver.t1
    alpha, beta = t1 if isinstance(t1, tuple) else (t1, t1)
    return np.asarray(alpha), np.asarray(beta)


def t1_diagnostic(solver: ccsd.CCSDBase) -> float:
    """Returns the T₁ diagnostic of the converged `solver` over spin orbitals."""
    t1 = spin_blocks(solver)
    n_electrons = sum(len(t) for t in t1)
    diagnostic = float(np.sqrt(sum(float(np.sum(t**2)) for t in t1) / (2 * n_electrons)))
    if isinstance(solver, ccsd.CCSD):
        assert abs(diagnostic - float(solver.get_t1_diagnostic())) < 1e-14
    return diagnostic


def restricted_open_t1_diagnostic(solver: ccsd.CCSDBase) -> float:
    """Returns the T₁ diagnostic of `solver`, whose orbitals are the same for both spins: first the closed, then the
    open and then the empty ones."""
    alpha, beta = spin_blocks(solver)
    n_closed, n_open = len(beta), len(alpha) - len(beta)
    total = np.sum((alpha[:n_closed] + beta[:, n_open:]) ** 2)
    total += 2 * np.sum(beta[:, :n_open] ** 2) + 2 * np.sum(alpha[n_closed:] ** 2)
    return float(np.sqrt(total / (len(alpha) + len(beta))) / 2)


def solve_ccsd(name: str, solver: ccsd.CCSDBase) -> float:
    """Converges `solver` tightly and returns the correlation energy."""
    solver.conv_tol = 1e-12
    solver.conv_tol_normt = 1e-10
    solver.max_cycle = 200
    solver.kernel()
    assert solver.converged, f"{name} did not converge"
    energy = solver.e_corr
    assert energy is not None
    return float(energy)


def full_ci_energy(name: str, mf: hf.SCF, hartree_fock: float) -> float:
    """Returns the exact correlation energy of the converged `mf` in its basis."""
    solver = fci.FCI(mf)
    solver.conv_tol = 1e-13
    energy, _ = solver.kernel()
    assert solver.converged, f"{name} did not converge"
    return float(energy) - hartree_fock


def print_reference(
    name: str,
    description: str,
    mol: gto.Mole,
    atoms: Atoms,
    hartree_fock: float,
    correlation: float,
    diagnostic: float,
) -> None:
    """Prints one reference system."""
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: CcsdReference = CcsdReference {{")
    print_atoms(atoms)
    print(f"    multiplicity: {mol.nelec[0] - mol.nelec[1] + 1},")
    print(f"    hartree_fock: {hartree_fock!r},")
    print(f"    correlation: {correlation!r},")
    print(f"    t1_diagnostic: {diagnostic!r},")
    print("};")


def print_system(name: str, description: str, mf: hf.SCF, atoms: Atoms, exact: bool = False) -> None:
    """Prints one system with all electrons, with the energy of full configuration interaction if `exact`."""
    hartree_fock = converge(name, mf)
    solver = cc.CCSD(mf)
    correlation = solve_ccsd(name, solver)
    if exact:
        exact_correlation = full_ci_energy(name, mf, hartree_fock)
        assert abs(correlation - exact_correlation) < 1e-10, name
        correlation = exact_correlation
    restricted_open = isinstance(mf, scf.rohf.ROHF)
    diagnostic = restricted_open_t1_diagnostic(solver) if restricted_open else t1_diagnostic(solver)
    print_reference(name, description, mf.mol, atoms, hartree_fock, correlation, diagnostic)


def print_frozen_system(name: str, description: str, mf: hf.SCF, atoms: Atoms, n_frozen: dict[str, int]) -> None:
    """Prints one system twice, with a frozen core of `n_frozen` orbitals per atom of each element separated in both
    ways. For ROHF, the orbitals that are divided are the semi-canonical ones."""
    hartree_fock = converge(name, mf)
    mol = mf.mol
    if isinstance(mf, scf.rohf.ROHF):
        coefficients, energies, _, _ = semi_canonicalize(mf)
    else:
        coefficients, energies = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
        if coefficients.ndim == 2:
            coefficients, energies = np.stack([coefficients] * 2), np.stack([energies] * 2)
    overlap = scf.hf.get_ovlp(mol)
    core = core_orbitals(mol, n_frozen)
    n_core = core.shape[1]
    frozen, rotated = [], []
    for c, e, n in zip(coefficients, energies, mol.nelec, strict=True):
        overlaps = c[:, :n].T @ overlap @ core
        indices, _, rest = without_core(overlaps, c, np.asarray(e))
        frozen.append(indices)
        rotated.append(np.hstack([c[:, :n] @ np.linalg.svd(overlaps)[0][:, :n_core], rest.occupied, rest.empty]))
    for way, orbitals, indices in [
        ("canonical", np.asarray(coefficients), frozen),
        ("rotated", np.stack(rotated), [list(range(n_core))] * 2),
    ]:
        if mol.spin == 0:
            solver = cc.CCSD(mf, frozen=indices[0], mo_coeff=orbitals[0])
        else:
            unrestricted = mf.to_uhf()
            for spin, n in enumerate(mol.nelec):
                occupations = np.asarray(unrestricted.mo_occ)
                assert np.all(occupations[spin][:n] == 1), "the occupied orbitals must come first"
            solver = cc.UCCSD(unrestricted, frozen=indices, mo_coeff=orbitals)
        correlation = solve_ccsd(name, solver)
        diagnostic = t1_diagnostic(solver)
        if isinstance(mf, scf.rohf.ROHF):
            diagnostic = projected_t1_diagnostic(solver, orbitals, indices, overlap)
        text = f"{description}, {way} core."
        print_reference(f"FROZEN_{name}_{way.upper()}", text, mol, atoms, hartree_fock, correlation, diagnostic)


def projected_t1_diagnostic(
    solver: ccsd.CCSDBase, orbitals: np.ndarray, frozen: list[list[int]], overlap: np.ndarray
) -> float:
    """Returns the T₁ diagnostic for ROHF from amplitudes over different orbitals of both spins.

    The amplitudes become matrices over the basis functions, from which projectors on the closed, open and empty
    orbitals pick the parts of the formula."""
    densities, projectors = [], []
    amplitudes = spin_blocks(solver)
    for c, t, indices in zip(orbitals, amplitudes, frozen, strict=True):
        n = len(t) + len(indices)
        occupied = np.delete(c[:, :n], indices, axis=1)
        densities.append(occupied @ t @ c[:, n:].T)
        projectors.append((occupied @ occupied.T @ overlap, c[:, n:] @ c[:, n:].T @ overlap))
    alpha, beta = densities
    closed, empty = projectors[1][0], projectors[0][1]

    def square(matrix: np.ndarray) -> float:
        return float(np.trace(matrix.T @ overlap @ matrix @ overlap))

    closed_alpha, empty_beta = closed @ alpha, beta @ empty.T
    total = square(closed_alpha + empty_beta)
    total += 2 * (square(alpha) - square(closed_alpha)) + 2 * (square(beta) - square(empty_beta))
    return float(np.sqrt(total / sum(len(t) for t in amplitudes)) / 2)


def check_published_energy() -> None:
    """Checks PySCF against the energy published for water in STO-3G."""
    mf = scf.RHF(gto.M(atom=H2O, unit="Bohr", basis="sto-3g", verbose=0))
    converge("water", mf)
    energy = solve_ccsd("water", cc.CCSD(mf))
    assert abs(energy - CRAWFORD_H2O_STO_3G_CCSD) < 1e-10, f"{energy} differs from the published value"


def main() -> None:
    check_published_energy()
    print("//! Hartree–Fock and CCSD correlation energies in hartree from PySCF.")
    print("//!")
    print(f"//! Generated by `reference_scripts/ccsd.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! Geometries in bohr.")
    print()
    print("use super::CcsdReference;")
    for name, description, path in [
        ("H2O_STO_3G", "Water in STO-3G, RHF.", STO_3G),
        ("H2O_CC_PVDZ", "Water in cc-pVDZ, RHF.", CC_PVDZ),
    ]:
        print_system(name, description, scf.RHF(build_molecule(name, H2O, read_basis(path), 1)), H2O)
    for name, description, atoms, multiplicity in [
        ("OH_CC_PVDZ", "OH (²Π) in cc-pVDZ, UHF.", OH, 2),
        ("CH2_CC_PVDZ", "Triplet CH2 in cc-pVDZ, UHF.", CH2, 3),
        ("O2_CC_PVDZ", "Triplet O2 in cc-pVDZ, UHF.", O2, 3),
    ]:
        mf = scf.UHF(build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), multiplicity))
        print_system(name, description, mf, atoms)
        mf = scf.ROHF(build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), multiplicity))
        print_system(f"ROHF_{name}", description.replace("UHF", "ROHF"), mf, atoms)
    mf = scf.RHF(build_molecule("H2_CC_PVDZ", H2, read_basis(CC_PVDZ), 1))
    print_system("H2_CC_PVDZ", "H2 in cc-pVDZ, RHF, full configuration interaction.", mf, H2, exact=True)

    water, hydroxyl = build_molecule("H2O", H2O, read_basis(CC_PVDZ), 1), build_molecule("OH", OH, read_basis(CC_PVDZ), 2)
    print_frozen_system("H2O", "Water in cc-pVDZ, RHF", scf.RHF(water), H2O, {"O": 1})
    print_frozen_system("OH", "OH (²Π) in cc-pVDZ, UHF", scf.UHF(hydroxyl), OH, {"O": 1})
    print_frozen_system("ROHF_OH", "OH (²Π) in cc-pVDZ, ROHF", scf.ROHF(hydroxyl), OH, {"O": 1})
    methylene = build_molecule("CH2", CH2, read_basis(CC_PVDZ_HCNO), 3)
    print_frozen_system("ROHF_CH2", "Triplet CH2 in cc-pVDZ, ROHF", scf.ROHF(methylene), CH2, {"C": 1})
    for name, description, mf, atoms in [
        ("H2O_FITTED", "Water in cc-pVDZ, RHF, fitted integrals.", scf.RHF(water), H2O),
        ("OH_FITTED", "OH (²Π) in cc-pVDZ, UHF, fitted integrals.", scf.UHF(hydroxyl), OH),
        ("ROHF_OH_FITTED", "OH (²Π) in cc-pVDZ, ROHF, fitted integrals.", scf.ROHF(hydroxyl), OH),
    ]:
        print_system(name, description, with_fitted_integrals(mf), atoms)


if __name__ == "__main__":
    main()
