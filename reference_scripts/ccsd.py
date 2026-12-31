"""Reference energies for the `qc_coupled_cluster` tests (`tests/energies`), from PySCF.

Geometries in bohr, spherical functions:

- `H2O_STO_3G`, `H2O_CC_PVDZ`: RHF-CCSD of water at the geometry of `rhf.py`, with the basis data of
  the `qc_basis` test fixtures.
- `N2_CC_PVDZ`, `CO_CC_PVDZ`: RHF-CCSD of N2 and CO, along z.
- `OH_CC_PVDZ`, `CH2_CC_PVDZ`, `O2_CC_PVDZ`: UHF-CCSD of the systems of `uhf.py`.
- `H2_CC_PVDZ`: H2 at R = 1.4 in cc-pVDZ. For two electrons CCSD is exact, so the energy comes from
  full configuration interaction, another method and another program of PySCF.

- `ROHF_...`: OH, CH2 and O2 with ROHF and separate amplitudes for each spin.
- `FROZEN_..._CANONICAL`, `FROZEN_..._ROTATED`: with the 1s orbital of O or C frozen in the two ways of `mp2.py`.
- `..._FITTED`: with integrals fitted in def2-universal-JKFIT for Hartree–Fock and CCSD.

Except for H2 there is also the correction (T), as a constant with `_TRIPLES` at the end of its name. For ROHF it is that
of Watts, Gauss and Bartlett (<https://doi.org/10.1063/1.464480>): the converged amplitudes are rotated to the orbitals
that diagonalise the Fock matrix of each spin within the occupied and within the empty orbitals, and the elements between
both sets enter the correction.

All electrons are correlated unless a core is frozen. Each system is printed with its Hartree–Fock energy, its
correlation energy and the T₁ diagnostic. For N correlated electrons that is

- `sqrt(sum(t1**2) / (2 N))` over spin orbitals for RHF and UHF. For closed shells this is PySCF's definition; PySCF has
  none for open shells.
- `sqrt(S / N) / 2` for ROHF, the formula of Psi4 (`ccenergy/diagnostic.cc`), where S sums `(t_alpha + t_beta)**2` over
  closed and empty orbitals, `2 t_beta**2` over closed and open and `2 t_alpha**2` over open and empty ones.

The published CCSD and (T) energies of water in STO-3G, from the Crawford group's programming projects 5 and 6
(<https://github.com/CrawfordGroup/ProgrammingProjects>, `Project#05/output/h2o/STO-3G/output.txt` and the same file of
`Project#06`), are checked with PySCF's own copy of the basis set, because the fixture has more digits in its contraction
coefficients (see `rhf.py`).

Usage (from the repository root):
    OMP_NUM_THREADS=4 uv run reference_scripts/ccsd.py > crates/qc_coupled_cluster/tests/energies/reference_values.rs
"""

import numpy as np
import pyscf
from ao_basis import FIXTURE as CC_PVDZ
from ao_basis import read_basis
from mp2 import closed_without_core, core_orbitals, diagonalizing, fock_matrices, with_fitted_integrals, without_core
from pyscf import cc, fci, gto, lib, scf
from pyscf.cc import ccsd, uccsd
from pyscf.scf import hf
from rhf import CC_PVDZ_HCNO, CO, H2, H2O, N2, STO_3G, Atoms
from uhf import CH2, O2, OH, build_molecule, converge, print_atoms

CRAWFORD_H2O_STO_3G_CCSD = -0.070680088376
CRAWFORD_H2O_STO_3G_TRIPLES = -0.000099877272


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


def restricted_open_t1_diagnostic(alpha: np.ndarray, beta: np.ndarray) -> float:
    """Returns the T₁ diagnostic for the singles amplitudes of both spins, over orbitals that are the same for both:
    first the closed, then the open and then the empty ones."""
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


def restricted_open_solver(mf: scf.rohf.ROHF, orbitals: np.ndarray, n_frozen: int) -> uccsd.UCCSD:
    """Returns the unconverged CCSD of the converged `mf` for the `orbitals` of both spins. Those of each spin are the
    frozen, the other occupied and the empty ones."""
    occupations = [np.arange(orbitals.shape[2]) < n for n in mf.mol.nelec]
    return cc.UCCSD(
        mf.to_uhf(), frozen=n_frozen or None, mo_coeff=orbitals, mo_occ=np.array(occupations, dtype=float)
    )


def restricted_open_triples(
    mf: scf.rohf.ROHF,
    orbitals: np.ndarray,
    n_frozen: int,
    singles: tuple[np.ndarray, ...],
    doubles: tuple[np.ndarray, ...],
) -> float:
    """Returns the correction (T) of the converged `mf` for CCSD amplitudes as PySCF has them, one array for each
    combination of spins.

    The columns of `orbitals`, common to both spins, are the frozen, the other closed, the open and the empty orbitals.
    """
    rotated, occupied, empty = [], [], []
    for fock, n in zip(fock_matrices(mf), mf.mol.nelec, strict=True):
        parts = orbitals[:, n_frozen:n], orbitals[:, n:]
        new = [diagonalizing(fock, part)[0] for part in parts]
        rotated.append(np.hstack([orbitals[:, :n_frozen], *new]))
        for rotations, part, combinations in zip((occupied, empty), parts, new, strict=True):
            rotations.append(part.T @ scf.hf.get_ovlp(mf.mol) @ combinations)
    solver = restricted_open_solver(mf, np.stack(rotated), n_frozen)
    integrals = solver.ao2mo(solver.mo_coeff)
    new_singles = tuple(o.T @ t @ v for o, t, v in zip(occupied, singles, empty, strict=True))
    new_doubles = tuple(
        lib.einsum("ijab,ik,jl,ac,bd->klcd", t, occupied[s], occupied[r], empty[s], empty[r])
        for t, (s, r) in zip(doubles, [(0, 0), (0, 1), (1, 1)], strict=True)
    )
    common = restricted_open_solver(mf, np.stack([orbitals] * 2), n_frozen)
    energy = common.energy(singles, doubles, common.ao2mo(common.mo_coeff))
    assert abs(solver.energy(new_singles, new_doubles, integrals) - energy) < 1e-10, "the rotation changed the energy"
    singles, doubles = (tuple(np.array(t, order="C") for t in new) for new in (new_singles, new_doubles))
    return float(solver.ccsd_t(singles, doubles, integrals))


def print_triples(name: str, triples: float) -> None:
    """Prints the correction (T) of the system `name`."""
    print()
    print(f"/// The correction (T) for [`{name}`].")
    print(f"pub(super) const {name}_TRIPLES: f64 = {triples!r};")


def triples_energy(name: str, mf: hf.SCF, solver: ccsd.CCSDBase, n_frozen: int = 0) -> float:
    """Returns the correction (T) of the converged `solver`, for ROHF with the first `n_frozen` orbitals as core."""
    assert isinstance(solver, (ccsd.CCSD, uccsd.UCCSD)), f"{name} has no correction (T)"
    if not isinstance(mf, scf.rohf.ROHF):
        return float(solver.ccsd_t())
    singles, doubles = solver.t1, solver.t2
    assert isinstance(singles, tuple) and isinstance(doubles, tuple), name
    alpha, beta = np.asarray(solver.mo_coeff)
    assert np.array_equal(alpha, beta), "the orbitals of both spins must be the same"
    return restricted_open_triples(mf, alpha, n_frozen, singles, doubles)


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
    diagnostic = restricted_open_t1_diagnostic(*spin_blocks(solver)) if restricted_open else t1_diagnostic(solver)
    print_reference(name, description, mf.mol, atoms, hartree_fock, correlation, diagnostic)
    if not exact:
        print_triples(name, triples_energy(name, mf, solver))


def print_frozen_system(name: str, description: str, mf: hf.SCF, atoms: Atoms, n_frozen: dict[str, int]) -> None:
    """Prints one system twice, with a frozen core of `n_frozen` orbitals per atom of each element separated in both
    ways. For ROHF, the core is taken out of the closed orbitals, so it is the same for both spins."""
    hartree_fock = converge(name, mf)
    mol = mf.mol
    if isinstance(mf, scf.rohf.ROHF):
        ways = restricted_open_orbitals(mf, n_frozen)
    else:
        ways = spin_orbitals(mf, n_frozen)
    for way, (orbitals, indices) in ways.items():
        if mol.spin == 0:
            solver = cc.CCSD(mf, frozen=indices[0], mo_coeff=orbitals[0])
        else:
            unrestricted = mf.to_uhf()
            for spin, n in enumerate(mol.nelec):
                occupations = np.asarray(unrestricted.mo_occ)
                assert np.all(occupations[spin][:n] == 1), "the occupied orbitals must come first"
            solver = cc.UCCSD(unrestricted, frozen=indices, mo_coeff=orbitals)
        correlation = solve_ccsd(name, solver)
        restricted_open = isinstance(mf, scf.rohf.ROHF)
        diagnostic = restricted_open_t1_diagnostic(*spin_blocks(solver)) if restricted_open else t1_diagnostic(solver)
        text = f"{description}, {way} core."
        frozen_name = f"FROZEN_{name}_{way.upper()}"
        print_reference(frozen_name, text, mol, atoms, hartree_fock, correlation, diagnostic)
        print_triples(frozen_name, triples_energy(name, mf, solver, len(indices[0])))


def restricted_open_orbitals(
    mf: scf.rohf.ROHF, n_frozen: dict[str, int]
) -> dict[str, tuple[np.ndarray, list[list[int]]]]:
    """Returns the orbitals of the converged `mf`, the same for both spins, with the core first, and the indices of
    the core, for both ways to separate it."""
    others = np.asarray(mf.mo_coeff)[:, mf.mol.nelec[1] :]
    ways = {}
    for way, (frozen, closed) in closed_without_core(mf, n_frozen).items():
        ways[way] = (np.stack([np.hstack([frozen, closed, others])] * 2), [list(range(frozen.shape[1]))] * 2)
    return ways


def spin_orbitals(mf: hf.SCF, n_frozen: dict[str, int]) -> dict[str, tuple[np.ndarray, list[list[int]]]]:
    """Returns the orbitals of both spins of the converged RHF or UHF solution `mf` and the indices of the core, for
    both ways to separate it."""
    mol = mf.mol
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
    return {"canonical": (coefficients, frozen), "rotated": (np.stack(rotated), [list(range(n_core))] * 2)}


def check_published_energies() -> None:
    """Checks PySCF against the energies published for water in STO-3G."""
    mf = scf.RHF(gto.M(atom=H2O, unit="Bohr", basis="sto-3g", verbose=0))
    converge("water", mf)
    solver = cc.CCSD(mf)
    energies = [solve_ccsd("water", solver), float(solver.ccsd_t())]
    for energy, published in zip(energies, [CRAWFORD_H2O_STO_3G_CCSD, CRAWFORD_H2O_STO_3G_TRIPLES], strict=True):
        assert abs(energy - published) < 1e-10, f"{energy} differs from the published value {published}"


def main() -> None:
    check_published_energies()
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
    for name, description, atoms in [
        ("N2_CC_PVDZ", "N2 in cc-pVDZ, RHF.", N2),
        ("CO_CC_PVDZ", "CO in cc-pVDZ, RHF.", CO),
    ]:
        print_system(name, description, scf.RHF(build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), 1)), atoms)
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
