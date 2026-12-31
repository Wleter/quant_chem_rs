"""Reference energies for the `qc_coupled_cluster` tests of orbitals with a definite angular momentum about the axis
(`tests/axial_orbitals`), from PySCF's integrals and equations.

The systems and their solutions with one electron or one hole in the pi orbital with `m = 1` are those of `axial_mp2.py`,
in cc-pVDZ with spherical functions. The equations are those of PySCF's CCSD over spin orbitals (`GCCSD`), with integrals
over the complex orbitals. With suitable phases of the orbitals all of these are real numbers. For RCCSD the equations are
projected as in `rccsd.py`.

For solutions whose pi orbitals are equally occupied, triplet O2, real and complex orbitals give the same energies. There
the results are checked against PySCF's `UCCSD` and `rccsd.py` with real orbitals.

Each system is printed with the correlation energy and the T₁ diagnostic (see `ccsd.py`) of CCSD for UHF, of CCSD with
independent amplitudes of both spins for ROHF, and of RCCSD: with all electrons correlated, and with the 1s shells of C
and O frozen in both ways of `mp2.py`.

The systems are computed at the same time, in a process each.

Usage (from the repository root):
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run reference_scripts/axial_ccsd.py \\
        > crates/qc_coupled_cluster/tests/axial_orbitals/reference_values.rs
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyscf
from ao_basis import read_basis
from axial_mp2 import closed_orbitals, solve_restricted_open, unrestricted_orbitals
from axial_orbitals import O2_CATION, AxialUHF, Counts, axial_functions
from axial_orbitals import solve as solve_hartree_fock
from ccsd import restricted_open_t1_diagnostic, solve_ccsd, spin_blocks, t1_diagnostic
from mp2 import fock_matrices
from pyscf import cc, gto, scf
from pyscf.cc import gccsd
from rccsd import SpinRaising, iterate
from rccsd import solve as solve_with_real_orbitals
from rhf import CC_PVDZ_HCNO, Atoms
from uhf import CH, O2, OH, build_molecule, converge, print_atoms

# The correlation energy in hartree and the T₁ diagnostic.
Result = tuple[float, float]

# All electrons correlated, and a frozen core separated in both ways.
WAYS = ("all_electrons", "canonical", "rotated")

# The occupied and the empty orbitals of one spin.
Orbitals = tuple[np.ndarray, np.ndarray]

# Description, atoms, charge, and the occupied orbitals of spin up and spin down for each `m`.
SYSTEMS: dict[str, tuple[str, Atoms, int, tuple[Counts, Counts]]] = {
    "OH": ("OH (²Π) in cc-pVDZ.", OH, 0, ({0: 3, 1: 1, -1: 1}, {0: 3, 1: 1})),
    "CH": ("CH (²Π) in cc-pVDZ.", CH, 0, ({0: 3, 1: 1}, {0: 3})),
    "O2_CATION": ("O2⁺ (²Πg) in cc-pVDZ.", O2_CATION, 1, ({0: 5, 1: 2, -1: 1}, {0: 5, 1: 1, -1: 1})),
}


def with_real_coefficients(mol: gto.Mole, orbitals: np.ndarray) -> np.ndarray:
    """Returns `orbitals` with the phases for which their coefficients in the functions with a definite `m` are real."""
    functions = np.hstack(list(axial_functions(mol).values()))
    coefficients = functions.conj().T @ orbitals
    largest = np.take_along_axis(coefficients, np.argmax(np.abs(coefficients), axis=0)[None], axis=0)
    coefficients = coefficients * np.abs(largest) / largest
    assert np.abs(coefficients.imag).max(initial=0.0) < 1e-9
    return functions @ coefficients.real


def real(x: np.ndarray) -> np.ndarray:
    """Returns `x` without its imaginary part, which must vanish."""
    assert np.abs(np.imag(x)).max() < 1e-10
    return np.real(x)


def solve(
    mol: gto.Mole, spins: list[Orbitals], focks: list[np.ndarray], restricted: bool
) -> tuple[float, np.ndarray, np.ndarray]:
    """Returns the CCSD correlation energy and the singles amplitudes of both spins, for the orbitals `spins` and the Fock
    matrices `focks` over the basis functions.

    The equations are projected if `restricted`. Then both spins must have the same spatial orbitals in the same order,
    if the occupied ones are followed by the empty ones.
    """
    spins = [
        (with_real_coefficients(mol, occupied), with_real_coefficients(mol, empty)) for occupied, empty in spins
    ]
    orbitals = np.hstack([spin[kind] for kind in range(2) for spin in spins])
    n_occupied = [occupied.shape[1] for occupied, _ in spins]
    n = sum(n_occupied)
    spin_of = np.concatenate([np.full(spins[spin][kind].shape[1], spin) for kind in range(2) for spin in range(2)])
    spatial = np.concatenate(
        [np.arange(spins[spin][kind].shape[1]) + kind * n_occupied[spin] for kind in range(2) for spin in range(2)]
    )
    same_spin = np.equal.outer(spin_of, spin_of)
    bra = orbitals.conj()
    # (pq|rs), and from it <pq||rs>.
    integrals = real(np.einsum("abcd,ap,bq,cr,ds->pqrs", mol.intor("int2e"), bra, orbitals, bra, orbitals, optimize=True))
    integrals = integrals * same_spin[:, :, None, None] * same_spin[None, None]
    integrals = integrals.transpose(0, 2, 1, 3) - integrals.transpose(0, 2, 3, 1)

    o, v = slice(0, n), slice(n, None)
    eris = gccsd._PhysicistsERIs(mol)
    eris.fock = sum(real(bra.T @ fock @ orbitals) * np.outer(spin_of == s, spin_of == s) for s, fock in enumerate(focks))
    eris.mo_energy = np.diag(np.asarray(eris.fock)).copy()
    space = {"o": o, "v": v}
    for name in ("oooo", "ooov", "oovv", "ovov", "ovvo", "ovvv", "vvvv"):
        # PySCF declares the attributes as `None`.
        setattr(eris, name, integrals[tuple(space[index] for index in name)])
    solver = gccsd.GCCSD(scf.GHF(mol))
    raising = SpinRaising(spin_of, spatial, n)

    def update(amplitudes: np.ndarray) -> np.ndarray:
        return raising.joined(*gccsd.update_amps(solver, *raising.split(amplitudes), eris))

    singles_gaps = np.subtract.outer(eris.mo_energy[o], eris.mo_energy[v])
    gaps = raising.joined(singles_gaps, 2 * (singles_gaps[:, None, :, None] + singles_gaps[None, :, None, :]))
    singles, doubles = raising.split(iterate(update, gaps, raising, restricted))
    alpha, beta = (singles[np.ix_(spin_of[o] == s, spin_of[v] == s)] for s in range(2))
    return float(gccsd.energy(solver, singles, doubles, eris)), alpha, beta


def unrestricted_results(mf: scf.uhf.UHF, ways: tuple[str, ...] = WAYS) -> dict[str, Result]:
    """Returns the results for the converged UHF solution `mf`, for the given `ways` to treat the core."""
    potential = np.asarray(mf.get_veff())
    focks = [mf.get_hcore() + potential[spin] for spin in range(2)]
    results = {}
    orbitals = unrestricted_orbitals(mf)
    for name in ways:
        spins = orbitals[name]
        energy, alpha, beta = solve(mf.mol, [(spin.occupied, spin.empty) for spin in spins], focks, restricted=False)
        n_electrons = len(alpha) + len(beta)
        results[name] = energy, float(np.sqrt((np.sum(alpha**2) + np.sum(beta**2)) / (2 * n_electrons)))
    return results


def restricted_open_results(
    mf: scf.rohf.ROHF, restricted: bool, ways: tuple[str, ...] = WAYS
) -> dict[str, Result]:
    """Does the same for the converged ROHF solution `mf`, with RCCSD if `restricted`."""
    results = {}
    closed_by_way = closed_orbitals(mf)
    for name in ways:
        closed = closed_by_way[name]
        c, occupations = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
        opened, empty = c[:, occupations == 1], c[:, occupations == 0]
        spins = [(np.hstack([closed, opened]), empty), (closed, np.hstack([opened, empty]))]
        energy, alpha, beta = solve(mf.mol, spins, fock_matrices(mf), restricted)
        results[name] = energy, restricted_open_t1_diagnostic(alpha, beta)
    return results


def solve_unrestricted(name: str, mol: gto.Mole, counts: tuple[Counts, Counts]) -> scf.uhf.UHF:
    """Returns the converged UHF solution with the occupied orbitals `counts` of spin up and spin down."""
    mf = solve_hartree_fock(name, mol, AxialUHF, counts)
    assert isinstance(mf, scf.uhf.UHF)
    return mf


def check_equal_occupations() -> None:
    """Checks that real and complex orbitals give the same results if those of `m` and `-m` are equally occupied."""
    mol = build_molecule("O2", O2, read_basis(CC_PVDZ_HCNO), 3)
    counts = ({0: 5, 1: 2, -1: 2}, {0: 5, 1: 1, -1: 1})
    unrestricted, restricted_open = scf.uhf.UHF(mol), scf.rohf.ROHF(mol)
    for mf in (unrestricted, restricted_open):
        converge("O2", mf)
    solver = cc.UCCSD(unrestricted)
    expected = [(solve_ccsd("O2", solver), t1_diagnostic(solver))]
    solver = cc.UCCSD(restricted_open)
    expected.append((solve_ccsd("O2", solver), restricted_open_t1_diagnostic(*spin_blocks(solver))))
    solution = solve_with_real_orbitals(restricted_open, np.asarray(restricted_open.mo_coeff), 0, restricted=True)
    expected.append((solution.energy, restricted_open_t1_diagnostic(solution.alpha, solution.beta)))
    axial, ways = solve_restricted_open("O2", mol, counts), ("all_electrons",)
    computed = [
        unrestricted_results(solve_unrestricted("O2", mol, counts), ways),
        restricted_open_results(axial, False, ways),
        restricted_open_results(axial, True, ways),
    ]
    for results, reference in zip(computed, expected, strict=True):
        assert np.allclose(results["all_electrons"], reference, rtol=0, atol=1e-9), (results, reference)


def results_of_system(name: str) -> list[dict[str, Result]]:
    """Returns the results of UHF-CCSD, ROHF-CCSD and RCCSD for the system `name`."""
    _, atoms, charge, counts = SYSTEMS[name]
    mol = build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), 2, charge=charge)
    restricted_open = solve_restricted_open(name, mol, counts)
    return [
        unrestricted_results(solve_unrestricted(name, mol, counts)),
        restricted_open_results(restricted_open, restricted=False),
        restricted_open_results(restricted_open, restricted=True),
    ]


def print_system(name: str, results_of_methods: list[dict[str, Result]]) -> None:
    """Prints one doublet with its results."""
    description, atoms, charge, _ = SYSTEMS[name]
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: AxialReference = AxialReference {{")
    print_atoms(atoms)
    print(f"    charge: {charge},")
    for method, results in zip(("uhf", "rohf", "rohf_restricted"), results_of_methods, strict=True):
        print(f"    {method}: [")
        for result in results.values():
            print(f"        {list(result)},")
        print("    ],")
    print("};")


def main() -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        check = pool.submit(check_equal_occupations)
        results = dict(zip(SYSTEMS, pool.map(results_of_system, SYSTEMS), strict=True))
        check.result()
    print("//! CCSD correlation energies in hartree and T₁ diagnostics of ²Π states with m = 1, with integrals and")
    print("//! equations from PySCF.")
    print("//!")
    print(f"//! Generated by `reference_scripts/axial_ccsd.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! Geometries in bohr.")
    print()
    print("use super::AxialReference;")
    for name, of_system in results.items():
        print_system(name, of_system)


if __name__ == "__main__":
    main()
