"""Reference energies of partially spin-restricted CCSD for the `qc_coupled_cluster` tests (`tests/energies`).

RCCSD of Knowles, Hampel and Werner (<https://doi.org/10.1063/1.465990>) for ROHF orbitals keeps only amplitudes with
`S₊ T|0⟩ = 0`, where `S₊` raises the spin of one electron and `|0⟩` is the ROHF determinant. PySCF doesn't have it. Here
the equations are those of PySCF's CCSD with independent amplitudes of both spins (`UCCSD`), and both the amplitudes and
what is left of the equations are projected, over spin orbitals, on the space with this property. The projection solves a
linear system with conjugate gradients.

The energies published in table III of <https://arxiv.org/abs/2412.11029> for five molecules in cc-pVDZ with a frozen 1s
orbital are reproduced to all five digits.

Geometries in bohr, spherical functions:

- `RCCSD_...`: OH, CH2 and O2 in cc-pVDZ, all electrons correlated.
- `FROZEN_RCCSD_..._CANONICAL`, `FROZEN_RCCSD_..._ROTATED`: OH and CH2 with the 1s orbital of O or C frozen in the two
  ways of `mp2.py`.

The T₁ diagnostic is that for ROHF in `ccsd.py`.

Usage (from the repository root):
    OMP_NUM_THREADS=4 uv run reference_scripts/rccsd.py \\
        > crates/qc_coupled_cluster/tests/energies/restricted_reference_values.rs
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyscf
from ao_basis import read_basis
from ccsd import print_reference, restricted_open_orbitals, restricted_open_t1_diagnostic
from pyscf import cc, gto, lib, scf
from pyscf.cc.addons import spatial2spin, spin2spatial
from rhf import CC_PVDZ_HCNO, Atoms
from scipy.sparse.linalg import LinearOperator, cg
from uhf import CH2, O2, OH, build_molecule, converge

ANGSTROM = 1 / 0.52917721092
"""Å in bohr, CODATA 2010 as in PySCF."""


@dataclass
class PublishedEnergy:
    """Correlation energies of a hydride in cc-pVDZ with a frozen 1s orbital, in hartree."""

    element: str
    distance: float
    """In Å."""
    n_open: int
    restricted: float
    unrestricted: float


PUBLISHED = [
    PublishedEnergy("Be", 1.3426, 1, -0.03837, -0.03838),
    PublishedEnergy("B", 1.2006, 2, -0.05573, -0.05578),
    PublishedEnergy("C", 1.1199, 1, -0.10901, -0.10907),
    PublishedEnergy("N", 1.0362, 2, -0.12998, -0.13010),
    PublishedEnergy("O", 0.9697, 1, -0.16741, -0.16747),
]


def antisymmetrized(x: np.ndarray, first: int, second: int) -> np.ndarray:
    """Returns `x` minus itself with two axes exchanged."""
    return x - np.swapaxes(x, first, second)


class SpinRaising:
    """The operator `S₊`, applied to excitations of one and two electrons from a determinant.

    Excitations are vectors with the elements `r_i^a` and `r_ij^ab / 2` over spin orbitals, so that their scalar product
    counts each distinct excitation once.
    """

    def __init__(self, spins: np.ndarray, spatial: np.ndarray, n_occupied: int) -> None:
        """Takes the spin (0 for up) and the number of the spatial orbital of every spin orbital, the occupied ones
        first."""
        n = n_occupied
        # Elements between a spin-up and a spin-down orbital with the same spatial orbital.
        raising = np.array(np.equal.outer(spatial, spatial) & np.less.outer(spins, spins), dtype=float)
        self.oo, self.vv, self.ov = raising[:n, :n], raising[n:, n:], raising[:n, n:]
        self.shape = self.ov.shape

    def split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the elements for one and for two electrons."""
        o, v = self.shape
        return x[: o * v].reshape(o, v), 2 * x[o * v :].reshape(o, o, v, v)

    def joined(self, singles: np.ndarray, doubles: np.ndarray) -> np.ndarray:
        """Returns the vector of the excitations."""
        return np.concatenate([singles.ravel(), doubles.ravel() / 2])

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Returns `S₊ x`."""
        singles, doubles = self.split(x)
        r1 = singles @ self.vv.T - self.oo.T @ singles + lib.einsum("kc,ikac->ia", self.ov, doubles)
        r2 = antisymmetrized(lib.einsum("ac,ijcb->ijab", self.vv, doubles), 2, 3)
        r2 -= antisymmetrized(lib.einsum("ki,kjab->ijab", self.oo, doubles), 0, 1)
        return self.joined(r1, r2)

    def apply_adjoint(self, x: np.ndarray) -> np.ndarray:
        """Returns the adjoint operator applied to `x`."""
        singles, doubles = self.split(x)
        r1 = singles @ self.vv - self.oo @ singles
        r2 = antisymmetrized(lib.einsum("ca,ijcb->ijab", self.vv, doubles), 2, 3)
        r2 -= antisymmetrized(lib.einsum("ik,kjab->ijab", self.oo, doubles), 0, 1)
        r2 += antisymmetrized(antisymmetrized(lib.einsum("ia,jb->ijab", singles, self.ov), 0, 1), 2, 3)
        return self.joined(r1, r2)

    def project(self, x: np.ndarray) -> np.ndarray:
        """Returns the part of `x` that `S₊` maps to zero."""
        raised = self.apply(x)
        # Rounding errors in `raised` need not have a solution, so smaller thresholds may never be met.
        threshold = 1e-13
        if np.linalg.norm(raised) < threshold:
            return x
        solution, info = cg(RaisingSquare(self, x.size), raised, rtol=1e-12, atol=threshold, maxiter=100)
        assert info == 0, "the projection did not converge"
        return x - self.apply_adjoint(np.asarray(solution))


class RaisingSquare(LinearOperator):
    """`S₊ S₊†` for vectors of excitations."""

    def __init__(self, raising: SpinRaising, size: int) -> None:
        super().__init__(float, (size, size))
        self.raising = raising

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        return self.raising.apply(self.raising.apply_adjoint(x))


def iterate(
    update: Callable[[np.ndarray], np.ndarray], gaps: np.ndarray, raising: SpinRaising, restricted: bool
) -> np.ndarray:
    """Returns the vector of the amplitudes that `update` doesn't change, projected if `restricted`.

    `update` returns the amplitudes that the CCSD equations give if a vector of amplitudes is inserted, for the energy
    differences `gaps` by which the equations are divided.
    """
    amplitudes = np.zeros_like(gaps)
    diis = lib.diis.DIIS()
    diis.space = 8
    for _ in range(200):
        step = update(amplitudes) - amplitudes
        if restricted:
            # The energy differences must be negative for the solution to be that of the projected equations.
            assert np.all(gaps < 0)
            step = raising.project(raising.project(step * gaps) / gaps)
        amplitudes = amplitudes + step
        if np.linalg.norm(step) < 1e-10:
            break
        amplitudes = np.asarray(diis.update(amplitudes, step))
    else:
        raise RuntimeError("the CCSD equations did not converge")
    assert not restricted or np.linalg.norm(raising.apply(amplitudes)) < 1e-10
    return amplitudes


@dataclass
class Solution:
    """Correlation energy in hartree and singles amplitudes of both spins, over orbitals common to them."""

    energy: float
    alpha: np.ndarray
    beta: np.ndarray


def solve(mf: scf.rohf.ROHF, orbitals: np.ndarray, n_frozen: int, restricted: bool) -> Solution:
    """Solves the CCSD equations for the converged `mf`, with the amplitudes and equations projected if `restricted`.

    The columns of `orbitals` are the frozen, the other closed, the open and the empty orbitals.
    """
    n_alpha, n_beta = mf.mol.nelec
    n_orbitals = orbitals.shape[1]
    occupied = [(i, spin) for i in range(n_alpha) for spin in range(2) if i < (n_alpha, n_beta)[spin]]
    empty = [(i, spin) for i in range(n_orbitals) for spin in range(2) if i >= (n_alpha, n_beta)[spin]]
    spatial, spins = np.array(occupied + empty).T
    spatial, spins = spatial[2 * n_frozen :], spins[2 * n_frozen :]
    solver = cc.UCCSD(
        mf.to_uhf(),
        frozen=n_frozen or None,
        mo_coeff=np.array([orbitals, orbitals]),
        mo_occ=np.array([np.arange(n_orbitals) < n_spin for n_spin in (n_alpha, n_beta)], dtype=float),
    )
    integrals = solver.ao2mo(solver.mo_coeff)
    n = len(occupied) - 2 * n_frozen
    raising = SpinRaising(spins, spatial, n)

    def spin_blocks(amplitudes: np.ndarray) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Returns the singles and the doubles as PySCF has them, one array for each combination of spins."""
        singles, doubles = raising.split(amplitudes)
        return spin2spatial(singles, spins), spin2spatial(doubles, spins)

    energies = np.zeros(len(spins))
    for spin in range(2):
        energies[spins == spin] = integrals.mo_energy[spin]
    singles_gaps = energies[:n, None] - energies[None, n:]
    gaps = raising.joined(singles_gaps, 2 * (singles_gaps[:, None, :, None] + singles_gaps[None, :, None, :]))

    def update(amplitudes: np.ndarray) -> np.ndarray:
        singles, doubles = solver.update_amps(*spin_blocks(amplitudes), integrals)
        return raising.joined(spatial2spin(singles, spins), spatial2spin(doubles, spins))

    singles, doubles = spin_blocks(iterate(update, gaps, raising, restricted))
    alpha, beta = singles
    return Solution(float(solver.energy(singles, doubles, integrals)), alpha, beta)


def check_published_energies() -> None:
    """Checks both kinds of CCSD against the published energies, given with five digits."""
    for reference in PUBLISHED:
        atoms = [(reference.element, (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, reference.distance * ANGSTROM))]
        mf = scf.ROHF(gto.M(atom=atoms, unit="Bohr", basis="cc-pvdz", spin=reference.n_open, verbose=0))
        converge(reference.element, mf)
        orbitals = np.asarray(mf.mo_coeff)
        energy = solve(mf, orbitals, 1, restricted=True).energy
        assert abs(energy - reference.restricted) < 6e-6, f"{reference}: {energy}"
        energy = solve(mf, orbitals, 1, restricted=False).energy
        # The unrestricted energy of BeH differs by 1 in the last digit.
        assert abs(energy - reference.unrestricted) < 1.6e-5, f"{reference}: {energy}"


def print_system(name: str, description: str, atoms: Atoms, n_frozen: dict[str, int]) -> None:
    """Prints a triplet or doublet molecule with all electrons, and with a frozen core separated in both ways if
    `n_frozen` has numbers of orbitals per element."""
    multiplicity = 2 if name == "OH" else 3
    mf = scf.ROHF(build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), multiplicity))
    hartree_fock = converge(name, mf)
    cases = [(f"RCCSD_{name}", "all electrons", np.asarray(mf.mo_coeff), 0)]
    if n_frozen:
        for way, (orbitals, frozen) in restricted_open_orbitals(mf, n_frozen).items():
            cases.append((f"FROZEN_RCCSD_{name}_{way.upper()}", f"{way} core", orbitals[0], len(frozen[0])))
    for constant, electrons, orbitals, n in cases:
        solution = solve(mf, orbitals, n, restricted=True)
        diagnostic = restricted_open_t1_diagnostic(solution.alpha, solution.beta)
        text = f"{description} in cc-pVDZ, {electrons}."
        print_reference(constant, text, mf.mol, atoms, hartree_fock, solution.energy, diagnostic)


def main() -> None:
    check_published_energies()
    print("//! ROHF energies and correlation energies of partially spin-restricted CCSD in hartree.")
    print("//!")
    print(f"//! Generated by `reference_scripts/rccsd.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! Geometries in bohr.")
    print()
    print("use super::CcsdReference;")
    print_system("OH", "OH (²Π)", OH, {"O": 1})
    print_system("CH2", "Triplet CH2", CH2, {"C": 1})
    print_system("O2", "Triplet O2", O2, {})


if __name__ == "__main__":
    main()
