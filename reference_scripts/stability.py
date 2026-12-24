"""Reference eigenvalues of the orbital Hessian for the `qc_hartree_fock` tests of stability, from PySCF.

The complete Hessian for real rotations of the orbitals of both spins is built from the operator of
PySCF's second-order SCF solver (`newton_ah.gen_g_hop_uhf`) and diagonalised. PySCF's own stability
analysis is not used: its iterations keep the symmetry of their start vectors, so it calls stretched H2
stable. Solutions in cc-pVDZ, spherical functions, geometries in bohr, without point-group symmetry:

- RHF of water, of N2 at R = 2.074 and 3.0, and of H2 at R = 2.2, 2.4 and 5.0;
- UHF of triplet O2 at R = 2.282 and of OH (doublet) at R = 1.8324;
- ROHF of triplet CH2, of OH, of triplet O2 at R = 2.282 and 4.0, and of singlet N2 at R = 3.0.

The Hessian for ROHF is that of `newton_ah.gen_g_hop_rohf`, over the rotations shared by both spins. PySCF
normalises them over the orbitals. Here they are normalised over the electrons, so those between closed and
empty orbitals, which change two electrons, are scaled by 1/√2.

For singlets with an unstable RHF solution (H2 at R = 2.4 and 5.0, N2 at R = 3.0, O2 at R = 2.282), the UHF
solution is found by rotating the orbitals along the lowest eigenvector and solving again, until the lowest
eigenvalue is not negative.

Usage (from the repository root):
    uv run reference_scripts/stability.py > crates/qc_hartree_fock/src/stability/reference_values.rs
"""

import numpy as np
import pyscf
import scipy.linalg
from ao_basis import read_basis
from one_electron_integrals import rust_floats
from pyscf import gto, scf
from pyscf.soscf import newton_ah
from rhf import CC_PVDZ_HCNO, H2O, Atoms
from uhf import CH2, O2, OH

N_EIGENVALUES = 10
# Eigenvalues above minus this count as zero, in hartree.
ZERO = 1e-5


def diatomic(symbol: str, distance: float) -> Atoms:
    """Returns two equal atoms on the z axis, centred at the origin."""
    return [(symbol, (0.0, 0.0, -distance / 2)), (symbol, (0.0, 0.0, distance / 2))]


def build_molecule(atoms: Atoms, multiplicity: int) -> gto.Mole:
    """Returns the molecule in cc-pVDZ without point-group symmetry."""
    basis = read_basis(CC_PVDZ_HCNO)
    used_basis = {symbol: basis[symbol] for symbol, _ in atoms}
    return gto.M(atom=atoms, unit="Bohr", basis=used_basis, spin=multiplicity - 1, verbose=0)


def solve(name: str, atoms: Atoms, multiplicity: int) -> scf.uhf.UHF:
    """Returns the RHF solution for singlets and the UHF solution otherwise, both as UHF objects."""
    mol = build_molecule(atoms, multiplicity)
    mf = scf.RHF(mol) if multiplicity == 1 else scf.UHF(mol)
    converge(name, mf)
    unrestricted = mf.to_uhf()
    assert isinstance(unrestricted, scf.uhf.UHF)
    return unrestricted


def converge(name: str, mf: scf.hf.SCF, density: np.ndarray | None = None) -> None:
    """Runs `mf` to tight convergence, from `density` if it is given."""
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 200
    mf.kernel(dm0=density)
    assert mf.converged, f"{name} did not converge"


def orbital_hessian(mf: scf.uhf.UHF) -> np.ndarray:
    """Returns the Hessian over the rotations of spin up, then of spin down, each with the empty orbital
    as the slower index."""
    _, product, diagonal = newton_ah.gen_g_hop_uhf(mf, mf.mo_coeff, mf.mo_occ)
    hessian = np.array([product(unit) for unit in np.eye(len(diagonal))])
    assert np.allclose(hessian, hessian.T, atol=1e-10)
    return hessian


def restricted_open_hessian(mf: scf.rohf.ROHF) -> np.ndarray:
    """Returns the Hessian over the rotations between closed, open and empty orbitals."""
    assert mf.mo_occ is not None, "the orbitals must be converged"
    occupations = np.asarray(mf.mo_occ)
    _, product, diagonal = newton_ah.gen_g_hop_rohf(mf, mf.mo_coeff, occupations)
    hessian = np.array([product(unit) for unit in np.eye(len(diagonal))])
    # The asymmetry is of the size of the remaining gradient.
    assert np.allclose(hessian, hessian.T, atol=1e-8)
    # The number of electrons that each rotation changes, in the order of PySCF: the row is the orbital
    # with fewer electrons.
    changed = occupations - occupations[:, None]
    scale = 1 / np.sqrt(changed[changed > 0])
    return scale[:, None] * hessian * scale


def rotated_density(mf: scf.uhf.UHF, rotation: np.ndarray) -> np.ndarray:
    """Returns the density matrices of both spins after the orbitals are rotated by `rotation`, in the
    order of `orbital_hessian`."""
    assert mf.mo_coeff is not None and mf.mo_occ is not None, "the orbitals must be converged"
    densities = []
    start = 0
    for coefficients, occupations in zip(mf.mo_coeff, mf.mo_occ, strict=True):
        occupied, empty = np.flatnonzero(occupations > 0), np.flatnonzero(occupations == 0)
        generator = np.zeros((len(occupations), len(occupations)))
        size = len(empty) * len(occupied)
        generator[np.ix_(empty, occupied)] = rotation[start : start + size].reshape(len(empty), len(occupied))
        start += size
        rotated = (coefficients @ scipy.linalg.expm(generator - generator.T))[:, occupied]
        densities.append(rotated @ rotated.T)
    return np.array(densities)


def print_atoms(atoms: Atoms) -> None:
    """Prints the field `atoms` of a reference."""
    print("    atoms: &[")
    for symbol, position in atoms:
        print(f'        ("{symbol}", [{rust_floats(position)}]),')
    print("    ],")


def print_followed(name: str, description: str, atoms: Atoms) -> None:
    """Prints the UHF solution that following the instabilities of the RHF solution leads to."""
    mf = solve(name, atoms, 1)
    while True:
        eigenvalues, eigenvectors = np.linalg.eigh(orbital_hessian(mf))
        if eigenvalues[0] > -ZERO:
            break
        previous = float(mf.e_tot)
        converge(name, mf, rotated_density(mf, eigenvectors[:, 0]))
        assert mf.e_tot < previous, f"{name}: the energy did not decrease"
    s_squared, _ = mf.spin_square()
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: FollowedReference = FollowedReference {{")
    print_atoms(atoms)
    print(f"    energy: {float(mf.e_tot)!r},")
    print(f"    s_squared: {float(s_squared)!r},")
    print("};")


def print_system(name: str, description: str, atoms: Atoms, multiplicity: int = 1) -> None:
    """Prints the energy and the lowest eigenvalues, at the RHF solution for singlets and at the UHF
    solution otherwise."""
    mf = solve(name, atoms, multiplicity)
    print_reference(name, description, atoms, multiplicity, float(mf.e_tot), orbital_hessian(mf))


def print_restricted_open(name: str, description: str, atoms: Atoms, multiplicity: int) -> None:
    """Prints the energy and the lowest eigenvalues at the ROHF solution."""
    # `scf.ROHF` returns an RHF object for singlets.
    mf = scf.rohf.ROHF(build_molecule(atoms, multiplicity))
    converge(name, mf)
    print_reference(name, description, atoms, multiplicity, float(mf.e_tot), restricted_open_hessian(mf))


def print_reference(
    name: str, description: str, atoms: Atoms, multiplicity: int, energy: float, hessian: np.ndarray
) -> None:
    """Prints one reference with the lowest eigenvalues of `hessian`."""
    eigenvalues = np.linalg.eigvalsh(hessian)
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: StabilityReference = StabilityReference {{")
    print_atoms(atoms)
    print(f"    multiplicity: {multiplicity},")
    print(f"    energy: {energy!r},")
    print(f"    n_rotations: {len(eigenvalues)},")
    print("    lowest: &[")
    for start in range(0, N_EIGENVALUES, 5):
        print(f"        {rust_floats(eigenvalues[start : min(start + 5, N_EIGENVALUES)])},")
    print("    ],")
    print("};")


def main() -> None:
    print("//! The lowest eigenvalues of the orbital Hessian in hartree from PySCF, for the tests of stability.")
    print("//!")
    print(f"//! Generated by `reference_scripts/stability.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! cc-pVDZ, spherical functions, geometries in bohr.")
    print()
    print("use super::tests::{")
    print("    FollowedReference,")
    print("    StabilityReference,")
    print("};")
    print_system("WATER", "RHF of water.", H2O)
    print_system("N2", "RHF of N2 at R = 2.074.", diatomic("N", 2.074))
    print_system("N2_STRETCHED", "RHF of N2 at R = 3.0.", diatomic("N", 3.0))
    print_system("H2_STABLE", "RHF of H2 at R = 2.2.", diatomic("H", 2.2))
    print_system("H2_UNSTABLE", "RHF of H2 at R = 2.4.", diatomic("H", 2.4))
    print_system("H2_STRETCHED", "RHF of H2 at R = 5.0.", diatomic("H", 5.0))
    print_system("O2_TRIPLET", "UHF of triplet O2 at R = 2.282.", O2, 3)
    print_system("OH_DOUBLET", "UHF of OH at R = 1.8324.", OH, 2)
    print_restricted_open("CH2_ROHF", "ROHF of triplet CH2.", CH2, 3)
    print_restricted_open("OH_ROHF", "ROHF of OH at R = 1.8324.", OH, 2)
    print_restricted_open("O2_ROHF", "ROHF of triplet O2 at R = 2.282.", O2, 3)
    print_restricted_open("O2_STRETCHED_ROHF", "ROHF of triplet O2 at R = 4.0.", diatomic("O", 4.0), 3)
    print_restricted_open("N2_STRETCHED_ROHF", "ROHF of singlet N2 at R = 3.0.", diatomic("N", 3.0), 1)
    print_followed("H2_UNSTABLE_FOLLOWED", "UHF of H2 at R = 2.4.", diatomic("H", 2.4))
    print_followed("H2_STRETCHED_FOLLOWED", "UHF of H2 at R = 5.0.", diatomic("H", 5.0))
    print_followed("N2_STRETCHED_FOLLOWED", "UHF of N2 at R = 3.0.", diatomic("N", 3.0))
    print_followed("O2_SINGLET_FOLLOWED", "UHF of singlet O2 at R = 2.282.", O2)


if __name__ == "__main__":
    main()
