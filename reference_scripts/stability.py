"""Reference eigenvalues of the orbital Hessian for the `qc_hartree_fock` tests of stability, from PySCF.

The complete Hessians for real and for imaginary rotations of the orbitals of both spins are built from the
operator of PySCF's second-order SCF solver (`newton_ah.gen_g_hop_uhf`) and diagonalised. PySCF's own stability
analysis is not used: its iterations keep the symmetry of their start vectors, so it calls stretched H2
stable. Solutions in cc-pVDZ, spherical functions, geometries in bohr, without point-group symmetry:

- RHF of water, of N2 at R = 2.074 and 3.0, and of H2 at R = 2.2, 2.4 and 5.0;
- UHF of triplet O2 at R = 2.282 and of OH (doublet) at R = 1.8324;
- ROHF of triplet CH2, of OH, of triplet O2 at R = 2.282 and 4.0, and of singlet N2 at R = 3.0;
- UHF and ROHF of O2+ (doublet) at R = 2.11, with the unpaired electron in a real pi orbital.

The Hessian for ROHF is that of `newton_ah.gen_g_hop_rohf`, over the rotations shared by both spins. PySCF
normalises them over the orbitals. Here they are normalised over the electrons, so those between closed and
empty orbitals, which change two electrons, are scaled by 1/√2.

For singlets with an unstable RHF solution (H2 at R = 2.4 and 5.0, N2 at R = 3.0, O2 at R = 2.282), the UHF
solution is found by rotating the orbitals along the lowest eigenvector and solving again, until the lowest
eigenvalue is not negative. The same is done with the unstable ROHF solutions, which stay ROHF.

Usage (from the repository root):
    uv run reference_scripts/stability.py > crates/qc_hartree_fock/src/stability/reference_values.rs
"""

from collections.abc import Callable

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


def build_molecule(atoms: Atoms, multiplicity: int, symmetry: bool = False, charge: int = 0) -> gto.Mole:
    """Returns the molecule in cc-pVDZ, with its point-group symmetry if `symmetry` is set."""
    basis = read_basis(CC_PVDZ_HCNO)
    used_basis = {symbol: basis[symbol] for symbol, _ in atoms}
    return gto.M(
        atom=atoms,
        unit="Bohr",
        basis=used_basis,
        spin=multiplicity - 1,
        charge=charge,
        symmetry=symmetry,
        verbose=0,
    )


def solve(name: str, atoms: Atoms, multiplicity: int, charge: int = 0) -> scf.uhf.UHF:
    """Returns the RHF solution for singlets and the UHF solution otherwise, both as UHF objects."""
    mol = build_molecule(atoms, multiplicity, charge=charge)
    mf = scf.RHF(mol) if multiplicity == 1 else scf.UHF(mol)
    converge(name, mf)
    unrestricted = mf.to_uhf()
    assert isinstance(unrestricted, scf.uhf.UHF)
    return unrestricted


def solve_restricted_open(
    name: str, atoms: Atoms, multiplicity: int, symmetry: bool, charge: int = 0
) -> scf.rohf.ROHF:
    """Returns the ROHF solution without point-group symmetry.

    With `symmetry` the iterations start from the solution that has the symmetry of the molecule. Otherwise
    rounding errors grow along rotations that lower the energy, and may keep the iterations from ending at an
    unstable solution.
    """
    density = None
    if symmetry:
        symmetric = scf.ROHF(build_molecule(atoms, multiplicity, symmetry=True, charge=charge))
        converge(name, symmetric)
        density = np.asarray(symmetric.make_rdm1())
        if density.ndim == 2:
            density = np.array([density / 2, density / 2])
    # `scf.ROHF` returns an RHF object for singlets.
    mf = scf.rohf.ROHF(build_molecule(atoms, multiplicity, charge=charge))
    converge(name, mf, density)
    return mf


def converge(name: str, mf: scf.hf.SCF, density: np.ndarray | None = None) -> None:
    """Runs `mf` to tight convergence, from `density` if it is given."""
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 200
    mf.kernel(dm0=density)
    assert mf.converged, f"{name} did not converge"


def matrix_of(product: Callable[[np.ndarray], np.ndarray], dimension: int, imaginary: bool = False) -> np.ndarray:
    """Returns the matrix that the operator `product` is for real rotations, or that for `imaginary` ones, after
    checking that it doesn't mix the two."""
    phase = 1j if imaginary else 1.0
    columns = np.array([np.asarray(product(phase * unit)) / phase for unit in np.eye(dimension)])
    assert np.abs(columns.imag).max() < 1e-9
    return columns.real


def orbital_hessian(mf: scf.uhf.UHF, imaginary: bool = False) -> np.ndarray:
    """Returns the Hessian over the real or the imaginary rotations of spin up, then of spin down, each with the
    empty orbital as the slower index."""
    _, product, diagonal = newton_ah.gen_g_hop_uhf(mf, mf.mo_coeff, mf.mo_occ)
    hessian = matrix_of(product, len(diagonal), imaginary)
    assert np.allclose(hessian, hessian.T, atol=1e-10)
    return hessian


def restricted_open_hessian(mf: scf.rohf.ROHF, imaginary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Returns the Hessian over the real or the imaginary rotations between closed, open and empty orbitals, and
    the factor of each rotation that normalises it."""
    assert mf.mo_occ is not None, "the orbitals must be converged"
    occupations = np.asarray(mf.mo_occ)
    _, product, diagonal = newton_ah.gen_g_hop_rohf(mf, mf.mo_coeff, occupations)
    hessian = matrix_of(product, len(diagonal), imaginary)
    # The asymmetry is of the size of the remaining gradient.
    assert np.allclose(hessian, hessian.T, atol=1e-8)
    # The number of electrons that each rotation changes, in the order of PySCF: the row is the orbital
    # with fewer electrons.
    changed = occupations - occupations[:, None]
    scale = 1 / np.sqrt(changed[changed > 0])
    return scale[:, None] * hessian * scale, scale


def rotated_restricted_open_orbitals(mf: scf.rohf.ROHF, rotation: np.ndarray) -> np.ndarray:
    """Returns the coefficients of the orbitals after they are rotated by `rotation`, the elements of the
    generator in the order of `restricted_open_hessian`."""
    assert mf.mo_coeff is not None and mf.mo_occ is not None, "the orbitals must be converged"
    occupations = np.asarray(mf.mo_occ)
    generator = np.zeros((len(occupations), len(occupations)))
    generator[occupations[:, None] < occupations] = rotation
    return np.asarray(mf.mo_coeff) @ scipy.linalg.expm(generator - generator.T)


def rotated_restricted_open_density(mf: scf.rohf.ROHF, rotation: np.ndarray) -> np.ndarray:
    """Returns the density matrices of both spins for `rotated_restricted_open_orbitals`."""
    rotated = rotated_restricted_open_orbitals(mf, rotation)
    occupations = np.asarray(mf.mo_occ)
    return np.array([rotated[:, occupations > spin] @ rotated[:, occupations > spin].T for spin in (0, 1)])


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


def follow(name: str, mf: scf.uhf.UHF) -> None:
    """Rotates the orbitals of the converged `mf` along its lowest instability and converges it again, until it
    is stable."""
    while True:
        eigenvalues, eigenvectors = np.linalg.eigh(orbital_hessian(mf))
        if eigenvalues[0] > -ZERO:
            break
        previous = float(mf.e_tot)
        converge(name, mf, rotated_density(mf, eigenvectors[:, 0]))
        assert mf.e_tot < previous, f"{name}: the energy did not decrease"


def print_followed(name: str, description: str, atoms: Atoms) -> None:
    """Prints the UHF solution that following the instabilities of the RHF solution leads to."""
    mf = solve(name, atoms, 1)
    follow(name, mf)
    s_squared, _ = mf.spin_square()
    print_solution(name, description, atoms, float(mf.e_tot), float(s_squared), orbital_hessian(mf, imaginary=True))


def print_followed_restricted_open(name: str, description: str, atoms: Atoms, multiplicity: int) -> None:
    """Prints the ROHF solution that following the instabilities of the symmetric one leads to."""
    mf = solve_restricted_open(name, atoms, multiplicity, symmetry=True)
    while True:
        hessian, scale = restricted_open_hessian(mf)
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        if eigenvalues[0] > -ZERO:
            break
        previous = float(mf.e_tot)
        converge(name, mf, rotated_restricted_open_density(mf, scale * eigenvectors[:, 0]))
        assert mf.e_tot < previous, f"{name}: the energy did not decrease"
    spin = (multiplicity - 1) / 2
    imaginary, _ = restricted_open_hessian(mf, imaginary=True)
    print_solution(name, description, atoms, float(mf.e_tot), spin * (spin + 1), imaginary)


def print_solution(
    name: str, description: str, atoms: Atoms, energy: float, s_squared: float, imaginary: np.ndarray
) -> None:
    """Prints one solution reached by following instabilities, with the Hessian `imaginary` for imaginary rotations.
    That for real ones has no negative eigenvalues."""
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: FollowedReference = FollowedReference {{")
    print_atoms(atoms)
    print(f"    energy: {energy!r},")
    print(f"    s_squared: {s_squared!r},")
    print(f"    lowest_imaginary: {float(np.linalg.eigvalsh(imaginary)[0])!r},")
    print("};")


def print_system(name: str, description: str, atoms: Atoms, multiplicity: int = 1, charge: int = 0) -> None:
    """Prints the energy and the lowest eigenvalues, at the RHF solution for singlets and at the UHF
    solution otherwise."""
    mf = solve(name, atoms, multiplicity, charge)
    hessians = (orbital_hessian(mf), orbital_hessian(mf, imaginary=True))
    print_reference(name, description, atoms, charge, multiplicity, float(mf.e_tot), hessians)


def print_restricted_open(
    name: str, description: str, atoms: Atoms, multiplicity: int, symmetry: bool = False, charge: int = 0
) -> None:
    """Prints the energy and the lowest eigenvalues at the solution of `solve_restricted_open`."""
    mf = solve_restricted_open(name, atoms, multiplicity, symmetry, charge)
    hessians = (restricted_open_hessian(mf)[0], restricted_open_hessian(mf, imaginary=True)[0])
    print_reference(name, description, atoms, charge, multiplicity, float(mf.e_tot), hessians)


def print_lowest(field: str, eigenvalues: np.ndarray, indent: str = "    ") -> None:
    """Prints a field with the lowest ones of the ascending `eigenvalues`."""
    lowest = eigenvalues[:N_EIGENVALUES]
    print(f"{indent}{field}: &[")
    for start in range(0, len(lowest), 5):
        print(f"{indent}    {rust_floats(lowest[start : start + 5])},")
    print(f"{indent}],")


def print_reference(
    name: str,
    description: str,
    atoms: Atoms,
    charge: int,
    multiplicity: int,
    energy: float,
    hessians: tuple[np.ndarray, np.ndarray],
) -> None:
    """Prints one reference with the lowest eigenvalues of the `hessians` for real and for imaginary rotations."""
    real, imaginary = (np.linalg.eigvalsh(hessian) for hessian in hessians)
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: StabilityReference = StabilityReference {{")
    print_atoms(atoms)
    print(f"    charge: {charge},")
    print(f"    multiplicity: {multiplicity},")
    print(f"    energy: {energy!r},")
    print(f"    n_rotations: {len(real)},")
    print_lowest("lowest", real)
    print_lowest("lowest_imaginary", imaginary)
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
    print_restricted_open("O2_ROHF", "ROHF of triplet O2 at R = 2.282.", O2, 3, symmetry=True)
    stretched_o2, stretched_n2 = diatomic("O", 4.0), diatomic("N", 3.0)
    print_restricted_open("O2_STRETCHED_ROHF", "ROHF of triplet O2 at R = 4.0.", stretched_o2, 3, symmetry=True)
    print_restricted_open("N2_STRETCHED_ROHF", "ROHF of singlet N2 at R = 3.0.", stretched_n2, 1, symmetry=True)
    cation = diatomic("O", 2.11)
    print_system("O2_CATION_UHF", "UHF of O2⁺ at R = 2.11, with a real πg orbital.", cation, 2, charge=1)
    print_restricted_open("O2_CATION_ROHF", "ROHF of O2⁺ at R = 2.11, with a real πg orbital.", cation, 2, charge=1)
    print_followed("H2_UNSTABLE_FOLLOWED", "UHF of H2 at R = 2.4.", diatomic("H", 2.4))
    print_followed("H2_STRETCHED_FOLLOWED", "UHF of H2 at R = 5.0.", diatomic("H", 5.0))
    print_followed("N2_STRETCHED_FOLLOWED", "UHF of N2 at R = 3.0.", diatomic("N", 3.0))
    print_followed("O2_SINGLET_FOLLOWED", "UHF of singlet O2 at R = 2.282.", O2)
    followed = [
        ("O2_ROHF_FOLLOWED", "Lower ROHF solution of triplet O2 at R = 2.282.", O2, 3),
        ("O2_STRETCHED_ROHF_FOLLOWED", "Lower ROHF solution of triplet O2 at R = 4.0.", stretched_o2, 3),
        ("N2_STRETCHED_ROHF_FOLLOWED", "Lower ROHF solution of singlet N2 at R = 3.0.", stretched_n2, 1),
    ]
    for name, description, atoms, multiplicity in followed:
        print_followed_restricted_open(name, description, atoms, multiplicity)


if __name__ == "__main__":
    main()
