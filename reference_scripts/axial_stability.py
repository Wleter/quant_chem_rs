"""Reference eigenvalues of the orbital Hessian for the `qc_hartree_fock` tests of stability with orbitals of a definite
angular momentum about the axis (`stability/tests/axial.rs`), from PySCF.

The solutions are those of `axial_orbitals.py`, in cc-pVDZ with spherical functions and geometries in bohr:

- UHF and ROHF of `OH`, `CH` and `O2_CATION`, stationary points with one electron more in `m = 1` than in `m = -1`;
- UHF of OH and ROHF of CN (2Sigma+) at stretched bonds, and the solutions with the same occupied orbitals that following
  their instabilities leads to.

The Hessian is that of PySCF's second-order SCF solver. The coefficients of the orbitals in the functions that go as
`exp(i m phi)` are made real, and the rotations are real too. Those that change `m` by `M` and by `-M` are coupled with each
other and with no others, so the eigenvalues are given for each `|M|`. Imaginary rotations have the same eigenvalues for
`|M| > 0`, which is checked, and are given separately for `M = 0`. As in `stability.py`, the rotations of ROHF are normalised over the electrons.

Usage (from the repository root):
    uv run reference_scripts/axial_stability.py > \\
        crates/qc_hartree_fock/src/stability/tests/axial/reference_values.rs
"""

import numpy as np
import pyscf
import scipy.linalg
from ao_basis import read_basis
from axial_orbitals import O2_CATION, AxialOrbitals, AxialROHF, AxialUHF, Counts, solve
from one_electron_integrals import rust_floats
from pyscf.soscf import newton_ah
from rhf import CC_PVDZ_HCNO, Atoms
from stability import ZERO, converge, matrix_of, print_atoms, print_lowest
from uhf import CH, OH, build_molecule

OH_STRETCHED: Atoms = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.0))]
CN_STRETCHED: Atoms = [("C", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 3.0))]

# The number of occupied orbitals of spin up and spin down for each m.
SpinCounts = tuple[Counts, Counts]


def real_orbitals(mf: AxialOrbitals) -> tuple[np.ndarray, np.ndarray]:
    """Returns the coefficients of all orbitals, with phases that make them real in the functions `mf.functions`, and the
    `m` of each orbital. The coefficients of UHF have the spin as the first index."""
    m = np.concatenate([np.full(functions.shape[1], m) for m, functions in mf.functions.items()])
    functions = np.concatenate(list(mf.functions.values()), axis=1)
    # The functions are orthonormal combinations of the spherical ones.
    in_functions = functions.conj().T @ np.asarray(mf.mo_coeff)
    largest = np.take_along_axis(in_functions, np.abs(in_functions).argmax(axis=-2, keepdims=True), axis=-2)
    in_functions = in_functions * (np.abs(largest) / largest)
    assert np.abs(in_functions.imag).max() < 1e-10
    return functions @ in_functions.real, m


def hessian(mf: AxialOrbitals, imaginary: bool = False) -> tuple[list[np.ndarray], np.ndarray]:
    """Returns the Hessian over the real or the imaginary rotations that change `m` by `M` or `-M` for each `|M|` = 0,
    1, ..., and the generator of each real rotation with `M = 0`, normalised, for spin up and spin down."""
    coefficients, m = real_orbitals(mf)
    occupied = mf.filled() > 0
    n = len(m)
    if isinstance(mf, AxialUHF):
        _, product, diagonal = newton_ah.gen_g_hop_uhf(mf, coefficients, mf.filled())
        # PySCF takes the rotations of spin up first, each with the empty orbital as the slower index.
        rotations = [
            (a, i, (1.0, 0.0) if spin == 0 else (0.0, 1.0), 1.0)
            for spin in (0, 1)
            for a in np.flatnonzero(~occupied[spin])
            for i in np.flatnonzero(occupied[spin])
        ]
    else:
        electrons = mf.filled().sum(axis=0)
        _, product, diagonal = newton_ah.gen_g_hop_rohf(mf, coefficients, electrons)
        # The row is the orbital with fewer electrons.
        changed = electrons - electrons[:, None]
        rotations = [
            (a, i, (1.0, 1.0), 1 / np.sqrt(changed[a, i])) for a, i in np.argwhere(changed > 0)
        ]
    assert len(rotations) == len(diagonal)

    scale = np.array([factor for _, _, _, factor in rotations])
    matrix = scale[:, None] * matrix_of(product, len(rotations), imaginary) * scale
    # The asymmetry is of the size of the remaining gradient.
    assert np.allclose(matrix, matrix.T, atol=1e-8)
    change = np.array([abs(m[a] - m[i]) for a, i, _, _ in rotations])
    assert np.abs(matrix[change[:, None] != change]).max() < 1e-9
    blocks = [matrix[np.ix_(change == value, change == value)] for value in range(change.max() + 1)]

    kept = np.flatnonzero(change == 0)
    generators = np.zeros((len(kept), 2, n, n))
    for generator, k in zip(generators, kept, strict=True):
        a, i, of_spins, factor = rotations[k]
        for spin in (0, 1):
            generator[spin, a, i] = factor * of_spins[spin]
            generator[spin, i, a] = -factor * of_spins[spin]
    return blocks, generators


def rotated_density(mf: AxialOrbitals, generators: np.ndarray) -> np.ndarray:
    """Returns the density matrices of both spins after the orbitals are rotated by `generators`, one for each spin."""
    coefficients, _ = real_orbitals(mf)
    if coefficients.ndim == 2:
        coefficients = np.array([coefficients, coefficients])
    densities = []
    for c, generator, occupied in zip(coefficients, generators, mf.filled() > 0, strict=True):
        rotated = (c @ scipy.linalg.expm(generator))[:, occupied]
        densities.append(rotated @ rotated.conj().T)
    return np.array(densities)


def follow(name: str, mf: AxialOrbitals) -> int:
    """Rotates the orbitals of the converged `mf` along its lowest instability and converges it again, until no rotation
    between orbitals of the same `m` lowers the energy. Returns the number of rotations."""
    steps = 0
    while True:
        blocks, generators = hessian(mf)
        eigenvalues, eigenvectors = np.linalg.eigh(blocks[0])
        if eigenvalues[0] > -ZERO:
            return steps
        previous = float(mf.e_tot)
        converge(name, mf, rotated_density(mf, np.tensordot(eigenvectors[:, 0], generators, axes=1)))
        assert mf.e_tot < previous, f"{name}: the energy did not decrease"
        steps += 1


def print_solution(
    name: str,
    description: str,
    atoms: Atoms,
    charge: int,
    method: type[AxialOrbitals],
    counts: SpinCounts,
    followed: bool = False,
) -> None:
    """Prints the solution of the doublet with the occupied orbitals `counts`, and if `followed` is set the solution that
    following its instabilities with `M = 0` leads to."""
    mf = solve(name, build_molecule(name, atoms, read_basis(CC_PVDZ_HCNO), 2, charge=charge), method, counts)
    spectra, imaginary = (
        [np.linalg.eigvalsh(block) for block in hessian(mf, imaginary=kind)[0]] for kind in (False, True)
    )
    for real_values, imaginary_values in zip(spectra[1:], imaginary[1:], strict=True):
        assert np.allclose(real_values, imaginary_values, atol=1e-7), f"{name}: different eigenvalues for |M| > 0"
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: AxialReference = AxialReference {{")
    print_atoms(atoms)
    print(f"    charge: {charge},")
    print(f"    energy: {float(mf.e_tot)!r},")
    print("    spectra: &[")
    for eigenvalues in spectra:
        print("        AxialSpectrum {")
        print(f"            n_rotations: {len(eigenvalues)},")
        print_lowest("lowest", eigenvalues, indent=" " * 12)
        print("        },")
    print("    ],")
    print_lowest("lowest_imaginary", imaginary[0])
    if followed:
        assert follow(name, mf) > 0, f"{name} is stable"
        lowest = [np.linalg.eigvalsh(block)[0] for block in hessian(mf)[0]]
        print("    followed: Some(AxialFollowed {")
        print(f"        energy: {float(mf.e_tot)!r},")
        print(f"        lowest: &[{rust_floats(np.array(lowest))}],")
        print("    }),")
    else:
        print("    followed: None,")
    print("};")


def main() -> None:
    print("//! The lowest eigenvalues of the orbital Hessian in hartree from PySCF, for orbitals of definite m, by the")
    print("//! change of m in the rotations. The Π states have m = 1.")
    print("//!")
    print(f"//! Generated by `reference_scripts/axial_stability.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! cc-pVDZ, spherical functions, geometries in bohr.")
    print()
    print("use super::{AxialFollowed, AxialReference, AxialSpectrum};")
    one_hole: SpinCounts = ({0: 3, 1: 1, -1: 1}, {0: 3, 1: 1})
    one_electron: SpinCounts = ({0: 3, 1: 1}, {0: 3})
    pi_g: SpinCounts = ({0: 5, 1: 2, -1: 1}, {0: 5, 1: 1, -1: 1})
    for method, name in ((AxialUHF, "UHF"), (AxialROHF, "ROHF")):
        print_solution(f"OH_{name}", f"{name} of OH.", OH, 0, method, one_hole)
        print_solution(f"CH_{name}", f"{name} of CH.", CH, 0, method, one_electron)
        print_solution(f"O2_CATION_{name}", f"{name} of O2⁺ (²Πg).", O2_CATION, 1, method, pi_g)
    print_solution(
        "OH_STRETCHED_UHF", "UHF of OH at R = 3.0.", OH_STRETCHED, 0, AxialUHF, one_hole, followed=True
    )
    sigma_hole: SpinCounts = ({0: 5, 1: 1, -1: 1}, {0: 4, 1: 1, -1: 1})
    print_solution(
        "CN_STRETCHED_ROHF", "ROHF of CN (²Σ⁺) at R = 3.0.", CN_STRETCHED, 0, AxialROHF, sigma_hole, followed=True
    )


if __name__ == "__main__":
    main()
