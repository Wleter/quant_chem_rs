"""Times PySCF's 8-fold packed electron-repulsion tensor on one thread, for the systems of the
`eri_tensor` benchmark of `qc_integral`: six equal shells on different centres for each class of
shell quartets, and water clusters in cc-pVDZ. For the clusters it also times density fitting with
cc-pVDZ-JKFIT.

Usage (from the repository root):
    uv run reference_scripts/eri_timing.py
"""

import timeit
from functools import partial

import pyscf
from ao_basis import FIXTURE, H2O_ATOMS, read_basis
from pyscf import df, gto, lib

REPEATS = 20

# As in `benches/eri_tensor.rs`, in bohr.
CLASS_CENTERS = [
    (0.0, 0.1, 0.2),
    (1.4, -0.3, 0.5),
    (-0.6, 1.5, -0.4),
    (0.7, 0.9, 1.8),
    (-1.2, -0.8, 1.1),
    (0.4, -1.7, -0.9),
]
CLASS_PRIMITIVES = [(2.5, 0.2), (0.9, 0.5), (0.35, 0.4)]
WATER_DISTANCE = 5.5


def class_molecule(l: int, n_primitives: int) -> gto.Mole:
    """Returns six shells of angular momentum `l` with `n_primitives` primitives each."""
    basis = {"H": [[l, *CLASS_PRIMITIVES[:n_primitives]]]}
    return gto.M(atom=[("H", center) for center in CLASS_CENTERS], unit="Bohr", basis=basis, verbose=0)


def water_cluster(n_molecules: int) -> gto.Mole:
    """Returns `n_molecules` water molecules in cc-pVDZ in a row along x."""
    atoms = [
        (symbol, (x + WATER_DISTANCE * n, y, z)) for n in range(n_molecules) for symbol, (x, y, z) in H2O_ATOMS
    ]
    return gto.M(atom=atoms, unit="Bohr", basis=read_basis(FIXTURE), verbose=0)


def best_time(mol: gto.Mole) -> float:
    """Returns the shortest time in seconds of one evaluation of the packed tensor."""
    return min(timeit.repeat(partial(mol.intor, "int2e", aosym="s8"), number=1, repeat=REPEATS))


def best_fitting_time(mol: gto.Mole) -> float:
    """Returns the shortest time in seconds of computing the density-fitting vectors."""
    auxmol = df.addons.make_auxmol(mol, "cc-pvdz-jkfit")
    return min(timeit.repeat(partial(df.incore.cholesky_eri, mol, auxmol=auxmol), number=1, repeat=REPEATS))


def main() -> None:
    lib.num_threads(1)
    print(f"PySCF {pyscf.__version__}, {lib.num_threads()} thread, best of {REPEATS}")
    n_pairs = len(CLASS_CENTERS) * (len(CLASS_CENTERS) + 1) // 2
    n_quartets = n_pairs * (n_pairs + 1) // 2
    for l, name in enumerate(("ssss", "pppp", "dddd", "ffff")):
        for n_primitives in (1, 3):
            time = best_time(class_molecule(l, n_primitives))
            print(f"{name} {n_primitives}: {time * 1e6:10.1f} us, {time / n_quartets * 1e9:9.0f} ns per quartet")
    for n_molecules in (1, 3):
        mol = water_cluster(n_molecules)
        print(f"(H2O){n_molecules} cc-pVDZ, N = {mol.nao}: {best_time(mol) * 1e3:.3f} ms, "
              f"density fitting {best_fitting_time(mol) * 1e3:.3f} ms")


if __name__ == "__main__":
    main()
