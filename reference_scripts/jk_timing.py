"""Times PySCF's J/K builds on one thread, for comparison with the `jk_builders` benchmark of `qc_jk`:
from the integrals in memory (`in_core_jk`) and from density-fitting vectors (`factorized_jk`).

The integrals (in the 8-fold packed layout) and vectors are random numbers, because the times depend
only on the numbers of functions `N`, vectors (`5 N`) and occupied orbitals (`N / 5`).

Usage (from the repository root):
    uv run reference_scripts/jk_timing.py
"""

import timeit
from collections.abc import Callable
from functools import partial

import numpy as np
import pyscf
from pyscf import df, gto, lib
from pyscf.df import df_jk
from pyscf.scf import hf

REPEATS = 20


def print_best(name: str, n: int, build: Callable[[], object]) -> None:
    best = min(timeit.repeat(build, number=1, repeat=REPEATS))
    print(f"N = {n:3}  {name:12}  {best * 1e3:9.4f} ms")


def main() -> None:
    lib.num_threads(1)
    rng = np.random.default_rng(2026)
    print(f"PySCF {pyscf.__version__}, {lib.num_threads()} thread, best of {REPEATS}")
    for n in (24, 50, 100):
        n_pairs = n * (n + 1) // 2
        eri = rng.random(n_pairs * (n_pairs + 1) // 2)
        density = rng.random((n, n))
        density += density.T
        for name, with_j, with_k in (("J", True, False), ("K", False, True), ("JK", True, True)):
            print_best(name, n, partial(hf.dot_eri_dm, eri, density, hermi=1, with_j=with_j, with_k=with_k))

        fitting = df.DF(gto.M(atom=[("H", (0.0, 0.0, 1.5 * i)) for i in range(n)], basis="sto-3g", spin=None, verbose=0))
        fitting._cderi = rng.random((5 * n, n_pairs))
        # With the orbitals attached, PySCF builds K from them instead of the density.
        orbitals, occupations = rng.random((n, n // 5)), np.ones(n // 5)
        occupied = lib.tag_array(orbitals @ orbitals.T, mo_coeff=orbitals, mo_occ=occupations)
        for name, with_j, with_k in (("J", True, False), ("K", False, True), ("JK", True, True)):
            print_best(f"{name} (fitted)", n, partial(df_jk.get_jk, fitting, occupied, 1, with_j, with_k))


if __name__ == "__main__":
    main()
