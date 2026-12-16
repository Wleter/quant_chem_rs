"""Times PySCF's in-core J/K build on one thread, for comparison with the `in_core_jk` benchmark of
`qc_scf`.

The integrals are random numbers in the 8-fold packed layout, because the time depends only on the
number of functions.

Usage (from the repository root):
    uv run reference_scripts/jk_timing.py
"""

import timeit
from functools import partial

import numpy as np
import pyscf
from pyscf import lib
from pyscf.scf import hf

REPEATS = 20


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
            build = partial(hf.dot_eri_dm, eri, density, hermi=1, with_j=with_j, with_k=with_k)
            best = min(timeit.repeat(build, number=1, repeat=REPEATS))
            print(f"N = {n:3}  {name:2}  {best * 1e3:9.4f} ms")


if __name__ == "__main__":
    main()
