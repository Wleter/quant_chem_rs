"""Reference one-electron matrices (overlap, kinetic energy, attraction to point charges) for
`qc_integral` tests: overlap and kinetic energy from PySCF, the attraction from mpmath.

Systems, geometries in bohr:

- `H2O_STO3G`: water in STO-3G (PySCF's basis data), s and p shells only, Cartesian. Point
  charges: the nuclei.
- `HIGH_L`: two centres with hand-made two-primitive shells, s, p, d, f, g on centre A and p, f
  on centre B, Cartesian (`cart=True`). Covers every angular-momentum pair up to (g, f) on two
  centres and up to (g, g) on one centre. Point charges: the nuclei (Ne, Ar) and one negative
  charge away from both centres.
- `HIGH_L_SPHERICAL`: the same with spherical functions (`cart=False`).

The potential matrix is `V = -sum_C Z_C <1/|r - C|>`. PySCF's has errors up to 2.3e-13 here, more
than those of `qc_integral`, so the printed values are computed with mpmath (`exact_integrals.py`)
and rounded to f64. They are checked against PySCF's (`int1e_nuc` for the nuclei plus
`-Z int1e_rinv`, with the `rinv` origin at the charge, for each extra charge), which confirms
order, signs and normalisation.

Shells are printed with the contraction coefficients as given in the basis data (for
normalised primitives, before any contraction renormalisation), in PySCF's AO order.

Normalisation: `qc_integral` normalises every Cartesian component so that `x^l, y^l, z^l` have
unit norm (roadmap D4). libcint does this for s and p, but for `l >= 2` it only normalises the
radial part, so its `x^l` has norm `4 pi / (2l + 1)`. PySCF's Cartesian matrices are
converted to the `qc_integral` convention by multiplying each `l >= 2` row and column by
`sqrt((2l + 1) / (4 pi))`. Spherical functions are unit-normalised in both codes and are not
converted.

Usage (from the repository root):
    uv run reference_scripts/one_electron_integrals.py \
        > crates/qc_integral/src/one_electron/reference_values.rs
"""

from collections.abc import Iterator

import exact_integrals
import mpmath
import numpy as np
import pyscf
from pyscf import gto

H2O_ATOMS = "O 0.0 0.0 0.2217; H 0.0 1.4309 -0.8867; H 0.0 -1.4309 -0.8867"

A_EXPONENTS = [1.7, 0.45]
A_COEFFICIENTS = [0.6, 0.5]
B_EXPONENTS = [0.9, 0.3]
B_COEFFICIENTS = [0.4, 0.7]
HIGH_L_ATOMS = "Ne 0.1 -0.2 0.3; Ar 1.1 0.7 -0.9"
HIGH_L_BASIS = {
    "Ne": [[l, *zip(A_EXPONENTS, A_COEFFICIENTS)] for l in range(5)],
    "Ar": [[l, *zip(B_EXPONENTS, B_COEFFICIENTS)] for l in (1, 3)],
}
# (charge, position in bohr) in addition to the nuclei.
HIGH_L_EXTRA_CHARGES = [(-0.7, (0.5, -1.2, 0.8))]


def axial_scale(mol: gto.Mole, shell: int) -> np.ndarray:
    """Factors converting the Cartesian functions of `shell` from libcint's normalisation to the
    axial one of `qc_integral` (all 1 for spherical shells and for l < 2)."""
    l = mol.bas_angular(shell)
    factor = np.sqrt((2 * l + 1) / (4 * np.pi)) if mol.cart and l >= 2 else 1.0
    n_functions = (l + 1) * (l + 2) // 2 if mol.cart else 2 * l + 1
    return np.full(n_functions * mol.bas_nctr(shell), factor)


def to_axial_normalisation(mol: gto.Mole, matrix: np.ndarray) -> np.ndarray:
    if not mol.cart:
        return matrix
    scale = np.concatenate([axial_scale(mol, shell) for shell in range(mol.nbas)])
    return matrix * scale[:, None] * scale[None, :]


def rust_floats(values) -> str:
    return ", ".join(f"{float(v)!r}" for v in values)


def potential(mol: gto.Mole, extra_charges) -> np.ndarray:
    matrix = mol.intor("int1e_nuc")
    for charge, position in extra_charges:
        with mol.with_rinv_origin(position):
            matrix = matrix - charge * mol.intor("int1e_rinv")
    return matrix


def print_matrix(field: str, matrix: np.ndarray) -> None:
    print(f"    {field}: &[")
    for row in matrix:
        for i in range(0, len(row), 6):
            print(f"        {rust_floats(row[i:i + 6])},")
    print("    ],")


def contracted_shells(mol: gto.Mole) -> Iterator[tuple[list[float], int, list[float], list[float]]]:
    """Yields `(center, l, exponents, coefficients)` for each contracted function of `mol`, in
    PySCF's AO order, with the coefficients for normalised primitives.

    A general contraction (one PySCF shell with several coefficient columns) gives one entry per
    column, in column order. PySCF orders the functions of such a shell column by column, so the
    AO order is unchanged.
    """
    shell = 0
    for atom in range(mol.natm):
        # `_basis` holds the coefficients as given, before PySCF's renormalisation. PySCF orders
        # an atom's shells by `l`, keeping the given order within equal `l` (stable sort).
        for l, *primitives in sorted(mol._basis[mol.atom_symbol(atom)], key=lambda entry: entry[0]):
            n_columns = len(primitives[0]) - 1
            assert mol.bas_atom(shell) == atom and mol.bas_angular(shell) == l
            assert mol.bas_nctr(shell) == n_columns and all(len(p) == n_columns + 1 for p in primitives)
            center = [float(x) for x in mol.atom_coord(atom)]
            exponents = [float(p[0]) for p in primitives]
            for column in range(1, n_columns + 1):
                yield center, l, exponents, [float(p[column]) for p in primitives]
            shell += 1
    assert shell == mol.nbas


def print_shells(mol: gto.Mole) -> None:
    """Prints the `shells` field of a Rust test system: one `ShellData` per contracted function
    of `mol`."""
    print("    shells: &[")
    kind = "ShellKind::Cartesian" if mol.cart else "ShellKind::Spherical"
    for center, l, exponents, coefficients in contracted_shells(mol):
        print(f"        ShellData {{ center: [{rust_floats(center)}], l: {l}, kind: {kind}, "
              f"exponents: &[{rust_floats(exponents)}], coefficients: &[{rust_floats(coefficients)}] }},")
    print("    ],")


def exact_functions(mol: gto.Mole) -> list[exact_integrals.Function]:
    """The basis functions of `mol` for `exact_integrals`, in PySCF's AO order."""
    functions = [
        function
        for shell in contracted_shells(mol)
        for function in exact_integrals.functions(exact_integrals.make_shell(*shell), mol.cart)
    ]
    assert len(functions) == mol.nao
    return functions


def exact_potential(mol: gto.Mole, charges) -> np.ndarray:
    """The potential matrix of all `charges` (pairs of charge and position), computed with mpmath
    and rounded to f64."""
    functions = exact_functions(mol)
    matrix = np.zeros((mol.nao, mol.nao))
    for i, a in enumerate(functions):
        for j, b in enumerate(functions[: i + 1]):
            matrix[i, j] = matrix[j, i] = float(exact_integrals.potential(a, b, charges))
    return matrix


def print_system(name: str, description: str, mol: gto.Mole, extra_charges=()) -> None:
    print(f"/// {description}")
    print(f"pub(super) const {name}: System = System {{")
    print_shells(mol)
    print("    charges: &[")
    nuclei = [(float(mol.atom_charge(a)), [float(x) for x in mol.atom_coord(a)]) for a in range(mol.natm)]
    charges = nuclei + list(extra_charges)
    for charge, position in charges:
        print(f"        PointCharge {{ charge: {float(charge)!r}, position: [{rust_floats(position)}] }},")
    print("    ],")
    print_matrix("overlap", to_axial_normalisation(mol, mol.intor("int1e_ovlp")))
    print_matrix("kinetic", to_axial_normalisation(mol, mol.intor("int1e_kin")))
    attraction = exact_potential(mol, charges)
    pyscf_attraction = to_axial_normalisation(mol, potential(mol, extra_charges))
    assert np.allclose(attraction, pyscf_attraction, rtol=0, atol=1e-12), "mpmath and PySCF disagree"
    print_matrix("nuclear_attraction", attraction)
    print("};")
    print()


def main() -> None:
    print("//! One-electron matrices for the one-electron integral tests: overlap and kinetic energy from")
    print("//! PySCF, nuclear attraction from mpmath at 40 digits, rounded to `f64`.")
    print("//!")
    print(f"//! Generated by `reference_scripts/one_electron_integrals.py` (PySCF {pyscf.__version__}, mpmath")
    print(f"//! {mpmath.__version__}). Do not edit by hand. Geometries in bohr, matrices row-major in PySCF's AO")
    print("//! order, Cartesian ones in the axial `x^l` normalisation of `qc_integral`.")
    print()
    print("use qc_shell::ShellKind;")
    print()
    print("use crate::PointCharge;")
    print("use crate::test_utils::{ShellData, System};")
    print()
    h2o = gto.M(atom=H2O_ATOMS, unit="Bohr", basis="sto-3g", cart=True, verbose=0)
    print_system("H2O_STO3G", "Water in STO-3G (s and p shells only), charges at the nuclei.", h2o)
    for name, cart in (("HIGH_L", True), ("HIGH_L_SPHERICAL", False)):
        kind = "Cartesian" if cart else "Spherical"
        high_l = gto.M(atom=HIGH_L_ATOMS, unit="Bohr", basis=HIGH_L_BASIS, cart=cart, spin=None, verbose=0)
        print_system(
            name,
            f"{kind} shells s, p, d, f, g on one centre and p, f on another, charges at the nuclei and one more.",
            high_l,
            HIGH_L_EXTRA_CHARGES,
        )


if __name__ == "__main__":
    main()
