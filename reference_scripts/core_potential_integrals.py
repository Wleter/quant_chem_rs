"""Reference matrices of the semi-local and local parts of effective core potentials (ECPs), for the
tests of `qc_core_potential`.

Matrices of semi-local parts are computed by brute force: on spheres around the ECP, the functions
(evaluated by PySCF) are projected on spherical harmonics with a Gauss-Legendre rule in cos(theta)
and equidistant phi, and the radial integral uses many Gauss-Legendre panels. This shares no formulas
with `qc_core_potential`, which integrates over the angles analytically. Those of local parts are done analytically with mpmath, see
`exact_integrals.py`. PySCF's own integrals, which are a quadrature for both parts, must agree.

Printed, geometry in bohr:

- `SHELLS`, `POTENTIAL`: hand-made shells s to g on three centres, the ECP at the first of them, with
  all powers of r from -2 to 2 and semi-local parts up to g;
- `SPHERICAL`, `CARTESIAN`: its matrices over both kinds of functions, Cartesian ones in the axial
  normalisation (see `one_electron_integrals.py`);
- `HYDROGEN_IODIDE`: the matrix of HI in def2-SVP, H at the origin and I at z = 3.04;
- `TIGHT`: elements between s functions with exponents up to 1e6, beside a potential with one term
  for each l. For these the integral over the angles is a Bessel function, and the radial integral is
  done by mpmath with 30 digits;
- `LOCAL_POTENTIAL`, `LOCAL_SPHERICAL`, `LOCAL_CARTESIAN`, `LOCAL_HYDROGEN_IODIDE`: terms of a local
  part at the first centre of `SHELLS`, from diffuse to tight, their matrices over these shells, and
  the matrix of the local part of HI;
- `SINGULAR_POTENTIAL`, `SINGULAR_SPHERICAL`, `SINGULAR_CARTESIAN`: the same with terms that contain
  1/r and 1/r^2.

Usage (from the repository root):
    uv run reference_scripts/core_potential_integrals.py > crates/qc_core_potential/tests/matrices/reference_values.rs
"""

import json
from collections.abc import Sequence
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any

import numpy as np
import pyscf
from ao_basis import pyscf_basis
from exact_integrals import gaussian_potential
from mpmath import mp, mpf
from one_electron_integrals import contracted_shells, exact_functions, rust_floats, to_axial_normalisation
from pyscf import gto
from pyscf.data.elements import ELEMENTS
from pyscf.gto import ecp
from scipy.special import sph_harm_y

ATOMS = "Ne 0.1 -0.2 0.3; Ar 1.1 0.7 -0.9; O -0.8 0.5 1.2"
BASIS = {
    "Ne": [[0, (60.0, 0.2), (2.5, 0.7)], [1, (3.0, 0.4), (0.5, 0.8)], [2, (1.7, 0.6), (0.45, 0.5)]],
    "Ar": [[0, (6.0, 0.3), (0.8, 0.6)], [1, (0.9, 0.4), (0.3, 0.7)], [4, (1.3, 0.5), (0.6, 0.5)]],
    "O": [[0, (1.2, 0.55), (0.35, 0.6)], [2, (2.1, 0.3), (0.7, 0.5)], [3, (1.1, 0.5), (0.4, 0.65)]],
}
# (l, power of r, exponent, coefficient) of each term.
type Term = tuple[int, int, float, float]
POTENTIAL: list[Term] = [
    (0, -2, 1.3, 0.8),
    (0, 0, 4.0, 25.0),
    (0, 0, 0.9, -3.0),
    (1, -1, 2.2, 6.0),
    (1, 0, 0.7, 1.5),
    (2, 0, 1.1, -4.0),
    (2, 2, 0.8, 2.0),
    (3, 1, 0.6, 1.2),
    (4, 0, 0.5, -0.9),
]
# (power of r, exponent, coefficient) of each term.
type LocalTerm = tuple[int, float, float]
LOCAL_POTENTIAL: list[LocalTerm] = [(0, 0.05, -0.7), (0, 1.1, -4.0), (0, 150.0, 60.0)]
SINGULAR_POTENTIAL: list[LocalTerm] = [
    (-2, 0.05, 0.3),
    (-2, 1.4, -0.8),
    (-2, 200.0, 0.9),
    (-1, 0.08, -0.5),
    (-1, 0.9, 2.5),
    (-1, 60.0, -9.0),
]
TIGHT_POTENTIAL: list[Term] = [(0, 0, 0.9, 30.0), (1, -1, 0.6, -5.0), (2, 2, 0.8, 2.0)]
# Exponent and centre of the s functions, relative to the potential.
TIGHT_FUNCTIONS = [
    (0.2, (0.0, 0.0, 0.0)),
    (1e5, (0.0, 0.0, 0.0)),
    (0.3, (0.6, 1.2, -1.2)),
    (1e3, (1.2, 0.0, 1.6)),
    (1e5, (1.2, 0.0, 1.6)),
    (1e6, (1.2, 0.0, 1.6)),
]

HI_BASIS = Path("crates/qc_basis/test_data/def2-svp_h_i.json")
# Agreement demanded of PySCF, which stops its quadrature at about this error.
PYSCF_TOLERANCE = 1e-9


def pyscf_ecp(terms: list[Term], local_terms: list[LocalTerm], core_electrons: int = 2) -> list[Any]:
    """Returns a potential of semi-local `terms` and `local_terms` in PySCF's format."""
    local: list[list[list[float]]] = [[] for _ in range(7)]
    for power, exponent, coefficient in local_terms:
        local[power + 2].append([exponent, coefficient])
    parts: list[Any] = [[-1, local]]
    for l in range(max(term[0] for term in terms) + 1):
        powers: list[list[list[float]]] = [[] for _ in range(7)]
        for _, power, exponent, coefficient in (term for term in terms if term[0] == l):
            powers[power + 2].append([exponent, coefficient])
        parts.append([l, powers])
    return [core_electrons, parts]


def bse_terms(element: dict[str, Any]) -> tuple[list[Term], list[LocalTerm]]:
    """Returns the semi-local and the local terms of an element of a BSE JSON file."""
    potentials = element["ecp_potentials"]
    l_local = max(potential["angular_momentum"][0] for potential in potentials)
    terms = [
        (potential["angular_momentum"][0], n - 2, float(exponent), float(coefficient))
        for potential in potentials
        for n, exponent, coefficient in zip(
            potential["r_exponents"], potential["gaussian_exponents"], potential["coefficients"][0], strict=True
        )
    ]
    return [term for term in terms if term[0] < l_local], [term[1:] for term in terms if term[0] == l_local]


def read_core_potentials(path: Path) -> dict[str, list[Any]]:
    """Returns the ECPs in the BSE JSON file at `path` in PySCF's format, by element symbol."""
    elements = json.loads(path.read_text())["elements"]
    return {
        str(ELEMENTS[int(z)]): pyscf_ecp(*bse_terms(element), core_electrons=element["ecp_electrons"])
        for z, element in elements.items()
        if "ecp_potentials" in element
    }


def panels(edges: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns nodes and weights of Gauss-Legendre rules between the `edges`."""
    x, w = np.polynomial.legendre.leggauss(order)
    half = 0.5 * np.diff(edges)[:, None]
    return (edges[:-1, None] + half * (1.0 + x)).ravel(), (half * w).ravel()


def brute_force(mol: gto.Mole, atom: int, terms: list[Term], n_theta: int) -> np.ndarray:
    """Returns the matrix of the semi-local `terms` around `atom`."""
    cos, weight = np.polynomial.legendre.leggauss(n_theta)
    phi = np.arange(2 * n_theta) * np.pi / n_theta
    theta = np.repeat(np.arccos(cos), len(phi))
    phi, weight = np.tile(phi, n_theta), np.repeat(weight, len(phi)) * np.pi / n_theta
    directions = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]).T
    # Complex harmonics serve as well as real ones, since each l is summed over m.
    n_l = max(term[0] for term in terms) + 1
    harmonics = [np.array([sph_harm_y(l, m, theta, phi) for m in range(-l, l + 1)]).conj() * weight for l in range(n_l)]

    # Panels become shorter towards the potential, for its tight functions.
    edges = np.concatenate([[0.0], np.geomspace(1e-3, 0.5, 12), np.arange(0.75, 12.1, 0.25)])
    matrix = np.zeros((mol.nao, mol.nao))
    for r, w in zip(*panels(edges, 12), strict=True):
        functions = mol.eval_gto("GTOval", mol.atom_coord(atom) + r * directions)
        for l in range(n_l):
            u = sum(c * r ** (power + 2) * np.exp(-a * r * r) for k, power, a, c in terms if k == l)
            projections = harmonics[l] @ functions
            matrix += w * u * (projections.conj().T @ projections).real
    return matrix


def checked_matrix(mol: gto.Mole, atom: int, terms: list[Term], n_theta: int) -> np.ndarray:
    """Returns the brute-force matrix after comparison with a coarser grid and with PySCF."""
    matrix = brute_force(mol, atom, terms, n_theta)
    coarse = brute_force(mol, atom, terms, 3 * n_theta // 4)
    # Rounding errors are relative to the largest elements.
    difference = np.abs(matrix - coarse).max() / max(1.0, np.abs(matrix).max())
    assert difference < 2e-14, f"the grids differ by {difference}"
    from_pyscf = np.block([
        [ecp.type2_by_shell(mol, (i, j), cart=bool(mol.cart)) for j in range(mol.nbas)] for i in range(mol.nbas)
    ])
    error = np.abs(matrix - from_pyscf).max()
    assert error < PYSCF_TOLERANCE, f"PySCF differs by {error}"
    return to_axial_normalisation(mol, matrix)


def local_matrix(mol: gto.Mole, atom: int, terms: list[LocalTerm]) -> np.ndarray:
    """Returns the matrix of the local `terms` around `atom`, after comparison with PySCF."""
    functions = exact_functions(mol)
    center = [float(x) for x in mol.atom_coord(atom)]
    matrix = np.zeros((mol.nao, mol.nao))
    for i, a in enumerate(functions):
        for j, b in enumerate(functions[: i + 1]):
            matrix[i, j] = matrix[j, i] = float(gaussian_potential(a, b, terms, center))
    from_pyscf = np.block([
        [ecp.type1_by_shell(mol, (i, j), cart=bool(mol.cart)) for j in range(mol.nbas)] for i in range(mol.nbas)
    ])
    error = np.abs(matrix - to_axial_normalisation(mol, from_pyscf)).max()
    assert error < PYSCF_TOLERANCE, f"PySCF differs by {error}"
    return matrix


def tight_element(a: tuple[float, Any], b: tuple[float, Any]) -> float:
    """Returns the element of `TIGHT_POTENTIAL` between two normalised s functions."""
    mp.dps = 30
    exponents = [mpf(f[0]) for f in (a, b)]
    centers = [[mpf(repr(x)) for x in f[1]] for f in (a, b)]
    distances = [mpf(mp.sqrt(sum(x * x for x in center))) for center in centers]
    dot = sum(x * y for x, y in zip(*centers, strict=True))
    cosine = dot / (distances[0] * distances[1]) if all(distances) else mpf(1)
    legendre = (mpf(1), cosine, (3 * cosine**2 - 1) / 2)

    def scaled_bessel(l: int, x: mpf) -> mpf:
        # The power series, below 40, and the polynomial in 1/x that remains when exp(-2x) vanishes.
        if x < 40:
            term, total, j = x**l / mp.fprod(range(1, 2 * l + 2, 2)), mpf(0), 0
            while j <= x or term > total * mpf(10) ** -32:
                total += term
                j += 1
                term *= x * x / (2 * j * (2 * (l + j) + 1))
            return total * mp.exp(-x)
        y = 1 / (2 * x)
        return y * (mpf(1), 1 - 2 * y, 1 - 6 * y + 12 * y * y)[l]

    def integrand(r: mpf) -> mpf:
        total = mpf(0)
        for l, power, exponent, coefficient in TIGHT_POTENTIAL:
            value = mpf(repr(coefficient)) * r ** (power + 2) * mp.exp(-mpf(repr(exponent)) * r * r)
            for alpha, d in zip(exponents, distances, strict=True):
                value *= mp.exp(-alpha * (r - d) ** 2) * scaled_bessel(l, 2 * alpha * r * d)
            total += (2 * l + 1) * legendre[l] * value
        return total

    # Panels around the distance of each function, from its width upwards.
    points: set[mpf] = {mpf(0), mpf(9)}
    for alpha, d in zip(exponents, distances, strict=True):
        width = mpf(1 / mp.sqrt(alpha))
        points |= {d} | {d + s * 2**k * width for s in (-1, 1) for k in range(8)}
    norm = mp.fprod((2 * alpha / mp.pi) ** (mpf(3) / 4) for alpha in exponents)
    return float(4 * mp.pi * norm * mp.quad(integrand, sorted(p for p in points if 0 <= p <= 9)))


def print_matrix(name: str, description: str, matrix: np.ndarray) -> None:
    print()
    print(f"/// {description}")
    print(f"pub const {name}: &[f64] = &[")
    for row in matrix:
        print(f"    {rust_floats(row)},")
    print("];")


def print_terms(name: str, terms: Sequence[Term | LocalTerm], type_name: str = "TermData") -> None:
    print()
    print(f"pub const {name}: &[{type_name}] = &[")
    for term in terms:
        print(f"    {term},")
    print("];")


def main() -> None:
    print("//! Matrices of effective core potentials, for the tests.")
    print("//!")
    print(f"//! Generated by `reference_scripts/core_potential_integrals.py` (PySCF {pyscf.__version__}).")
    print("//! Do not edit by hand. Geometry in bohr, matrices row-major in PySCF's AO order.")
    print()
    print("/// Centre, `l`, exponents and coefficients.")
    print("pub type ShellData = ([f64; 3], usize, [f64; 2], [f64; 2]);")
    print()
    print("/// `l`, power of the distance, exponent and coefficient.")
    print("pub type TermData = (usize, i32, f64, f64);")
    print()
    print("/// Power of the distance, exponent and coefficient.")
    print("pub type LocalTermData = (i32, f64, f64);")
    print()
    ne_ecp = pyscf_ecp(POTENTIAL, LOCAL_POTENTIAL)
    molecules = [
        gto.M(atom=ATOMS, unit="Bohr", basis=BASIS, ecp={"Ne": ne_ecp}, cart=cart, spin=None, verbose=0)
        for cart in (False, True)
    ]
    print("/// Shells s to g on three centres, the first of which is that of the potential.")
    print("pub const SHELLS: &[ShellData] = &[")
    for center, l, exponents, coefficients in contracted_shells(molecules[0]):
        print(f"    ([{rust_floats(center)}], {l}, [{rust_floats(exponents)}], [{rust_floats(coefficients)}]),")
    print("];")
    print_terms("POTENTIAL", POTENTIAL)
    for name, mol in zip(("SPHERICAL", "CARTESIAN"), molecules, strict=True):
        print_matrix(name, f"The matrix over {name.lower()} functions.", checked_matrix(mol, 0, POTENTIAL, 48))

    elements = json.loads(HI_BASIS.read_text())["elements"]
    terms, local_terms = bse_terms(elements["53"])
    hi = gto.M(
        atom="H 0 0 0; I 0 0 3.04",
        unit="Bohr",
        basis={"H": pyscf_basis(elements["1"]), "I": pyscf_basis(elements["53"])},
        ecp={"I": pyscf_ecp(terms, local_terms)},
        verbose=0,
    )
    print_matrix("HYDROGEN_IODIDE", "The matrix of HI in def2-SVP.", checked_matrix(hi, 1, terms, 64))

    print_terms("TIGHT_POTENTIAL", TIGHT_POTENTIAL)
    print()
    print("/// Exponents and centres of s functions relative to the potential.")
    print(f"pub const TIGHT_FUNCTIONS: [(f64, [f64; 3]); {len(TIGHT_FUNCTIONS)}] = [")
    for exponent, center in TIGHT_FUNCTIONS:
        print(f"    ({exponent!r}, [{rust_floats(center)}]),")
    print("];")
    pairs = list(combinations_with_replacement(range(len(TIGHT_FUNCTIONS)), 2))
    print()
    print("/// Indices of two of these functions and their element.")
    print(f"pub const TIGHT: [(usize, usize, f64); {len(pairs)}] = [")
    for i, j in pairs:
        print(f"    ({i}, {j}, {tight_element(TIGHT_FUNCTIONS[i], TIGHT_FUNCTIONS[j])!r}),")
    print("];")

    print_terms("LOCAL_POTENTIAL", LOCAL_POTENTIAL, "LocalTermData")
    for name, mol in zip(("SPHERICAL", "CARTESIAN"), molecules, strict=True):
        description = f"The matrix of the local part over {name.lower()} functions."
        print_matrix(f"LOCAL_{name}", description, local_matrix(mol, 0, LOCAL_POTENTIAL))
    print_matrix("LOCAL_HYDROGEN_IODIDE", "The matrix of the local part of HI.", local_matrix(hi, 1, local_terms))

    print_terms("SINGULAR_POTENTIAL", SINGULAR_POTENTIAL, "LocalTermData")
    for name, cart in (("SPHERICAL", False), ("CARTESIAN", True)):
        ne_ecp = pyscf_ecp(POTENTIAL, SINGULAR_POTENTIAL)
        mol = gto.M(atom=ATOMS, unit="Bohr", basis=BASIS, ecp={"Ne": ne_ecp}, cart=cart, spin=None, verbose=0)
        description = f"The matrix of the singular local part over {name.lower()} functions."
        print_matrix(f"SINGULAR_{name}", description, local_matrix(mol, 0, SINGULAR_POTENTIAL))


if __name__ == "__main__":
    main()
