"""Reference energies for the `qc_hartree_fock` tests of `rhf`, from PySCF.

Systems, geometries in bohr:

- `H2_STO_3G`: H2 at R = 1.4, the example of Szabo and Ostlund, section 3.5.2.
- `HEH_STO_3G`: HeH+ at R = 1.4632 with the Slater exponents 2.0925 (He) and 1.24 (H), the example
  of Szabo and Ostlund, section 3.5.3. STO-3G in basis-set libraries has another exponent for He.
- `H2O_STO_3G`, `H2O_CC_PVDZ`, `H2O_CC_PVDZ_CARTESIAN`: water at the geometry of the Crawford
  group's programming project 3 (<https://github.com/CrawfordGroup/ProgrammingProjects>), with the
  basis data of the `qc_basis` test fixtures.
- `H2O_STRETCHED_STO_3G`: water with both bonds stretched to 3.28 bohr, where iterations without
  convergence acceleration oscillate.
- `N2_CC_PVDZ`, `CO_CC_PVDZ`: N2 at R = 2.074 and CO at R = 2.132 in cc-pVDZ, linear molecules with
  and without an inversion centre.
- `HNO_CC_PVDZ`: HNO near its equilibrium geometry (N–O 2.28, N–H 2.0 bohr, angle 108°) in cc-pVDZ, a
  planar molecule with no other symmetry.
- `N2_STRETCHED_GROUND`, `N2_STRETCHED_PI_G`: total energies of N2 at R = 4.0 in cc-pVDZ in two
  configurations, fixed by the electrons per irrep. Iterations that fill the lowest orbitals can end
  in either, depending on the guess.

Each system is printed with its total energy and orbital energies, and with the orbital energies of
the superposition-of-atomic-potentials (SAP) Hamiltonian that starts the iterations, from PySCF's
three-centre integrals with the data of `qc_scf` (`sap_helfem_large.json`; PySCF itself has only the
GRASP fits).

Linear molecules are solved with PySCF's linear point groups (`Dooh`, `Coov`), HNO with `Cs`, and
their orbital symmetries are printed in the notation of `qc_symmetry` without the x/y component: the
irrep `A1g` becomes `σg`, `E1u` (either component) `πu`, `E2` `δ`, `A'` `a′`. Components are left
out because PySCF and `qc_symmetry` may order the two orbitals of a pair differently. Water is
solved without symmetry: of its two mirror planes, PySCF's `Cs` need not pick the molecular plane
that `qc_symmetry` uses.

The published energy of water in STO-3G is checked with PySCF's own copy of the basis set. The
fixture has more digits in its contraction coefficients, which lowers the energy by 2.6e-8 hartree.

Usage (from the repository root):
    uv run reference_scripts/rhf.py > crates/qc_hartree_fock/src/rhf/reference_values.rs
"""

import json
import re
from pathlib import Path

import numpy as np
import pyscf
from ao_basis import FIXTURE as CC_PVDZ
from ao_basis import PyscfShell, pyscf_basis, read_basis
from one_electron_integrals import rust_floats
from pyscf import df, gto, scf, symm
from pyscf.scf import hf_symm

STO_3G = Path("crates/qc_basis/test_data/sto-3g_h_o.json")
CC_PVDZ_HCNO = Path("crates/qc_basis/test_data/cc-pvdz_h_c_n_o.json")
SAP = Path("crates/qc_scf/data/sap/sap_helfem_large.json")

# Lower-case Greek letters for Λ = 0, 1, 2, …, as in `qc_symmetry`.
LAMBDA_LETTERS = "σπδφγηι"

Atoms = list[tuple[str, tuple[float, float, float]]]

H2: Atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]
HEH: Atoms = [("He", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4632))]
H2O: Atoms = [
    ("O", (0.0, -0.143225816552, 0.0)),
    ("H", (1.638036840407, 1.136548822547, 0.0)),
    ("H", (-1.638036840407, 1.136548822547, 0.0)),
]
H2O_STRETCHED: Atoms = [("O", (0.0, 0.0, 0.0)), ("H", (2.6, 2.0, 0.0)), ("H", (-2.6, 2.0, 0.0))]
N2: Atoms = [("N", (0.0, 0.0, -1.037)), ("N", (0.0, 0.0, 1.037))]
CO: Atoms = [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 2.132))]
HNO: Atoms = [("N", (0.0, 0.0, 0.0)), ("O", (2.28, 0.0, 0.0)), ("H", (-0.618, 1.902, 0.0))]
N2_STRETCHED: Atoms = [("N", (0.0, 0.0, -2.0)), ("N", (0.0, 0.0, 2.0))]
# Electrons per irrep of `Dooh` of two closed-shell configurations of stretched N2.
N2_CONFIGURATIONS = [
    (
        "N2_STRETCHED_GROUND",
        "N2 at R = 4.0 in cc-pVDZ, ground configuration 1σg² 1σu² 2σg² 2σu² 1πu⁴ 3σg².",
        {"A1g": 6, "A1u": 4, "E1ux": 2, "E1uy": 2},
    ),
    (
        "N2_STRETCHED_PI_G",
        "N2 at R = 4.0 in cc-pVDZ, with the πu pair moved to πg: 1σg² 1σu² 2σg² 2σu² 3σg² 1πg⁴.",
        {"A1g": 6, "A1u": 4, "E1gx": 2, "E1gy": 2},
    ),
]
CRAWFORD_H2O_STO_3G = -74.942079928192

# Least-squares fit of three Gaussians to a 1s Slater function with exponent 1.
STO_3G_EXPONENTS = (2.227660584, 0.405771156, 0.109818)
STO_3G_COEFFICIENTS = (0.154328967, 0.535328142, 0.444634542)


def slater_1s(zeta: float) -> list[PyscfShell]:
    """Returns the STO-3G shell of a 1s Slater function with exponent `zeta`."""
    primitives = zip(STO_3G_EXPONENTS, STO_3G_COEFFICIENTS, strict=True)
    return [[0, *([exponent * zeta**2, coefficient] for exponent, coefficient in primitives)]]


def symmetry_label(irrep: str) -> str:
    """Returns the `qc_symmetry` label, without component, of an irrep of `Dooh`, `Coov` or `Cs`."""
    planar = {"A'": "a′", 'A"': "a″"}
    if irrep in planar:
        return planar[irrep]
    match = re.fullmatch(r"(A1|E(\d+))([gu]?)[xy]?", irrep)
    assert match is not None, f"unexpected irrep {irrep} (Σ⁻ has no functions of atom-centred shells)"
    lambda_ = 0 if match[1] == "A1" else int(match[2])
    return LAMBDA_LETTERS[lambda_] + match[3]


def solve(mol: gto.Mole, irrep_nelec: dict[str, int] | None = None) -> tuple[float, np.ndarray, list[str]]:
    """Returns the total RHF energy, the orbital energies and, if `mol` has a point group, the orbital
    symmetries of `mol`, tightly converged, with the electrons per irrep `irrep_nelec` if given."""
    mf = scf.RHF(mol)
    if irrep_nelec is not None:
        assert isinstance(mf, hf_symm.SymAdaptedRHF), "electrons per irrep need a point group"
        mf.irrep_nelec = irrep_nelec
    mf.conv_tol = 1e-11
    # The errors of the orbital energies are linear in the gradient.
    mf.conv_tol_grad = 1e-10
    energy = mf.kernel()
    assert mf.converged
    orbital_energies = mf.mo_energy
    assert isinstance(energy, float) and isinstance(orbital_energies, np.ndarray)
    labels: list[str] = []
    if mol.symmetry:
        irreps = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff)
        labels = [symmetry_label(str(irrep)) for irrep in irreps]
    return float(energy), orbital_energies, labels


def screening_charges(z: int, core_electrons: int) -> np.ndarray:
    """Returns the exponents and charges, as rows, that screen the nucleus `z` in the superposition of
    atomic potentials, without the tightest ones that sum to `-core_electrons`."""
    # One s shell `[0, [exponent, coefficient], ...]` per element.
    (shell,) = pyscf_basis(json.loads(SAP.read_text())["elements"][str(z)])
    charges = np.array(shell[1:])
    if core_electrons == 0:
        return charges
    charges = charges[np.argsort(-charges[:, 0])]
    remainders = core_electrons + np.cumsum(charges[:, 1])
    last = int(np.argmax(remainders <= 0.0))
    charges[last, 1] = remainders[last]
    return charges[last:]


def sap_hamiltonian(mol: gto.Mole) -> np.ndarray:
    """Returns the Hamiltonian of an electron of `mol` in the superposition of atomic potentials."""
    potentials: dict[str, np.ndarray] = {}
    screening = np.zeros((mol.nao, mol.nao))
    for atom in range(mol.natm):
        symbol = mol.atom_symbol(atom)
        core_electrons = mol.atom_nelec_core(atom)
        assert isinstance(core_electrons, (int, np.integer))
        potentials[symbol] = screening_charges(gto.charge(symbol), int(core_electrons))
        for exponent, coefficient in potentials[symbol]:
            unit_charge = gto.fakemol_for_charges(mol.atom_coords()[[atom]], exponent)
            # s functions are the same in both kinds, but `aux_e2` needs equal kinds.
            unit_charge.cart = mol.cart
            screening -= coefficient * df.incore.aux_e2(mol, unit_charge, "int3c2e")[:, :, 0]
    if not mol.cart:
        # PySCF's own function handles spherical functions only.
        assert np.allclose(screening, scf.hf.make_sap(mol, potentials), rtol=0, atol=1e-12)
    return scf.hf.get_hcore(mol) + screening


def sap_orbital_energies(mol: gto.Mole) -> np.ndarray:
    """Returns the orbital energies of `mol` in the superposition of atomic potentials."""
    energies, _ = scf.hf.eig(sap_hamiltonian(mol), scf.hf.get_ovlp(mol))
    assert isinstance(energies, np.ndarray)
    return energies


def print_energies(field: str, energies: np.ndarray) -> None:
    """Prints a list of orbital energies as a field of a reference system."""
    print(f"    {field}: &[")
    for start in range(0, len(energies), 5):
        print(f"        {rust_floats(energies[start:start + 5])},")
    print("    ],")


def check_published_energy() -> None:
    """Checks PySCF against the energy published for water in STO-3G."""
    energy, _, _ = solve(gto.M(atom=H2O, unit="Bohr", basis="sto-3g", verbose=0))
    assert abs(energy - CRAWFORD_H2O_STO_3G) < 1e-10, f"{energy} differs from the published value"


def print_system(
    name: str,
    description: str,
    atoms: Atoms,
    basis: dict[str, list[PyscfShell]],
    charge: int = 0,
    cart: bool = False,
    symmetry: str | None = None,
) -> None:
    """Prints one reference system, solved in the point group `symmetry` if given."""
    symbols = {symbol for symbol, _ in atoms}
    used_basis = {symbol: shells for symbol, shells in basis.items() if symbol in symbols}
    mol = gto.M(
        atom=atoms, unit="Bohr", basis=used_basis, charge=charge, cart=cart, symmetry=symmetry or False, verbose=0
    )
    if symmetry is not None:
        assert mol.groupname == symmetry, f"{name}: PySCF found {mol.groupname}"
    energy, orbital_energies, labels = solve(mol)
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: RhfReference = RhfReference {{")
    print("    atoms: &[")
    for symbol, position in atoms:
        print(f'        ("{symbol}", [{rust_floats(position)}]),')
    print("    ],")
    print(f"    charge: {charge},")
    print(f"    energy: {energy!r},")
    print_energies("orbital_energies", orbital_energies)
    print_energies("sap_orbital_energies", sap_orbital_energies(mol))
    quoted = ", ".join(f'"{label}"' for label in labels)
    print(f"    orbital_symmetries: &[{quoted}],")
    print("};")


def print_configurations(basis: dict[str, list[PyscfShell]]) -> None:
    """Prints the total energies of N2 stretched to R = 4.0 bohr in two fixed configurations."""
    used_basis = {"N": basis["N"]}
    mol = gto.M(atom=N2_STRETCHED, unit="Bohr", basis=used_basis, symmetry="Dooh", verbose=0)
    assert mol.groupname == "Dooh"
    for name, description, irrep_nelec in N2_CONFIGURATIONS:
        energy, _, labels = solve(mol, irrep_nelec)
        occupied = sorted(labels[: mol.nelectron // 2])
        print()
        print(f"/// {description} Occupied: {', '.join(occupied)}.")
        print(f"pub(super) const {name}: f64 = {energy!r};")


def main() -> None:
    check_published_energy()
    print("//! Total and orbital energies in hartree from PySCF, for the `rhf` tests.")
    print("//!")
    print(f"//! Generated by `reference_scripts/rhf.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! Geometries in bohr.")
    print()
    print("use super::tests::RhfReference;")
    sto_3g, cc_pvdz, cc_pvdz_hcno = read_basis(STO_3G), read_basis(CC_PVDZ), read_basis(CC_PVDZ_HCNO)
    print_system("H2_STO_3G", "H2 in STO-3G.", H2, sto_3g, symmetry="Dooh")
    heh_basis = {"He": slater_1s(2.0925), "H": slater_1s(1.24)}
    description = "HeH+ in STO-3G with Slater exponents 2.0925 and 1.24."
    print_system("HEH_STO_3G", description, HEH, heh_basis, charge=1, symmetry="Coov")
    print_system("H2O_STO_3G", "Water in STO-3G.", H2O, sto_3g)
    print_system("H2O_STRETCHED_STO_3G", "Water with stretched bonds in STO-3G.", H2O_STRETCHED, sto_3g)
    print_system("H2O_CC_PVDZ","Water in cc-pVDZ, spherical functions.", H2O, cc_pvdz)
    description = "Water in cc-pVDZ, Cartesian functions."
    print_system("H2O_CC_PVDZ_CARTESIAN", description, H2O, cc_pvdz, cart=True)
    print_system("N2_CC_PVDZ", "N2 in cc-pVDZ, spherical functions.", N2, cc_pvdz_hcno, symmetry="Dooh")
    print_system("CO_CC_PVDZ", "CO in cc-pVDZ, spherical functions.", CO, cc_pvdz_hcno, symmetry="Coov")
    print_system("HNO_CC_PVDZ", "HNO in cc-pVDZ, spherical functions.", HNO, cc_pvdz_hcno, symmetry="Cs")
    print_configurations(cc_pvdz_hcno)


if __name__ == "__main__":
    main()
