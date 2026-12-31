"""Reference interaction energies with the counterpoise correction for the `qc_calculation` tests, from PySCF.

The energy of the whole molecule minus those of its fragments, each in the basis functions of all atoms
(Boys and Bernardi, <https://doi.org/10.1080/00268977000101561>). Geometries in bohr, spherical functions,
all electrons correlated:

- He2 at R = 5.6 and He-H2, T-shaped with r = 1.4 and R = 6, in cc-pVDZ: RHF with MP2, CCSD and CCSD(T);
- linear He3 with 4 bohr between neighbours in cc-pVDZ, an outer atom and He2: RHF with CCSD(T);
- H-H2, linear with r = 1.4 and 4 bohr from H to the nearer H, in cc-pVDZ: UHF and ROHF with CCSD and
  CCSD(T), for ROHF also with the partially spin-restricted CCSD(T) of `rccsd.py`;
- triplet Li2 at R = 7.9 in cc-pVTZ: UHF with MP2;
- singlet Li2 at R = 5.05 in cc-pVTZ: RHF for the molecule and ROHF for the atoms;
- RbHe+ at R = 6 in def2-SVP with an effective core potential for Rb: RHF with MP2.

Usage (from the repository root):
    uv run reference_scripts/interaction.py > crates/qc_calculation/src/interaction/reference_values.rs
"""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyscf
from ao_basis import read_basis
from ccsd import solve_ccsd, triples_energy
from core_potential_integrals import read_core_potentials
from pyscf import cc, gto, mp, scf
from pyscf.scf import hf
from rccsd import solve as solve_projected
from rhf import Atoms
from uhf import CC_PVTZ_LI, converge

FIXTURES = Path("crates/qc_basis/test_data")


@dataclass
class Part:
    """The whole molecule or a fragment: the indices of its atoms, its charge and its multiplicity."""

    atoms: list[int]
    charge: int = 0
    multiplicity: int = 1


class Energies(NamedTuple):
    """The energies of a molecule in hartree."""

    hartree_fock: float
    correlation: float = 0.0
    """The correlation energy, 0 without one."""
    triples: float | None = None
    """The part of the correction (T) in `correlation`, for CCSD(T)."""


def interaction_energies(whole: Energies, fragments: list[Energies]) -> Energies:
    """Returns the energies of the `whole` molecule minus those of its `fragments`."""
    triples = whole.triples
    if triples is not None:
        triples -= sum(fragment.triples or 0.0 for fragment in fragments)
    return Energies(
        whole.hartree_fock - sum(fragment.hartree_fock for fragment in fragments),
        whole.correlation - sum(fragment.correlation for fragment in fragments),
        triples,
    )


def build(atoms: Atoms, basis_file: Path, part: Part) -> gto.Mole:
    """Returns `part` with the other `atoms` as ghost atoms, which have no effective core potential."""
    basis = read_basis(basis_file)
    potentials = read_core_potentials(basis_file)
    labels = [symbol if index in part.atoms else f"ghost-{symbol}" for index, (symbol, _) in enumerate(atoms)]
    real = {atoms[index][0] for index in part.atoms}
    return gto.M(
        atom=[(label, position) for label, (_, position) in zip(labels, atoms, strict=True)],
        unit="Bohr",
        basis={label: basis[label.removeprefix("ghost-")] for label in labels},
        ecp={symbol: potential for symbol, potential in potentials.items() if symbol in real},
        charge=part.charge,
        spin=part.multiplicity - 1,
        verbose=0,
    )


def energies(name: str, mol: gto.Mole, method: str, correlation: str | None) -> Energies:
    """Returns the energies of `mol`.

    `correlation` is `"mp2"`, `"ccsd"`, `"ccsd(t)"` or, with the partially spin-restricted CCSD for ROHF,
    `"rccsd(t)"`.
    """
    mf: hf.SCF = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[method](mol)
    hartree_fock = converge(name, mf)
    if correlation is None:
        return Energies(hartree_fock)
    if mol.nelectron == 1 and correlation != "mp2":
        # A single electron has no correlation, and PySCF can't compute its amplitudes.
        return Energies(hartree_fock, 0.0, None if correlation == "ccsd" else 0.0)
    if correlation == "ccsd":
        return Energies(hartree_fock, solve_ccsd(name, cc.CCSD(mf)))
    if correlation == "ccsd(t)":
        solver = cc.CCSD(mf)
        without_triples = solve_ccsd(name, solver)
        triples = triples_energy(name, mf, solver)
        return Energies(hartree_fock, without_triples + triples, triples)
    if correlation == "rccsd(t)":
        assert isinstance(mf, scf.rohf.ROHF), name
        solution = solve_projected(mf, np.asarray(mf.mo_coeff), 0, restricted=True)
        return Energies(hartree_fock, solution.energy + solution.triples, solution.triples)
    solver = mp.MP2(mf)
    solver.kernel()
    energy = solver.e_corr
    assert energy is not None
    return Energies(hartree_fock, float(energy))


def print_system(
    name: str,
    description: str,
    atoms: Atoms,
    basis_file: Path,
    parts: list[Part],
    method: str,
    correlation: str | None,
) -> None:
    """Prints the interaction energy of the `parts`: the whole molecule, then its fragments."""
    results = [energies(name, build(atoms, basis_file, part), method, correlation) for part in parts]
    whole, *fragments = results
    interaction = interaction_energies(whole, fragments)
    triples = "None" if interaction.triples is None else f"Some({interaction.triples!r})"
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: InteractionReference = InteractionReference {{")
    print(f"    hartree_fock: {interaction.hartree_fock!r},")
    print(f"    correlation: {interaction.correlation!r},")
    print(f"    triples: {triples},")
    print(f"    fragments: {[part.hartree_fock + part.correlation for part in fragments]!r},")
    print("};")


def main() -> None:
    print("//! Interaction energies and total energies of the two fragments in hartree from PySCF, for the tests of")
    print("//! `interaction`.")
    print("//!")
    print(f"//! Generated by `reference_scripts/interaction.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print()
    print("use super::tests::InteractionReference;")
    h_he = FIXTURES / "cc-pvdz_h_he.json"
    he2: Atoms = [("He", (0.0, 0.0, 0.0)), ("He", (0.0, 0.0, 5.6))]
    closed = [Part([0, 1]), Part([0]), Part([1])]
    for name, correlation in [("MP2", "mp2"), ("CCSD", "ccsd"), ("CCSD_T", "ccsd(t)")]:
        description = f"He2 at R = 5.6 bohr in cc-pVDZ, RHF and {correlation.upper()}."
        print_system(f"HE2_{name}", description, he2, h_he, closed, "rhf", correlation)
    he_h2: Atoms = [("He", (0.0, 0.0, 6.0)), ("H", (-0.7, 0.0, 0.0)), ("H", (0.7, 0.0, 0.0))]
    parts = [Part([0, 1, 2]), Part([0]), Part([1, 2])]
    for name, correlation in [("CCSD", "ccsd"), ("CCSD_T", "ccsd(t)")]:
        description = f"T-shaped He-H2 at r = 1.4 and R = 6 bohr in cc-pVDZ, RHF and {correlation.upper()}."
        print_system(f"HE_H2_{name}", description, he_h2, h_he, parts, "rhf", correlation)
    he3: Atoms = [("He", (0.0, 0.0, z)) for z in (0.0, 4.0, 8.0)]
    description = "Linear He3 with 4 bohr between neighbours in cc-pVDZ, an outer atom and He2, RHF and CCSD(T)."
    print_system("HE3_CCSD_T", description, he3, h_he, parts, "rhf", "ccsd(t)")
    h_h2: Atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 4.0)), ("H", (0.0, 0.0, 5.4))]
    parts = [Part([0, 1, 2], multiplicity=2), Part([0], multiplicity=2), Part([1, 2])]
    for method in ["uhf", "rohf"]:
        for name, correlation in [("CCSD", "ccsd"), ("CCSD_T", "ccsd(t)")]:
            description = f"Linear H-H2 at 4 and 5.4 bohr in cc-pVDZ, {method.upper()} and {correlation.upper()}."
            print_system(f"H_H2_{method.upper()}_{name}", description, h_h2, h_he, parts, method, correlation)
    description = "Linear H-H2 at 4 and 5.4 bohr in cc-pVDZ, ROHF and RCCSD(T)."
    print_system("H_H2_RCCSD_T", description, h_h2, h_he, parts, "rohf", "rccsd(t)")
    li2: Atoms = [("Li", (0.0, 0.0, 0.0)), ("Li", (0.0, 0.0, 7.9))]
    doublets = [Part([0], multiplicity=2), Part([1], multiplicity=2)]
    description = "Triplet Li2 at R = 7.9 bohr in cc-pVTZ, UHF and MP2."
    print_system("LI2_TRIPLET_MP2", description, li2, CC_PVTZ_LI, [Part([0, 1], multiplicity=3), *doublets], "uhf", "mp2")
    li2 = [("Li", (0.0, 0.0, 0.0)), ("Li", (0.0, 0.0, 5.05))]
    description = "Singlet Li2 at R = 5.05 bohr in cc-pVTZ, RHF, and ROHF for the atoms."
    print_system("LI2_SINGLET", description, li2, CC_PVTZ_LI, [Part([0, 1]), *doublets], "rohf", None)
    rbhe: Atoms = [("Rb", (0.0, 0.0, 0.0)), ("He", (0.0, 0.0, 6.0))]
    parts = [Part([0, 1], charge=1), Part([0], charge=1), Part([1])]
    description = "RbHe+ at R = 6 bohr in def2-SVP, RHF and MP2."
    print_system("RBHE_CATION_MP2", description, rbhe, FIXTURES / "def2-svp_he_rb.json", parts, "rhf", "mp2")


if __name__ == "__main__":
    main()
