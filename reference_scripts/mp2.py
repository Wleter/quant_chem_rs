"""Reference energies for the `qc_mp2` tests (`tests/energies`), from PySCF.

Geometries in bohr, spherical functions, all electrons correlated:

- `H2O_STO_3G`, `H2O_CC_PVDZ`: RHF-MP2 of water at the geometry of `rhf.py`, with the basis data of
  the `qc_basis` test fixtures.
- `LI_CC_PVTZ`, `CH2_CC_PVDZ`, `O2_CC_PVDZ`, `OH_CC_PVDZ`: UHF-MP2 of the systems of `uhf.py`.
- `H2O_FITTED`, `OH_FITTED`: the same calculations of water and OH in cc-pVDZ with integrals fitted in
  def2-universal-JKFIT, from the `qc_basis` test fixture, for Hartree–Fock and MP2.

- `FROZEN_...`: calculations with a frozen core. The core is spanned by the lowest orbitals of the free
  atoms in spherically averaged Hartree-Fock theory (`free_atom.py`). It is separated from the other
  occupied orbitals in two ways: by freezing the canonical orbitals with the largest weights in the core,
  for which PySCF's frozen-core MP2 gives the same energy, or by rotating the occupied orbitals. The second
  way is computed here from the textbook formulas, with integrals from PySCF. RbHe+ at R = 4.0 bohr mixes
  core and valence orbitals, so the first way is left out.
- `ROHF_...`: MP2 of the open shells with ROHF, by the method of Knowles et al. (Chem. Phys. Lett. 186, 130
  (1991)) with semi-canonical orbitals and single excitations: PySCF's `ROMP2` with all electrons, which also checks
  the textbook formulas used here with a frozen core. The core is taken out of the closed orbitals of ROHF, so it is
  the same for both spins. The orbitals of the 1s shells of C and O are frozen. `ROHF_OH_FITTED` has fitted integrals
  and no frozen core.

Each system is printed with its Hartree–Fock energy and the contributions of electron pairs with
equal and with opposite spins to the correlation energy.

The published MP2 energy of water in STO-3G, from the Crawford group's programming project 4
(<https://github.com/CrawfordGroup/ProgrammingProjects>), is checked with PySCF's own copy of the
basis set, because the fixture has more digits in its contraction coefficients (see `rhf.py`).

Usage (from the repository root):
    uv run reference_scripts/mp2.py > crates/qc_mp2/tests/energies/reference_values.rs
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyscf
from ao_basis import FIXTURE as CC_PVDZ
from ao_basis import read_basis
from compressed_integrals import JKFIT
from core_potential_integrals import read_core_potentials
from free_atom import solve_atom
from pyscf import ao2mo, df, gto, mp, scf
from pyscf.mp.romp2 import ROMP2
from pyscf.scf import hf
from rhf import CC_PVDZ_HCNO, H2O, N2, STO_3G, Atoms
from uhf import CC_PVTZ_LI, CH2, O2, OH, ORIGIN, build_molecule, converge, print_atoms

FIXTURES = Path("crates/qc_basis/test_data")
CRAWFORD_H2O_STO_3G_MP2 = -0.049149636120


def correlation_energy(name: str, mf: hf.SCF) -> tuple[float, float, float]:
    """Returns the total Hartree–Fock energy of `mf` and the same-spin and opposite-spin parts of its MP2
    correlation energy."""
    energy = converge(name, mf)
    mp2 = mp.MP2(mf)
    mp2.kernel()
    same_spin, opposite_spin, total = mp2.e_corr_ss, mp2.e_corr_os, mp2.e_corr
    assert same_spin is not None and opposite_spin is not None and total is not None
    assert abs(same_spin + opposite_spin - total) < 1e-12
    return energy, float(same_spin), float(opposite_spin)


def print_system(name: str, description: str, mf: hf.SCF, atoms: Atoms) -> None:
    """Prints one reference system."""
    energy, same_spin, opposite_spin = correlation_energy(name, mf)
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: Mp2Reference = Mp2Reference {{")
    print_atoms(atoms)
    print(f"    multiplicity: {mf.mol.spin + 1},")
    print(f"    hartree_fock: {energy!r},")
    print(f"    same_spin: {same_spin!r},")
    print(f"    opposite_spin: {opposite_spin!r},")
    print("};")


def with_fitted_integrals(mf: hf.SCF) -> hf.SCF:
    """Returns `mf` with fitted instead of exact integrals in memory, which PySCF then uses everywhere."""
    auxiliary = {symbol: shells for symbol, shells in read_basis(JKFIT).items() if symbol in mf.mol.elements}
    vectors = df.incore.cholesky_eri(mf.mol, auxmol=df.addons.make_auxmol(mf.mol, auxiliary))
    assert isinstance(vectors, np.ndarray)
    mf._eri = ao2mo.restore(8, vectors.T @ vectors, mf.mol.nao)
    return mf


@dataclass
class SpinOrbitals:
    """Correlated occupied and empty orbitals of one spin, with their energies."""

    occupied: np.ndarray
    occupied_energies: np.ndarray
    empty: np.ndarray
    empty_energies: np.ndarray


def core_orbitals(mol: gto.Mole, n_frozen: dict[str, int]) -> np.ndarray:
    """Returns orthonormal combinations of the lowest `n_frozen` orbitals of each free atom of `mol`."""
    columns = []
    for atom, (_, _, start, stop) in enumerate(mol.aoslice_by_atom()):
        symbol = mol.atom_symbol(atom)
        n = n_frozen.get(symbol, 0)
        if n == 0:
            continue
        # The basis and the core potentials in PySCF's internal format, for this atom only.
        alone = gto.M(
            atom=[(symbol, ORIGIN)],
            basis={symbol: mol._basis[symbol]},
            ecp={symbol: mol._ecp[symbol]} if symbol in mol._ecp else {},
            spin=None,
            verbose=0,
        )
        _, _, coefficients, _ = solve_atom(alone)
        block = np.zeros((mol.nao, n))
        block[start:stop] = coefficients[:, :n]
        columns.append(block)
    core = np.hstack(columns)
    values, vectors = np.linalg.eigh(core.T @ scf.hf.get_ovlp(mol) @ core)
    return core @ vectors / np.sqrt(values)


def correlation_parts(mol: gto.Mole, spins: list[SpinOrbitals]) -> tuple[float, float]:
    """Returns the same-spin and opposite-spin MP2 energies of the orbitals of spin up and spin down, which may be
    complex."""

    def amplitudes(first: SpinOrbitals, second: SpinOrbitals) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(ia|jb)`, with the conjugates of `i` and `j`, and `(ia|jb) / D`."""
        coefficients = (first.occupied, first.empty, second.occupied, second.empty)
        if any(np.iscomplexobj(c) for c in coefficients):
            i, a, j, b = coefficients
            integrals = np.einsum(
                "pqrs,pi,qa,rj,sb->iajb", mol.intor("int2e"), i.conj(), a, j.conj(), b, optimize=True
            )
        else:
            integrals = ao2mo.kernel(mol, coefficients, compact=False)
            assert isinstance(integrals, np.ndarray)
            integrals = integrals.reshape([c.shape[1] for c in coefficients])
        pairs = [np.subtract.outer(s.occupied_energies, s.empty_energies) for s in (first, second)]
        return integrals, integrals / np.add.outer(*pairs)

    same_spin = 0.0
    for spin in spins:
        integrals, scaled = amplitudes(spin, spin)
        same_spin += 0.5 * float(np.sum(scaled.conj() * (integrals - integrals.transpose(0, 3, 2, 1))).real)
    integrals, scaled = amplitudes(*spins)
    return same_spin, float(np.sum(scaled.conj() * integrals).real)


def print_frozen_system(
    name: str,
    description: str,
    atoms: Atoms,
    path: Path,
    n_frozen: dict[str, int],
    charge: int = 0,
    multiplicity: int = 1,
    canonical: bool = True,
) -> None:
    """Prints one system with a frozen core of `n_frozen` orbitals per atom of each element."""
    basis, core_potentials = read_basis(path), read_core_potentials(path)
    symbols = {symbol for symbol, _ in atoms}
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis={symbol: basis[symbol] for symbol in symbols},
        ecp={symbol: core_potentials[symbol] for symbol in symbols if symbol in core_potentials},
        charge=charge,
        spin=multiplicity - 1,
        verbose=0,
    )
    mf = scf.hf.RHF(mol) if multiplicity == 1 else scf.uhf.UHF(mol)
    hartree_fock = converge(name, mf)
    overlap = scf.hf.get_ovlp(mol)
    core = core_orbitals(mol, n_frozen)

    split = []
    coefficients, energies = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    if multiplicity == 1:
        coefficients, energies = np.stack([coefficients] * 2), np.stack([energies] * 2)
    for c, e, n in zip(coefficients, energies, mol.nelec, strict=True):
        split.append(without_core(c[:, :n].T @ overlap @ core, c, e))
    frozen = [indices for indices, _, _ in split]
    whole, rotated = [orbitals for _, orbitals, _ in split], [orbitals for _, _, orbitals in split]

    whole_parts = correlation_parts(mol, whole)
    if canonical:
        mp2 = mp.MP2(mf, frozen=frozen[0] if multiplicity == 1 else frozen)
        mp2.kernel()
        same_spin, opposite_spin = mp2.e_corr_ss, mp2.e_corr_os
        assert same_spin is not None and opposite_spin is not None
        assert np.allclose(whole_parts, (same_spin, opposite_spin), rtol=0, atol=1e-11), name
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: FrozenCoreReference = FrozenCoreReference {{")
    print_atoms(atoms)
    print(f"    charge: {charge},")
    print(f"    multiplicity: {multiplicity},")
    print(f"    hartree_fock: {hartree_fock!r},")
    print(f"    canonical: {f'Some({list(whole_parts)})' if canonical else 'None'},")
    print(f"    rotated: {list(correlation_parts(mol, rotated))},")
    print("};")


def without_core(overlaps: np.ndarray, c: np.ndarray, e: np.ndarray) -> tuple[list[int], SpinOrbitals, SpinOrbitals]:
    """Takes the core out of the occupied orbitals of one spin, given their `overlaps` with the core orbitals and
    the coefficients `c` and energies `e` of all orbitals, the occupied ones first.

    Returns the indices of the frozen canonical orbitals, the orbitals without these, and those with the core
    rotated out.
    """
    n, n_core = overlaps.shape
    order = np.argsort(-np.sum(np.abs(overlaps) ** 2, axis=1))
    kept = np.sort(order[n_core:])
    # The left singular vectors beyond the number of core orbitals are orthogonal to the core.
    rest = np.linalg.svd(overlaps)[0][:, n_core:]
    energies, vectors = np.linalg.eigh(rest.conj().T @ np.diag(e[:n]) @ rest)
    return (
        sorted(order[:n_core].tolist()),
        SpinOrbitals(c[:, kept], e[kept], c[:, n:], e[n:]),
        SpinOrbitals(c[:, :n] @ rest @ vectors, energies, c[:, n:], e[n:]),
    )


def singles(focks: list[np.ndarray], spins: list[SpinOrbitals]) -> float:
    """Returns the energy of the single excitations, with the Fock matrices over the basis functions."""
    energy = 0.0
    for fock, spin in zip(focks, spins, strict=True):
        coupling = spin.occupied.conj().T @ fock @ spin.empty
        energy += float(np.sum(np.abs(coupling) ** 2 / np.subtract.outer(spin.occupied_energies, spin.empty_energies)))
    return energy


def diagonalizing(fock: np.ndarray, orbitals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the combinations of `orbitals` that diagonalise `fock`, and its diagonal elements."""
    energies, vectors = np.linalg.eigh(orbitals.conj().T @ fock @ orbitals)
    return orbitals @ vectors, energies


def semicanonical(mf: scf.rohf.ROHF, closed: np.ndarray) -> list[SpinOrbitals]:
    """Returns the semi-canonical orbitals of both spins of the converged `mf`, with only `closed` as closed orbitals
    and all open and empty ones."""
    c, occupations = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    opened, empty = c[:, occupations == 1], c[:, occupations == 0]
    spins = []
    for fock, occupied, others in zip(
        fock_matrices(mf), (np.hstack([closed, opened]), closed), (empty, np.hstack([opened, empty])), strict=True
    ):
        spins.append(SpinOrbitals(*diagonalizing(fock, occupied), *diagonalizing(fock, others)))
    return spins


def fock_matrices(mf: scf.rohf.ROHF) -> list[np.ndarray]:
    """Returns the Fock matrices of spin up and spin down over the basis functions."""
    potential = np.asarray(mf.get_veff())
    return [mf.get_hcore() + potential[spin] for spin in range(2)]


def closed_without_core(mf: scf.rohf.ROHF, n_frozen: dict[str, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Returns the frozen and the other closed orbitals of the converged `mf`, for both ways to separate the core."""
    c, energies = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    n = mf.mol.nelec[1]
    assert np.all(np.asarray(mf.mo_occ)[:n] == 2), "the closed orbitals must come first"
    overlaps = c[:, :n].conj().T @ scf.hf.get_ovlp(mf.mol) @ core_orbitals(mf.mol, n_frozen)
    indices, whole, rotated = without_core(overlaps, c, energies)
    frozen = c[:, :n] @ np.linalg.svd(overlaps)[0][:, : overlaps.shape[1]]
    return {"canonical": (c[:, indices], whole.occupied), "rotated": (frozen, rotated.occupied)}


def print_restricted_open(
    name: str, description: str, mf: scf.rohf.ROHF, atoms: Atoms, n_frozen: dict[str, int]
) -> None:
    """Prints one system with ROHF: all electrons, and a frozen core in both ways if `n_frozen` has orbitals."""
    hartree_fock = converge(name, mf)
    focks = fock_matrices(mf)

    def parts(closed: np.ndarray) -> list[float]:
        spins = semicanonical(mf, closed)
        return [*correlation_parts(mf.mol, spins), singles(focks, spins)]

    mp2 = ROMP2(mf)
    mp2.kernel()
    all_electrons = [float(part) for part in (mp2.e_corr_ss, mp2.e_corr_os, mp2.e_corr_singles) if part is not None]
    assert mp2.e_corr is not None and abs(sum(all_electrons) - mp2.e_corr) < 1e-12
    frozen = {}
    if n_frozen:
        closed = np.asarray(mf.mo_coeff)[:, np.asarray(mf.mo_occ) == 2]
        assert np.allclose(parts(closed), all_electrons, rtol=0, atol=1e-10), name
        frozen = {way: parts(rest) for way, (_, rest) in closed_without_core(mf, n_frozen).items()}
    print()
    print(f"/// {description}")
    print(f"pub(super) const {name}: RohfReference = RohfReference {{")
    print_atoms(atoms)
    print(f"    multiplicity: {mf.mol.spin + 1},")
    print(f"    hartree_fock: {hartree_fock!r},")
    print(f"    all_electrons: {all_electrons},")
    for way in ("canonical", "rotated"):
        print(f"    {way}: {f'Some({frozen[way]})' if n_frozen else 'None'},")
    print("};")


def print_restricted_open_systems() -> None:
    """Prints all systems with ROHF."""
    for name, description, atoms, path, multiplicity, n_frozen in [
        ("ROHF_LI", "The Li atom in cc-pVTZ", [("Li", ORIGIN)], CC_PVTZ_LI, 2, {}),
        ("ROHF_CH2", "Triplet CH2 in cc-pVDZ", CH2, CC_PVDZ_HCNO, 3, {"C": 1}),
        ("ROHF_O2", "Triplet O2 in cc-pVDZ", O2, CC_PVDZ_HCNO, 3, {"O": 1}),
        ("ROHF_OH", "OH (²Π) in cc-pVDZ", OH, CC_PVDZ_HCNO, 2, {"O": 1}),
    ]:
        mf = scf.ROHF(build_molecule(name, atoms, read_basis(path), multiplicity))
        print_restricted_open(name, f"{description}, ROHF.", mf, atoms, n_frozen)
    mf = with_fitted_integrals(scf.ROHF(build_molecule("ROHF_OH_FITTED", OH, read_basis(CC_PVDZ), 2)))
    assert isinstance(mf, scf.rohf.ROHF)
    description = "OH (²Π) in cc-pVDZ, ROHF, with integrals fitted in def2-universal-JKFIT."
    print_restricted_open("ROHF_OH_FITTED", description, mf, OH, {})


def check_published_energy() -> None:
    """Checks PySCF against the energy published for water in STO-3G."""
    mf = scf.RHF(gto.M(atom=H2O, unit="Bohr", basis="sto-3g", verbose=0))
    _, same_spin, opposite_spin = correlation_energy("water", mf)
    energy = same_spin + opposite_spin
    assert abs(energy - CRAWFORD_H2O_STO_3G_MP2) < 1e-10, f"{energy} differs from the published value"


def main() -> None:
    check_published_energy()
    print("//! Hartree–Fock and MP2 energies in hartree from PySCF.")
    print("//!")
    print(f"//! Generated by `reference_scripts/mp2.py` (PySCF {pyscf.__version__}). Do not edit by hand.")
    print("//! Geometries in bohr.")
    print()
    print("use super::{FrozenCoreReference, Mp2Reference, RohfReference};")
    for name, description, path in [
        ("H2O_STO_3G", "Water in STO-3G, RHF.", STO_3G),
        ("H2O_CC_PVDZ", "Water in cc-pVDZ, RHF.", CC_PVDZ),
    ]:
        print_system(name, description, scf.RHF(build_molecule(name, H2O, read_basis(path), 1)), H2O)
    for name, description, atoms, path, multiplicity in [
        ("LI_CC_PVTZ", "The Li atom in cc-pVTZ, UHF.", [("Li", ORIGIN)], CC_PVTZ_LI, 2),
        ("CH2_CC_PVDZ", "Triplet CH2 in cc-pVDZ, UHF.", CH2, CC_PVDZ_HCNO, 3),
        ("O2_CC_PVDZ", "Triplet O2 in cc-pVDZ, UHF.", O2, CC_PVDZ_HCNO, 3),
        ("OH_CC_PVDZ", "OH (²Π) in cc-pVDZ, UHF.", OH, CC_PVDZ_HCNO, 2),
    ]:
        print_system(name, description, scf.UHF(build_molecule(name, atoms, read_basis(path), multiplicity)), atoms)
    description = "with integrals fitted in def2-universal-JKFIT"
    mf = scf.RHF(build_molecule("H2O_FITTED", H2O, read_basis(CC_PVDZ), 1))
    print_system("H2O_FITTED", f"Water in cc-pVDZ, RHF, {description}.", with_fitted_integrals(mf), H2O)
    mf = scf.UHF(build_molecule("OH_FITTED", OH, read_basis(CC_PVDZ), 2))
    print_system("OH_FITTED", f"OH (²Π) in cc-pVDZ, UHF, {description}.", with_fitted_integrals(mf), OH)
    description = "Water in cc-pVDZ, RHF, with O 1s frozen."
    print_frozen_system("FROZEN_H2O", description, H2O, CC_PVDZ, {"O": 1})
    print_frozen_system("FROZEN_N2", "N2 in cc-pVDZ, RHF, with both 1s frozen.", N2, CC_PVDZ_HCNO, {"N": 1})
    print_frozen_system("FROZEN_OH", "OH (²Π) in cc-pVDZ, UHF, with O 1s frozen.", OH, CC_PVDZ, {"O": 1}, multiplicity=2)
    hi: Atoms = [("H", ORIGIN), ("I", (0.0, 0.0, 3.04))]
    description = "HI in def2-SVP, RHF, with I 4s4p frozen."
    print_frozen_system("FROZEN_HI", description, hi, FIXTURES / "def2-svp_h_i.json", {"I": 4})
    for distance, canonical in [(4.0, False), (10.0, True)]:
        rbhe: Atoms = [("Rb", ORIGIN), ("He", (0.0, 0.0, distance))]
        description = f"RbHe+ at R = {distance} in def2-SVP, RHF, with Rb 4s4p frozen."
        name, path = f"FROZEN_RBHE_{distance:.0f}", FIXTURES / "def2-svp_he_rb.json"
        print_frozen_system(name, description, rbhe, path, {"Rb": 4}, charge=1, canonical=canonical)
    print_restricted_open_systems()


if __name__ == "__main__":
    main()
