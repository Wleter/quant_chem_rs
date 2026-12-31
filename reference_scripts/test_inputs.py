"""Reference total energies and dipole moments for the scans in `test_inputs/`, from PySCF.

Hartree-Fock in spherical basis functions with the data in `basis_files/`. The geometries are set up here,
independently of the input files, in bohr:

- Li2 in cc-pVTZ at several distances `R`: the singlet with RHF and with UHF, where the UHF solution is
  reached by following the instabilities of the RHF one, and the triplet with one 2s electron in a gerade and
  one in an ungerade orbital, with ROHF;
- He2+ in aug-cc-pVTZ at several distances `R`, with UHF and with ROHF, following instabilities. For ROHF
  the second-order solver of PySCF continues from the rotated orbitals. It keeps the occupied orbitals,
  while PySCF's ordinary iterations always close the lowest one, which isn't the closed one of He + He+;
- He2 with the counterpoise-corrected MP2 interaction energy at several distances `R`, in the limit of a complete
  basis set, from aug-cc-pVTZ and aug-cc-pVQZ;
- He2 with the counterpoise-corrected CCSD(T) interaction energy at the same distances, in aug-cc-pVTZ;
- RbHe+ in def2-QZVPPD at several distances `R`, with RHF and an effective core potential for Rb;
- H and H2 with ROHF, CCSD(T) and its counterpoise-corrected interaction energy, at the geometries described below;
- He and H2 (`r` = 1.4) with RHF, also with fitted integrals (AutoAux), with MP2, with the counterpoise-corrected
  MP2 interaction energy (`interaction.py`) and with CCSD, and H and H2
  with ROHF, also with MP2 (`ROMP2` of PySCF, which includes single excitations) and with CCSD (separate
  amplitudes for each spin, or partially spin-restricted as in `rccsd.py`), in aug-cc-pVTZ, in Jacobi coordinates:
  the distance `R` from the middle of H2 to the atom, and the angle `theta` between the directions to the atom
  and to the second H of H2, at the nodes of the Gauss-Legendre rule in `cos(theta)` between 0 and 90 degrees.

Each file has the points in the order of the scan: the values of the variables (bohr, degrees), the
total energy in hartree and, where they apply, the Hartree-Fock dipole moment about the origin in e bohr, the
expectation value of the squared total spin (UHF), the correlation energy, which the total energy includes,
the part of the correction (T) in it,
the interaction energy with its parts of the correlation energies and of (T), and the T₁ diagnostic of CCSD (see `ccsd.py`).

Usage (from the repository root):
    uv run reference_scripts/test_inputs.py
"""

import json
from pathlib import Path

import numpy as np
import pyscf
from ccsd import restricted_open_t1_diagnostic, solve_ccsd, spin_blocks, t1_diagnostic, triples_energy
from interaction import Part, build, energies, interaction_energies
from pyscf import cc, df, mp, scf
from pyscf.cc.ccsd import CCSDBase
from pyscf.mp.romp2 import ROMP2
from rccsd import solve as solve_projected
from rhf import Atoms
from scan import HE_H2_BOND, atom_h2, converged_open_shell, solve
from stability import ZERO, diatomic, follow, restricted_open_hessian, rotated_restricted_open_orbitals

BASIS_FILES = Path("basis_files")
OUTPUT_DIR = Path("test_inputs/reference_output")
LI2_DISTANCES = [4.0, 5.25, 8.0]
LI2_UHF_DISTANCES = [6.0, 8.0, 15.0]
LI2_TRIPLET_DISTANCES = [5.0, 8.0, 12.0]
HE2_CATION_DISTANCES = [2.0, 3.4, 6.0]
HE2_CATION_ROHF_DISTANCES = [3.0, 3.4, 6.0]
RBHE_CATION_DISTANCES = [4.5, 6.5, 12.0]
HE_H2_DISTANCES = [3.0, 9.0, 20.0]
H_H2_DISTANCES = [2.0, 4.0, 10.0]
HE2_DISTANCES = [5.6, 8.0]
N_ANGLES = 2
# CCSD takes long, so its scans have only the shorter distances.
N_CCSD_DISTANCES = 2
CC_PVTZ_LI = BASIS_FILES / "cc-pvtz_li.json"
AUG_CC_PVTZ_H_HE = BASIS_FILES / "aug-cc-pvtz_h_he.json"
AUG_CC_PVQZ_H_HE = BASIS_FILES / "aug-cc-pvqz_h_he.json"
DEF2_QZVPPD_HE_RB = BASIS_FILES / "def2-qzvppd_he_rb.json"

Point = dict[str, dict[str, float] | float | list[float]]


def point(variables: dict[str, float], mf: scf.hf.SCF) -> Point:
    """Returns the entry of one point of a scan, with the solution `mf`."""
    dipole = np.asarray(mf.dip_moment(unit="AU", origin=(0.0, 0.0, 0.0), verbose=0))
    entry: Point = {"variables": variables, "energy": float(mf.e_tot), "dipole": dipole.tolist()}
    if isinstance(mf, scf.uhf.UHF):
        entry["s_squared"] = float(mf.spin_square()[0])
    return entry


def correlated_point(variables: dict[str, float], mf: scf.hf.SCF, correlation: float | None) -> Point:
    """Returns the entry of one point of a scan, with the solution `mf` and its correlation energy."""
    assert correlation is not None
    entry = point(variables, mf)
    entry["energy"] = float(mf.e_tot + correlation)
    entry["correlation_energy"] = float(correlation)
    return entry


def triples_point(
    name: str,
    variables: dict[str, float],
    atoms: Atoms,
    mf: scf.hf.SCF,
    solver: CCSDBase,
    method: str,
    parts: list[Part],
) -> Point:
    """Returns the entry of one point of a scan with CCSD(T), without the T₁ diagnostic.

    It has the interaction energy of the `parts`: the whole molecule, then its fragments. Converges `solver`, which
    belongs to the solution `mf` of the Hartree-Fock `method`."""
    without_triples = solve_ccsd(name, solver)
    triples = triples_energy(name, mf, solver)
    entry = correlated_point(variables, mf, without_triples + triples)
    entry["triples_energy"] = triples
    molecules = [build(atoms, AUG_CC_PVTZ_H_HE, part) for part in parts]
    whole, *fragments = [energies(name, mol, method, "ccsd(t)") for mol in molecules]
    interaction = interaction_energies(whole, fragments)
    entry["interaction_energy"] = interaction.hartree_fock + interaction.correlation
    entry["interaction_correlation_energy"] = interaction.correlation
    assert interaction.triples is not None
    entry["interaction_triples_energy"] = interaction.triples
    return entry


def li2_points() -> list[Point]:
    """Returns the points of `test_inputs/li2_scan.json5`."""
    return [point({"R": r}, solve(diatomic("Li", r), CC_PVTZ_LI)) for r in LI2_DISTANCES]


def li2_uhf_points() -> list[Point]:
    """Returns the points of `test_inputs/li2_uhf.json5`."""
    points = []
    for r in LI2_UHF_DISTANCES:
        mf = solve(diatomic("Li", r), CC_PVTZ_LI).to_uhf()
        assert isinstance(mf, scf.uhf.UHF)
        follow(f"Li2 at R = {r}", mf)
        points.append(point({"R": r}, mf))
    return points


def li2_triplet_points() -> list[Point]:
    """Returns the points of `test_inputs/li2_triplet_rohf.json5`."""
    electrons = {"A1g": (2, 1), "A1u": (2, 1)}
    return [
        point(
            {"R": r},
            converged_open_shell(
                diatomic("Li", r), 3, CC_PVTZ_LI, "Dooh", restricted=True, irrep_nelec=electrons
            ),
        )
        for r in LI2_TRIPLET_DISTANCES
    ]


def he2_cation_points() -> list[Point]:
    """Returns the points of `test_inputs/he2_cation_uhf.json5`."""
    points = []
    for r in HE2_CATION_DISTANCES:
        mf = converged_open_shell(diatomic("He", r), 2, AUG_CC_PVTZ_H_HE, charge=1)
        assert isinstance(mf, scf.uhf.UHF)
        follow(f"He2+ at R = {r}", mf)
        points.append(point({"R": r}, mf))
    return points


def he2_cation_rohf_points() -> list[Point]:
    """Returns the points of `test_inputs/he2_cation_rohf.json5`."""
    points = []
    for r in HE2_CATION_ROHF_DISTANCES:
        mf = converged_open_shell(diatomic("He", r), 2, AUG_CC_PVTZ_H_HE, restricted=True, charge=1)
        assert isinstance(mf, scf.rohf.ROHF)
        while True:
            hessian, scale = restricted_open_hessian(mf)
            eigenvalues, eigenvectors = np.linalg.eigh(hessian)
            if eigenvalues[0] > -ZERO:
                break
            previous = float(mf.e_tot)
            rotated = rotated_restricted_open_orbitals(mf, scale * eigenvectors[:, 0])
            occupations = np.asarray(mf.mo_occ)
            solver = mf.newton()
            assert isinstance(solver, scf.rohf.ROHF)
            solver.conv_tol = 1e-11
            # The solver doesn't get below 2e-7. The error of the energy is of the order of the square.
            solver.conv_tol_grad = 5e-7
            solver.kernel(rotated, occupations)
            assert solver.converged and solver.e_tot < previous, f"He2+ at R = {r}"
            mf = solver
        points.append(point({"R": r}, mf))
    return points


def basis_set_limit(hartree_fock: list[float], correlation: list[float]) -> tuple[float, float]:
    """Returns the limits of Hartree-Fock and correlation energies in triple- and quadruple-zeta basis sets.

    They solve `E_X = E + B exp(-1.63 X)` (<https://doi.org/10.1016/S0009-2614(99)00179-7>) and
    `E_X = E + A / X**3` (<https://doi.org/10.1063/1.473863>) for `E` with X = 3 and 4.
    """
    cardinal_numbers = np.array([3.0, 4.0])
    errors = np.exp(-1.63 * cardinal_numbers), cardinal_numbers**-3
    limits = [
        np.linalg.solve(np.column_stack([np.ones(2), error]), np.array(energies))[0]
        for error, energies in zip(errors, (hartree_fock, correlation), strict=True)
    ]
    return float(limits[0]), float(limits[1])


def he2_extrapolated_points() -> list[Point]:
    """Returns the points of `test_inputs/he2_avtz.json5` and `he2_avqz.json5`, extrapolated to the basis-set limit."""
    points: list[Point] = []
    for r in HE2_DISTANCES:
        parts = [Part([0, 1]), Part([0]), Part([1])]
        # For each basis set, the Hartree-Fock and correlation energies of the molecule and its fragments.
        molecule, *fragments = np.array(
            [
                [energies(f"He2 at R = {r}", build(diatomic("He", r), basis, part), "rhf", "mp2")[:2] for part in parts]
                for basis in (AUG_CC_PVTZ_H_HE, AUG_CC_PVQZ_H_HE)
            ]
        ).swapaxes(0, 1)
        interaction = molecule - sum(fragments)
        hartree_fock, correlation = basis_set_limit(*molecule.T.tolist())
        interaction_hartree_fock, interaction_correlation = basis_set_limit(*interaction.T.tolist())
        points.append(
            {
                "variables": {"R": r},
                "energy": hartree_fock + correlation,
                "correlation_energy": correlation,
                "interaction_energy": interaction_hartree_fock + interaction_correlation,
                "interaction_correlation_energy": interaction_correlation,
            }
        )
    return points


def he2_ccsd_t_points() -> list[Point]:
    """Returns the points of `test_inputs/he2_ccsd_t.json5`."""
    points = []
    for r in HE2_DISTANCES:
        atoms = diatomic("He", r)
        mf = solve(atoms, AUG_CC_PVTZ_H_HE)
        solver = cc.CCSD(mf)
        parts = [Part([0, 1]), Part([0]), Part([1])]
        entry = triples_point(f"He2 at R = {r}", {"R": r}, atoms, mf, solver, "rhf", parts)
        entry["t1_diagnostic"] = t1_diagnostic(solver)
        points.append(entry)
    return points


def rbhe_cation_points() -> list[Point]:
    """Returns the points of `test_inputs/rbhe_cation.json5`."""
    points = []
    for r in RBHE_CATION_DISTANCES:
        atoms: Atoms = [("Rb", (0.0, 0.0, -r / 2)), ("He", (0.0, 0.0, r / 2))]
        points.append(point({"R": r}, solve(atoms, DEF2_QZVPPD_HE_RB, charge=1)))
    return points


def atom_h2_geometries(atom: str, distances: list[float]) -> list[tuple[dict[str, float], Atoms]]:
    """Returns the variables and the atoms of the points of a scan of `atom` and H2, `distances` for each angle."""
    nodes, _ = np.polynomial.legendre.leggauss(N_ANGLES)
    # From [-1, 1] to cosines in [0, 1], in the order of ascending angles.
    angles = sorted(float(angle) for angle in np.degrees(np.arccos((nodes + 1) / 2)))
    return [
        ({"r": HE_H2_BOND, "theta": theta, "R": distance}, atom_h2(atom, HE_H2_BOND, distance, theta))
        for theta in angles
        for distance in distances
    ]


def he_h2_points() -> list[Point]:
    """Returns the points of `test_inputs/he_h2.json5`."""
    geometries = atom_h2_geometries("He", HE_H2_DISTANCES)
    return [point(variables, solve(atoms, AUG_CC_PVTZ_H_HE)) for variables, atoms in geometries]


def he_h2_fitted_points() -> list[Point]:
    """Returns the points of `test_inputs/he_h2_density_fitting.json5`."""
    points = []
    for variables, atoms in atom_h2_geometries("He", HE_H2_DISTANCES):
        exact = solve(atoms, AUG_CC_PVTZ_H_HE)
        mf = exact.density_fit(auxbasis=df.autoaux(exact.mol))
        assert isinstance(mf, scf.hf.RHF)
        mf.kernel(exact.make_rdm1())
        assert mf.converged
        points.append(point(variables, mf))
    return points


def he_h2_mp2_points() -> list[Point]:
    """Returns the points of `test_inputs/he_h2_mp2.json5`."""
    points = []
    for variables, atoms in atom_h2_geometries("He", HE_H2_DISTANCES):
        mf = solve(atoms, AUG_CC_PVTZ_H_HE)
        mp2 = mp.MP2(mf)
        mp2.kernel()
        points.append(correlated_point(variables, mf, mp2.e_corr))
    return points


def he_h2_interaction_points() -> list[Point]:
    """Returns the points of `test_inputs/he_h2_interaction.json5`."""
    points = he_h2_mp2_points()
    for entry, (variables, atoms) in zip(points, atom_h2_geometries("He", HE_H2_DISTANCES), strict=True):
        parts = [Part([0, 1, 2]), Part([0]), Part([1, 2])]
        molecules = [build(atoms, AUG_CC_PVTZ_H_HE, part) for part in parts]
        whole, *fragments = [energies(f"He + H2 at {variables}", mol, "rhf", "mp2") for mol in molecules]
        interaction = interaction_energies(whole, fragments)
        entry["interaction_energy"] = interaction.hartree_fock + interaction.correlation
        entry["interaction_correlation_energy"] = interaction.correlation
    return points


def he_h2_ccsd_points() -> list[Point]:
    """Returns the points of `test_inputs/he_h2_ccsd.json5`."""
    points = []
    for variables, atoms in atom_h2_geometries("He", HE_H2_DISTANCES[:N_CCSD_DISTANCES]):
        mf = solve(atoms, AUG_CC_PVTZ_H_HE)
        solver = cc.CCSD(mf)
        entry = correlated_point(variables, mf, solve_ccsd(f"He + H2 at {variables}", solver))
        entry["t1_diagnostic"] = t1_diagnostic(solver)
        points.append(entry)
    return points


def h_h2_points() -> list[Point]:
    """Returns the points of `test_inputs/h_h2_rohf.json5`."""
    geometries = atom_h2_geometries("H", H_H2_DISTANCES)
    return [
        point(variables, converged_open_shell(atoms, 2, AUG_CC_PVTZ_H_HE, restricted=True))
        for variables, atoms in geometries
    ]


def h_h2_mp2_points() -> list[Point]:
    """Returns the points of `test_inputs/h_h2_rohf_mp2.json5`."""
    points = []
    for variables, atoms in atom_h2_geometries("H", H_H2_DISTANCES):
        mf = converged_open_shell(atoms, 2, AUG_CC_PVTZ_H_HE, restricted=True)
        mp2 = ROMP2(mf)
        mp2.kernel()
        points.append(correlated_point(variables, mf, mp2.e_corr))
    return points


def h_h2_ccsd_points() -> list[Point]:
    """Returns the points of `test_inputs/h_h2_rohf_ccsd.json5`."""
    points = []
    for variables, atoms in atom_h2_geometries("H", H_H2_DISTANCES[:N_CCSD_DISTANCES]):
        mf = converged_open_shell(atoms, 2, AUG_CC_PVTZ_H_HE, restricted=True)
        solver = cc.CCSD(mf)
        entry = correlated_point(variables, mf, solve_ccsd(f"H + H2 at {variables}", solver))
        entry["t1_diagnostic"] = restricted_open_t1_diagnostic(*spin_blocks(solver))
        points.append(entry)
    return points


def h_h2_ccsd_t_points() -> list[Point]:
    """Returns the points of `test_inputs/h_h2_rohf_ccsd_t.json5`."""
    points = []
    for variables, atoms in atom_h2_geometries("H", H_H2_DISTANCES[:N_CCSD_DISTANCES]):
        mf = converged_open_shell(atoms, 2, AUG_CC_PVTZ_H_HE, restricted=True)
        solver = cc.CCSD(mf)
        parts = [Part([0, 1, 2], multiplicity=2), Part([0], multiplicity=2), Part([1, 2])]
        entry = triples_point(f"H + H2 at {variables}", variables, atoms, mf, solver, "rohf", parts)
        entry["t1_diagnostic"] = restricted_open_t1_diagnostic(*spin_blocks(solver))
        points.append(entry)
    return points


def h_h2_rccsd_points() -> list[Point]:
    """Returns the points of `test_inputs/h_h2_rohf_rccsd.json5`."""
    points = []
    for variables, atoms in atom_h2_geometries("H", H_H2_DISTANCES[:N_CCSD_DISTANCES]):
        mf = converged_open_shell(atoms, 2, AUG_CC_PVTZ_H_HE, restricted=True)
        assert isinstance(mf, scf.rohf.ROHF)
        solution = solve_projected(mf, np.asarray(mf.mo_coeff), 0, restricted=True)
        entry = correlated_point(variables, mf, solution.energy)
        entry["t1_diagnostic"] = restricted_open_t1_diagnostic(solution.alpha, solution.beta)
        points.append(entry)
    return points


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scans = {
        "li2_scan": li2_points,
        "li2_uhf": li2_uhf_points,
        "li2_triplet_rohf": li2_triplet_points,
        "he2_cation_uhf": he2_cation_points,
        "he2_cation_rohf": he2_cation_rohf_points,
        "he2_extrapolated": he2_extrapolated_points,
        "he2_ccsd_t": he2_ccsd_t_points,
        "rbhe_cation": rbhe_cation_points,
        "he_h2": he_h2_points,
        "he_h2_density_fitting": he_h2_fitted_points,
        "he_h2_mp2": he_h2_mp2_points,
        "he_h2_interaction": he_h2_interaction_points,
        "he_h2_ccsd": he_h2_ccsd_points,
        "h_h2_rohf": h_h2_points,
        "h_h2_rohf_mp2": h_h2_mp2_points,
        "h_h2_rohf_ccsd": h_h2_ccsd_points,
        "h_h2_rohf_ccsd_t": h_h2_ccsd_t_points,
        "h_h2_rohf_rccsd": h_h2_rccsd_points,
    }
    for name, compute in scans.items():
        source = f"reference_scripts/test_inputs.py (PySCF {pyscf.__version__})"
        text = json.dumps({"generated_by": source, "points": compute()}, indent=2)
        (OUTPUT_DIR / f"{name}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
