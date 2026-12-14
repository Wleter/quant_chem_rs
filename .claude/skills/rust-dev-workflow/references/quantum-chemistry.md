# Quantum-chemistry conventions and references

Electronic-structure codes give plausible-looking wrong numbers when a convention is implicit:
a missing factor of 2 in the density, swapped integral indices, unnormalised d functions.
Each convention below must be **decided once, recorded in `workspace.md` ("Conventions"),
documented on the types/functions that rely on it, and covered by a test**. The author decides
each one (`roadmap.md`, D3–D17). If a design needs an undecided one, explain the options and ask.

## Conventions to fix

### Units and constants
- Hartree atomic units internally: lengths in bohr, energies in Eₕ. Convert only at input/output
  boundaries, and name the unit in the field or type when it isn't atomic (e.g. `angstrom`).
- One source for physical constants (a single module, CODATA year stated). Codes differ here:
  PySCF and Psi4 use different CODATA bohr values. Comparing an Å-input geometry across codes
  can therefore differ by ~1e-9 Eₕ. Give reference geometries in bohr when that matters.

### Basis functions
- **Primitive normalisation.** Contraction coefficients from basis-set libraries refer to
  normalised primitives. The contracted function is then renormalised. State whether this is
  done, and test that `S_μμ = 1` for every contracted function.
- **Cartesian normalisation.** Either every Cartesian component is unit-normalised, or all of
  them use the axial (`x^l`) factor (libcint/PySCF style), which leaves e.g. `xy` with norm ≠ 1.
  This changes `S` in a Cartesian basis.
- **Cartesian vs. spherical.** 6d/10f vs. 5d/7f. Each basis set has a conventional choice
  (Dunning cc-pVXZ spherical, Pople 6-31G* traditionally Cartesian d). References must use
  the same choice, otherwise energies differ at the mEₕ level.
- **Component ordering.** Cartesian: usually lexicographic (`xx, xy, xz, yy, yz, zz`).
  Spherical: `m = −l..l` or another order, and whether p shells are `x, y, z` or `m = −1, 0, 1`.
  This matters for any exchange with other codes (orbitals, Molden output) and for tests that
  compare matrices element by element rather than invariants.
- **Basis-set data.** Where basis definitions come from (bundled Basis Set Exchange JSON,
  NWChem/Gaussian format files) and how they are loaded. Tests must not need the network.

### Integrals and matrices
- **ERI notation.** Chemists' `(ij|kl) = ∫∫ φi(1) φj(1) r12⁻¹ φk(2) φl(2)` vs. physicists'
  `⟨ij|kl⟩ = (ik|jl)`. Pick one for storage and name functions after it. Never convert
  implicitly.
- **Symmetry and storage.** Real orbitals give 8-fold permutational symmetry. State which
  index packing is used (full 4-index, compound `ij ≥ kl`, or on-the-fly) and test it against
  full unpacked evaluation on a small basis.
- **Algorithm.** Obara–Saika, McMurchie–Davidson, Head-Gordon–Pople or Rys quadrature. The
  Boys function `F_m(T)` needs separate small-`T` and large-`T` evaluation. Test both regimes
  and the switch point.
- **Matrix layout.** Which index is AO vs. MO in coefficient matrices (`C[(μ, i)]`: column `i`
  is MO `i` is the usual choice), and the linear-algebra backend (`faer`, as in
  `coupled_chan_rs`).

### SCF and wavefunctions
- **Density matrix.** Closed shell: `P = 2 C_occ C_occᵀ` (Szabo–Ostlund) or `D = C_occ C_occᵀ`
  with the 2 in the energy expressions. UHF: `Pα`, `Pβ`. Mixing these up gives energies wrong by
  a clean factor, so name the variable after its convention.
- **Spin treatment.** RHF/UHF/ROHF, spin-orbital vs. spatial-orbital formulation for post-HF.
- **Orthogonalisation.** Symmetric vs. canonical. With canonical orthogonalisation, also the
  threshold for dropping near-linearly-dependent combinations (overlap eigenvalue below ~1e-8).
- **Convergence.** Criteria on the energy change *and* on the density change or `FPS − SPF`
  commutator norm. Defaults must be tight enough for the target, since interaction energies of
  1e-6 Eₕ need ~1e-10 Eₕ total-energy convergence. Non-convergence is a returned error, not
  a panic.
- **Orbital phases and degeneracy.** Eigenvectors have arbitrary sign, and degenerate orbitals
  an arbitrary rotation. Never compare orbitals or MO-basis quantities directly in tests.
  Compare invariants (energies, densities, projectors) or fix the phase explicitly.
- **Frozen core** for correlated methods: default and how it is selected.

### Geometry and potential energy curves/surfaces
- Geometry input: units, whether the code recentres or reorients the molecule (affects
  comparison of non-invariant quantities), and atom specification (symbol, nuclear charge, ghost
  atoms for counterpoise).
- Nuclear repulsion is part of the total energy. State which energy every function returns
  (electronic only vs. total).
- PES scans: initial guess from the previous point (continuity of the electronic state), what
  happens to a point that fails to converge (record and continue, don't abort the scan), and
  smoothness checks (no jumps between solutions).
- Interaction energies: supermolecular difference with Boys–Bernardi counterpoise correction
  (monomers computed in the full dimer basis with ghost atoms) when requested. RHF dissociating
  incorrectly (e.g. H2 at large R) is physics, not a bug.

## Literature

- A. Szabo, N. S. Ostlund, *Modern Quantum Chemistry* (1989). SCF, closed-shell conventions,
  worked STO-3G examples (H2, HeH⁺).
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure Theory* (2000).
  Ch. 9 for Gaussian integrals (Obara–Saika, McMurchie–Davidson, Boys function), and also
  spherical harmonics, normalisation, CC and MP theory.
- S. Obara, A. Saika, J. Chem. Phys. 84, 3963 (1986), <https://doi.org/10.1063/1.450106>.
- L. E. McMurchie, E. R. Davidson, J. Comput. Phys. 26, 218 (1978),
  <https://doi.org/10.1016/0021-9991(78)90092-X>.
- P. Pulay, DIIS: Chem. Phys. Lett. 73, 393 (1980), <https://doi.org/10.1016/0009-2614(80)80396-4>.
- S. F. Boys, F. Bernardi, Mol. Phys. 19, 553 (1970), <https://doi.org/10.1080/00268977000101561>.
- Crawford group programming projects (github.com/CrawfordGroup/ProgrammingProjects). Step-by-
  step SCF/MP2/CCSD for H2O/STO-3G with intermediate values (integrals, energies). Useful as
  increment-level references.

Verify a citation (authors, volume, page, DOI) before putting it into code. If you can't check
it, say so in the summary rather than guessing.

## Reference values

- **Generate with established codes**: PySCF (`pip install pyscf`) or Psi4. Record the code,
  version, input (geometry in bohr, basis, Cartesian/spherical, convergence) and the script
  itself in the test comment or under a `reference_scripts/` directory, so the value can be
  regenerated. Ask the author before installing anything.
- **Published values** (Szabo–Ostlund tables, Crawford projects, NIST CCCBDB). Note the exact
  geometry and conventions, since many tables use rounded geometries or a different basis
  variant.
- Never use the workspace's own output as a reference, not even a previous version's.
