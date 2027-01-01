# Roadmap archive

Full option texts (pros, cons, rejected alternatives) of decided items, and the detailed
increment records of finished milestones. Read only when a decided item is revisited.

## Before 2026-12-16

Everything decided or finished up to then (D1–D7, D18, D21, D22/D23 partly, D25, D26; M0–M2
increments in full, including the BSE JSON format facts behind D5) is in the full roadmap at
`claude_config` commit `11cdf1a`:

```
git -C ../quant_chem_rs_claude show 11cdf1a:.claude/context/roadmap.md
```

## Since 2026-12-16

(Option texts of decisions made from now on are moved here, under their id.)

### D8, D9, D10 (decided 2026-12-16)

Option texts as they were in the roadmap at `claude_config` commit `324aa80` (show it as above).

### D11, D12, D13 (decided 2026-12-16)

Option texts as they were in the roadmap at `claude_config` commit `cfda7b5`.

### D19, D20 (decided 2026-12-21)

Option texts as they were in the roadmap at `claude_config` commit `80f77e5`.

### M4–M7 (closed 2026-12-23)

Increment records, designs and deviations in full as they were in the roadmap at `claude_config` commit
`be46b40`.

### M3, M8, D11, D13, D19, D23, D24 (condensed 2026-12-24)

Increment records, reference energies and option texts in full as they were in the roadmap at `claude_config` commit
`bd2231c`. The same commit has the longer crate files (one-off checks, timings before and after optimisations).

### D14, D16 (decided 2026-12-26)

Option texts as they were in the roadmap at `claude_config` commit `3dd0a25`.

### D31, D32, D33, D34 (decided 2026-12-26)

Option texts as proposed (never committed in the roadmap):

#### D17 Frozen core
- **Default.** A. nothing frozen (chosen): no hidden table, right for alkalis; slower, less suited to cc-pVXZ. B. core frozen by element: faster, right for light
  main-group molecules, but programs define the core differently. C. no default, the input must state it: no surprises, one more required entry.
- **Input.** A. keyword or orbitals per element (chosen): valid along a scan. B. one total number: freezes the lowest by energy, the wrong ones in RbHe⁺ (error about
  6300 cm⁻¹). C. list of orbital indices: flexible, but the order can change along a scan.
- **`"standard"`.** A. small core (chosen). B. full noble-gas core: simpler, fails for RbHe⁺.

#### D31 Integrals of the semi-local part of ECPs
Projection on `|lm⟩` around the ECP atom leaves a radial integral without a simple closed form.
- **A. One radial grid per ECP atom, shared by all functions (recommended).** Tabulate `⟨lm|φ_μ⟩(r_k)` for all functions once, then
  `V = Σ_l A_l diag(w_k r_k² U_l(r_k)) A_lᵀ`, a matrix product. Pro: simple, fast, error controlled by one grid. Con: tight functions of a neighbour
  need extra points around its distance. Probe (s functions, Cs def2-ECP, Python): 200 points give 1e-10 or better at 4.3 and 7 bohr, but with an
  exponent of 1e5 at 2 bohr 800 points still leave 8e-6, so the grid must be refined around neighbours.
- **B. Quadrature per pair of shells** (Flores-Moreno et al., <https://doi.org/10.1002/jcc.20410>; PySCF is of this kind). Pro: published, adapts to each pair.
  Con: more code, the same tables recomputed for every pair.
- **C. Analytical recurrences** (McMurchie, Davidson, <https://doi.org/10.1016/0021-9991(81)90053-X>). Pro: no grid. Con: many special cases, delicate numerically.

#### D32 Where the replaced core electrons are counted
The electron number, nuclear repulsion, attraction, dipole moment and charges must all use `Z − N_core`.
- **A. In `Molecule` (recommended):** each atom has its number of core electrons (0 without ECP), and one method gives the effective charge that all of
  these use. Pro: nothing can use the wrong charge. Con: a molecule is then built after the basis set is known.
- **B. `Molecule` keeps all electrons,** `ScfSystem` and the properties subtract. Pro: geometry independent of the basis. Con: every use has to remember it.

#### D33 ECPs in the input
- **A. Taken from the basis file whenever it has one (recommended),** reported in the log and the output; inline elements take `ecp_electrons` and
  `ecp_potentials` in the BSE layout. An inline element that replaces one with an ECP must state its ECP or `ecp_electrons: 0`, otherwise an error. Pro: a
  basis fitted to an ECP is meaningless without it.
- **B. As A, plus a separate file** `basis.ecp_file`, for combining a basis and an ECP from different sources. Can be added to A later.
- **C. Only when asked for,** an error otherwise. Pro: explicit. Con: an entry that has only one sensible value.

#### D34 Initial guess with ECPs
The bundled SAP data (D11) screen the nucleus with all electrons, so they can't be added to an ECP as they are. PySCF RHF def2-SVP, SCF iterations to 1e-10 and
energy of the starting density above the converged one (Eₕ):

| | HI | Sr | Rb2 | RbHe⁺ | SrF⁺ | I2 | AgH | AuH |
|---|---|---|---|---|---|---|---|---|
| A, outer screening | 8, 0.26 | 5, 0.03 | 9, 0.38 | 6, 0.24 | 9, 0.11 | 8, 0.57 | 13, 7.9 | 12, 2.8 |
| B, core guess | 9, 13 | 9, 0.74 | 9, 2.2 | 6, 0.77 | 13, 7.2 | 9, 22 | 13, 6.4 | 13, 6.6 |
| PySCF default (`minao`) | 9, 26 | 7, 58 | 9, 5.1 | 6, 2.4 | 10, 58 | 8, 52 | 10, 10 | 10, 9.5 |

- **A. SAP with the outer screening only (recommended).** Leave out the tightest screening charges, `N_core` in total, as those of the core. Con: a heuristic
  of ours without a citation; poorer where d electrons lie close to the core (Ag, Au).
- **B. Core Hamiltonian** for molecules with ECPs. Pro: trivial. Con: poor start.
- **C. Densities of free atoms** computed with the ECP (SAD). Pro: physical. Con: needs an atomic SCF with fractional occupations.

### F19 (closed 2026-12-26)

Design and increment records in full as they were in the roadmap at `claude_config` commit `bd784c8`.

### D39–D43 (decided 2026-12-27)
- **D39.** A. antisymmetrised physicists' notation inside CC (chosen). B. chemists' everywhere: one notation, but every published term has to be translated.
- **D40.** A. full tensors over spin orbitals: simplest, but `(2V)⁴` numbers (He–H2 aug-cc-pVTZ 2.6 GB) and about 64 times the work of a closed-shell code.
  B. spin blocks (chosen): faster and smaller, more terms.
- **D41.** A. usable from the input at once (chosen). B. library only until the closed-shell code exists.
- **D42.** Alternative: amplitudes 1e-6, saves 2–3 iterations, errors in the roadmap.
- **D43.** Alternatives: optional entry, or a warning above 0.02.

### D77–D80 (decided 2026-12-31)
- **D77.** A. a command on finished results (chosen). B. several basis sets in one input, all run together.
- **D78.** A. two points, `X⁻³` (chosen). B. exponent as an option. C. fit through three points.
- **D79.** A. energy of the larger basis set. B. two points with `exp(−1.63 X)` (chosen).
- **D80.** A. given explicitly (chosen). B. read from the name of the basis set.

### D81–D84 (decided 2026-12-31)
- **D81.** A. `method: "ccsd(t)"` (chosen). B. `method: "ccsd"` with `triples: "(t)"`: extends to other triples corrections, one more entry that is an error for MP2.
- **D82.** A. fixed `ijk` (chosen). B. fixed `abc`: scratch only `~o³`, but tiny, slow products for few electrons.
- **D83.** A. one thread, independent batches (chosen). B. implement D15 now with (T) as first user: M12 grows by a design of its own and the dependency `rayon`.
- **D84.** A. own function (chosen). B. a flag in `CcsdSettings`: UHF and ROHF would accept it and fail at run time.

### D15 `parallel.level` — replaced by `parallel.points` (D90, 2027-01-01)
An entry for the level (points, tasks, matrix operations, `"auto"`). The third level became part of the tasks in M9.4, so a number of points covers the others and their combinations.

### D91, D92 More elaborate `"auto"` and order of points (rejected by the author, 2027-01-01: not everything at once)
- **Memory from measured peaks:** of the first point, run alone, or of results in the scan directory (a test run `-i 1`). Accurate to a few %, but cores wait for the first point.
- **Tree of starts inside a line:** every `s`-th point from the one `s` before, the others outward from these. Steps with 12 points at once, whole lines / tree / ideal: 1 × 22: 22 / 7 / 2; 6 × 27: 32 / 16 / 14 (`m9/starts.py`).
  Same energies as in order (1e-6) for steps to 0.8 bohr: O2, N2 triplet (independent starts jump by 0.05–0.1 Eₕ there). Worth a look again if long scans of one variable matter.
