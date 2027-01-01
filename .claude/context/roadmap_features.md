# Feature catalogue

Moved here from `roadmap.md`. Read when planning a milestone.

What each feature is for, so it can be chosen in or out. `core` = needed for the goal of HF +
CC + PES. `recommended` = strongly useful. `later`/`optional` = depends on research needs.

| ID | Feature | What it is for | Class | Status |
|----|---------|----------------|-------|--------|
| F1 | Molecule, element data, xyz input, ghost atoms | Geometry definition, counterpoise | core | done (M1) |
| F2 | Gaussian basis sets, loader, normalisation | Everything | core | done (M1) |
| F3 | One-electron integrals (S, T, V) | Hamiltonian | core | done (M2) |
| F4 | ERIs with screening | Hamiltonian, Fock build | core | done (M3) |
| F5 | Multipole integrals | Dipole moments, properties | recommended | dipole done (43079c3), higher multipoles open |
| F6 | RHF | Closed-shell reference | core | done (M4) |
| F7 | UHF | Open-shell reference, bond breaking | recommended | done (M8) |
| F8 | ROHF | Spin-pure open-shell reference for RCCSD(T) | optional | done (M8), high spin only |
| F9 | DIIS, damping, level shift | SCF convergence | core | done (M5) |
| F10 | SAD/SAP guess, guess from previous point | Robust and continuous SCF along scans | recommended | done: SAP (M5), previous point (M7); SAD not chosen (D11) |
| F11 | SCF stability analysis | Detect saddle-point solutions (wrong state along PES) | recommended | done (M8); orbitals with `m`: all changes of `m` checked, those that keep it followed (M15.11–12); complex rotations checked, not followed (M15.13). Not checked: orbitals that mix the spins (GHF) |
| F12 | Population analysis, dipole | Physical interpretation | optional | done (45c5fc7) |
| F13 | AO→MO transformation | All correlated methods | core | done (M10.1, M10.3) |
| F14 | MP2 | Cheap correlation, sanity check for CC | recommended | done (M10): RHF, UHF and ROHF, all integral storages, frozen core |
| F15 | CCSD | Accurate correlation | core | open |
| F16 | CCSD(T) | "Gold standard" accuracy for PES | core | done: closed shells M12, open shells F17 |
| F17 | Open-shell CCSD(T) (UHF or RCCSD(T)) | Radicals, open-shell atom–molecule PES | CCSD: M11.11–16, (T): M16 | done |
| F18 | Point-group symmetry | State labels, state-selected PES, speed | core | labels and occupations done (M5); speed-up done (M14), blocks by `m` done (M15), general groups later (D13) |
| F19 | Density fitting / Cholesky ERIs | Larger systems, faster HF and MP2 | recommended | done 07c8800 |
| F20 | Effective core potentials (ECPs) | Heavy atoms (Rb, Cs, Sr, …), scalar relativity | later | done (2026-12-27) |
| F21 | PES scan driver | Potential curves/surfaces | core | done (M7) |
| F22 | Counterpoise correction | Accurate interaction energies (BSSE removal) | recommended | done (M13.1, M13.2) |
| F23 | CBS extrapolation | Basis-set-limit interaction energies | recommended | done (M13.3) |
| F24 | Output compatible with `coupled_chan_rs` | Feed PES into scattering calculations | recommended | open |
| F25 | Molden/cube export | Visualise orbitals | optional | open |
| F26 | Analytic gradients, geometry optimisation | Equilibrium geometries | later | open |
| F27 | DFT | Cheaper correlation for large systems | later | open |
| F28 | EOM-CCSD | Excited-state PES | later | open |
| F29 | Python bindings (PyO3) | Scripting, notebooks | optional | open |
| F30 | Obara–Saika / Head-Gordon–Pople integral engine | Faster ERIs, especially at higher angular momentum | later | next after M12 (author, 2026-12-31), section F30 in `roadmap.md` |
| F31 | Scalar relativity, all-electron (spin-free X2C) | Heavy atoms without ECPs | later | open (D27) |
| F32 | Perturbative spin-orbit coupling between states | `Ω`-resolved curves of heavy molecules | later | open (D27) |
| F33 | Two-/four-component SCF and CC | Strong spin-orbit coupling | later | open (D27) |
| F34 | Choice of the two-electron interaction | Range-separated DFT (`erf(ω r12)/r12`) | later | direction agreed (2026-12-17), when a method needs it |
| F35 | Two-electron integrals as local rules (Rys quadrature) | Derivative integrals: gradients (F26), relativistic terms (D27) | later | direction agreed (2026-12-17), consider with F26 |
| F36 | Maximum overlap method (MOM) | Follow a configuration without symmetry, or through crossings within one symmetry | later | recorded by the author (2026-12-21), not scheduled |
| F37 | Other rules for generated auxiliary basis sets | Fitting errors controlled by a threshold (atomic Cholesky), or fewer functions; numbers in D30 | later | noted by the author (2026-12-26), not scheduled |
| F38 | CCSD without integrals over four empty orbitals in memory | Basis sets from quintuple zeta on: ways C, D (vectors) and E (exact integrals) of D47, the best one picked by the numbers of orbitals. To ask before it: the input entry, and whether the default picks by memory and numbers of orbitals | later | wanted by the author, moved from M11.10 (2026-12-28), D47 |
| F39 | Open-shell CCSD with purer spin | Wave function closer to a spin eigenfunction than in RCCSD. Spin equations of Szalay and Gauss (correct ⟨S²⟩ within a truncated space), or fully spin-adapted (<https://arxiv.org/abs/2111.04186>; published energies for tests in its table VII, long equations, probably generated) | later | found promising by the author (2026-12-28), D52; needs an own design |
| F40 | Reusable plans of tensor contractions | Speed of CCSD iterations and of further calculations with the same orbital spaces, e.g. scans | recommended | postponed (author, 2026-12-31), design proposed (`roadmap.md`) |
| F41 | Calculations on several nodes | Large single calculations: (T) and the SCF over the nodes of a cluster, later CCSD. Many points of a scan need it less, since processes on several nodes share a scan already | later | on hold (author, 2027-01-01) with D94–D96, experiments done |

Notes on the less obvious ones:
- **F11** Along a PES, SCF can converge to a different (higher, or symmetry-broken) solution
  than at the neighbouring point, causing jumps in the curve. Stability analysis detects that.
- **F20** All-electron calculations on heavy atoms are expensive and miss relativistic effects.
  ECPs replace core electrons with a potential and are standard for alkali/alkaline-earth atoms
  in ultracold-physics PES. They need extra integral types (semi-local projector integrals).
- **F22** In a dimer calculation each monomer borrows the partner's basis functions, which
  artificially lowers the energy (basis-set superposition error). Counterpoise computes the
  monomers in the full dimer basis using ghost atoms (Boys–Bernardi,
  <https://doi.org/10.1080/00268977000101561>).
- **F23** Correlation energy converges slowly with basis size (`~X^-3` for cc-pVXZ). Two
  calculations (e.g. X = 3, 4) extrapolate to the limit (Helgaker et al. 1997,
  <https://doi.org/10.1063/1.473863>).
- **F30** A second, faster integral engine beside McMurchie–Davidson (D1): Obara–Saika
  recurrences (<https://doi.org/10.1063/1.450106>) with the Head-Gordon–Pople horizontal
  recurrence (<https://doi.org/10.1063/1.455553>), specialised kernels for low angular momentum.
  The McMurchie–Davidson engine stays as the reference path. Needs its own design,
  which starts with a profile.
- **F34** The style of `qc_operator` (the caller writes the matrix element, its computation is hidden)
  for two electrons, step 1: the interaction becomes a parameter, sketch
  `EriTensor::compute(&basis, &inverse_distance_12())` or `&long_range(omega)`. Mainly the Boys
  function values change (as for Gaussian charges in `qc_integral`), the kernel stays, and the choice
  is made once per calculation, so it should cost almost nothing.
- **F35** Step 2: a closure for the element. `1/r12 = (2/√π) ∫₀^∞ exp(−t² r12²) dt` factorises for each
  `t`, and for Gaussians a few values of `t` are exact (Rys quadrature), so `(ab|cd)` is a sum of
  products of one-dimensional integrals and a rule like
  `|[x, y, z]| x.overlap() * y.overlap() * z.overlap()` works, with the sum over `t` hidden. The closure
  is compiled into the loop; the cost is a second integral algorithm with delicate roots and weights.
  Worth it for derivatives, not for plain `1/r12`, where the current kernel is fast. The same
  quadrature makes `1/|r − C|` a local rule, for derivatives around a potential.
- **F36** Instead of the lowest orbitals (per symmetry), occupy those with the largest overlap
  `Cᵀ_old S C_new` with the previously occupied ones (Gilbert, Besley, Gill,
  <https://doi.org/10.1021/jp801738f>). Keeps a configuration where symmetry can't tell states
  apart; also the usual route to excited SCF states.
- **F40** Every contraction in blocks chooses the order of its indices, builds layouts for its copies and finds the sub-blocks, though all this depends only on the spaces and the labels, not on the numbers. A plan would hold the
  chosen order, the layouts and the list of positions and strides, and be made once for all iterations and for all calculations with the same numbers of orbitals per irrep (points of a scan). What it can save in a run of N2 cc-pVDZ
  (SCF included, profile of 2026-12-30): layouts 5 %, finding sub-blocks 6 %, allocations about 5 %, against 16 % for copying. To be decided in its design: plans held by the equations, or a cache with spaces and labels as key;
  who owns it across scan points; its memory (three numbers per index and sub-block); whether buffers of the copies are reused too.

### F41 Calculations on several nodes — on hold (author, 2027-01-01)
Was increment 7 of M9. Waits for D94–D96 (`roadmap_decisions.md`): way between nodes, starting a run, which stages.
Agreed before (author, 2027-01-01): in the order (T), SCF, then CCSD with a design of its own. Nothing of it is in the code; `parallel.stages.<stage>` has room for `nodes` (D93).

**First prototype**, all methods over TCP (`quant_chem_rs_testing/m9/prototype.patch` on da517b7).
**Nodes** (network namespaces, `veth` + `netem`; cores shared, so the reference are as many independent copies at once). Real TCP adds 40–80 µs per step and stays below 8 Gbit/s: like 1 and 10 Gbit Ethernet, not InfiniBand.
Speed-up of 6 nodes with 1 thread, 10 Gbit/s: SCF with vectors 4.6 (6 water), (T) 5.0–5.9, Cholesky 1.5, CCSD iterations 2.1 (3 water, closed shell), 1.0 (o2, UHF). 2 nodes with 3 threads, 4 water CCSD(T): 1.7; (T) 2.0, iterations 1.6.
- (T) is ready for it: one all-reduce at the end. SCF too: `N²` numbers per iteration.
- CCSD is limited by what every node repeats (reordering, small products), not by the network (10 % of the time). It needs distributed amplitudes and intermediates, a design of its own; gathering after each product isn't enough.
- At 1 Gbit/s (3 nodes with 2 threads) Cholesky is slower than without nodes (0.3–0.4), and so is the SCF of small systems (0.4–0.6; 6 water 2.2): every distributed part needs an estimate whether it pays off.
- The exact tensor was summed over the nodes (`N⁴/8` numbers); it should stay distributed by rows, which also divides the memory. The prototype divides no memory at all.

**Second experiment**, TCP against MPI for (T) and J/K only (`m9/ways/prototype.patch` on e72b492, use in `m9/README.md`).
- One binary with the TCP ring of the prototype, MPICH 5.0.1 or Open MPI 5.0.10 (`quant_chem_rs_testing/m9/ways`, patch on e72b492). Emulated nodes, 25 µs, 10 Gbit/s unless noted. Speed-up of 3 nodes with 2 threads over 3 independent copies, best of 4 (first row), 2, or 1 (last row):

  | | TCP | MPICH | Open MPI |
  |---|---|---|---|
  | SCF, 6 H2O, vectors | 1.61 | 1.65 | 1.55 |
  | SCF, 6 H2O, exact | 1.80 | 1.77 | 1.73 |
  | SCF, o3, UHF | 1.39 | 1.28 | 1.09 |
  | (T), 3 H2O, tasks dealt in turns | 2.11 | 2.29 | 1.79 |
  | SCF, 6 H2O, vectors, 1 Gbit/s | 1.30 | 1.18 | 1.34 |

- All-reduce between 2 nodes: 1 number 81 / 37 / 37 µs, 10⁶ numbers 14.7 / 13.6 / 14.3 ms. On one computer MPI uses shared memory: 15.5 / 3.4 / 1.3 µs, 8.7 / 3.0 / 3.1 ms. InfiniBand could not be tried; there MPI should be well ahead.
- Energies within 2e-12 Eₕ of one node, all ranks equal to the last bit in every run. MPI only recommends the latter, so a loop must take its decision to stop from one rank.
- Starting: TCP 2 ms, MPI 140–160 ms. A killed rank ends the run on all nodes with each of them.
- (T): tasks dealt in turns (`rank`, `rank + p`, …) are uneven, 1.07–1.70 s of work per rank; scattered by a hash of their index 1.61, 1.72, 1.72 s (the computer was busy then, so no speed-up). Use the scattered order, and sort by cost if that is not enough.
- Small SCF gain nothing (o2, 0.08 s). Integrals, CCSD iterations and memory are not divided, so whole calculations gain 1.2–1.4 here at most.

**If taken up:** a type for the nodes in `qc_parallel` with (T) first (scattered tasks), then J/K of the SCF with an estimate whether it pays off.
