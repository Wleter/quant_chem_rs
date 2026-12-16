# Performance

This is a numerical project. Speed in the hot spots is a requirement, not a later polish. Run
times decide which molecules, basis sets and PES grids are feasible. Correctness still comes
first: an optimised path is only done when it is tested against a simple reference path.

## Know the hot spots

Expected cost centres (confirm by profiling, don't assume):

| Area | Scaling | What dominates |
|------|---------|----------------|
| ERI evaluation | `N⁴` (screened less) | Boys function, recurrences, contraction loops |
| Fock build J/K | `N⁴` | Integral-density contractions, memory traffic |
| AO→MO transformation | `N⁵` | Matrix products |
| MP2 | `N⁵` | Transformation |
| CCSD | `o²v⁴` | Particle–particle ladder and other contractions |
| (T) | `o³v⁴` | Triples loop |
| PES scan | × points | Embarrassingly parallel over points |

Code outside these (input parsing, setup, output) is written for clarity, not speed.

## Rules for hot code

- **Design for it.** Choose data layouts with the inner loops in mind: contiguous storage,
  the innermost loop running over the contiguous index, structure-of-arrays for primitive data
  (exponents, coefficients, centres) used in kernels.
- **No allocation in inner loops.** Preallocate scratch buffers and reuse them across shell
  quartets, iterations and scan points (as `coupled_chan_rs` does with faer `MemBuffer`).
- **Use GEMM.** Express tensor contractions (transformation, CC terms, J/K with density
  fitting) as matrix products via faer, reshaping/permuting indices once, instead of nested
  scalar loops.
- **Exploit structure.** Permutational symmetry of integrals, Schwarz screening, zero blocks
  (spin, symmetry), sparsity of the density difference in incremental Fock builds.
- **Specialise statically.** Use const generics or monomorphised kernels for low angular
  momenta in integral code, and no `dyn` dispatch or `Box` in inner loops. Keep a general
  fallback path.
- **Parallelise coarsely.** `rayon` over shell quartets/batches with thread-local accumulators
  reduced at the end (no locks or atomics on shared matrices in the inner loop), over PES
  points, over CC blocks. Check for false sharing and load imbalance (sort work by cost).
- **Precompute** shell-pair data (Gaussian product centres, exponents, prefactors) once per
  geometry, and Boys-function tables once per program.
- **Avoid needless work.** No redundant clones of matrices/tensors, no recomputation of
  invariant quantities inside iterations, and no bounds checks in proven-safe inner loops
  (iterators/`chunks_exact`), with `unsafe` only when measured to matter and documented.

## Measure

- Every hot-spot feature gets a benchmark (harness per roadmap M0) on realistic sizes, not
  just toy molecules. Record baseline numbers (machine, threads, time) in the crate's context
  file under "Verification"/"Performance", and compare after changes.
- Profile before optimising, see "Profiling". Report where time goes and optimise what dominates.
- Compare with an established code (PySCF single-thread/multi-thread timings) to see whether
  we're in the right order of magnitude. Being 10× slower on the same algorithm is a finding.
- Benchmarks and numerical tests in `--release`; debug timings are meaningless.

## Profiling

`.claude/scripts/profile.sh <crate> <bench> <filter> [seconds]` runs one criterion benchmark under
`cargo flamegraph`, e.g. `profile.sh qc_integral eri_tensor eri_class/pppp/3`. It prints the self
time per function and writes `target/profiles/<bench>_<filter>.svg`. The author likes to look at
the flamegraph: give its path, don't delete it (`cargo clean` does).

- The filter must match a single benchmark, otherwise the profile mixes them. Profile a realistic
  system as well as single classes: setup costs dominate tiny ones.
- In the table, code inlined into a function counts for that function. The flamegraph shows
  inlined functions separately (a wide box is much time; the order along x means nothing).
- The kernel setting `perf_event_paranoid = 2` on the author's machine allows user-space events
  only. That is why the script records `cycles:u` with `--user-callchains`; call graphs fail
  without the latter. No system change is needed.
- "No perf in this shell" means the session started in an older Nix shell: prefix the command
  with `env -u IN_NIX_SHELL`.
- Timings come from `cargo.sh bench`, not from profiled runs.

## In reviews and self-reviews

Flag in hot code: allocations, clones, `dyn`/`Box` dispatch, non-contiguous inner loops,
scalar loops that should be GEMM, missing screening/symmetry, lock contention, recomputation
inside iteration loops. In cold code, don't trade readability for speed.

## Reporting

When an increment touches a hot spot, the summary includes benchmark numbers before/after (or
the first baseline), and a note on remaining known bottlenecks.
