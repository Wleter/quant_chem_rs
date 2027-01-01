<!-- synced: 1c53806 -->
# qc_parallel

Threads that share the work of a calculation (D15, M9). The only crate that uses `rayon`, which no public item names.
Entry point: `Threads`.

**Depends on (internal):** none · `rayon`, `thiserror` · **Used by:** `qc_matrix`, `qc_tensor`, `qc_iteration`, `qc_jk`, `qc_scf`, `qc_hartree_fock`, `qc_orbital_integrals`, `qc_mp2`, `qc_coupled_cluster`, `qc_calculation`

## Modules

- `lib` — `Threads` (`serial`, `new(n)`, `n_threads`, `map`, `map_with` with one state per thread, `sum_parts` for sums of large results, which are added in order as soon as possible and their memory reused), `ThreadsError`, `divide` (consecutive ranges of about equal cost).

## Conventions and invariants

- `Threads` is passed down as an argument, beside `MemoryBudget`; no global pool, no environment variables. A clone is a handle on the same threads. What an item calls gets `Threads::serial()`, or an API without threads.
- The calling thread works too, so the pool has `n − 1` threads. They start in `new` (0.1 ms each) and sleep between calls.
- Same bits for any number of threads, if the items depend only on the problem and the results are added in their order. Callers keep to this; then the number of threads, or fewer for lack of memory, is never visible in a result.
- The states are made by the caller before the threads start, so that memory comes from the budget with an ordinary error, and their number limits the threads.
- Items come from a locked iterator, one at a time. Waking the threads costs some 10 µs; each caller chooses items large enough.
- Different numbers of threads per stage (M9.6b): another `Threads` with fewer, in `qc_calculation`. A handle that uses only some of a larger pool was tried and is up to 15 % slower (i7-9750H, 6 of 12: CCSD of o2 median 1672 vs. 1461 ms, integrals of 4 H2O 207 vs. 177).

## Verification

- `sum_parts`: order of the additions, reuse of cleared parts. `divide`: no items, costs of zero, one large item, shares of a triangle.
- Order, every thread at work at once (barrier), mutable parts, limit by states, panics passed on with their message, nested use of the same threads.
- `SharedSums` (M9.3, `set` M9.5): several threads add to or replace scattered elements of one slice, each its own. The only `unsafe` of the workspace: one cast of `&mut [f64]` to `&[AtomicU64]`. Relaxed load and store, so as fast as a plain
  addition; if two threads hit the same element, a value can be lost, but nothing is undefined. Used where the elements of an item can't be cut out as a slice (integrals by sets of shell pairs).
