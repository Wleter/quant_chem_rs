<!-- synced: 4b2dd33 -->
# qc_orbital_integrals

Electron-repulsion integrals over orbitals (F13, M10). Entry points: `transform`, `EriSource` (exact tensor or vectors), `BlockHalfTransformed` and `TransformedVectors` (symmetry blocks, M14.5, M14.7b), and the frozen core (D17, D35):
`FrozenCore`, `CoreSelection`, `CoreSeparation`, `CorrelatedOrbitals`, `RestrictedOpenOrbitals`, each made of `OrbitalSet`s (coefficients, energies, irreps; `energies_by_irrep` for sorted ones).

**Depends on (internal):** `qc_core_potential`, `qc_hartree_fock`, `qc_integral`, `qc_matrix`, `qc_molecule`, `qc_parallel`, `qc_scf`, `qc_shell`, `qc_symmetry`, `qc_tensor`, `qc_utils` (dev: `qc_basis`, `qc_jk`, `qc_operator`, `criterion`) · **Used by:** `qc_mp2`, `qc_coupled_cluster`, `qc_calculation`

## Modules

- `transform` — `(pq|rs)` from an `EriTensor` or `EriFactors` for four independent sets of orbitals. `transform/reference_values.rs` from
  `uv run reference_scripts/orbital_integrals.py`.
- `half_transform` — `HalfTransformed` keeps `(ij|rs)` (vectors: `B_rs,P`); `with_bra([p, q])` gives `OrbitalIntegrals`, which computes `(pq|rs)` for any range of pairs `rs`.
  Uses the two halves of `transform`. Doesn't split itself by the budget, the caller chooses the sets. Used by closed-shell CCSD.
- `block_half_transform` — `BlockHalfTransformed::new(&EriBlocks, [r, s], budget)`, then `transform([p, q], budget)` gives a `BlockTensor` with rows `pq`, columns `rs`. Takes `OrbitalSet`s
  sorted by irrep (`OrbitalSet::sorted_by_irrep`), any part of the orbitals (`select`). `size` tells the memory beforehand. Exact integrals only.
- `transformed_vectors` — `TransformedVectors::new(&EriFactorBlocks, [p, q], budget)` keeps `B_pq,P` in blocks; `integrals(&ket)` gives a `BlockTensor`, `write_columns` some columns `rs` of one block. For CCSD, which needs the
  same pairs several times. `BlockSource::transform` uses `transform_factors` instead, which splits the vectors by the budget. The second pair is half the work if it is the same object.
- `block_source` — `BlockSource::{Blocks(&EriBlocks), FactorBlocks(&EriFactorBlocks), Plain(EriSource)}`, what methods over blocks take: `arranged(set)` sorts by irrep or drops the irreps (`Plain`), `transform` gives a `BlockTensor`, one block for `Plain`; `basis` for matrices of operators.
- `frozen_core` — `FrozenCore::new(system, selection, separation, budget)` once per geometry (one atomic HF per atom with a core), `CorrelatedOrbitals::new(orbitals, occupied, core)` per spin.
  ROHF: `CorrelatedOrbitals::semicanonical(reference, core)` takes the core out of the closed orbitals, then diagonalises `F^σ` per spin and irrep.
  `RestrictedOpenOrbitals` are the same orbitals before that rotation, common to both spins, with the mean energies of `result.orbitals`; `of_spins` gives them as `CorrelatedOrbitals`, whose Fock matrices are then not diagonal.
- `benches/transform.rs` — criterion, `(ia|jb)`; for molecules also `(ab|ip)`, plain / one block / blocks.

## Conventions and invariants

- Orbitals with `m` (M15.4, D64): `OrbitalSet`s of a solution are real, but have the irreps with `m` (`axial_irrep`), so rotations are per label and σ and δ don't mix. `BlockSource::arranged` converts them: irreps of real
  functions, or `±m`, where both orbitals of a pair get the coefficients of the x function (`√2 Re ψ`). It panics if a pair is incomplete or its energies differ by more than 1e-6 Eₕ. Never pass sets that are not arranged to blocks.
  One-electron matrices over arranged orbitals only by `BlockSource::operator_elements`: `Cᵀ F C` gives elements between `m` and `−m` that should vanish, and for solutions `with_axial_orbitals` the elements of `−m` from the block of `F` for `+m`.
- `OrbitalSet::with_equal_pairs` is right for every closed shell, also with degenerate orbitals within an irrep, which `arranged` leaves different for `±m`.
- `OrbitalSet::form` (M15.10c): `Axial` for solutions `with_axial_orbitals`, whose `−m` columns are in the places of the sines; irreps alone can't tell `πy` from `π−`. `arranged` moves them to the cosines (`over_cosines`, by
  `SymmetryAdaptedBasis::exchange_pairs`) and gives form `Real`; pairs may differ or be incomplete. If all pairs of a set are equal up to sign and 1e-10 (measured: 6e-14), both orbitals get the same column, so the set is self-conjugate
  (M15.10d1). All or nothing: a degeneracy within an irrep, or one differing pair, leaves the whole set as it is. Plain integrals and those over real functions panic. The frozen core needs no change: its projector is the same matrix in both forms.
- Tensors over such orbitals are `(pq|r̄s̄)`, columns with inverse spaces. `BlockHalfTransformed` doesn't need the conjugates in the sets (D68, sets lacking some). If the sets have them with exactly equal coefficients
  (`is_self_conjugate`), `±M` is stored once in the first half, and in the second half `−M` is copied from `M`. Mixed cases (only bra or only ket) work too.
  `OrbitalSet::conjugated` gives the set of the conjugates, sorted by irrep: same coefficients, inverse irreps (M15.8).
- `TransformedVectors` and `transform_factors` over `χ_m` (M15.7): `B_pq,P` for `M` and `−M`; stored once if the sets are self-conjugate, then `of_product(−M)` gives the stored vectors with the places of the conjugate pairs
  (`StoredVectors::pairs`). Otherwise both are transformed from the vectors for `M`. `fill_matrices` has the matrices with `M ≥ 0` computed and copies the others, for exact integrals and vectors.

- The pair `kl` is transformed first, for each packed pair `ij`, then `ij` for each `rs`: the result of the second half is then contiguous in `Tensor4`.
- `unpack_symmetric` puts the batch index between the two function indices, so each half is two matrix products per batch, without a loop over pairs.
- The half-transformed integrals fill what the budget has left, for as many orbitals `s` as fit; each part repeats the whole first half.
- Vectors: `B_pq,P` for as many `P` as the budget has room for, then one product per part; no repeated work. If `pq` and `rs` are the same matrices (pointer comparison),
  `B` is computed once and `add_gram` does half the product; copies of the same orbitals only cost time.
- Cheapest with the smaller set of each pair first; the caller orders the sets.
- Blocks: `C̃ = U⁻¹ C`, only rows of the orbital's own irrep. Others must be below 1e-10 of its largest coefficient (panic, also for unsorted sets). Per triangle of `EriBlocks` and batch, each rectangle
  `K × L` of `kl` is unpacked once as `(l, batch, k)`, from which either index can be transformed first (the cheaper one), and gives both `(R, S) = (K, L)` and `(L, K)`; triangles give one.
  `gather_columns` and `BATCH_SIZE` are shared with `transform`. Neither half splits by the budget; scratch of a batch is not reserved, as in `transform`.

- Threads (M9.5): an argument of `BlockSource::transform`, `BlockHalfTransformed`, `TransformedVectors`. Items are batches of 16 matrices of all products of irreps together (vectors: of one product), so equal bits for both halves and `B_pq,P`; the
  products of vectors use `qc_matrix`'s `add_products`/`add_gram`, equal bits in all cases tried. `Workspaces` holds the scratch of each thread: that of the others is reserved, at most a quarter of what the budget has left, otherwise fewer threads; that of
  the calling one is not, so a budget that is enough for one thread is enough for several. `fill_matrices` gives all matrices of a tensor at once. `Plain` stays serial, as reference.

- Frozen core: `"standard"` is a table of shells per `l`, minus the shells an ECP replaces (`qc_core_potential::replaced_shells`), so filled 4f is never taken for 5p. Numbers per element take the lowest levels by energy.
  With ECP60 the Xe shells 5s5p stay in the standard core (Au: 4 orbitals). ECPs with other electron counts than in the table are an error.
- Unlisted elements freeze nothing; a listed element that is in no atom (ghosts count) is an error. `CoreSelection::n_orbitals` checks this without computing
  anything, for `resolve`. Only `CoreSeparation` derives serde; the input form of the selection is `qc_calculation::FrozenCoreInput`.
- The projector on the core has the rank of the core, so the rotated valence orbitals are exactly orthogonal to it. Their coupling to the core in F is neglected.

- Rotations (semi-canonical, rotated core) are done per irrep, so degenerate orbitals of different irreps don't mix; elements of `F` and of the core projector between irreps are not used. Orbitals stay in
  ascending energy, not grouped by irrep; only irreps are kept, not labels (σ and δ of one irrep may mix if degenerate).

## Verification

- 2 and 5 threads against one in all comparisons of blocks: equal bits for exact integrals, 1e-12 for vectors; number of threads for a given budget.
- `m`: `(pq|r̄s̄)` against complex sums over real integrals from `EriTensor` (2e-12, imaginary parts below 1e-12): CO, tilted N2 (both kinds); also with different orbitals for `±m` in bra, ket or both, and sets without some conjugates;
  exact memory of the first half.

- Irreps: tilted N2 (both separations) and tilted triplet O2 (semi-canonical, common, with and without core) against no symmetry: energies 1e-9, projectors 1e-8, no overlap with SCF orbitals of other irreps (1e-12);
  K⁺ with irreps that are completely in the core. `(pq|rs)` over all orbitals of H2O, HCN and tilted N2 (2, 4, 8 irreps): below 1e-12 unless the product of irreps is the identity, and then the largest of each combination is above 1e-3.
- Frozen core: energies in `qc_mp2`; here every error, both sides of every step of the standard table, orthonormality and diagonal Hamiltonian of both ways.
- `semicanonical` (CH2, both ways): orthonormal, `F^σ` diagonal within both sets, β occupied space inside the α one.
- H2O cc-pVDZ vs. PySCF 2.15.1 `ao2mo`, element by element with coefficients given by a formula (no arbitrary signs): below 5e-13 for elements up to 70 (tested 1e-12).
- Direct `N⁴` sums (1e-13), permutational symmetry, identity coefficients (exact), split by the memory budget.
- `HalfTransformed` vs. `transform` (1e-13), exact and vectors, ranges of pairs, empty sets.
- Blocks vs. `transform` from `EriTensor`, all elements, zeros included (1e-12): H2O (plane, none; spherical, Cartesian), tilted HNO, CO, tilted N2 (both kinds), α/β sets of tilted triplet O2, sets lacking irreps, empty
  sets; PySCF elements through `Symmetry::None` (1e-12); exact reservations. For `(vv|vv)` of tilted N2 the two differ by 1.2e-12 (not tested): `transform` breaks `(pq|rs) = (rs|pq)` by 1.1e-12, the blocks by 9e-14.
- Vectors in blocks: vs. `transform` from the exact integrals (1e-11 with a Cholesky threshold of 1e-14; at 1e-13 the irregular orbitals, coefficients up to 8, amplify the errors to 5e-10), the same molecules and sets; ranges
  of columns, parts by the budget, an irrep without vectors, budget exact.
- Vectors: definition with a coarse threshold (1e-13), Cholesky 1e-12 vs. the PySCF elements (1e-10), same-pair path = general path, split by the budget.

## Performance

`(ia|jb)`, N/5 occupied, 1 thread, i7-9750H, 2026-12-27 with other load (~8), so only the ratios count: 0.44, 12, 340 ms at N = 24, 50, 100.
Batches of 8, 16 and 32 pairs are equal within the noise; 64 and 256 are up to 1.7 and 2.6 times slower than 16. Not profiled, not compared with PySCF.

`BlockHalfTransformed`, both halves (2026-12-29, i7-9750H, 1 thread, load 6–9, fastest of 4 interleaved runs), ms, plain / one block / blocks:

| | `(ia\|jb)` | `(ab\|ip)`, all `p` |
|---|---|---|
| He–H2 plane, aug-cc-pVTZ | 21.2 / 18.8 / 11.2 | 25.5 / 25.7 / 12.5 |
| He2, aug-cc-pVTZ | 4.0 / 3.9 / 0.42 | 4.8 / 4.9 / 0.53 |
| N2, cc-pVDZ | 1.09 / 1.08 / 0.18 | 1.33 / 1.25 / 0.24 |
| H2O plane, cc-pVDZ | 0.48 / 0.45 / 0.25 | 0.64 / 0.62 / 0.34 |

Parities → `m` (M15.4, 2026-12-30, load 5–12 and falling), µs: He2 aug-cc-pVTZ `(ia|jb)` 559 → 297, `(ab|ip)` 701 → 506; N2 cc-pVDZ 223 → 154, 295 → 253. Real functions as fast as at 4b2cff5 (within 1–4 %, 8 interleaved runs).

He–H2: gathering, unpacking and copying take more time than the matrix products, and their data only halve with 2 irreps.
