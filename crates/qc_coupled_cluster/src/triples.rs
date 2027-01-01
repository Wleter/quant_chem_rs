//! The correction (T) for the excitations of three electrons of a closed shell.
//!
//! It is a sum over three occupied orbitals `i`, `j` and `k`, and for each choice over all empty
//! orbitals `a`, `b` and `c`. A task is the part of the sum with given `i`, `j` and `k`. All
//! quantities that the tasks need are computed before the first one and only read by them, so the
//! tasks are independent of each other.
//!
//! # Method
//!
//! Most of the time is spent on the connected part `W` of the numerators, the sum of
//!
//! `Σ_d (ia|bd) t_kj^cd − Σ_l (jl|kc) t_il^ab`
//!
//! over the six orders of the pairs `ia`, `jb` and `kc`. Both sums are one product of two matrices,
//! with a summed index `s` that runs over the empty orbitals `d` and then the occupied ones `l`:
//! the [`Ladder`] of `i` with the columns `ab`, and the [`Lines`] of `k` and `j` with the columns
//! `c`. A ladder is stored for both orders of `ab`. Each product can then be added directly to `W`,
//! whichever of the orbitals `a`, `b` and `c` is the one of the lines.
//!
//! # Symmetry
//!
//! The occupied orbitals of a task have one irrep each, so the elements of `W` that don't vanish
//! are those with `Γ_a Γ_b Γ_c = Γ_i Γ_j Γ_k`. They are stored in [blocks](Block) with one irrep for
//! each of `a`, `b` and `c`.
//!
//! For orbitals with a definite angular momentum, `i`, `j`, `k` and `s` stand for the orbitals
//! themselves in the ladders and `a`, `b` and `c` for their conjugates, and in the lines `s` stands
//! for the conjugate too. A task and the one with the conjugates of its orbitals have the same
//! energy, so only one of them is computed.

use std::collections::BTreeMap;

use log::info;
use qc_matrix::{
    MatrixMut,
    MatrixRef,
};
use qc_orbital_integrals::OrbitalSet;
use qc_parallel::Threads;
use qc_symmetry::Irrep;
use qc_tensor::{
    BlockTensor,
    SubBlock,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::spatial_blocks::{
    OrbitalSpaces,
    PURPOSE,
};

/// The orders of three indices.
const PERMUTATIONS: [[usize; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0]];

/// The integrals and amplitudes over all orbitals from which [`Triples`] are made, for sets with
/// the conjugates of all their orbitals.
#[derive(Debug)]
pub(crate) struct TriplesSource {
    /// `t_i^a` in the order `ia`.
    pub(crate) singles: BlockTensor,
    /// `t_ij^ab` in the order `ijab`.
    pub(crate) doubles: BlockTensor,
    /// `(bd|kc)` in the order `bdkc`.
    pub(crate) vvov: BlockTensor,
    /// `(kc|ij)` in the order `kcij`.
    pub(crate) ovoo: BlockTensor,
    /// `(kc|ld)` in the order `kcld`.
    pub(crate) ovov: BlockTensor,
}

/// The energy of the excitations of three electrons, as a sum over independent tasks.
#[derive(Debug)]
pub(crate) struct Triples<'a> {
    occupied: Vec<Occupied>,
    /// For each pair of occupied orbitals, the second one running fastest.
    pairs: Vec<OccupiedPair>,
    empty: EmptyOrbitals,
    /// The blocks of `W` for each product of the irreps of `i`, `j` and `k`.
    blocks: BTreeMap<Irrep, TripleLayout>,
    budget: &'a MemoryBudget,
}

/// An occupied orbital `x` with the quantities that have only this one.
#[derive(Debug)]
struct Occupied {
    irrep: Irrep,
    energy: f64,
    /// The position of the conjugate orbital, which is the orbital itself for real functions.
    conjugate: usize,
    /// `t_x^a` for the `a` with the irrep of `x`.
    singles: Vec<f64>,
    /// The ladders with the columns `ab` and `ba`, where `a` belongs to `x`.
    ladders: [Ladder; 2],
}

/// `(xa|db)` in the rows `d` and `−t_xl^ab` in the rows `l` below, with pairs of `a` and `b` as
/// columns, for an occupied orbital `x`.
#[derive(Debug)]
struct Ladder {
    values: Vec<f64>,
    /// For each irrep of the rows the position of its matrix.
    starts: Vec<usize>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

/// The quantities with two occupied orbitals `y` and `z`.
#[derive(Debug)]
struct OccupiedPair {
    lines: Lines,
    /// `(yb|zc)` in the order `bc`, for the pairs with the product of the irreps of `y` and `z`.
    integrals: Vec<f64>,
    /// The share of the budget held by `lines` and `integrals`.
    _reservation: MemoryReservation,
}

/// `t_yz^cd` in the rows `d` and `(yc|zl)` in the rows `l` below, with the columns `c`, for two
/// occupied orbitals `y` and `z`.
#[derive(Debug)]
struct Lines {
    values: Vec<f64>,
    /// For each irrep of `c` the position of its matrix and the number of the irrep of its rows, or
    /// `None` if there are no such rows.
    matrices: Vec<Option<(usize, usize)>>,
}

/// The empty orbitals and the summed index `s`.
#[derive(Debug)]
struct EmptyOrbitals {
    /// The irreps with the energies of their orbitals.
    irreps: Vec<(Irrep, Vec<f64>)>,
    summed: Vec<SummedIrrep>,
    /// The pairs of empty orbitals for each product of their irreps.
    pairs: BTreeMap<Irrep, PairLayout>,
}

/// The values of the summed index `s` with one irrep: first empty, then occupied orbitals.
#[derive(Clone, Copy, Debug)]
struct SummedIrrep {
    irrep: Irrep,
    n_empty: usize,
    n_occupied: usize,
}

impl SummedIrrep {
    fn dim(self) -> usize {
        self.n_empty + self.n_occupied
    }
}

/// The order of the pairs of empty orbitals `p` and `q` with one product of their irreps.
///
/// Pairs with the same two irreps are consecutive, with `p` running fastest.
#[derive(Clone, Debug, Default)]
struct PairLayout {
    len: usize,
    /// The numbers of the irreps of `p` and `q`, and the position of their first pair.
    parts: Vec<([usize; 2], usize)>,
}

impl PairLayout {
    /// Returns the position of the first pair with the given irreps.
    fn start(&self, irreps: [usize; 2]) -> usize {
        let part = self.parts.iter().find(|(other, _)| *other == irreps);
        part.expect("the irreps have the product of the layout").1
    }
}

/// The blocks of a tensor over `a`, `b` and `c` with one product of their irreps.
#[derive(Clone, Debug, Default)]
struct TripleLayout {
    len: usize,
    blocks: Vec<Block>,
}

impl TripleLayout {
    /// Returns the position of the first element with the given irreps.
    fn start(&self, irreps: [usize; 3]) -> usize {
        let block = self.blocks.iter().find(|block| block.irreps == irreps);
        block.expect("the irreps have the product of the layout").start
    }
}

/// The elements with one irrep for each of `a`, `b` and `c`, which are consecutive, with `a`
/// running fastest and `c` slowest.
#[derive(Clone, Copy, Debug)]
struct Block {
    /// The numbers of the irreps.
    irreps: [usize; 3],
    dims: [usize; 3],
    start: usize,
}

/// The part of the sum with the occupied orbitals `i ≥ j ≥ k`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Task {
    orbitals: [usize; 3],
    /// How many parts are equal to this one, because they have the same orbitals in another order
    /// or the conjugates of all of them.
    count: f64,
}

/// Memory for the intermediate results of a task, which can be used for one after the other.
#[derive(Debug)]
struct Scratch {
    connected: Vec<f64>,
    /// `V`, the sum of the connected and the disconnected part.
    total: Vec<f64>,
    /// Two matrices over pairs of empty orbitals.
    planes: [Vec<f64>; 2],
    /// The share of the budget held by the vectors.
    _reservations: [MemoryReservation; 4],
}

impl<'a> Triples<'a> {
    /// Returns the sum for the given `source`, over the `occupied` and the `empty` orbitals in the
    /// order of `spaces`.
    pub(crate) fn new(
        source: TriplesSource,
        [occupied, empty]: [&OrbitalSet; 2],
        spaces: &OrbitalSpaces<'a>,
    ) -> Result<Self, MemoryError> {
        let budget = spaces.budget;
        let empty = EmptyOrbitals::new(empty, spaces);
        let TriplesSource {
            singles,
            doubles,
            vvov,
            ovoo,
            ovov,
        } = source;

        // The orbitals with their irreps and numbers within them.
        let mut orbitals = Vec::with_capacity(occupied.len());
        for &(irrep, dim) in spaces.occupied.blocks() {
            orbitals.extend((0..dim).map(|number| (irrep, number)));
        }
        let mut all = Vec::with_capacity(orbitals.len());
        for (&x, &energy) in orbitals.iter().zip(occupied.energies_by_irrep().into_iter().flatten()) {
            let conjugate = (x.0.inverse(), x.1);
            let conjugate = orbitals.iter().position(|&other| other == conjugate);
            all.push(Occupied {
                irrep: x.0,
                energy,
                conjugate: conjugate.expect("the set has the conjugates of all orbitals"),
                singles: empty.singles(&singles, x),
                ladders: [
                    Ladder::new([&vvov, &doubles], x, false, &empty, budget)?,
                    Ladder::new([&vvov, &doubles], x, true, &empty, budget)?,
                ],
            });
        }
        drop(vvov);
        let mut pairs = Vec::with_capacity(orbitals.len().pow(2));
        for &y in &orbitals {
            for &z in &orbitals {
                pairs.push(OccupiedPair::new([&doubles, &ovoo, &ovov], [y, z], &empty, budget)?);
            }
        }

        let mut triples = Self {
            occupied: all,
            pairs,
            empty,
            blocks: BTreeMap::new(),
            budget,
        };
        for task in triples.tasks() {
            let product = triples.irrep_of(task.orbitals);
            let empty = &triples.empty;
            triples.blocks.entry(product).or_insert_with(|| empty.triples(product));
        }
        Ok(triples)
    }

    /// Returns the energy in Eₕ.
    ///
    /// The tasks are divided among the `threads`. Their energies are added in the order of the
    /// list, so rounding errors don't depend on the order in which they are computed.
    pub(crate) fn energy(&self, threads: &Threads) -> Result<f64, MemoryError> {
        let tasks = self.tasks();
        let mut scratches = one_per_thread(threads.n_threads().min(tasks.len()), || self.scratch())?;
        let energies = threads.map_with(&mut scratches, tasks, |scratch, task| self.energy_of(task, scratch));
        Ok(energies.iter().sum())
    }

    /// Returns the tasks, whose sum is that over all `i`, `j` and `k`.
    fn tasks(&self) -> Vec<Task> {
        let mut tasks = Vec::new();
        for i in 0..self.occupied.len() {
            for j in 0..=i {
                for k in 0..=j {
                    // Three electrons can't leave the same orbital.
                    if i == k {
                        continue;
                    }
                    let orbitals = [i, j, k];
                    let mut conjugates = orbitals.map(|x| self.occupied[x].conjugate);
                    conjugates.sort_unstable_by(|x, y| y.cmp(x));
                    if conjugates > orbitals {
                        continue;
                    }
                    let n_orders = if i == j || j == k { 3.0 } else { 6.0 };
                    tasks.push(Task {
                        orbitals,
                        count: if conjugates == orbitals { n_orders } else { 2.0 * n_orders },
                    });
                }
            }
        }
        tasks
    }

    /// Returns memory that is enough for each of the tasks.
    fn scratch(&self) -> Result<Scratch, MemoryError> {
        let len = self.blocks.values().map(|layout| layout.len).max().unwrap_or(0);
        let largest = self.empty.irreps.iter().map(|(_, energies)| energies.len()).max();
        let vec = |len| self.budget.filled_vec(len, 0.0, PURPOSE);
        let (connected, first) = vec(len)?;
        let (total, second) = vec(len)?;
        let (plane, third) = vec(largest.unwrap_or(0).pow(2))?;
        let (other_plane, fourth) = vec(plane.len())?;
        Ok(Scratch {
            connected,
            total,
            planes: [plane, other_plane],
            _reservations: [first, second, third, fourth],
        })
    }

    /// Returns the part of the energy that belongs to `task`,
    ///
    /// `⅓ Σ W^abc (4 V^abc + V^bca + V^cab − 2 V^acb − 2 V^bac − 2 V^cba) / D`
    ///
    /// with `D = ε_i + ε_j + ε_k − ε_a − ε_b − ε_c`, where all quantities have the occupied
    /// orbitals `i`, `j` and `k`. The sum over the empty ones is the same for every order of `i`,
    /// `j` and `k`.
    fn energy_of(&self, task: Task, scratch: &mut Scratch) -> f64 {
        let layout = &self.blocks[&self.irrep_of(task.orbitals)];
        let Scratch {
            connected,
            total,
            planes: [plane, transposed],
            ..
        } = scratch;
        let (w, v) = (&mut connected[..layout.len], &mut total[..layout.len]);
        self.connected(task.orbitals, layout, w);
        v.copy_from_slice(w);
        self.add_disconnected(task.orbitals, layout, v);

        let occupied: f64 = task.orbitals.iter().map(|&x| self.occupied[x].energy).sum();
        let mut sum = 0.0;
        for block in &layout.blocks {
            let [n_a, n_b, n_c] = block.dims;
            let [a_energies, b_energies, c_energies] = block.irreps.map(|irrep| &self.empty.irreps[irrep].1);
            let w = &w[block.start..][..n_a * n_b * n_c];
            let [abc, bca, cab, acb, bac, cba] = PERMUTATIONS.map(|order| {
                let start = layout.start(order.map(|n| block.irreps[n]));
                &v[start..][..w.len()]
            });
            for (c, c_energy) in c_energies.iter().enumerate() {
                // The three terms in which a runs faster than b, and the transpose of the others.
                for (b, plane) in plane.chunks_exact_mut(n_a).take(n_b).enumerate() {
                    let abc = &abc[n_a * (b + n_b * c)..][..n_a];
                    let acb = &acb[n_a * (c + n_c * b)..][..n_a];
                    let cab = cab[c + n_c * n_a * b..].iter().step_by(n_c);
                    for (((sum, abc), acb), cab) in plane.iter_mut().zip(abc).zip(acb).zip(cab) {
                        *sum = 4.0 * abc - 2.0 * acb + cab;
                    }
                }
                for (a, transposed) in transposed.chunks_exact_mut(n_b).take(n_a).enumerate() {
                    let bac = &bac[n_b * (a + n_a * c)..][..n_b];
                    let bca = &bca[n_b * (c + n_c * a)..][..n_b];
                    let cba = cba[c + n_c * n_b * a..].iter().step_by(n_c);
                    for (((sum, bac), bca), cba) in transposed.iter_mut().zip(bac).zip(bca).zip(cba) {
                        *sum = bca - 2.0 * bac - 2.0 * cba;
                    }
                }
                for (b, b_energy) in b_energies.iter().enumerate() {
                    let w = &w[n_a * (b + n_b * c)..][..n_a];
                    let plane = &mut plane[n_a * b..][..n_a];
                    for (v, other) in plane.iter_mut().zip(transposed[b..].iter().step_by(n_b)) {
                        *v += other;
                    }
                    sum += sum_of_quotients(w, plane, occupied - b_energy - c_energy, a_energies);
                }
            }
        }
        task.count / 3.0 * sum
    }

    /// Overwrites `w` with `W_ijk^abc`, for the given occupied orbitals.
    ///
    /// It is the sum of `Σ_d (ia|bd) t_kj^cd − Σ_l (jl|kc) t_il^ab` over the six orders of the
    /// pairs `ia`, `jb` and `kc`.
    ///
    /// If two of the occupied orbitals are equal, exchanging them with their empty orbitals turns
    /// three of the terms into the others. Only three are then computed, and the transposed ones
    /// added to them.
    fn connected(&self, orbitals: [usize; 3], layout: &TripleLayout, w: &mut [f64]) {
        w.fill(0.0);
        let [i, j, k] = orbitals;
        // In the products with `kc` = 1 the elements of `W` are not consecutive, so these are left
        // out.
        let (terms, equal) = if i == j {
            (&[[0, 1, 2], [1, 2, 0], [2, 1, 0]][..], Some([1, 0, 2]))
        } else if j == k {
            (&[[1, 2, 0], [0, 1, 2], [1, 0, 2]][..], Some([0, 2, 1]))
        } else {
            (&PERMUTATIONS[..], None)
        };
        for block in &layout.blocks {
            let [n_a, n_b, n_c] = block.dims;
            let w = &mut w[block.start..][..n_a * n_b * n_c];
            // The pair `ia` belongs to the ladder, `kc` has the orbital c of the lines.
            for &[i, j, k] in terms {
                let lines = &self.pair(orbitals[k], orbitals[j]).lines;
                let Some((start, summed)) = lines.matrices[block.irreps[k]] else {
                    continue;
                };
                let n_summed = self.empty.summed[summed].dim();
                let matrix = |values, n_columns| MatrixRef::from_column_major_slice(values, n_summed, n_columns);
                let lines = matrix(&lines.values[start..][..n_summed * block.dims[k]], block.dims[k]);

                let (first, second) = (i.min(j), i.max(j));
                let ladder = &self.occupied[orbitals[i]].ladders[usize::from(j < i)];
                let product = self.occupied[orbitals[i]].irrep * self.empty.summed[summed].irrep;
                let start = self.empty.pairs[&product].start([block.irreps[first], block.irreps[second]]);
                let n_pairs = block.dims[first] * block.dims[second];
                let ladder = &ladder.values[ladder.starts[summed] + n_summed * start..][..n_summed * n_pairs];
                match k {
                    0 => MatrixMut::from_column_major_slice(w, n_a, n_b * n_c).add_product(
                        1.0,
                        lines.transpose(),
                        matrix(ladder, n_pairs),
                    ),
                    1 => {
                        let planes = w.chunks_exact_mut(n_a * n_b).zip(ladder.chunks_exact(n_summed * n_a));
                        for (w, ladder) in planes {
                            MatrixMut::from_column_major_slice(w, n_a, n_b).add_product(
                                1.0,
                                matrix(ladder, n_a).transpose(),
                                lines,
                            );
                        }
                    }
                    _ => MatrixMut::from_column_major_slice(w, n_a * n_b, n_c).add_product(
                        1.0,
                        matrix(ladder, n_pairs).transpose(),
                        lines,
                    ),
                }
            }
        }
        if let Some(order) = equal {
            add_exchanged(layout, order, w);
        }
    }

    /// Adds `t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb)` to `v`, for the given occupied
    /// orbitals.
    fn add_disconnected(&self, orbitals: [usize; 3], layout: &TripleLayout, v: &mut [f64]) {
        let irreps = orbitals.map(|x| self.occupied[x].irrep);
        for block in &layout.blocks {
            let [n_a, n_b, n_c] = block.dims;
            let v = &mut v[block.start..][..n_a * n_b * n_c];
            for (single, [first, second]) in [(0, [1, 2]), (1, [0, 2]), (2, [0, 1])] {
                if self.empty.irreps[block.irreps[single]].0 != irreps[single] {
                    continue;
                }
                let singles = &self.occupied[orbitals[single]].singles;
                let start =
                    self.empty.pairs[&(irreps[first] * irreps[second])].start([block.irreps[first], block.irreps[second]]);
                let integrals = &self.pair(orbitals[first], orbitals[second]).integrals[start..];
                for (column, v) in v.chunks_exact_mut(n_a).enumerate() {
                    let (b, c) = (column % n_b, column / n_b);
                    let (values, factor) = match single {
                        0 => (singles.as_slice(), integrals[column]),
                        1 => (&integrals[n_a * c..], singles[b]),
                        _ => (&integrals[n_a * b..], singles[c]),
                    };
                    for (v, value) in v.iter_mut().zip(values) {
                        *v += factor * value;
                    }
                }
            }
        }
    }

    fn pair(&self, y: usize, z: usize) -> &OccupiedPair {
        &self.pairs[y * self.occupied.len() + z]
    }

    /// Returns the product of the irreps of three occupied orbitals.
    fn irrep_of(&self, orbitals: [usize; 3]) -> Irrep {
        let [i, j, k] = orbitals.map(|x| self.occupied[x].irrep);
        i * j * k
    }
}

impl EmptyOrbitals {
    fn new(empty: &OrbitalSet, spaces: &OrbitalSpaces<'_>) -> Self {
        let blocks = spaces.empty.blocks().iter().zip(empty.energies_by_irrep());
        let irreps: Vec<(Irrep, Vec<f64>)> = blocks.map(|(&(irrep, _), energies)| (irrep, energies.to_vec())).collect();
        let mut summed: Vec<SummedIrrep> = irreps
            .iter()
            .map(|(irrep, energies)| SummedIrrep {
                irrep: *irrep,
                n_empty: energies.len(),
                n_occupied: 0,
            })
            .collect();
        for &(irrep, n_occupied) in spaces.occupied.blocks() {
            match summed.iter_mut().find(|summed| summed.irrep == irrep) {
                Some(summed) => summed.n_occupied = n_occupied,
                None => summed.push(SummedIrrep {
                    irrep,
                    n_empty: 0,
                    n_occupied,
                }),
            }
        }
        let mut pairs: BTreeMap<Irrep, PairLayout> = BTreeMap::new();
        for (q, (q_irrep, q_energies)) in irreps.iter().enumerate() {
            for (p, (p_irrep, p_energies)) in irreps.iter().enumerate() {
                let layout = pairs.entry(*p_irrep * *q_irrep).or_default();
                layout.parts.push(([p, q], layout.len));
                layout.len += p_energies.len() * q_energies.len();
            }
        }
        Self { irreps, summed, pairs }
    }

    /// Returns the layout of a tensor over three empty orbitals with the given `product` of their
    /// irreps.
    fn triples(&self, product: Irrep) -> TripleLayout {
        let mut layout = TripleLayout::default();
        for (c, (c_irrep, c_energies)) in self.irreps.iter().enumerate() {
            let Some(pairs) = self.pairs.get(&(product * c_irrep.inverse())) else {
                continue;
            };
            for &([a, b], _) in &pairs.parts {
                let dims = [self.irreps[a].1.len(), self.irreps[b].1.len(), c_energies.len()];
                layout.blocks.push(Block {
                    irreps: [a, b, c],
                    dims,
                    start: layout.len,
                });
                layout.len += dims.iter().product::<usize>();
            }
        }
        layout
    }

    /// Returns `t_x^a` for the empty orbitals `a` with the irrep of the occupied orbital `x`.
    fn singles(&self, singles: &BlockTensor, x: (Irrep, usize)) -> Vec<f64> {
        let dim = self
            .irreps
            .iter()
            .find(|(irrep, _)| *irrep == x.0)
            .map_or(0, |(_, a)| a.len());
        let mut values = vec![0.0; dim];
        if dim > 0 {
            add_elements(&mut values, 1.0, singles, &[Index::one(x), Index::all(x.0.inverse(), dim, 1)]);
        }
        values
    }
}

impl Ladder {
    /// Returns the ladder of the occupied orbital `x`, given by its irrep and its number within it,
    /// from `(bd|kc)` and `t_ij^ab`. The orbital that belongs to `x` is the first one of the pairs,
    /// or the second one if `swapped`.
    fn new(
        [integrals, doubles]: [&BlockTensor; 2],
        x: (Irrep, usize),
        swapped: bool,
        empty: &EmptyOrbitals,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let pairs = |summed: &SummedIrrep| empty.pairs.get(&(x.0 * summed.irrep));
        let mut starts = Vec::with_capacity(empty.summed.len());
        let mut len = 0;
        for summed in &empty.summed {
            starts.push(len);
            len += summed.dim() * pairs(summed).map_or(0, |pairs| pairs.len);
        }
        let (mut values, reservation) = budget.filled_vec(len, 0.0, PURPOSE)?;
        for (summed, start) in empty.summed.iter().zip(&starts) {
            for &([p, q], first) in pairs(summed).map_or(&[][..], |pairs| &pairs.parts) {
                let n_summed = summed.dim();
                let n_p = empty.irreps[p].1.len();
                let index = |irrep: usize, stride| {
                    let (irrep, energies) = &empty.irreps[irrep];
                    Index::all(irrep.inverse(), energies.len(), stride)
                };
                let (p, q) = (index(p, n_summed), index(q, n_summed * n_p));
                let (a, b) = if swapped { (q, p) } else { (p, q) };
                let values = &mut values[start + n_summed * first..];
                if summed.n_empty > 0 {
                    let d = Index::all(summed.irrep, summed.n_empty, 1);
                    add_elements(values, 1.0, integrals, &[d, b, Index::one(x), a]);
                }
                if summed.n_occupied > 0 {
                    let l = Index::all(summed.irrep, summed.n_occupied, 1);
                    add_elements(&mut values[summed.n_empty..], -1.0, doubles, &[Index::one(x), l, a, b]);
                }
            }
        }
        Ok(Self {
            values,
            starts,
            _reservation: reservation,
        })
    }
}

impl OccupiedPair {
    /// Returns the quantities of the occupied orbitals `y` and `z`, given by their irreps and their
    /// numbers within them, from `t_ij^ab`, `(kc|ij)` and `(kc|ld)`.
    fn new(
        [doubles, ovoo, ovov]: [&BlockTensor; 3],
        [y, z]: [(Irrep, usize); 2],
        empty: &EmptyOrbitals,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let product = y.0 * z.0;
        let mut len = 0;
        let mut matrices = Vec::with_capacity(empty.irreps.len());
        for (irrep, energies) in &empty.irreps {
            let summed = product * irrep.inverse();
            let summed = empty.summed.iter().position(|other| other.irrep == summed);
            matrices.push(summed.map(|summed| (len, summed)));
            len += summed.map_or(0, |summed| empty.summed[summed].dim() * energies.len());
        }
        let pairs = empty.pairs.get(&product);
        let n_pairs = pairs.map_or(0, |pairs| pairs.len);
        let reservation = budget.reserve((len + n_pairs) * size_of::<f64>(), PURPOSE)?;

        let (y, z) = (Index::one(y), Index::one(z));
        let mut lines = vec![0.0; len];
        for ((irrep, energies), matrix) in empty.irreps.iter().zip(&matrices) {
            let &Some((start, summed)) = matrix else {
                continue;
            };
            let summed = empty.summed[summed];
            let c = Index::all(irrep.inverse(), energies.len(), summed.dim());
            let conjugate = summed.irrep.inverse();
            if summed.n_empty > 0 {
                let d = Index::all(conjugate, summed.n_empty, 1);
                add_elements(&mut lines[start..], 1.0, doubles, &[y, z, c, d]);
            }
            if summed.n_occupied > 0 {
                let l = Index::all(conjugate, summed.n_occupied, 1);
                add_elements(&mut lines[start + summed.n_empty..], 1.0, ovoo, &[y, c, z, l]);
            }
        }
        let mut integrals = vec![0.0; n_pairs];
        for &([b, c], start) in pairs.map_or(&[][..], |pairs| &pairs.parts) {
            let [b, c] = [b, c].map(|irrep| &empty.irreps[irrep]);
            let n_b = b.1.len();
            let (b, c) = (Index::all(b.0.inverse(), n_b, 1), Index::all(c.0.inverse(), c.1.len(), n_b));
            add_elements(&mut integrals[start..], 1.0, ovov, &[y, b, z, c]);
        }
        Ok(Self {
            lines: Lines { values: lines, matrices },
            integrals,
            _reservation: reservation,
        })
    }
}

/// Adds to each element of `w` the one with two of the orbitals `a`, `b` and `c` exchanged, which
/// are in the given `order` then.
fn add_exchanged(layout: &TripleLayout, order: [usize; 3], w: &mut [f64]) {
    for block in &layout.blocks {
        let exchanged = order.map(|n| block.irreps[n]);
        // Each pair of blocks once, and each pair of elements in a block that is its own partner.
        if exchanged < block.irreps {
            continue;
        }
        let other_start = layout.start(exchanged);
        let [n_a, n_b, n_c] = block.dims;
        let other_dims = order.map(|n| block.dims[n]);
        let other_strides = [1, other_dims[0], other_dims[0] * other_dims[1]];
        // An exchange is its own inverse, so this is the distance for the orbital in each position.
        let [a_stride, b_stride, c_stride] = order.map(|n| other_strides[n]);
        for c in 0..n_c {
            for b in 0..n_b {
                let start = block.start + n_a * (b + n_b * c);
                let other_start = other_start + b * b_stride + c * c_stride;
                for a in 0..n_a {
                    let (element, other) = (start + a, other_start + a * a_stride);
                    if exchanged != block.irreps || element <= other {
                        let sum = w[element] + w[other];
                        w[element] = sum;
                        w[other] = sum;
                    }
                }
            }
        }
    }
}

/// Returns `Σ_n w_n v_n / (difference − energies_n)`.
pub(crate) fn sum_of_quotients(w: &[f64], v: &[f64], difference: f64, energies: &[f64]) -> f64 {
    // Separate sums allow vector instructions.
    const LANES: usize = 8;
    let mut sums = [0.0; LANES];
    let quotient = |((w, v), energy): ((&f64, &f64), &f64)| w * v / (difference - energy);
    let (w_chunks, w_rest) = w.as_chunks::<LANES>();
    let (v_chunks, v_rest) = v.as_chunks::<LANES>();
    let (energy_chunks, energy_rest) = energies.as_chunks::<LANES>();
    for ((w, v), energies) in w_chunks.iter().zip(v_chunks).zip(energy_chunks) {
        for (n, sum) in sums.iter_mut().enumerate() {
            *sum += quotient(((&w[n], &v[n]), &energies[n]));
        }
    }
    let rest = w_rest.iter().zip(v_rest).zip(energy_rest).map(quotient);
    sums.iter().sum::<f64>() + rest.sum::<f64>()
}

/// Orbitals of one irrep as an index of a [`BlockTensor`], with their positions in a copy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Index {
    irrep: Irrep,
    /// The number of orbitals of the same irrep before the first one.
    start: usize,
    dim: usize,
    /// The distance of neighbours in the copy.
    stride: usize,
}

impl Index {
    /// Returns the index for a single orbital, given by its irrep and its number within it.
    pub(crate) fn one((irrep, start): (Irrep, usize)) -> Self {
        Self {
            irrep,
            start,
            dim: 1,
            stride: 0,
        }
    }

    /// Returns the index for all `dim` orbitals of an irrep.
    pub(crate) fn all(irrep: Irrep, dim: usize, stride: usize) -> Self {
        Self {
            irrep,
            start: 0,
            dim,
            stride,
        }
    }

    /// Returns the irrep of the orbitals.
    pub(crate) fn irrep(self) -> Irrep {
        self.irrep
    }

    /// Returns the index for the complex conjugates of the same orbitals.
    pub(crate) fn conjugate(self) -> Self {
        Self {
            irrep: self.irrep.inverse(),
            ..self
        }
    }
}

/// Adds `factor` times the elements of `source` for the given `indices`, one for each of its own,
/// to `target`.
///
/// Elements are matched by the irreps of the functions. So an index can be over orbitals in the
/// source and over their conjugates in the target only if the set of the source has both, with the
/// same coefficients.
pub(crate) fn add_elements(target: &mut [f64], factor: f64, source: &BlockTensor, indices: &[Index]) {
    add_sub_block(
        target,
        factor,
        &sub_block(source, indices.iter().map(|index| index.irrep)),
        indices,
    );
}

/// Returns the elements of `source` whose indices have the given irreps.
pub(crate) fn sub_block(source: &BlockTensor, irreps: impl Iterator<Item = Irrep>) -> SubBlock<'_> {
    let numbers = irreps.zip(source.spaces()).map(|(irrep, space)| {
        let number = space.blocks().iter().position(|&(other, _)| other == irrep);
        number.expect("the source has orbitals of all irreps")
    });
    source.sub_block(&Vec::from_iter(numbers))
}

/// Adds `factor` times the elements of `source` for the given `indices`, whose irreps are those of
/// `source`, to `target`.
pub(crate) fn add_sub_block(target: &mut [f64], factor: f64, source: &SubBlock<'_>, indices: &[Index]) {
    let mut start = 0;
    // Dimension and the distances in the target and in the source, the innermost loop first. All
    // tensors have at most four indices.
    let mut loops = [(1, 0, 0); 4];
    let mut n_loops = 0;
    for (index, &stride) in indices.iter().zip(&source.strides) {
        start += index.start * stride;
        if index.dim != 1 {
            loops[n_loops] = (index.dim, index.stride, stride);
            n_loops += 1;
        }
    }
    let loops = &mut loops[..n_loops.max(1)];
    loops.sort_unstable_by_key(|&(_, target_stride, _)| target_stride);
    let (&(dim, target_stride, source_stride), outer) = loops.split_first().expect("there is a loop");
    for number in 0..outer.iter().map(|&(dim, ..)| dim).product() {
        let (mut to, mut from, mut rest) = (0, start, number);
        for &(dim, target_stride, source_stride) in outer {
            to += rest % dim * target_stride;
            from += rest % dim * source_stride;
            rest /= dim;
        }
        for n in 0..dim {
            target[to + n * target_stride] += factor * source.values[from + n * source_stride];
        }
    }
}

/// Returns `n_threads` values of `make`, memory for threads that compute parts of a sum, or as many
/// as the memory budget is enough for.
///
/// # Errors
///
/// Returns the error of `make` if there isn't enough memory for one.
pub(crate) fn one_per_thread<S>(n_threads: usize, make: impl Fn() -> Result<S, MemoryError>) -> Result<Vec<S>, MemoryError> {
    let mut values = Vec::with_capacity(n_threads);
    for n in 0..n_threads {
        match make() {
            Ok(value) => values.push(value),
            Err(error) if n == 0 => return Err(error),
            Err(error) => {
                info!("the correction (T) uses {n} of {n_threads} threads: {error}");
                break;
            }
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use qc_integral::EriTensor;
    use qc_orbital_integrals::{
        BlockSource,
        CorrelatedOrbitals,
    };
    use qc_tensor::IndexSpace;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::ccsd::Equations;
    use crate::closed_shell::ClosedShellEquations;
    use crate::equations::tests::{
        basis,
        orbitals,
    };
    use crate::spatial_blocks::BlockIntegrals;
    use crate::spatial_blocks::tests::{
        for_each_linear_molecule,
        for_each_symmetry,
        irregular_doubles,
    };

    /// The integrals `eri` over `orbitals`, which are sorted by irrep, with irregular amplitudes.
    fn source(eri: BlockSource<'_>, orbitals: &CorrelatedOrbitals, spaces: &OrbitalSpaces<'_>) -> TriplesSource {
        let CorrelatedOrbitals { occupied, empty } = orbitals;
        let [o, v] = [occupied, empty].map(|set| eri.arranged(set));
        let singles = spaces.tensor_from_fn("i|a", |indices| {
            let [i, a] = indices[..] else { unreachable!() };
            if occupied.irreps[i] * empty.irreps[a] == Irrep::IDENTITY {
                (0.9 + 2.1 * i as f64 + 1.3 * a as f64).cos()
            } else {
                0.0
            }
        });
        let doubles = irregular_doubles(spaces, orbitals);
        let integrals = BlockIntegrals::new(eri, &o, &v, spaces).unwrap();
        integrals.into_triples_source(singles, doubles)
    }

    /// Returns the energy as the published sum over spin orbitals,
    /// `Σ_{i<j<k, a<b<c} t_c D (t_c + t_d)`, where the numerators of the connected and of the
    /// disconnected amplitudes are
    ///
    /// - `D t_c = P(i/jk) P(a/bc) (Σ_e t_jk^ae ⟨ei‖bc⟩ − Σ_m t_im^bc ⟨ma‖jk⟩)`,
    /// - `D t_d = P(i/jk) P(a/bc) t_i^a ⟨jk‖bc⟩`,
    ///
    /// and `P(i/jk) X_ijk = X_ijk − X_jik − X_kji`.
    fn plain_energy(source: &TriplesSource, orbitals: &CorrelatedOrbitals, spaces: &OrbitalSpaces<'_>) -> f64 {
        type SpinOrbital = (usize, bool);
        let tensors = [
            (&source.singles, "ia"),
            (&source.doubles, "ijab"),
            (&source.vvov, "bdkc"),
            (&source.ovoo, "kcij"),
            (&source.ovov, "kcld"),
        ];
        let [t1, t2, vvov, ovoo, ovov] = tensors.map(|(tensor, labels)| {
            let elements = spaces.all_elements(tensor, labels);
            let dims: Vec<usize> = tensor.spaces().map(IndexSpace::dim).collect();
            move |indices: &[SpinOrbital]| {
                let pairs = indices.iter().zip(&dims).rev();
                elements[pairs.fold(0, |number, ((index, _), dim)| number * dim + index)]
            }
        });
        // Zero unless the spins of p and q and those of r and s are equal.
        let if_equal = |[p, q, r, s]: [SpinOrbital; 4], value: f64| if p.1 == q.1 && r.1 == s.1 { value } else { 0.0 };
        let singles = |i: SpinOrbital, a: SpinOrbital| if i.1 == a.1 { t1(&[i, a]) } else { 0.0 };
        let doubles = |i, j, a, b| if_equal([i, a, j, b], t2(&[i, j, a, b])) - if_equal([i, b, j, a], t2(&[i, j, b, a]));
        // ⟨ei‖bc⟩, ⟨ma‖jk⟩ and ⟨jk‖bc⟩
        let vovv = |e, i, b, c| if_equal([e, b, i, c], vvov(&[e, b, i, c])) - if_equal([e, c, i, b], vvov(&[e, c, i, b]));
        let ovoo = |m, a, j, k| if_equal([m, j, a, k], ovoo(&[k, a, m, j])) - if_equal([m, k, a, j], ovoo(&[j, a, m, k]));
        let oovv = |j, k, b, c| if_equal([j, b, k, c], ovov(&[j, b, k, c])) - if_equal([j, c, k, b], ovov(&[j, c, k, b]));

        let spin_orbitals = |n: usize| Vec::from_iter((0..n).flat_map(|p| [(p, true), (p, false)]));
        let (o, v) = (spin_orbitals(spaces.occupied.dim()), spin_orbitals(spaces.empty.dim()));
        let triples = |orbitals: &[SpinOrbital]| {
            let mut triples = Vec::new();
            for r in 0..orbitals.len() {
                for q in 0..r {
                    triples.extend((0..q).map(|p| [orbitals[p], orbitals[q], orbitals[r]]));
                }
            }
            triples
        };
        let permuted = |[p, q, r]: [SpinOrbital; 3]| [(1.0, [p, q, r]), (-1.0, [q, p, r]), (-1.0, [r, q, p])];
        let (mut energy, empty) = (0.0, triples(&v));
        for occupied in triples(&o) {
            for &empty in &empty {
                let (mut connected, mut disconnected) = (0.0, 0.0);
                for (sign, [i, j, k]) in permuted(occupied) {
                    for (other_sign, [a, b, c]) in permuted(empty) {
                        let sign = sign * other_sign;
                        connected += sign * v.iter().map(|&e| doubles(j, k, a, e) * vovv(e, i, b, c)).sum::<f64>();
                        connected -= sign * o.iter().map(|&m| doubles(i, m, b, c) * ovoo(m, a, j, k)).sum::<f64>();
                        disconnected += sign * singles(i, a) * oovv(j, k, b, c);
                    }
                }
                let of = |set: &OrbitalSet, orbitals: [SpinOrbital; 3]| {
                    orbitals.map(|(p, _)| set.energies[p]).iter().sum::<f64>()
                };
                let difference = of(&orbitals.occupied, occupied) - of(&orbitals.empty, empty);
                energy += connected * (connected + disconnected) / difference;
            }
        }
        energy
    }

    #[test]
    fn test_energy_vs_spin_orbitals() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let basis = basis();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        for n_occupied in [2, 3, 4] {
            let orbitals = orbitals(n_occupied, 0.2);
            let spaces = OrbitalSpaces::new(&orbitals.occupied, &orbitals.empty, &budget, &threads);
            let expected = plain_energy(&source((&eri).into(), &orbitals, &spaces), &orbitals, &spaces);
            // One empty orbital can't take three electrons.
            assert_eq!(expected.abs() > 1e-3, n_occupied < 4, "{n_occupied}: {expected}");
            let source = source((&eri).into(), &orbitals, &spaces);
            let sets = [&orbitals.occupied, &orbitals.empty];
            let triples = Triples::new(source, sets, &spaces).unwrap();
            let case = format!("{n_occupied} occupied");
            let tolerance = 1e-12 * expected.abs().max(1.0);
            assert_approx_eq!(abs => triples.energy(&Threads::serial()).unwrap(), expected, tolerance, "{case}");
        }
    }

    #[test]
    fn test_one_occupied_orbital_gives_zero() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let basis = basis();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let orbitals = orbitals(1, 0.2);
        let spaces = OrbitalSpaces::new(&orbitals.occupied, &orbitals.empty, &budget, &threads);
        let sets = [&orbitals.occupied, &orbitals.empty];
        let mut triples = Triples::new(source((&eri).into(), &orbitals, &spaces), sets, &spaces).unwrap();
        assert!(triples.tasks().is_empty());
        // The part that is left out for this reason.
        let task = Task {
            orbitals: [0; 3],
            count: 1.0,
        };
        // The energy is a sum of terms of the size of W² that cancel.
        let layout = triples.empty.triples(triples.irrep_of([0; 3]));
        let mut w = vec![0.0; layout.len];
        triples.connected([0; 3], &layout, &mut w);
        let size: f64 = w.iter().map(|w| w * w).sum();
        triples.blocks.insert(triples.irrep_of([0; 3]), layout);
        let energy = triples.energy_of(task, &mut triples.scratch().unwrap());
        assert!(size > 1.0 && energy.abs() < 1e-14 * size, "{energy}, {size}");
    }

    #[test]
    fn test_blocks_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_symmetry(|name, sources, orbitals| {
            let [blocks, expected, factors] = sources.map(|eri| {
                let [o, v] = [&orbitals.occupied, &orbitals.empty].map(|set| eri.arranged(set));
                let spaces = OrbitalSpaces::new(&o, &v, &budget, &threads);
                let source = source(eri, orbitals, &spaces);
                let triples = Triples::new(source, [&o, &v], &spaces).unwrap();
                triples.energy(&Threads::serial()).unwrap()
            });
            assert!(expected.abs() > 1e-3, "{name}: {expected}");
            assert_approx_eq!(blocks, expected, 1e-11, "{name}");
            assert_approx_eq!(factors, expected, 1e-10, "{name}, vectors");
        });
    }

    #[test]
    fn test_axial_orbitals_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_linear_molecule(|name, sources, orbitals| {
            // The amplitudes over other orbitals are different, but not the energy. Those of the
            // second iteration have singles.
            let [axial, expected, factors] = sources.map(|eri| {
                let equations = ClosedShellEquations::new(orbitals, eri, &budget, &threads).unwrap();
                let mut amplitudes = equations.first_order_amplitudes().unwrap();
                for _ in 0..2 {
                    amplitudes = equations.updated(&amplitudes).unwrap();
                }
                equations
                    .into_triples(amplitudes)
                    .unwrap()
                    .energy(&Threads::serial())
                    .unwrap()
            });
            assert!(expected.abs() > 1e-3, "{name}: {expected}");
            assert_approx_eq!(axial, expected, 1e-11, "{name}");
            assert_approx_eq!(factors, expected, 1e-10, "{name}, vectors");
        });
    }

    #[test]
    fn test_conjugate_orbitals_give_equal_energies() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let mut n_pairs = 0;
        for_each_linear_molecule(|name, [axial, ..], orbitals| {
            let equations = ClosedShellEquations::new(orbitals, axial, &budget, &threads).unwrap();
            let amplitudes = equations.first_order_amplitudes().unwrap();
            let amplitudes = equations.updated(&amplitudes).unwrap();
            let mut triples = equations.into_triples(amplitudes).unwrap();
            let tasks = triples.tasks();
            let n_choices: f64 = tasks.iter().map(|task| task.count).sum();
            let n_occupied = triples.occupied.len();
            assert_eq!(n_choices, (n_occupied.pow(3) - n_occupied) as f64, "{name}");
            // The irreps of the tasks that are not computed.
            let products = Vec::from_iter(triples.blocks.keys().map(|product| product.inverse()));
            for product in products {
                triples.blocks.insert(product, triples.empty.triples(product));
            }
            let mut scratch = triples.scratch().unwrap();
            for task in tasks {
                let conjugate = Task {
                    orbitals: task.orbitals.map(|x| triples.occupied[x].conjugate),
                    ..task
                };
                n_pairs += usize::from(conjugate != task);
                let [energy, other] = [task, conjugate].map(|task| triples.energy_of(task, &mut scratch));
                assert_approx_eq!(energy, other, 1e-13, "{name}: {task:?}");
            }
        });
        assert!(n_pairs > 0);
    }

    #[test]
    fn test_tasks_are_independent() {
        fn assert_sync<T: Sync>(_: &T) {}

        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_symmetry(|name, [eri, ..], orbitals| {
            let [o, v] = [&orbitals.occupied, &orbitals.empty].map(|set| eri.arranged(set));
            let spaces = OrbitalSpaces::new(&o, &v, &budget, &threads);
            let triples = Triples::new(source(eri, orbitals, &spaces), [&o, &v], &spaces).unwrap();
            assert_sync(&triples);

            let tasks = triples.tasks();
            // Together the tasks have all ordered choices of three orbitals that are not all the
            // same.
            let n_choices: f64 = tasks.iter().map(|task| task.count).sum();
            assert_eq!(n_choices, (o.len().pow(3) - o.len()) as f64, "{name}");

            let mut scratch = triples.scratch().unwrap();
            let used = budget.used();
            let in_order = Vec::from_iter(tasks.iter().map(|&task| triples.energy_of(task, &mut scratch)));
            assert_eq!(budget.used(), used, "{name}");
            let mut reversed = Vec::from_iter(tasks.iter().rev().map(|&task| triples.energy_of(task, &mut scratch)));
            reversed.reverse();
            assert_eq!(in_order, reversed, "{name}");
            drop(scratch);
            for n_threads in [1, 3] {
                let threads = Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap();
                assert_eq!(triples.energy(&threads).unwrap(), in_order.iter().sum::<f64>(), "{name}");
            }
        });
    }
}
