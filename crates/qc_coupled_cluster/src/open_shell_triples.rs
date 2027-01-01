//! The correction (T) for the excitations of three electrons of an open shell.
//!
//! It is a sum over spin orbitals `i < j < k` and `a < b < c`. A task is the part of the sum with
//! given `i`, `j` and `k`. All quantities that the tasks need are computed before the first one and
//! only read by them, so the tasks are independent of each other.
//!
//! # Method
//!
//! The spin orbitals are in a fixed order, those with spin up first. Spin is treated like an irrep:
//! orbitals with the same spin and irrep are a [`Species`], and products of species have a
//! [`Label`] that is conserved in all quantities. So the excitations of electrons with equal and
//! with different spins are the same sums over different species.
//!
//! The numerators of the published energy (Watts, Gauss and Bartlett,
//! <https://doi.org/10.1063/1.464480>) are antisymmetric in `i`, `j` and `k` and in `a`, `b` and
//! `c`. For `a < b < c` they are
//!
//! `U(a, bc) − U(b, ac) + U(c, ab)`,
//!
//! where `U` is needed only for ordered pairs. Its connected part is
//!
//! `U(p, qr) = F_i,jk(p, qr) − F_j,ik(p, qr) + F_k,ij(p, qr)` with
//!
//! `F_x,yz(p, qr) = Σ_e t_yz^pe ⟨ex‖qr⟩ − Σ_m t_xm^qr ⟨mp‖yz⟩`.
//!
//! Both sums are one product of two matrices, with a summed index `s` that runs over the empty
//! orbitals `e` and then the occupied ones `m`: the [`Lines`] of `y` and `z` with the columns `p`,
//! and the [`Ladder`] of `x` with the columns `qr`. Most of the time is spent on these products.
//! In the disconnected part, `t_x^p ⟨yz‖qr⟩ + f_xp t_yz^qr` takes the place of `F`.
//!
//! The orbitals have to diagonalise the Fock matrix of their spin within the occupied and within
//! the empty ones. Its elements `f_xp` between both vanish for the orbitals of an unrestricted
//! solution, but not for those of a restricted open-shell one.
//!
//! # Orbitals with a definite angular momentum
//!
//! The species are those of the orbitals themselves, and the tensors are read as described for
//! [`SpinTensor`](SpinTensor#complex-orbitals), so the orbitals `m` and `−m` can be different ones.

use std::collections::BTreeMap;
use std::ops::Mul;
use std::{
    array,
    iter,
};

use qc_matrix::{
    MatrixMut,
    MatrixRef,
};
use qc_orbital_integrals::{
    CorrelatedOrbitals,
    OrbitalSet,
};
use qc_parallel::Threads;
use qc_symmetry::Irrep;
use qc_tensor::BlockTensor;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::integrals::TriplesIntegrals;
use crate::spatial_blocks::PURPOSE;
use crate::spin_tensor::{
    Spin,
    SpinTensor,
};
use crate::triples::{
    Index,
    add_sub_block,
    one_per_thread,
    sub_block,
    sum_of_quotients,
};

/// The integrals and amplitudes from which [`OpenShellTriples`] are made.
#[derive(Debug)]
pub(crate) struct OpenShellTriplesSource {
    /// `t_i^a`
    pub(crate) singles: SpinTensor,
    /// `t_ij^ab`
    pub(crate) doubles: SpinTensor,
    /// The elements `f_ia` of the Fock matrix.
    pub(crate) coupling: SpinTensor,
    pub(crate) integrals: TriplesIntegrals,
}

/// The energy of the excitations of three electrons, as a sum over independent tasks.
#[derive(Debug)]
pub(crate) struct OpenShellTriples<'a> {
    occupied: Vec<Occupied>,
    /// For the occupied orbitals `y < z` at the position `y + z (z − 1) / 2`.
    pairs: Vec<OccupiedPair>,
    empty: EmptyOrbitals,
    /// The order of the elements of `U` for each label of three occupied orbitals.
    layouts: BTreeMap<Label, TripleLayout>,
    budget: &'a MemoryBudget,
}

/// What is conserved in every quantity: the product of the irreps of some spin orbitals and how
/// many of them have spin down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Label {
    irrep: Irrep,
    n_beta: i32,
}

impl Label {
    fn new(spin: Spin, irrep: Irrep) -> Self {
        Self {
            irrep,
            n_beta: spin as i32,
        }
    }

    /// Returns the label whose product with `other` is this one.
    fn without(self, other: Self) -> Self {
        Self {
            irrep: self.irrep * other.irrep.inverse(),
            n_beta: self.n_beta - other.n_beta,
        }
    }
}

impl Mul for Label {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self {
            irrep: self.irrep * other.irrep,
            n_beta: self.n_beta + other.n_beta,
        }
    }
}

/// A spin orbital, or all with the same spin and irrep, as an index of a [`SpinTensor`].
type SpinIndex = (Spin, Index);

/// The empty orbitals with the same spin and irrep.
#[derive(Debug)]
struct Species {
    spin: Spin,
    irrep: Irrep,
    energies: Vec<f64>,
}

impl Species {
    fn label(&self) -> Label {
        Label::new(self.spin, self.irrep)
    }

    fn dim(&self) -> usize {
        self.energies.len()
    }

    /// Returns the index for the first `dim` orbitals.
    fn index(&self, dim: usize, stride: usize) -> SpinIndex {
        (self.spin, Index::all(self.irrep, dim, stride))
    }

    /// Returns the index for the orbital with the given number.
    fn orbital(&self, number: usize) -> SpinIndex {
        (self.spin, Index::one((self.irrep, number)))
    }
}

/// The values of the summed index `s` with one spin and irrep: first empty, then occupied orbitals.
#[derive(Clone, Copy, Debug)]
struct SummedSpecies {
    spin: Spin,
    irrep: Irrep,
    n_empty: usize,
    n_occupied: usize,
}

impl SummedSpecies {
    fn label(&self) -> Label {
        Label::new(self.spin, self.irrep)
    }

    fn dim(&self) -> usize {
        self.n_empty + self.n_occupied
    }

    /// Returns the index for all empty orbitals, and that for all occupied ones, each `None` if
    /// there are none. The distance of neighbours in a copy is `stride`.
    fn indices(&self, stride: usize) -> [Option<SpinIndex>; 2] {
        [self.n_empty, self.n_occupied].map(|dim| (dim > 0).then(|| (self.spin, Index::all(self.irrep, dim, stride))))
    }
}

/// The empty orbitals and the summed index `s`.
#[derive(Debug)]
struct EmptyOrbitals {
    /// In the order of the spin orbitals.
    species: Vec<Species>,
    summed: Vec<SummedSpecies>,
    /// The pairs of empty orbitals for each of their labels.
    pairs: BTreeMap<Label, PairLayout>,
}

/// The order of the pairs of empty orbitals `q < r` with one label.
///
/// Pairs with the same two species are consecutive, with `q` running fastest (see [`pair_number`]).
#[derive(Clone, Debug, Default)]
struct PairLayout {
    len: usize,
    /// The numbers of the species of `q` and `r`, and the position of their first pair.
    parts: Vec<([usize; 2], usize)>,
}

impl PairLayout {
    /// Returns the position of the first pair with the given species.
    fn start(&self, species: [usize; 2]) -> usize {
        let part = self.parts.iter().find(|(other, _)| *other == species);
        part.expect("the species have the label of the layout").1
    }
}

/// Returns the number of pairs before the first one with the second orbital `r`, among those with
/// the same two species. If these are the same species, only the pairs `q < r` are counted.
/// Otherwise, each `r` has `n_first` pairs.
fn pair_number(is_same: bool, n_first: usize, r: usize) -> usize {
    if is_same { r * r.saturating_sub(1) / 2 } else { n_first * r }
}

/// The order of the elements of `U(p, qr)` for one label of `p`, `q` and `r`.
#[derive(Clone, Debug)]
struct TripleLayout {
    len: usize,
    /// For each species of `p` the position of the matrix with the rows `qr` and the columns `p`,
    /// and its number of rows.
    matrices: Vec<(usize, usize)>,
    blocks: Vec<TripleBlock>,
}

/// The elements with the same three species of `a < b < c`.
#[derive(Clone, Copy, Debug)]
struct TripleBlock {
    /// The numbers of the species of `a`, `b` and `c`.
    species: [usize; 3],
    /// For `a`, `b` and `c` in the place of `p` the position of the first pair of the other two
    /// among all pairs with their label.
    pairs: [usize; 3],
}

/// An occupied orbital `x` with the quantities that have only this one.
#[derive(Debug)]
struct Occupied {
    label: Label,
    energy: f64,
    /// The position of the orbital whose tasks have the same energies, because all orbitals and
    /// their complex conjugates are equal. Otherwise, and for a real orbital, that of `x` itself.
    conjugate: usize,
    /// The number of the species with the spin and irrep of `x`, and for its orbitals `p` the first
    /// factors of the terms of the disconnected part: `t_x^p`, and `f_xp` unless all of these are
    /// zero. `None` if there are no such orbitals.
    disconnected: Option<(usize, Vec<Vec<f64>>)>,
    ladder: Ladder,
}

/// `⟨ex‖qr⟩` in the columns `e` and `−t_xm^qr` in the columns `m` after them, with the pairs `q <
/// r` as rows, for an occupied orbital `x`.
#[derive(Debug)]
struct Ladder {
    values: Vec<f64>,
    /// For each species of the columns the position of its matrix.
    starts: Vec<usize>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

/// The quantities with two occupied orbitals `y < z`.
#[derive(Debug)]
struct OccupiedPair {
    lines: Lines,
    /// The second factors of the terms of the disconnected part, for the pairs `q < r` with the
    /// label of `y` and `z`: `⟨yz‖qr⟩`, and `t_yz^qr` unless all `f_ia` are zero.
    disconnected: Vec<Vec<f64>>,
    /// The share of the budget held by `lines` and `disconnected`.
    _reservation: MemoryReservation,
}

/// `t_yz^pe` in the rows `e` and `⟨mp‖yz⟩` in the rows `m` below, with the columns `p`, for two
/// occupied orbitals `y` and `z`.
#[derive(Debug)]
struct Lines {
    values: Vec<f64>,
    /// For each species of `p` the position of its matrix and the number of the species of its
    /// rows, or `None` if there are no such rows.
    matrices: Vec<Option<(usize, usize)>>,
}

/// The part of the sum with the occupied orbitals `i < j < k`, or with these and with the
/// conjugates of all of them.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Task {
    orbitals: [usize; 3],
    /// How many parts of the sum have this energy, 1 or 2.
    count: f64,
}

impl Task {
    /// Returns the sign, `x` and `[y, z]` for the three terms of `U`.
    fn terms(self) -> [(f64, usize, [usize; 2]); 3] {
        let [i, j, k] = self.orbitals;
        [(1.0, i, [j, k]), (-1.0, j, [i, k]), (1.0, k, [i, j])]
    }
}

/// A term `± (t_x^p ⟨yz‖qr⟩ + f_xp t_yz^qr)` of the disconnected part of `U(p, qr)`.
#[derive(Clone, Copy, Debug)]
struct DisconnectedTerm<'a> {
    sign: f64,
    /// The number of the species of `p`.
    species: usize,
    /// The first factors of the products, for all `p`.
    of_one: &'a [Vec<f64>],
    /// The second factors, for all pairs `qr`.
    of_pairs: &'a [Vec<f64>],
}

/// Memory for the intermediate results of a task, which can be used for one after the other.
#[derive(Debug)]
struct Scratch {
    /// The connected part of `U`.
    connected: Vec<f64>,
    /// The antisymmetrised elements of the connected part, and of its sum with the disconnected
    /// part, for all `a` with the same `b` and `c`.
    runs: [Vec<f64>; 2],
    /// The share of the budget held by `connected`.
    _reservation: MemoryReservation,
}

impl<'a> OpenShellTriples<'a> {
    /// Returns the sum for the given `source`, over the `orbitals` of spin up and of spin down in
    /// the order of its tensors.
    pub(crate) fn new(
        source: OpenShellTriplesSource,
        orbitals: [&CorrelatedOrbitals; 2],
        budget: &'a MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let empty = EmptyOrbitals::new(orbitals);
        let OpenShellTriplesSource {
            singles,
            doubles,
            coupling,
            integrals: TriplesIntegrals { ooov, oovv, vvov },
        } = source;
        // The factors of the terms t_x^p ⟨yz‖qr⟩ and f_xp t_yz^qr.
        let has_coupling = coupling.dot(&coupling) > 0.0;
        let [singles, coupling] = [&singles, &coupling].map(|tensor| ElementReader::new(tensor, 2));
        let [doubles, ooov, oovv] = [&doubles, &ooov, &oovv].map(|tensor| ElementReader::new(tensor, 4));
        let (mut of_one, mut of_pairs) = (vec![&singles], vec![&oovv]);
        if has_coupling {
            of_one.push(&coupling);
            of_pairs.push(&doubles);
        }

        let mut all = Vec::new();
        for (spin, irrep, energies) in species(orbitals.map(|orbitals| &orbitals.occupied)) {
            all.extend(
                energies
                    .into_iter()
                    .enumerate()
                    .map(|(number, energy)| (spin, irrep, number, energy)),
            );
        }
        let sets = orbitals
            .into_iter()
            .flat_map(|orbitals| [&orbitals.occupied, &orbitals.empty]);
        let has_equal_conjugates = sets.into_iter().all(OrbitalSet::is_self_conjugate);
        let vvov_elements = ElementReader::new(&vvov, 4);
        let mut places = Vec::with_capacity(all.len());
        let mut occupied = Vec::with_capacity(all.len());
        for (position, &(spin, irrep, number, energy)) in all.iter().enumerate() {
            let conjugate = if has_equal_conjugates {
                let conjugate = (spin, irrep.inverse(), number);
                let position = all
                    .iter()
                    .position(|&(spin, irrep, number, _)| (spin, irrep, number) == conjugate);
                position.expect("the set has the conjugates of all orbitals")
            } else {
                position
            };
            let x = (spin, Index::one((irrep, number)));
            let label = Label::new(spin, irrep);
            places.push((x, label));
            occupied.push(Occupied {
                label,
                energy,
                conjugate,
                disconnected: empty.elements_of_one(&of_one, x, label),
                ladder: Ladder::new([&vvov_elements, &doubles], (x, label), &empty, budget)?,
            });
        }
        drop(vvov);
        let mut pairs = Vec::with_capacity(places.len() * places.len().saturating_sub(1) / 2);
        for (n, &z) in places.iter().enumerate() {
            for &y in &places[..n] {
                pairs.push(OccupiedPair::new([&doubles, &ooov], &of_pairs, [y, z], &empty, budget)?);
            }
        }

        let mut layouts = BTreeMap::new();
        for (k, z) in occupied.iter().enumerate() {
            for (j, y) in occupied[..k].iter().enumerate() {
                for x in &occupied[..j] {
                    let label = x.label * y.label * z.label;
                    layouts.entry(label).or_insert_with(|| empty.triples(label));
                }
            }
        }
        Ok(Self {
            occupied,
            pairs,
            empty,
            layouts,
            budget,
        })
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

    /// Returns the tasks for which there are empty orbitals with the same label, one of each two
    /// with conjugate orbitals and equal energies.
    fn tasks(&self) -> Vec<Task> {
        let mut tasks = Vec::new();
        for k in 0..self.occupied.len() {
            for j in 0..k {
                for i in 0..j {
                    let orbitals = [i, j, k];
                    let mut conjugates = orbitals.map(|x| self.occupied[x].conjugate);
                    conjugates.sort_unstable();
                    let count = if conjugates == orbitals { 1.0 } else { 2.0 };
                    let task = Task { orbitals, count };
                    if conjugates >= orbitals && !self.layouts[&self.label(task)].blocks.is_empty() {
                        tasks.push(task);
                    }
                }
            }
        }
        tasks
    }

    /// Returns memory that is enough for each of the tasks.
    fn scratch(&self) -> Result<Scratch, MemoryError> {
        let len = self.layouts.values().map(|layout| layout.len).max().unwrap_or(0);
        let largest = self.empty.species.iter().map(Species::dim).max().unwrap_or(0);
        let (connected, reservation) = self.budget.filled_vec(len, 0.0, PURPOSE)?;
        Ok(Scratch {
            connected,
            runs: [vec![0.0; largest], vec![0.0; largest]],
            _reservation: reservation,
        })
    }

    /// Returns the part of the energy that belongs to `task`, `Σ_{a<b<c} W (W + V) / D`, where `W`
    /// is the connected and `V` the disconnected numerator, and
    /// `D = ε_i + ε_j + ε_k − ε_a − ε_b − ε_c`.
    fn energy_of(&self, task: Task, scratch: &mut Scratch) -> f64 {
        let layout = &self.layouts[&self.label(task)];
        let Scratch {
            connected, runs: [w, v], ..
        } = scratch;
        let u = &mut connected[..layout.len];
        self.connected(task, layout, u);
        let disconnected = self.disconnected(task);

        let occupied: f64 = task.orbitals.iter().map(|&x| self.occupied[x].energy).sum();
        let mut sum = 0.0;
        for block in &layout.blocks {
            let [a, b, c] = block.species;
            let [a_species, b_species, c_species] = block.species.map(|p| &self.empty.species[p]);
            let (n_a, n_b) = (a_species.dim(), b_species.dim());
            let [(a_start, bc_len), (b_start, ac_len), (c_start, ab_len)] = block.species.map(|p| layout.matrices[p]);
            let [bc_start, ac_start, ab_start] = block.pairs;
            for (r, c_energy) in c_species.energies.iter().enumerate() {
                let bc = bc_start + pair_number(b == c, n_b, r);
                let ac = ac_start + pair_number(a == c, n_a, r);
                let n_q = if b == c { r } else { n_b };
                for (q, b_energy) in b_species.energies[..n_q].iter().enumerate() {
                    let ab = ab_start + pair_number(a == b, n_a, q);
                    let n_p = if a == b { q } else { n_a };
                    if n_p == 0 {
                        continue;
                    }
                    let (w, v) = (&mut w[..n_p], &mut v[..n_p]);
                    let first = u[a_start + bc + q..].iter().step_by(bc_len);
                    let second = &u[b_start + ac_len * q + ac..][..n_p];
                    let third = &u[c_start + ab_len * r + ab..][..n_p];
                    for ((((w, v), first), second), third) in w.iter_mut().zip(&mut *v).zip(first).zip(second).zip(third) {
                        *w = first - second + third;
                        *v = *w;
                    }
                    for term in disconnected.iter().flatten() {
                        for (of_one, of_pairs) in term.of_one.iter().zip(term.of_pairs) {
                            if term.species == a {
                                add_scaled(v, term.sign * of_pairs[bc + q], &of_one[..n_p]);
                            }
                            if term.species == b {
                                add_scaled(v, -term.sign * of_one[q], &of_pairs[ac..][..n_p]);
                            }
                            if term.species == c {
                                add_scaled(v, term.sign * of_one[r], &of_pairs[ab..][..n_p]);
                            }
                        }
                    }
                    sum += sum_of_quotients(w, v, occupied - b_energy - c_energy, &a_species.energies[..n_p]);
                }
            }
        }
        task.count * sum
    }

    /// Overwrites `u` with the connected part of `U`.
    fn connected(&self, task: Task, layout: &TripleLayout, u: &mut [f64]) {
        let terms = task.terms();
        for ((p, species), &(start, n_pairs)) in self.empty.species.iter().enumerate().zip(&layout.matrices) {
            if n_pairs == 0 {
                continue;
            }
            let n_p = species.dim();
            let u = &mut u[start..][..n_pairs * n_p];
            let mut is_first = true;
            for (sign, x, yz) in terms {
                let lines = &self.pair(yz).lines;
                let Some((lines_start, summed)) = lines.matrices[p] else {
                    continue;
                };
                let ladder = &self.occupied[x].ladder;
                let n_summed = self.empty.summed[summed].dim();
                let ladder = &ladder.values[ladder.starts[summed]..][..n_pairs * n_summed];
                let ladder = MatrixRef::from_column_major_slice(ladder, n_pairs, n_summed);
                let lines = &lines.values[lines_start..][..n_summed * n_p];
                let lines = MatrixRef::from_column_major_slice(lines, n_summed, n_p);
                let u = MatrixMut::from_column_major_slice(u, n_pairs, n_p);
                if is_first {
                    u.copy_from_scaled_product(sign, ladder, lines);
                } else {
                    u.add_product(sign, ladder, lines);
                }
                is_first = false;
            }
            if is_first {
                u.fill(0.0);
            }
        }
    }

    /// Returns the three terms of the disconnected part, `None` for those that vanish because no
    /// empty orbital has the spin and irrep of `x`.
    fn disconnected(&self, task: Task) -> [Option<DisconnectedTerm<'_>>; 3] {
        task.terms().map(|(sign, x, yz)| {
            let (species, of_one) = self.occupied[x].disconnected.as_ref()?;
            Some(DisconnectedTerm {
                sign,
                species: *species,
                of_one,
                of_pairs: &self.pair(yz).disconnected,
            })
        })
    }

    /// Returns the quantities of the occupied orbitals `y < z`.
    fn pair(&self, [y, z]: [usize; 2]) -> &OccupiedPair {
        &self.pairs[y + z * (z - 1) / 2]
    }

    fn label(&self, task: Task) -> Label {
        let [i, j, k] = task.orbitals;
        self.occupied[i].label * self.occupied[j].label * self.occupied[k].label
    }
}

/// Adds `factor` times `other` to `values`.
fn add_scaled(values: &mut [f64], factor: f64, other: &[f64]) {
    for (value, other) in values.iter_mut().zip(other) {
        *value += factor * other;
    }
}

/// Returns the spin, the irrep and the energies of all orbitals with the same spin and irrep, for
/// the `sets` of spin up and of spin down.
fn species(sets: [&OrbitalSet; 2]) -> Vec<(Spin, Irrep, Vec<f64>)> {
    let mut species = Vec::new();
    for (spin, set) in Spin::BOTH.into_iter().zip(sets) {
        let mut first = 0;
        for energies in set.energies_by_irrep() {
            species.push((spin, set.irreps[first], energies.to_vec()));
            first += energies.len();
        }
    }
    species
}

impl EmptyOrbitals {
    fn new(orbitals: [&CorrelatedOrbitals; 2]) -> Self {
        let empty = species(orbitals.map(|orbitals| &orbitals.empty));
        let empty = empty
            .into_iter()
            .map(|(spin, irrep, energies)| Species { spin, irrep, energies });
        let empty: Vec<Species> = empty.collect();
        let mut summed: Vec<SummedSpecies> = empty
            .iter()
            .map(|species| SummedSpecies {
                spin: species.spin,
                irrep: species.irrep,
                n_empty: species.dim(),
                n_occupied: 0,
            })
            .collect();
        for (spin, irrep, energies) in species(orbitals.map(|orbitals| &orbitals.occupied)) {
            let n_occupied = energies.len();
            match summed.iter_mut().find(|summed| (summed.spin, summed.irrep) == (spin, irrep)) {
                Some(summed) => summed.n_occupied = n_occupied,
                None => summed.push(SummedSpecies {
                    spin,
                    irrep,
                    n_empty: 0,
                    n_occupied,
                }),
            }
        }
        let mut pairs: BTreeMap<Label, PairLayout> = BTreeMap::new();
        for (r, r_species) in empty.iter().enumerate() {
            for (q, q_species) in empty[..=r].iter().enumerate() {
                let layout = pairs.entry(q_species.label() * r_species.label()).or_default();
                layout.parts.push(([q, r], layout.len));
                layout.len += pair_number(q == r, q_species.dim(), r_species.dim());
            }
        }
        Self {
            species: empty,
            summed,
            pairs,
        }
    }

    /// Returns the order of the elements of `U` with the given `label` of the empty orbitals.
    fn triples(&self, label: Label) -> TripleLayout {
        let pairs_of = |species: usize| self.pairs.get(&label.without(self.species[species].label()));
        let mut len = 0;
        let mut matrices = Vec::with_capacity(self.species.len());
        let mut blocks = Vec::new();
        for (a, species) in self.species.iter().enumerate() {
            let pairs = pairs_of(a);
            let n_pairs = pairs.map_or(0, |pairs| pairs.len);
            matrices.push((len, n_pairs));
            len += species.dim() * n_pairs;
            let parts = pairs.map_or(&[][..], |pairs| &pairs.parts);
            for &([b, c], start) in parts.iter().filter(|([b, _], _)| a <= *b) {
                let start_of = |p: usize, pair| pairs_of(p).expect("the pair has this label").start(pair);
                blocks.push(TripleBlock {
                    species: [a, b, c],
                    pairs: [start, start_of(b, [a, c]), start_of(c, [a, b])],
                });
            }
        }
        TripleLayout { len, matrices, blocks }
    }

    /// Returns the number of the species with the given label of an occupied orbital `x`, and for
    /// each of the `tensors` with the indices `ia` the elements of `x` and the orbitals of this
    /// species.
    fn elements_of_one(&self, tensors: &[&ElementReader<'_>], x: SpinIndex, label: Label) -> Option<(usize, Vec<Vec<f64>>)> {
        let number = self.species.iter().position(|species| species.label() == label)?;
        let species = &self.species[number];
        let elements = |tensor: &&ElementReader<'_>| {
            let mut values = vec![0.0; species.dim()];
            tensor.add_to(&mut values, 1.0, [x, species.index(species.dim(), 1)]);
            values
        };
        Some((number, tensors.iter().map(elements).collect()))
    }

    /// Adds `factor` times the elements of `source` for all pairs of `layout`, which are
    /// consecutive in `target`. `indices` gives the indices of `source` for those of `q` and `r`.
    fn add_pairs(
        &self,
        target: &mut [f64],
        factor: f64,
        source: &ElementReader<'_>,
        layout: &PairLayout,
        indices: impl Fn([SpinIndex; 2]) -> [SpinIndex; 4],
    ) {
        for &([q, r], start) in &layout.parts {
            let (is_same, q, r) = (q == r, &self.species[q], &self.species[r]);
            if is_same {
                // The number of orbitals q is different for each r, and zero for the first one.
                let parts = (1..r.dim()).map(|number| {
                    let first = start + pair_number(true, q.dim(), number);
                    (first, indices([q.index(number, 1), r.orbital(number)]))
                });
                source.add_parts_to(target, factor, parts);
            } else {
                let all = indices([q.index(q.dim(), 1), r.index(r.dim(), q.dim())]);
                source.add_to(&mut target[start..], factor, all);
            }
        }
    }
}

impl Ladder {
    /// Returns the ladder of the occupied orbital `x`, given with its label, from `⟨ef‖mb⟩` and
    /// `t_ij^ab`.
    fn new(
        [integrals, doubles]: [&ElementReader<'_>; 2],
        (x, label): (SpinIndex, Label),
        empty: &EmptyOrbitals,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let pairs = |summed: &SummedSpecies| empty.pairs.get(&(label * summed.label()));
        let mut starts = Vec::with_capacity(empty.summed.len());
        let mut len = 0;
        for summed in &empty.summed {
            starts.push(len);
            len += summed.dim() * pairs(summed).map_or(0, |pairs| pairs.len);
        }
        let (mut values, reservation) = budget.filled_vec(len, 0.0, PURPOSE)?;
        for (summed, start) in empty.summed.iter().zip(&starts) {
            let Some(pairs) = pairs(summed) else {
                continue;
            };
            let values = &mut values[*start..];
            let [e, m] = summed.indices(pairs.len);
            if let Some(e) = e {
                // ⟨ex‖qr⟩ = −⟨qr‖xe⟩
                empty.add_pairs(values, -1.0, integrals, pairs, |[q, r]| [q, r, x, e]);
            }
            if let Some(m) = m {
                let values = &mut values[summed.n_empty * pairs.len..];
                empty.add_pairs(values, -1.0, doubles, pairs, |[q, r]| [x, m, q, r]);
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
    /// Returns the quantities of the occupied orbitals `y < z`, given with their labels, from
    /// `t_ij^ab` and `⟨mn‖ie⟩`. `disconnected` are the tensors with two occupied and two empty
    /// orbitals from which the factors of the disconnected part are taken.
    fn new(
        [doubles, ooov]: [&ElementReader<'_>; 2],
        disconnected: &[&ElementReader<'_>],
        [(y, y_label), (z, z_label)]: [(SpinIndex, Label); 2],
        empty: &EmptyOrbitals,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let label = y_label * z_label;
        let mut len = 0;
        let mut matrices = Vec::with_capacity(empty.species.len());
        for species in &empty.species {
            let summed = label.without(species.label());
            let summed = empty.summed.iter().position(|other| other.label() == summed);
            matrices.push(summed.map(|summed| (len, summed)));
            len += summed.map_or(0, |summed| empty.summed[summed].dim() * species.dim());
        }
        let pairs = empty.pairs.get(&label);
        let n_pairs = pairs.map_or(0, |pairs| pairs.len);
        let reservation = budget.reserve((len + disconnected.len() * n_pairs) * size_of::<f64>(), PURPOSE)?;

        let mut lines = vec![0.0; len];
        for (species, matrix) in empty.species.iter().zip(&matrices) {
            let &Some((start, summed)) = matrix else {
                continue;
            };
            let summed = empty.summed[summed];
            let p = species.index(species.dim(), summed.dim());
            let [e, m] = summed.indices(1);
            if let Some(e) = e {
                doubles.add_to(&mut lines[start..], 1.0, [y, z, p, e]);
            }
            if let Some(m) = m {
                // ⟨mp‖yz⟩ = ⟨yz‖mp⟩
                ooov.add_to(&mut lines[start + summed.n_empty..], 1.0, [y, z, m, p]);
            }
        }
        let elements = |tensor: &&ElementReader<'_>| {
            let mut values = vec![0.0; n_pairs];
            if let Some(pairs) = pairs {
                empty.add_pairs(&mut values, 1.0, tensor, pairs, |[q, r]| [y, z, q, r]);
            }
            values
        };
        Ok(Self {
            lines: Lines { values: lines, matrices },
            disconnected: disconnected.iter().map(elements).collect(),
            _reservation: reservation,
        })
    }
}

/// The elements of a [`SpinTensor`], with the places of all combinations of spins found once.
#[derive(Debug)]
struct ElementReader<'a> {
    /// What [`SpinTensor::stored`] gives for the spins with the number [`spin_number`].
    stored: Vec<Option<(f64, &'a BlockTensor, Vec<usize>)>>,
}

impl<'a> ElementReader<'a> {
    /// Returns the elements of `tensor`, which has `n_indices` indices.
    fn new(tensor: &'a SpinTensor, n_indices: usize) -> Self {
        let combinations = 0..1_usize << n_indices;
        let stored = combinations.map(|number| {
            let spins = (0..n_indices).map(|k| Spin::BOTH[number >> k & 1]);
            tensor.stored(&Vec::from_iter(spins))
        });
        Self {
            stored: stored.collect(),
        }
    }

    /// Adds `factor` times the elements for the given `indices`, one for each of the tensor, to
    /// `target`. The irreps of the indices are those of the orbitals, also for the indices of the
    /// ket, which stand for the conjugates in the tensor.
    fn add_to<const N: usize>(&self, target: &mut [f64], factor: f64, indices: [SpinIndex; N]) {
        self.add_parts_to(target, factor, [(0, indices)].into_iter());
    }

    /// Does the same as [`add_to`](Self::add_to) for several `parts` of the elements, given by their
    /// positions in `target` and their indices. All have the same spins and irreps.
    fn add_parts_to<const N: usize>(
        &self,
        target: &mut [f64],
        factor: f64,
        mut parts: impl Iterator<Item = (usize, [SpinIndex; N])>,
    ) {
        let Some(first) = parts.next() else {
            return;
        };
        let number: usize = first.1.iter().enumerate().map(|(k, &(spin, _))| (spin as usize) << k).sum();
        let (sign, tensor, order) = self.stored[number].as_ref().expect("the spins are conserved");
        let stored = |indices: [SpinIndex; N]| -> [Index; N] {
            array::from_fn(|position| {
                let k = order[position];
                let index = indices[k].1;
                if k < N / 2 { index } else { index.conjugate() }
            })
        };
        let source = sub_block(tensor, stored(first.1).iter().map(|index| index.irrep()));
        for (start, indices) in iter::once(first).chain(parts) {
            add_sub_block(&mut target[start..], factor * sign, &source, &stored(indices));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use qc_matrix::Matrix;
    use qc_orbital_integrals::OrbitalForm;
    use qc_symmetry::Parity;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::ccsd::Equations;
    use crate::equations::CcsdEquations;
    use crate::spatial_blocks::tests::for_each_linear_molecule;
    use crate::spin_tensor::SpinSpaces;
    use crate::spin_tensor::tests::irregular;

    /// Orbitals with the given irreps and irregular energies. The coefficients are not used here.
    fn orbitals([occupied, empty]: [&[Irrep]; 2], seed: f64) -> CorrelatedOrbitals {
        let set = |irreps: &[Irrep], first: f64| {
            let mut irreps = irreps.to_vec();
            irreps.sort_unstable();
            OrbitalSet {
                coefficients: Matrix::zeros(1, irreps.len()),
                energies: (0..irreps.len()).map(|p| first + 0.37 * p as f64).collect(),
                irreps,
                form: OrbitalForm::Real,
            }
        };
        CorrelatedOrbitals {
            occupied: set(occupied, -4.0 - seed),
            empty: set(empty, 0.4 + seed),
        }
    }

    /// Calls `test` for irregular integrals and amplitudes over orbitals of different kinds, more
    /// with spin up, more with spin down, or only with spin up.
    fn for_each_case(mut test: impl FnMut(&str, &dyn Fn() -> OpenShellTriplesSource, [&CorrelatedOrbitals; 2])) {
        let one = Irrep::IDENTITY;
        let [plus, minus, delta] = [1, -1, 2].map(|m| Irrep::axial(m, None));
        let [g, u] = [Parity::Gerade, Parity::Ungerade].map(|parity| Irrep::axial(0, Some(parity)));
        type Irreps<'a> = [&'a [Irrep]; 2];
        let cases: [(&str, [Irreps<'_>; 2]); 5] = [
            ("one irrep", [[&[one; 4], &[one; 4]], [&[one; 3], &[one; 5]]]),
            ("more spin down", [[&[one; 2], &[one; 4]], [&[one; 4], &[one; 3]]]),
            ("spin up only", [[&[one; 4], &[one; 5]], [&[], &[one; 6]]]),
            (
                "inversion",
                [[&[g, g, u, u], &[g, g, g, u, u]], [&[g, u, u], &[g, g, u, u, u]]],
            ),
            // Different numbers of orbitals for m and −m, and an irrep without empty orbitals.
            (
                "angular momentum",
                [
                    [&[one, one, plus, minus, delta], &[one, one, plus, plus, minus]],
                    [&[one, plus, plus], &[one, one, minus, plus, minus]],
                ],
            ),
        ];
        for (name, [alpha, beta]) in cases {
            let (alpha, beta) = (orbitals(alpha, 0.2), orbitals(beta, 0.5));
            let spaces = SpinSpaces::new([&alpha, &beta]);
            let source = || OpenShellTriplesSource {
                singles: irregular("ia", &spaces, 0.9),
                doubles: irregular("ijab", &spaces, 1.8),
                coupling: irregular("ia", &spaces, 4.2),
                integrals: TriplesIntegrals {
                    ooov: irregular("mnie", &spaces, 0.3),
                    oovv: irregular("mnef", &spaces, 2.4),
                    vvov: irregular("efmb", &spaces, 3.1),
                },
            };
            test(name, &source, [&alpha, &beta]);
        }
    }

    /// An orbital as an index of [`SpinTensor::element`] with its energy.
    type SpinOrbital = ((usize, Spin), f64);

    /// Returns the energy as the published sum over spin orbitals,
    /// `Σ_{i<j<k, a<b<c} t_c D (t_c + t_d)`, where the numerators of the connected and of the
    /// disconnected amplitudes are
    ///
    /// - `D t_c = P(i/jk) P(a/bc) (Σ_e t_jk^ae ⟨ei‖bc⟩ − Σ_m t_im^bc ⟨ma‖jk⟩)`,
    /// - `D t_d = P(i/jk) P(a/bc) (t_i^a ⟨jk‖bc⟩ + f_ia t_jk^bc)`,
    ///
    /// and `P(i/jk) X_ijk = X_ijk − X_jik − X_kji`.
    fn plain_energy(source: &OpenShellTriplesSource, orbitals: [&CorrelatedOrbitals; 2]) -> f64 {
        let spin_orbitals = |sets: [&OrbitalSet; 2]| -> Vec<SpinOrbital> {
            let of_spin = |(spin, set): (Spin, &OrbitalSet)| {
                let energies = set.energies.clone().into_iter().enumerate();
                energies.map(move |(p, energy)| ((p, spin), energy))
            };
            Spin::BOTH.into_iter().zip(sets).flat_map(of_spin).collect()
        };
        let o = spin_orbitals(orbitals.map(|orbitals| &orbitals.occupied));
        let v = spin_orbitals(orbitals.map(|orbitals| &orbitals.empty));
        let triples = |orbitals: &[SpinOrbital]| {
            let mut triples = Vec::new();
            for r in 0..orbitals.len() {
                for q in 0..r {
                    triples.extend((0..q).map(|p| [orbitals[p], orbitals[q], orbitals[r]]));
                }
            }
            triples
        };
        let permuted = |[p, q, r]: [SpinOrbital; 3]| {
            [(1.0, [p, q, r]), (-1.0, [q, p, r]), (-1.0, [r, q, p])].map(|(sign, orbitals)| (sign, orbitals.map(|p| p.0)))
        };
        let OpenShellTriplesSource {
            singles,
            doubles,
            coupling,
            integrals: TriplesIntegrals { ooov, oovv, vvov },
        } = source;
        let (mut energy, empty) = (0.0, triples(&v));
        for occupied in triples(&o) {
            for &empty in &empty {
                let (mut connected, mut disconnected) = (0.0, 0.0);
                for (sign, [i, j, k]) in permuted(occupied) {
                    for (other_sign, [a, b, c]) in permuted(empty) {
                        let sign = sign * other_sign;
                        for &(e, _) in &v {
                            // ⟨ei‖bc⟩ = −⟨bc‖ie⟩
                            connected -= sign * doubles.element(&[j, k, a, e]) * vvov.element(&[b, c, i, e]);
                        }
                        for &(m, _) in &o {
                            // ⟨ma‖jk⟩ = ⟨jk‖ma⟩
                            connected -= sign * doubles.element(&[i, m, b, c]) * ooov.element(&[j, k, m, a]);
                        }
                        disconnected += sign * singles.element(&[i, a]) * oovv.element(&[j, k, b, c]);
                        disconnected += sign * coupling.element(&[i, a]) * doubles.element(&[j, k, b, c]);
                    }
                }
                let of = |orbitals: [SpinOrbital; 3]| orbitals.iter().map(|p| p.1).sum::<f64>();
                energy += connected * (connected + disconnected) / (of(occupied) - of(empty));
            }
        }
        energy
    }

    #[test]
    fn test_energy_vs_plain_sum() {
        let budget = MemoryBudget::unlimited();
        for_each_case(|name, source, orbitals| {
            let expected = plain_energy(&source(), orbitals);
            assert!(expected.abs() > 1e-3, "{name}: {expected}");
            let triples = OpenShellTriples::new(source(), orbitals, &budget).unwrap();
            assert_approx_eq!(triples.energy(&Threads::serial()).unwrap(), expected, 1e-12, "{name}");

            // As for unrestricted orbitals.
            let uncoupled = || {
                let source = source();
                let coupling = SpinTensor::zeros("ia", &SpinSpaces::new(orbitals), &budget).unwrap();
                OpenShellTriplesSource { coupling, ..source }
            };
            let without = plain_energy(&uncoupled(), orbitals);
            assert!((without - expected).abs() > 1e-5, "{name}: {without}");
            let triples = OpenShellTriples::new(uncoupled(), orbitals, &budget).unwrap();
            assert_approx_eq!(
                triples.energy(&Threads::serial()).unwrap(),
                without,
                1e-12,
                "{name}, no coupling"
            );
        });
    }

    #[test]
    fn test_conjugate_orbitals_are_computed_once() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_linear_molecule(|name, [axial, ..], alpha| {
            // Spin down without the occupied orbitals that have an angular momentum.
            let set = &alpha.occupied;
            let without = |&i: &usize| set.irreps[i] == set.irreps[i].inverse();
            let beta = CorrelatedOrbitals {
                occupied: set.select(&Vec::from_iter((0..set.len()).filter(without))),
                empty: alpha.empty.clone(),
            };
            assert!(beta.occupied.len() < set.len(), "{name}");
            let equations = CcsdEquations::unrestricted(alpha, &beta, axial, &budget, &threads).unwrap();
            let amplitudes = equations.first_order_amplitudes().unwrap();
            let amplitudes = equations.updated(&amplitudes).unwrap();
            let mut triples = equations.into_triples(amplitudes).unwrap();
            let tasks = triples.tasks();
            let energy = triples.energy(&Threads::serial()).unwrap();
            assert!(energy.abs() > 1e-6, "{name}: {energy}");

            for (position, x) in triples.occupied.iter_mut().enumerate() {
                x.conjugate = position;
            }
            let all = triples.tasks();
            assert!(tasks.len() < all.len(), "{name}");
            assert_eq!(tasks.iter().map(|task| task.count).sum::<f64>(), all.len() as f64, "{name}");
            assert_approx_eq!(energy, triples.energy(&Threads::serial()).unwrap(), 1e-12, "{name}");
        });
    }

    #[test]
    fn test_tasks_are_independent() {
        fn assert_sync<T: Sync>(_: &T) {}

        let budget = MemoryBudget::unlimited();
        for_each_case(|name, source, orbitals| {
            let triples = OpenShellTriples::new(source(), orbitals, &budget).unwrap();
            assert_sync(&triples);
            let tasks = triples.tasks();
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
