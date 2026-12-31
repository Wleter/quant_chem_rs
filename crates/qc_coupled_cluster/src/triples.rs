//! The correction (T) for the excitations of three electrons of a closed shell.
//!
//! It is a sum over three occupied orbitals `i`, `j` and `k`, and for each choice over all empty
//! orbitals `a`, `b` and `c`. The occupied ones are divided into batches with a single irrep, and a
//! task is the part of the sum with `i`, `j` and `k` from three given batches. All quantities that
//! the tasks need are computed before the first one and only read by them, so the tasks are
//! independent of each other.
//!
//! # Orbitals with a definite angular momentum
//!
//! The names of the indices have the meaning of the stars in
//! [`spatial_blocks`](crate::spatial_blocks#orbitals-without-their-conjugates): `i*`, `j*`, `k*`
//! and one of the two indices of every sum are over the orbitals themselves, `a`, `b`, `c` and the
//! other summed index over their conjugates. A batch doesn't have the conjugates of its orbitals,
//! so here this holds for the rows and the columns of every tensor. The stars then fit in every
//! product as it is written, without replacing the orbitals of a factor by their conjugates.

use qc_orbital_integrals::OrbitalSet;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
    add_block_contraction,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::spatial_blocks::{
    OrbitalSpaces,
    PURPOSE,
};

/// The orders of three indices with the factors of `V` in the energy.
const PERMUTATIONS: [([usize; 3], f64); 6] = [
    ([0, 1, 2], 4.0),
    ([1, 2, 0], 1.0),
    ([2, 0, 1], 1.0),
    ([0, 2, 1], -2.0),
    ([1, 0, 2], -2.0),
    ([2, 1, 0], -2.0),
];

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
    batches: Vec<Batch>,
    /// For each pair of batches, the second one running fastest.
    pairs: Vec<BatchPair>,
    /// The conjugates of the empty orbitals.
    empty: IndexSpace,
    /// The energies of the empty orbitals of each irrep.
    empty_energies: Vec<Vec<f64>>,
    budget: &'a MemoryBudget,
}

/// Occupied orbitals `x` of one irrep, with the quantities that have one of them.
#[derive(Debug)]
struct Batch {
    space: IndexSpace,
    energies: Vec<f64>,
    /// `t_x^a` in the order `x*|a`.
    singles: BlockTensor,
    /// `t_xl^ab` in the order `l*|x*ab`.
    doubles: BlockTensor,
    /// `(xa|db)` in the order `d*|bx*a`.
    vvov: BlockTensor,
}

/// Quantities with two occupied orbitals `y` and `z` of two batches.
#[derive(Debug)]
struct BatchPair {
    /// `t_yz^bd` in the order `y*z*b|d`.
    doubles: BlockTensor,
    /// `(yl|zc)` in the order `y*z*c|l`.
    ovoo: BlockTensor,
    /// `(yb|zc)` in the order `y*z*|bc`.
    ovov: BlockTensor,
}

/// The part of the sum over `i`, `j` and `k` from three batches.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Task {
    batches: [usize; 3],
    /// How many parts are equal to this one, because they have the same batches in another order.
    count: f64,
}

impl<'a> Triples<'a> {
    /// Returns the sum for the given `source`, over the `occupied` and the `empty` orbitals in the
    /// order of `spaces`. The batches have up to `batch_size` orbitals.
    ///
    /// # Panics
    ///
    /// Panics if `batch_size` is zero.
    pub(crate) fn new(
        source: TriplesSource,
        [occupied, empty]: [&OrbitalSet; 2],
        spaces: &OrbitalSpaces<'a>,
        batch_size: usize,
    ) -> Result<Self, MemoryError> {
        let budget = spaces.budget;
        let TriplesSource {
            singles,
            doubles,
            vvov,
            ovoo,
            ovov,
        } = source;
        let mut parts = Vec::new();
        for (&(irrep, _), energies) in spaces.occupied.blocks().iter().zip(occupied.energies_by_irrep()) {
            for (number, energies) in energies.chunks(batch_size).enumerate() {
                let space = IndexSpace::from_irreps(&vec![irrep; energies.len()]);
                parts.push((space, number * batch_size, energies));
            }
        }
        // The names of the summed orbitals have the star only in one of the two factors.
        let batch = |label, (space, start, _): &(IndexSpace, usize, &[f64])| Index {
            label,
            space: space.clone(),
            start: *start,
        };
        let all = |label, space| Index { label, space, start: 0 };
        let conjugates = |label| all(label, spaces.empty.inverse());

        let mut batches = Vec::with_capacity(parts.len());
        for part in &parts {
            let x = || batch('x', part);
            batches.push(Batch {
                space: part.0.clone(),
                energies: part.2.to_vec(),
                singles: select((&singles, "xa"), &[x()], &[conjugates('a')], budget)?,
                doubles: select(
                    (&doubles, "xlab"),
                    &[all('l', spaces.occupied.clone())],
                    &[x(), conjugates('a'), conjugates('b')],
                    budget,
                )?,
                vvov: select(
                    (&vvov, "dbxa"),
                    &[all('d', spaces.empty.clone())],
                    &[conjugates('b'), x(), conjugates('a')],
                    budget,
                )?,
            });
        }
        drop(vvov);
        let mut pairs = Vec::with_capacity(parts.len() * parts.len());
        for y in &parts {
            for z in &parts {
                let yz = || [batch('y', y), batch('z', z)];
                let with = |index| Vec::from_iter(yz().into_iter().chain([index]));
                pairs.push(BatchPair {
                    doubles: select((&doubles, "yzbd"), &with(conjugates('b')), &[conjugates('d')], budget)?,
                    ovoo: select(
                        (&ovoo, "zcyl"),
                        &with(conjugates('c')),
                        &[all('l', spaces.occupied.inverse())],
                        budget,
                    )?,
                    ovov: select((&ovov, "ybzc"), &yz(), &[conjugates('b'), conjugates('c')], budget)?,
                });
            }
        }
        Ok(Self {
            batches,
            pairs,
            empty: spaces.empty.inverse(),
            empty_energies: empty.energies_by_irrep().into_iter().map(<[f64]>::to_vec).collect(),
            budget,
        })
    }

    /// Returns the energy in Eₕ.
    ///
    /// The energies of the tasks are added in the order of the list, so rounding errors don't
    /// depend on the order in which they are computed.
    pub(crate) fn energy(&self) -> Result<f64, MemoryError> {
        let energies = self.tasks().into_iter().map(|task| self.energy_of(task));
        Ok(energies.collect::<Result<Vec<f64>, _>>()?.iter().sum())
    }

    /// Returns the tasks, those with the most orbitals first.
    fn tasks(&self) -> Vec<Task> {
        let mut tasks = Vec::new();
        for (i, batch) in self.batches.iter().enumerate() {
            for j in 0..=i {
                for k in 0..=j {
                    // Three electrons can't leave the same orbital.
                    if i == k && batch.energies.len() == 1 {
                        continue;
                    }
                    let count = match (i == j, j == k) {
                        (true, true) => 1.0,
                        (false, false) => 6.0,
                        _ => 3.0,
                    };
                    tasks.push(Task {
                        batches: [i, j, k],
                        count,
                    });
                }
            }
        }
        let n_orbitals = |task: &Task| task.batches.map(|x| self.batches[x].energies.len()).iter().product::<usize>();
        tasks.sort_by_key(|task| std::cmp::Reverse(n_orbitals(task)));
        tasks
    }

    /// Returns the part of the energy that belongs to `task`,
    ///
    /// `⅓ Σ W^abc (4 V^abc + V^bca + V^cab − 2 V^acb − 2 V^bac − 2 V^cba) / D`
    ///
    /// with `D = ε_i + ε_j + ε_k − ε_a − ε_b − ε_c`, where all quantities have the occupied
    /// orbitals `i`, `j` and `k`. The sum over the empty ones is the same for every order of `i`,
    /// `j` and `k`.
    fn energy_of(&self, task: Task) -> Result<f64, MemoryError> {
        let w = self.connected(task.batches)?;
        let v = self.with_disconnected(&w, task.batches)?;
        let [i, j, k] = task.batches.map(|x| self.batches[x].energies.as_slice());
        let mut occupied = Vec::with_capacity(i.len() * j.len() * k.len());
        for k in k {
            for j in j {
                occupied.extend(i.iter().map(|i| i + j + k));
            }
        }
        let mut sum = 0.0;
        for w in w.sub_blocks() {
            let irreps: [usize; 3] = std::array::from_fn(|n| w.irreps[3 + n]);
            // V in all orders of the empty orbitals, with the distances between neighbours of a, b
            // and c.
            let v = PERMUTATIONS.map(|(order, factor)| {
                let [p, q, r] = order.map(|n| irreps[n]);
                let block = v.sub_block(&[0, 0, 0, p, q, r]);
                let mut strides = [0; 3];
                for (position, n) in order.into_iter().enumerate() {
                    strides[n] = block.strides[3 + position];
                }
                (block.values, strides, factor)
            });
            let [a_energies, b_energies, c_energies] = irreps.map(|irrep| &self.empty_energies[irrep]);
            for (c, c_energy) in c_energies.iter().enumerate() {
                for (b, b_energy) in b_energies.iter().enumerate() {
                    for (a, a_energy) in a_energies.iter().enumerate() {
                        // The orbitals ijk are consecutive rows.
                        let rows = |strides: &[usize]| {
                            let start = a * strides[0] + b * strides[1] + c * strides[2];
                            start..start + occupied.len()
                        };
                        let empty = a_energy + b_energy + c_energy;
                        let w = &w.values[rows(&w.strides[3..])];
                        let v = v.each_ref().map(|(v, strides, factor)| (&v[rows(strides)], factor));
                        for (n, (w, occupied)) in w.iter().zip(&occupied).enumerate() {
                            let combined: f64 = v.iter().map(|(v, factor)| *factor * v[n]).sum();
                            sum += w * combined / (occupied - empty);
                        }
                    }
                }
            }
        }
        Ok(task.count / 3.0 * sum)
    }

    /// Returns `W_ijk^abc` in the order `i*j*k*|abc`, for `i`, `j` and `k` from the given batches.
    ///
    /// It is the sum of `Σ_d (ia|bd) t_kj^cd − Σ_l (jl|kc) t_il^ab` over the six orders of the
    /// pairs `ia`, `jb` and `kc`.
    fn connected(&self, batches: [usize; 3]) -> Result<BlockTensor, MemoryError> {
        let rows = batches.map(|x| self.batches[x].space.clone());
        let columns = [(); 3].map(|()| self.empty.clone());
        let mut w = BlockTensor::zeros(&rows, &columns, self.budget, PURPOSE)?;
        for (order, _) in PERMUTATIONS {
            let [x, y, z] = order.map(|n| batches[n]);
            let [i, j, k] = order.map(|n| ['i', 'j', 'k'][n]);
            let [a, b, c] = order.map(|n| ['a', 'b', 'c'][n]);
            add_block_contraction(
                w.labelled_mut("ijkabc"),
                1.0,
                self.pair(z, y).doubles.labelled(&format!("{k}{j}{c}d")),
                self.batches[x].vvov.labelled(&format!("d{b}{i}{a}")),
                self.budget,
            )?;
            add_block_contraction(
                w.labelled_mut("ijkabc"),
                -1.0,
                self.pair(y, z).ovoo.labelled(&format!("{j}{k}{c}l")),
                self.batches[x].doubles.labelled(&format!("l{i}{a}{b}")),
                self.budget,
            )?;
        }
        Ok(w)
    }

    /// Returns `V_ijk^abc = W_ijk^abc + t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb)` in the order
    /// of `w`, the `W_ijk^abc` for the same batches.
    fn with_disconnected(&self, w: &BlockTensor, [i, j, k]: [usize; 3]) -> Result<BlockTensor, MemoryError> {
        let mut v = w.try_clone(self.budget, PURPOSE)?;
        for (singles, single, integrals, pair) in [
            (i, "ia", (j, k), "jkbc"),
            (j, "jb", (i, k), "ikac"),
            (k, "kc", (i, j), "ijab"),
        ] {
            add_block_contraction(
                v.labelled_mut("ijkabc"),
                1.0,
                self.batches[singles].singles.labelled(single),
                self.pair(integrals.0, integrals.1).ovov.labelled(pair),
                self.budget,
            )?;
        }
        Ok(v)
    }

    fn pair(&self, y: usize, z: usize) -> &BatchPair {
        &self.pairs[y * self.batches.len() + z]
    }
}

/// An index of a tensor over some of the orbitals of a set.
struct Index {
    label: char,
    space: IndexSpace,
    /// The number of orbitals of the same irrep before the first one.
    start: usize,
}

/// Returns the elements of `source` for the orbitals of the given `rows` and `columns`. The names
/// are those of the indices of `source`.
///
/// Elements are matched by the irreps of the functions, so an index can be over orbitals in the
/// source and over their conjugates in the result. This is right because the set of the source has
/// both.
fn select(
    (source, labels): (&BlockTensor, &str),
    rows: &[Index],
    columns: &[Index],
    budget: &MemoryBudget,
) -> Result<BlockTensor, MemoryError> {
    let spaces = |indices: &[Index]| Vec::from_iter(indices.iter().map(|index| index.space.clone()));
    let mut target = BlockTensor::zeros(&spaces(rows), &spaces(columns), budget, PURPOSE)?;
    let source_spaces: Vec<&IndexSpace> = source.spaces().collect();
    let indices: Vec<(&Index, usize)> = rows
        .iter()
        .chain(columns)
        .map(|index| (index, labels.find(index.label).expect("the source has the index")))
        .collect();
    target.for_each_sub_block_mut(|target| {
        let mut irreps = vec![0; indices.len()];
        for (&(index, position), &irrep) in indices.iter().zip(&target.irreps) {
            let irrep = index.space.blocks()[irrep].0;
            let mut irreps_of_source = source_spaces[position].blocks().iter();
            let number = irreps_of_source.position(|&(other, _)| other == irrep);
            irreps[position] = number.expect("the source has the conjugates of all orbitals");
        }
        let source = source.sub_block(&irreps);
        let strides = Vec::from_iter(indices.iter().map(|&(_, position)| source.strides[position]));
        let start: usize = indices
            .iter()
            .zip(&strides)
            .map(|((index, _), stride)| index.start * stride)
            .sum();
        for number in 0..target.dims[1..].iter().product() {
            let (mut to, mut from, mut rest) = (0, start, number);
            for index in 1..indices.len() {
                let n = rest % target.dims[index];
                rest /= target.dims[index];
                to += n * target.strides[index];
                from += n * strides[index];
            }
            for n in 0..target.dims[0] {
                target.values[to + n * target.strides[0]] = source.values[from + n * strides[0]];
            }
        }
    });
    Ok(target)
}

#[cfg(test)]
mod tests {
    use qc_integral::EriTensor;
    use qc_orbital_integrals::{
        BlockSource,
        CorrelatedOrbitals,
    };
    use qc_symmetry::Irrep;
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
        let basis = basis();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        for n_occupied in [2, 3, 4] {
            let orbitals = orbitals(n_occupied, 0.2);
            let spaces = OrbitalSpaces::new(&orbitals.occupied, &orbitals.empty, &budget);
            let expected = plain_energy(&source((&eri).into(), &orbitals, &spaces), &orbitals, &spaces);
            // One empty orbital can't take three electrons.
            assert_eq!(expected.abs() > 1e-3, n_occupied < 4, "{n_occupied}: {expected}");
            for batch_size in [1, 2, 3, 10] {
                let source = source((&eri).into(), &orbitals, &spaces);
                let sets = [&orbitals.occupied, &orbitals.empty];
                let triples = Triples::new(source, sets, &spaces, batch_size).unwrap();
                let case = format!("{n_occupied} occupied, batches of {batch_size}");
                let tolerance = 1e-12 * expected.abs().max(1.0);
                assert_approx_eq!(abs => triples.energy().unwrap(), expected, tolerance, "{case}");
            }
        }
    }

    #[test]
    fn test_one_occupied_orbital_gives_zero() {
        let budget = MemoryBudget::unlimited();
        let basis = basis();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let orbitals = orbitals(1, 0.2);
        let spaces = OrbitalSpaces::new(&orbitals.occupied, &orbitals.empty, &budget);
        let sets = [&orbitals.occupied, &orbitals.empty];
        let triples = Triples::new(source((&eri).into(), &orbitals, &spaces), sets, &spaces, 1).unwrap();
        assert!(triples.tasks().is_empty());
        // The part that is left out for this reason.
        let task = Task {
            batches: [0; 3],
            count: 1.0,
        };
        // The energy is a sum of terms of the size of W² that cancel.
        let w = triples.connected([0; 3]).unwrap();
        let size: f64 = w.as_slice().iter().map(|w| w * w).sum();
        let energy = triples.energy_of(task).unwrap();
        assert!(size > 1.0 && energy.abs() < 1e-14 * size, "{energy}, {size}");
    }

    #[test]
    fn test_blocks_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        for_each_symmetry(|name, sources, orbitals| {
            let [blocks, expected, factors] = sources.map(|eri| {
                [1, 2, 10].map(|batch_size| {
                    let [o, v] = [&orbitals.occupied, &orbitals.empty].map(|set| eri.arranged(set));
                    let spaces = OrbitalSpaces::new(&o, &v, &budget);
                    let source = source(eri, orbitals, &spaces);
                    let triples = Triples::new(source, [&o, &v], &spaces, batch_size).unwrap();
                    triples.energy().unwrap()
                })
            });
            assert!(expected[0].abs() > 1e-3, "{name}: {expected:?}");
            assert_approx_eq!(iter => &blocks, &[expected[0]; 3], 1e-11, "{name}");
            assert_approx_eq!(iter => &factors, &[expected[0]; 3], 1e-10, "{name}, vectors");
        });
    }

    #[test]
    fn test_axial_orbitals_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        for_each_linear_molecule(|name, sources, orbitals| {
            // The amplitudes over other orbitals are different, but not the energy. Those of the
            // second iteration have singles.
            let [axial, expected, factors] = sources.map(|eri| {
                [1, 2, 10].map(|batch_size| {
                    let equations = ClosedShellEquations::new(orbitals, eri, &budget).unwrap();
                    let mut amplitudes = equations.first_order_amplitudes().unwrap();
                    for _ in 0..2 {
                        amplitudes = equations.updated(&amplitudes).unwrap();
                    }
                    equations.into_triples(amplitudes, batch_size).unwrap().energy().unwrap()
                })
            });
            assert!(expected[0].abs() > 1e-3, "{name}: {expected:?}");
            assert_approx_eq!(iter => &axial, &[expected[0]; 3], 1e-11, "{name}");
            assert_approx_eq!(iter => &factors, &[expected[0]; 3], 1e-10, "{name}, vectors");
        });
    }

    #[test]
    fn test_tasks_are_independent() {
        fn assert_sync<T: Sync>(_: &T) {}

        let budget = MemoryBudget::unlimited();
        for_each_symmetry(|name, [eri, ..], orbitals| {
            let [o, v] = [&orbitals.occupied, &orbitals.empty].map(|set| eri.arranged(set));
            let spaces = OrbitalSpaces::new(&o, &v, &budget);
            let triples = Triples::new(source(eri, orbitals, &spaces), [&o, &v], &spaces, 2).unwrap();
            assert_sync(&triples);

            let tasks = triples.tasks();
            // Together the tasks have all ordered choices of three orbitals, except for those
            // from a batch of one.
            let sizes = Vec::from_iter(triples.batches.iter().map(|batch| batch.energies.len()));
            let n_choices: f64 = tasks
                .iter()
                .map(|task| task.count * task.batches.map(|x| sizes[x] as f64).iter().product::<f64>())
                .sum();
            let n_single = sizes.iter().filter(|&&size| size == 1).count();
            assert_eq!(n_choices, (o.len().pow(3) - n_single) as f64, "{name}");

            let used = budget.used();
            let in_order = Vec::from_iter(tasks.iter().map(|&task| triples.energy_of(task).unwrap()));
            assert_eq!(budget.used(), used, "{name}");
            let mut reversed = Vec::from_iter(tasks.iter().rev().map(|&task| triples.energy_of(task).unwrap()));
            reversed.reverse();
            assert_eq!(in_order, reversed, "{name}");
            assert_eq!(triples.energy().unwrap(), in_order.iter().sum::<f64>(), "{name}");
        });
    }
}
