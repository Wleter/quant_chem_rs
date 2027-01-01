//! Amplitudes of restricted open-shell orbitals in symmetry blocks.

use qc_iteration::DiisVector;
use qc_orbital_integrals::CorrelatedOrbitals;
use qc_parallel::Threads;
use qc_symmetry::Irrep;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use super::SPIN_PAIRS;
use crate::CcsdError;
use crate::ccsd::CcsdAmplitudes;
use crate::equations::{
    Amplitudes,
    square,
};
use crate::spatial_blocks::{
    OrbitalSpaces,
    PURPOSE,
};
use crate::spin_tensor::{
    Space,
    Spin,
    SpinSpaces,
    SpinTensor,
};

/// Where the orbitals of one spin and one [`Space`] are among those that both spins have together:
/// for each of their irreps, its position in the common space and the number of orbitals before
/// them that only the other spin has.
type SpinPart = Vec<(usize, usize)>;

/// The spaces of the closed, open and empty orbitals.
///
/// Both spins together have one occupied space, the closed and the open orbitals, and one empty
/// space, the open and the empty orbitals. Each is sorted by irrep. Within an irrep, the closed
/// orbitals come before the open ones, and these before the empty ones, so the orbitals of a spin
/// follow each other. An irrep can lack any of the three kinds.
#[derive(Debug)]
pub(super) struct OpenShellSpaces<'a> {
    /// The spaces that both spins have together.
    pub(super) all: OrbitalSpaces<'a>,
    /// The number of closed orbitals for each irrep of the occupied space.
    pub(super) n_closed: Vec<usize>,
    /// The number of open orbitals for each irrep of the empty space.
    pub(super) n_open: Vec<usize>,
    /// The spaces of the orbitals of spin up and of spin down.
    of_spins: [OrbitalSpaces<'a>; 2],
    /// The parts of the occupied and of the empty orbitals for spin up and down.
    parts: [[SpinPart; 2]; 2],
}

impl<'a> OpenShellSpaces<'a> {
    /// Returns the spaces for the orbitals of spin up and spin down, which are sorted by irrep.
    /// Within an irrep, the occupied orbitals of spin up are first those of spin down, and the
    /// empty ones of spin down end with those of spin up.
    pub(super) fn new([alpha, beta]: [&CorrelatedOrbitals; 2], budget: &'a MemoryBudget, threads: &'a Threads) -> Self {
        let all = OrbitalSpaces::new(&alpha.occupied, &beta.empty, budget, threads);
        let of_spins =
            [alpha, beta].map(|orbitals| OrbitalSpaces::new(&orbitals.occupied, &orbitals.empty, budget, threads));
        let dim = |space: &IndexSpace, irrep: Irrep| {
            let block = space.blocks().iter().find(|&&(other, _)| other == irrep);
            block.map_or(0, |&(_, dim)| dim)
        };
        let part = |space: &IndexSpace, all: &IndexSpace, are_last: bool| -> SpinPart {
            let blocks = all.blocks().iter().enumerate();
            blocks
                .filter_map(|(position, &(irrep, n_all))| {
                    let n = dim(space, irrep);
                    (n > 0).then_some((position, if are_last { n_all - n } else { 0 }))
                })
                .collect()
        };
        let closed = all.occupied.blocks().iter();
        let open = all.empty.blocks().iter();
        Self {
            n_closed: closed.map(|&(irrep, _)| dim(&of_spins[1].occupied, irrep)).collect(),
            n_open: open.map(|&(irrep, n)| n - dim(&of_spins[0].empty, irrep)).collect(),
            parts: [
                of_spins.each_ref().map(|spaces| part(&spaces.occupied, &all.occupied, false)),
                of_spins.each_ref().map(|spaces| part(&spaces.empty, &all.empty, true)),
            ],
            all,
            of_spins,
        }
    }

    pub(super) fn budget(&self) -> &'a MemoryBudget {
        self.all.budget
    }

    fn part(&self, space: Space, spin: Spin) -> &[(usize, usize)] {
        &self.parts[space as usize][spin as usize]
    }

    /// Returns the open orbitals, each in the occupied space and in the empty space, as the
    /// position of its irrep and the number in it.
    pub(super) fn open_orbitals(&self) -> Vec<[(usize, usize); 2]> {
        let mut orbitals = Vec::new();
        for (occupied, (&(irrep, n), &n_closed)) in self.all.occupied.blocks().iter().zip(&self.n_closed).enumerate() {
            let empty = self.all.empty.blocks().iter().position(|&(other, _)| other == irrep);
            orbitals.extend((n_closed..n).map(|i| {
                let empty = empty.expect("the open orbitals are in both spaces");
                [(occupied, i), (empty, i - n_closed)]
            }));
        }
        orbitals
    }

    /// Returns the tensor for the orbitals that exist for the given spins, with the elements that
    /// `fill` adds to the zeros of each block.
    ///
    /// The order of the indices is `i|a` or `ij|ab`, and `spins` are those of `i` and `j`. The
    /// columns are over the conjugates of the orbitals, as in [`OrbitalSpaces::tensor`]. `fill`
    /// gets the irreps of the indices as positions in the common spaces.
    pub(super) fn tensor_of_spins(
        &self,
        spins: &[Spin],
        mut fill: impl FnMut(&[usize], TargetBlock<'_>),
    ) -> Result<BlockTensor, MemoryError> {
        let indices = indices(spins);
        let spaces = |space: Space| -> Vec<IndexSpace> {
            let of_spin = |&spin: &Spin| match space {
                Space::Occupied => self.of_spins[spin as usize].occupied.clone(),
                Space::Empty => self.of_spins[spin as usize].empty.clone(),
            };
            spins.iter().map(of_spin).collect()
        };
        let [rows, columns] = [Space::Occupied, Space::Empty].map(spaces);
        let columns: Vec<IndexSpace> = columns.iter().map(IndexSpace::inverse).collect();
        let mut tensor = BlockTensor::zeros(&rows, &columns, self.budget(), PURPOSE)?;
        tensor.for_each_sub_block_mut(|block| {
            let parts = indices.iter().zip(&block.irreps);
            let (irreps, skipped): (Vec<usize>, Vec<usize>) =
                parts.map(|(&(space, spin), &irrep)| self.part(space, spin)[irrep]).unzip();
            fill(
                &irreps,
                TargetBlock {
                    dims: &block.dims,
                    skipped: &skipped,
                    strides: &block.strides,
                    values: block.values,
                },
            );
        });
        Ok(tensor)
    }

    /// Returns `amplitudes` over all occupied and empty orbitals, with zeros for the excitations
    /// that a spin doesn't have: `t_i^a` in the order `i|a` for both spins, and `t_ij^ab` in the
    /// order `ij|ab` for the [`SPIN_PAIRS`].
    pub(super) fn with_zeros(
        &self,
        amplitudes: &RestrictedOpenAmplitudes<'_>,
    ) -> Result<([BlockTensor; 2], [BlockTensor; 3]), MemoryError> {
        let [same_alpha, opposite, same_beta] = &amplitudes.doubles;
        Ok((
            self.singles_with_zeros(amplitudes)?,
            [
                self.tensor_with_zeros(&SPIN_PAIRS[0], same_alpha)?,
                self.tensor_with_zeros(&SPIN_PAIRS[1], opposite)?,
                self.tensor_with_zeros(&SPIN_PAIRS[2], same_beta)?,
            ],
        ))
    }

    /// Returns only the `t_i^a` of [`with_zeros`](Self::with_zeros).
    pub(super) fn singles_with_zeros(
        &self,
        amplitudes: &RestrictedOpenAmplitudes<'_>,
    ) -> Result<[BlockTensor; 2], MemoryError> {
        let [alpha, beta] = &amplitudes.singles;
        Ok([
            self.tensor_with_zeros(&[Spin::Alpha], alpha)?,
            self.tensor_with_zeros(&[Spin::Beta], beta)?,
        ])
    }

    fn tensor_with_zeros(&self, spins: &[Spin], part: &BlockTensor) -> Result<BlockTensor, MemoryError> {
        let indices = indices(spins);
        let mut all = self.all.tensor(if spins.len() == 1 { "i|a" } else { "ij|ab" })?;
        all.for_each_sub_block_mut(|block| {
            // The irreps in the spaces of the spins, if all of them have orbitals there.
            let irreps = indices.iter().zip(&block.irreps).map(|(&(space, spin), &irrep)| {
                let mut irreps = self.part(space, spin).iter();
                irreps.position(|&(position, _)| position == irrep)
            });
            let Some(irreps) = irreps.collect::<Option<Vec<usize>>>() else {
                return;
            };
            let source = part.sub_block(&irreps);
            let skipped = indices
                .iter()
                .zip(&irreps)
                .map(|(&(space, spin), &irrep)| self.part(space, spin)[irrep].1);
            let start: usize = skipped.zip(&block.strides).map(|(n, stride)| n * stride).sum();
            add_elements(
                &source.dims,
                (&mut block.values[start..], &block.strides),
                1.0,
                (source.values, &source.strides),
            );
        });
        Ok(all)
    }
}

/// Returns the space and the spin of each index of `i|a` or `ij|ab`, where `spins` are those of `i`
/// and `j`.
fn indices(spins: &[Spin]) -> Vec<(Space, Spin)> {
    let of_space = |space| spins.iter().map(move |&spin| (space, spin));
    of_space(Space::Occupied).chain(of_space(Space::Empty)).collect()
}

/// A block of a tensor over the orbitals of certain spins, for one irrep of each index.
#[derive(Debug)]
pub(super) struct TargetBlock<'a> {
    /// The numbers of orbitals.
    pub(super) dims: &'a [usize],
    /// The number of orbitals of the same irrep before them in the common space.
    pub(super) skipped: &'a [usize],
    pub(super) strides: &'a [usize],
    pub(super) values: &'a mut [f64],
}

/// Adds `factor` times the elements of `source` to those of `target`, for all values of the up
/// to four indices below `dims`. Both are given with the distance between neighbours for each
/// index.
pub(super) fn add_elements(
    dims: &[usize],
    (target, target_strides): (&mut [f64], &[usize]),
    factor: f64,
    (source, source_strides): (&[f64], &[usize]),
) {
    // Missing indices have one value.
    let at = |values: &[usize], index: usize, missing: usize| values.get(index).copied().unwrap_or(missing);
    let [mut n_0, mut n_1, n_2, n_3] = std::array::from_fn(|index| at(dims, index, 1));
    let [t_0, t_1, t_2, t_3] = std::array::from_fn(|index| at(target_strides, index, 0));
    let [s_0, s_1, s_2, s_3] = std::array::from_fn(|index| at(source_strides, index, 0));
    if n_0 * n_1 * n_2 * n_3 == 0 {
        return;
    }
    if [t_1, s_1] == [n_0 * t_0, n_0 * s_0] {
        // The values of the second index follow each other like those of the first one.
        (n_0, n_1) = (n_0 * n_1, 1);
    }
    let is_contiguous = [t_0, s_0] == [1, 1];
    for l in 0..n_3 {
        for k in 0..n_2 {
            for j in 0..n_1 {
                let target = &mut target[j * t_1 + k * t_2 + l * t_3..];
                let source = &source[j * s_1 + k * s_2 + l * s_3..];
                // Neighbouring elements have a loop of their own, which is faster.
                if is_contiguous {
                    for (value, x) in target[..n_0].iter_mut().zip(&source[..n_0]) {
                        *value += factor * x;
                    }
                } else {
                    let source = source.iter().step_by(s_0);
                    for (value, x) in target.iter_mut().step_by(t_0).zip(source).take(n_0) {
                        *value += factor * x;
                    }
                }
            }
        }
    }
}

/// The amplitudes of the excitations of one and two electrons, only those that each spin has.
#[derive(Debug)]
pub(crate) struct RestrictedOpenAmplitudes<'a> {
    /// `t_i^a` in the order `i|a`, for spin up and spin down.
    pub(super) singles: [BlockTensor; 2],
    /// `t_ij^ab` in the order `ij|ab`, for the [`SPIN_PAIRS`].
    pub(super) doubles: [BlockTensor; 3],
    /// The budget from which copies are reserved.
    pub(super) budget: &'a MemoryBudget,
    pub(super) threads: &'a Threads,
}

impl<'a> RestrictedOpenAmplitudes<'a> {
    /// Returns the same amplitudes as tensors over spin orbitals, whose spaces are `spaces`.
    pub(super) fn over_spin_orbitals(self, spaces: &SpinSpaces) -> Result<Amplitudes<'a>, MemoryError> {
        // The blocks for the different spins have the same order and the same rows and columns.
        let tensor = |labels, blocks: Vec<BlockTensor>| {
            let mut tensor = SpinTensor::zeros(labels, spaces, self.budget)?;
            assert_eq!(tensor.blocks.len(), blocks.len());
            for (target, block) in tensor.blocks.iter_mut().zip(blocks) {
                assert!(target.tensor.spaces().eq(block.spaces()), "different orbitals");
                target.tensor = block;
            }
            Ok::<_, MemoryError>(tensor)
        };
        Ok(Amplitudes {
            singles: tensor("ia", self.singles.into())?,
            doubles: tensor("ijab", self.doubles.into())?,
            budget: self.budget,
            threads: self.threads,
        })
    }

    /// Adds `factor · other`.
    pub(super) fn add_scaled(&mut self, factor: f64, other: &Self) {
        for (block, (_, other)) in self.blocks_mut().into_iter().zip(other.blocks()) {
            for (x, y) in block.iter_mut().zip(other) {
                *x += factor * y;
            }
        }
    }
}

impl CcsdAmplitudes for RestrictedOpenAmplitudes<'_> {
    fn subtract(&mut self, other: &Self) {
        self.add_scaled(-1.0, other);
    }

    fn norm(&self) -> f64 {
        square(self.blocks()).sqrt()
    }

    fn singles_norm(&self) -> f64 {
        square(self.singles.iter().map(|singles| (1.0, singles.as_slice())).collect()).sqrt()
    }
}

/// Scalar products count every distinct amplitude over spin orbitals once.
impl DiisVector for RestrictedOpenAmplitudes<'_> {
    type Error = CcsdError;

    fn try_clone(&self) -> Result<Self, CcsdError> {
        let copy = |tensor: &BlockTensor| tensor.try_clone(self.budget, "DIIS history of the coupled-cluster amplitudes");
        let [alpha, beta] = &self.singles;
        let [same_alpha, opposite, same_beta] = &self.doubles;
        Ok(Self {
            singles: [copy(alpha)?, copy(beta)?],
            doubles: [copy(same_alpha)?, copy(opposite)?, copy(same_beta)?],
            budget: self.budget,
            threads: self.threads,
        })
    }

    fn blocks(&self) -> Vec<(f64, &[f64])> {
        // For the same spin, t_ij^ab is stored for i, j and for a, b in both orders.
        let doubles = [0.25, 1.0, 0.25].into_iter().zip(&self.doubles);
        let singles = self.singles.iter().map(|singles| (1.0, singles));
        let tensors = singles.chain(doubles);
        tensors.map(|(weight, tensor)| (weight, tensor.as_slice())).collect()
    }

    fn blocks_mut(&mut self) -> Vec<&mut [f64]> {
        let tensors = self.singles.iter_mut().chain(&mut self.doubles);
        tensors.map(BlockTensor::as_mut_slice).collect()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use qc_matrix::Matrix;
    use qc_orbital_integrals::{
        OrbitalForm,
        OrbitalSet,
    };
    use qc_symmetry::SymmetryLabel;

    use super::*;

    /// The numbers of closed, open and empty orbitals of each irrep, given by a label that belongs
    /// to it.
    pub(in crate::restricted_open_shell) type Irreps = &'static [(&'static str, [usize; 3])];

    /// Returns the spaces of orbitals with the given irreps, which must be in ascending order.
    pub(in crate::restricted_open_shell) fn spaces<'a>(
        irreps: Irreps,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> OpenShellSpaces<'a> {
        let set = |kinds: &[usize]| {
            let irreps: Vec<Irrep> = irreps
                .iter()
                .flat_map(|(label, n)| {
                    let irrep = label.parse::<SymmetryLabel>().unwrap().irrep();
                    std::iter::repeat_n(irrep, kinds.iter().map(|&kind| n[kind]).sum())
                })
                .collect();
            assert!(irreps.is_sorted(), "the irreps are not in ascending order");
            OrbitalSet {
                coefficients: Matrix::zeros(1, irreps.len()),
                energies: vec![0.0; irreps.len()],
                irreps,
                form: OrbitalForm::Real,
            }
        };
        let alpha = CorrelatedOrbitals {
            occupied: set(&[0, 1]),
            empty: set(&[2]),
        };
        let beta = CorrelatedOrbitals {
            occupied: set(&[0]),
            empty: set(&[1, 2]),
        };
        OpenShellSpaces::new([&alpha, &beta], budget, threads)
    }

    /// Irregular `t_i^a` and `t_ij^ab` over all orbitals of `spaces`, also for the excitations that
    /// a spin doesn't have. Those for the same spin are antisymmetric.
    pub(in crate::restricted_open_shell) fn irregular(
        spaces: &OpenShellSpaces<'_>,
        seed: f64,
    ) -> ([BlockTensor; 2], [BlockTensor; 3]) {
        let singles = [0.0, 0.9].map(|spin| {
            spaces.all.tensor_from_fn("i|a", |indices| {
                (seed + spin + 1.7 * indices[0] as f64 + 0.6 * indices[1] as f64).sin()
            })
        });
        let doubles = [1.3, 2.1, 3.2].map(|spins| {
            let value = |i: usize, j: usize, a: usize, b: usize| {
                (seed + spins + 1.7 * i as f64 + 0.6 * j as f64 + (2.3 + i as f64) * a as f64 + 0.8 * b as f64).sin()
            };
            spaces.all.tensor_from_fn("ij|ab", |indices| {
                let [i, j, a, b] = indices[..] else { unreachable!() };
                if spins == 2.1 {
                    value(i, j, a, b)
                } else {
                    value(i, j, a, b) - value(j, i, a, b) - value(i, j, b, a) + value(j, i, b, a)
                }
            })
        });
        (singles, doubles)
    }
}
