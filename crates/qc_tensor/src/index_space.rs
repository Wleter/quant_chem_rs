//! Values of a tensor index, grouped by symmetry.

use std::collections::BTreeMap;

use qc_symmetry::Irrep;

/// The values of an index of a [`BlockTensor`](crate::BlockTensor), such as the occupied orbitals,
/// grouped by their irreps.
///
/// The irreps are in ascending order, except in an [inverse](Self::inverse) space, each with the
/// number of its values. Irreps without values are left out.
///
/// # Examples
///
/// ```
/// use qc_symmetry::SymmetryLabel;
/// use qc_tensor::IndexSpace;
///
/// // The occupied orbitals of water in its plane, in the order of their energies.
/// let irreps = ["a′", "a′", "a′", "a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
/// let occupied = IndexSpace::from_irreps(&irreps);
/// assert_eq!(occupied.blocks(), [(irreps[0], 4), (irreps[4], 1)]);
/// assert_eq!(occupied.dim(), 5);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexSpace {
    blocks: Vec<(Irrep, usize)>,
}

impl IndexSpace {
    /// Returns the space of an index whose values have the given irreps, in any order.
    ///
    /// Among the values of one irrep the order is kept, so the `n`-th value of an irrep is the one
    /// with its `n`-th occurrence in `irreps`.
    pub fn from_irreps(irreps: &[Irrep]) -> Self {
        let mut counts = BTreeMap::new();
        for &irrep in irreps {
            *counts.entry(irrep).or_insert(0) += 1;
        }
        Self {
            blocks: counts.into_iter().collect(),
        }
    }

    /// Returns the irreps with the numbers of their values, in the order in which the blocks of a
    /// tensor are stored.
    pub fn blocks(&self) -> &[(Irrep, usize)] {
        &self.blocks
    }

    /// Returns the number of values of all irreps.
    pub fn dim(&self) -> usize {
        self.blocks.iter().map(|&(_, dim)| dim).sum()
    }

    /// Returns the space of the complex conjugate functions, in the same order.
    ///
    /// For real functions it is `self`. For complex ones, a value has the same position as its
    /// conjugate in `self`. If an index has both `m` and `−m`, the two spaces have the same irreps
    /// in different orders. An index that is summed over belongs to a function in one tensor and to
    /// its conjugate in the other one.
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self {
            blocks: self.blocks.iter().map(|&(irrep, dim)| (irrep.inverse(), dim)).collect(),
        }
    }

    /// Returns whether the irreps with their numbers of values are those of `other`, or their
    /// inverses if `inverted`, in the same order.
    pub(crate) fn has_same_order(&self, other: &Self, inverted: bool) -> bool {
        let others = other.blocks.iter().map(|&(irrep, dim)| (invert_if(inverted, irrep), dim));
        self.blocks.iter().copied().eq(others)
    }

    /// Returns whether the irreps with their numbers of values are those of `other`, or their
    /// inverses if `inverted`, in any order.
    pub(crate) fn has_same_irreps(&self, other: &Self, inverted: bool) -> bool {
        self.blocks.len() == other.blocks.len()
            && self.blocks.iter().all(|&(irrep, dim)| {
                let position = other.position(invert_if(inverted, irrep));
                position.is_some_and(|position| other.blocks[position].1 == dim)
            })
    }

    /// Returns the position of `irrep` in [`blocks`](Self::blocks).
    pub(crate) fn position(&self, irrep: Irrep) -> Option<usize> {
        self.blocks.iter().position(|&(other, _)| other == irrep)
    }
}

/// Returns the inverse of `irrep` if `inverted`, otherwise `irrep`.
pub(crate) fn invert_if(inverted: bool, irrep: Irrep) -> Irrep {
    if inverted { irrep.inverse() } else { irrep }
}
