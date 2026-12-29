//! What the CCSD equations over spatial orbitals have in common: the integrals, and sums of
//! products whose indices are named by letters.
//!
//! Integrals are in chemists' notation, `(pq|rs)`.

use std::ops::Range;

use qc_matrix::Matrix;
use qc_orbital_integrals::{
    EriSource,
    HalfTransformed,
    OrbitalIntegrals,
};
use qc_tensor::{
    Labelled,
    LabelledMut,
    Tensor4,
    add_contraction,
    add_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::ladder::Ladder;
use crate::spin_tensor::Space;

/// What the memory of the tensors is used for, in errors.
pub(crate) const PURPOSE: &str = "coupled-cluster tensors";

/// The integrals `(pq|rs)` over spatial orbitals, named by the kinds of `p`, `q`, `r` and `s`: `o`
/// for occupied, `v` for empty (virtual) ones.
///
/// The orders are those in which the equations need them. The largest ones are stored in two
/// orders, because a reordered copy in every iteration would need the same memory.
#[derive(Debug)]
pub(crate) struct SpatialIntegrals {
    /// `(kc|ij)` in the order `kcij`.
    pub(crate) ovoo: Tensor4,
    /// `(ki|lj)` in the order `kilj`.
    pub(crate) oooo: Tensor4,
    /// `(ac|ki)` in the order `acki`.
    pub(crate) vvoo: Tensor4,
    /// `(kc|ld)` in the order `kcld`.
    pub(crate) ovov: Tensor4,
    /// `(kd|lc)` in the order `kcld`.
    pub(crate) ovov_exchanged: Tensor4,
    /// `(bd|kc)` in the order `bdkc`, for sums over one of the empty orbitals or over `kc`.
    pub(crate) vvov: Tensor4,
    /// `(bd|kc)` in the order `cdkb`, for sums over `cd` or `cdk`.
    pub(crate) vvov_exchanged: Tensor4,
    /// `(ac|bd)`
    pub(crate) vvvv: Ladder,
}

impl SpatialIntegrals {
    /// Computes the integrals over the occupied orbitals `o` and the empty orbitals `v` from the
    /// integrals `eri` over the basis functions. Integrals given by vectors are assembled
    /// completely.
    pub(crate) fn new(eri: EriSource<'_>, o: &Matrix, v: &Matrix, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let (n_occupied, n_empty) = (o.ncols(), v.ncols());
        // The largest first, because the transformation needs scratch space beside them.
        let vvvv = Ladder::new(eri, v, budget)?;

        // All others have a pair of an occupied orbital and any other one.
        let all = Matrix::from_column_major(o.nrows(), n_occupied + n_empty, [o.as_slice(), v.as_slice()].concat());
        let half = HalfTransformed::new(eri, [o, &all], budget)?;
        let oo = 0..n_occupied * n_occupied;
        let ov = oo.end..n_occupied * (n_occupied + n_empty);
        let integrals = |labels: &str, bra: &OrbitalIntegrals<'_>, ket: &Range<usize>| {
            let mut tensor = Tensor4::zeros(dims(labels, n_occupied, n_empty), budget, PURPOSE)?;
            bra.compute(ket.clone(), tensor.as_mut_slice());
            Ok::<_, MemoryError>(tensor)
        };
        let bra = half.with_bra([v, v], budget)?;
        let vvov = integrals("bdkc", &bra, &ov)?;
        let mut vvov_exchanged = Tensor4::zeros(dims("cdkb", n_occupied, n_empty), budget, PURPOSE)?;
        add_permuted(vvov_exchanged.labelled_mut("cdkb"), 1.0, vvov.labelled("bdkc"));
        let vvoo = integrals("acki", &bra, &oo)?;
        let bra = half.with_bra([o, v], budget)?;
        let ovov = integrals("kcld", &bra, &ov)?;
        let ovoo = integrals("kcij", &bra, &oo)?;
        let oooo = integrals("kilj", &half.with_bra([o, o], budget)?, &oo)?;
        let mut ovov_exchanged = Tensor4::zeros(ovov.dims(), budget, PURPOSE)?;
        add_permuted(ovov_exchanged.labelled_mut("kcld"), 1.0, ovov.labelled("kdlc"));
        Ok(Self {
            ovoo,
            oooo,
            vvoo,
            ovov,
            ovov_exchanged,
            vvov,
            vvov_exchanged,
            vvvv,
        })
    }
}

/// Returns the dimensions of a tensor whose indices run over the orbitals for which `labels` stand.
fn dims<const N: usize>(labels: &str, n_occupied: usize, n_empty: usize) -> [usize; N] {
    let dims: Vec<usize> = labels
        .chars()
        .map(|label| match Space::of(label) {
            Space::Occupied => n_occupied,
            Space::Empty => n_empty,
        })
        .collect();
    dims.try_into().expect("one letter for each index")
}

/// Equations whose indices run over one set of occupied and one of empty spatial orbitals.
pub(crate) trait SpatialEquations {
    /// Returns the numbers of occupied and of empty orbitals.
    fn n_orbitals(&self) -> [usize; 2];

    /// Returns the budget from which tensors are reserved.
    fn budget(&self) -> &MemoryBudget;

    /// Returns the dimensions of a tensor over the orbitals for which `labels` stand (see
    /// [`Space::of`]).
    fn dims<const N: usize>(&self, labels: &str) -> [usize; N] {
        let [n_occupied, n_empty] = self.n_orbitals();
        dims(labels, n_occupied, n_empty)
    }

    /// Returns a matrix of zeros over the orbitals for which `labels` stand (see [`Space::of`]).
    fn matrix(&self, labels: &str) -> Matrix {
        let [rows, columns] = self.dims(labels);
        Matrix::zeros(rows, columns)
    }

    /// Returns a tensor of zeros over the orbitals for which `labels` stand (see [`Space::of`]).
    fn tensor(&self, labels: &str) -> Result<Tensor4, MemoryError> {
        Tensor4::zeros(self.dims(labels), self.budget(), PURPOSE)
    }

    /// Adds `factor · Σ a · b` to `target`, summed over the indices that `a` and `b` share. Each
    /// tensor is given with the names of its indices.
    fn add(
        &self,
        (target, labels): (&mut impl Tensor, &str),
        factor: f64,
        (a, a_labels): (&impl Tensor, &str),
        (b, b_labels): (&impl Tensor, &str),
    ) -> Result<(), MemoryError> {
        add_contraction(
            target.named_mut(labels),
            factor,
            a.named(a_labels),
            b.named(b_labels),
            self.budget(),
        )
    }
}

/// Subtracts `Σ_k Y_kbkc` from the element `bc` of `target`, for `y` in the order `iakc`.
pub(crate) fn subtract_trace(target: &mut Matrix, y: &Tensor4) {
    let [n_occupied, n_empty, ..] = y.dims();
    for c in 0..n_empty {
        for k in 0..n_occupied {
            for b in 0..n_empty {
                target[(b, c)] -= y[[k, b, k, c]];
            }
        }
    }
}

/// A matrix or a tensor whose indices can be named by letters.
pub(crate) trait Tensor {
    fn named(&self, labels: &str) -> Labelled<'_>;
    fn named_mut(&mut self, labels: &str) -> LabelledMut<'_>;
}

impl Tensor for Matrix {
    fn named(&self, labels: &str) -> Labelled<'_> {
        Labelled::from_matrix(self, labels)
    }

    fn named_mut(&mut self, labels: &str) -> LabelledMut<'_> {
        LabelledMut::from_matrix(self, labels)
    }
}

impl Tensor for Tensor4 {
    fn named(&self, labels: &str) -> Labelled<'_> {
        self.labelled(labels)
    }

    fn named_mut(&mut self, labels: &str) -> LabelledMut<'_> {
        self.labelled_mut(labels)
    }
}
