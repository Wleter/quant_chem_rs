//! Densities and matrices over symmetry-adapted functions, for the builders that use integrals over
//! them.
//!
//! The symmetry-adapted functions are `φ̃_p = Σ_μ U_μp φ_μ`. A density `D = U D̃ Uᵀ` over the basis
//! functions is `D̃ = U⁻¹ D U⁻ᵀ` over the adapted ones. The matrices of an operator obey
//! `J̃ = Uᵀ J U`, so `J = U⁻ᵀ J̃ U⁻¹`. The inverse matters for Cartesian shells, where `U` is not
//! orthogonal. It combines only the functions of a shell and its image, so the transformations take
//! about `N²` operations.

use std::ops::Range;

use qc_integral::PairBlock;
use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_symmetry::{
    Irrep,
    SymmetryAdaptedBasis,
};

use crate::symmetric::symmetrised;

/// The elements of a density between two irreps count as zero if all are below this times its
/// largest element.
///
/// For a density with the symmetry of the molecule these elements are only rounding errors of the
/// products it was computed by, up to about 2 `f64::EPSILON` of the largest element in the
/// iterations and stability analyses of small molecules. If they are larger, the integrals are
/// contracted with them, which costs only time. Leaving them out changes an element of `J` or `K`
/// by at most the sum of the absolute integrals times the bound: below 1e-13 of the largest density
/// element for He–H2 in aug-cc-pVTZ, where these sums are up to 32 Eₕ.
///
/// Between functions with the angular momenta `m` and `−m` about an axis, the elements are the
/// differences between two blocks of the density over real functions, whose orbitals come from
/// separate diagonalisations. They reach about 40 `f64::EPSILON` in the iterations for N2 and O2,
/// so some of them are contracted.
const NEGLIGIBLE: f64 = 8.0 * f64::EPSILON;

/// The symmetry-adapted functions in the order in which integrals over them are stored: sorted by
/// irrep.
#[derive(Debug)]
pub(crate) struct AdaptedFunctions {
    /// For each function its row of `U⁻¹`.
    rows: Vec<SparseVector>,
    /// The columns of `U⁻¹`, whose elements are in the order of the functions.
    columns: Vec<SparseVector>,
    /// The functions of each irrep.
    pub(crate) irreps: Vec<Range<usize>>,
}

/// The indices and values of the elements of a vector that are not zero.
type SparseVector = Vec<(usize, f64)>;

impl AdaptedFunctions {
    /// `irreps` has the functions of `adapted` for each irrep in the order of the storage, as
    /// [`EriBlocks::irreps`](qc_integral::EriBlocks::irreps).
    pub(crate) fn new(adapted: &SymmetryAdaptedBasis<'_>, irreps: &[(Irrep, Vec<usize>)]) -> Self {
        let mut n = 0;
        let ranges = irreps.iter().map(|(_, functions)| {
            let start = n;
            n += functions.len();
            start..n
        });
        let ranges = ranges.collect();
        let order: Vec<usize> = irreps.iter().flat_map(|(_, functions)| functions).copied().collect();
        let inverse = adapted.inverse_transform();
        let inverse = Matrix::from_fn(n, n, |p, mu| inverse[(order[p], mu)]);
        Self {
            rows: sparse_columns(inverse.transpose()),
            columns: sparse_columns(inverse.as_ref()),
            irreps: ranges,
        }
    }

    /// Returns the pairs of functions in `blocks`, in their order in the storage.
    pub(crate) fn pairs(&self, blocks: &[PairBlock]) -> Vec<(usize, usize)> {
        let pairs = blocks.iter().flat_map(|block| {
            let (p_functions, q_functions) = (self.irreps[block.p].clone(), self.irreps[block.q].clone());
            let same = block.p == block.q;
            p_functions.flat_map(move |p| {
                let q_end = if same { p + 1 } else { q_functions.end };
                (q_functions.start..q_end).map(move |q| (p, q))
            })
        });
        pairs.collect()
    }

    /// Returns the symmetric matrix `density` over the basis functions as one over these functions.
    ///
    /// # Panics
    ///
    /// Panics if `density` is not a symmetric matrix over the basis functions.
    pub(crate) fn density(&self, density: MatrixRef<'_>) -> BlockDensity {
        let density = self.transformed_density(density);
        let largest = density.max_abs();
        BlockDensity::new(density, &self.irreps, largest)
    }

    /// As [`density`](Self::density), without looking for irreps that are not connected.
    pub(crate) fn transformed_density(&self, density: MatrixRef<'_>) -> Matrix {
        transformed(&symmetrised(density, self.rows.len()), &self.rows)
    }

    /// Returns the symmetric matrix `adapted` of an operator over these functions as one over the
    /// basis functions.
    pub(crate) fn matrix(&self, adapted: &Matrix) -> Matrix {
        transformed(adapted, &self.columns)
    }
}

/// A density over the functions of the storage.
pub(crate) struct BlockDensity {
    /// The density, with exact zeros between irreps that it doesn't connect.
    pub(crate) matrix: Matrix,
    /// Whether the elements between functions of two irreps differ from zero.
    pub(crate) connects: Vec<Vec<bool>>,
}

impl BlockDensity {
    /// Sets the elements of the `matrix`, which is symmetric or antisymmetric, between two of the
    /// `irreps` to zero if they are [`NEGLIGIBLE`] compared with `largest`, the largest element of
    /// the whole density that the matrix is a part of.
    pub(crate) fn new(mut matrix: Matrix, irreps: &[Range<usize>], largest: f64) -> Self {
        let n = matrix.nrows();
        // An infinite element has to reach the result, so then nothing but zeros is negligible.
        let negligible = if largest.is_finite() { NEGLIGIBLE * largest } else { 0.0 };
        let connects = irreps.iter().map(|columns| {
            let connects = irreps.iter().map(|rows| {
                let is_zero = columns.clone().all(|j| {
                    let elements = &matrix.as_slice()[j * n..][rows.clone()];
                    // False for NaN, which has to reach the result.
                    elements.iter().all(|x| x.abs() <= negligible)
                });
                if is_zero {
                    for j in columns.clone() {
                        matrix.as_mut_slice()[j * n..][rows.clone()].fill(0.0);
                    }
                }
                !is_zero
            });
            connects.collect()
        });
        Self {
            connects: connects.collect(),
            matrix,
        }
    }
}

/// Returns the elements of each column of `matrix` that are not zero.
fn sparse_columns(matrix: MatrixRef<'_>) -> Vec<SparseVector> {
    let columns = (0..matrix.ncols()).map(|j| {
        let elements = (0..matrix.nrows()).map(|i| (i, matrix[(i, j)]));
        elements.filter(|&(_, x)| x != 0.0).collect()
    });
    columns.collect()
}

/// Returns `Vᵀ S V` for the symmetric matrix `symmetric` = `S` and the columns of `V`.
fn transformed(symmetric: &Matrix, columns: &[SparseVector]) -> Matrix {
    let (n, n_columns) = (symmetric.nrows(), columns.len());
    let mut result = Matrix::zeros(n_columns, n_columns);
    let elements = result.as_mut_slice();
    // The column q of S V.
    let mut product = vec![0.0; n];
    for (q, column) in columns.iter().enumerate() {
        product.fill(0.0);
        for &(k, factor) in column {
            for (sum, x) in product.iter_mut().zip(&symmetric.as_slice()[k * n..][..n]) {
                *sum += factor * x;
            }
        }
        for (p, column) in columns[..=q].iter().enumerate() {
            let element = column.iter().map(|&(k, factor)| factor * product[k]).sum();
            elements[p + q * n_columns] = element;
            elements[q + p * n_columns] = element;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_negligible_elements() {
        // Functions 0, 1 and 2, 3 of two irreps.
        let irreps = [0..2, 2..4];
        let density = |between: f64| {
            Matrix::from_fn(4, 4, |i, j| match (i / 2, j / 2) {
                (0, 0) => -3.0,
                (1, 1) => 1e-5,
                _ => between,
            })
        };
        // A rounding error of the largest element is dropped, a slightly larger one is not, and
        // neither are NaN and small elements of another irrep.
        let rounding = 3.0 * f64::EPSILON;
        for (between, connects) in [
            (rounding, false),
            (-rounding, false),
            (20.0 * rounding, true),
            (f64::NAN, true),
        ] {
            let blocks = BlockDensity::new(density(between), &irreps, 3.0);
            assert_eq!(blocks.connects, [[true, connects], [connects, true]], "{between:e}");
            if !connects {
                assert_eq!(blocks.matrix, density(0.0), "{between:e}");
            }
        }
        let zero = BlockDensity::new(Matrix::zeros(4, 4), &irreps, 0.0);
        assert_eq!(zero.connects, [[false; 2]; 2]);
    }
}
