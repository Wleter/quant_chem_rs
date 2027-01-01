//! The electron-repulsion integrals over symmetry-adapted functions, in blocks.

use qc_parallel::{
    SharedSums,
    Threads,
};
use qc_shell::function_offsets;
use qc_symmetry::{
    Irrep,
    SymmetryAdaptedBasis,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::eri_tensor::{
    PRIMITIVE_THRESHOLD_FACTOR,
    symmetric_index,
    triangle_len,
};
use crate::screened_pairs::ScreenedPairs;
use crate::symmetry_pairs::{
    FunctionKind,
    FunctionPairs,
    PairBlock,
    PairImages,
    PairMap,
    PairSet,
    adapted_groups,
};

/// The electron-repulsion integrals `(pq|rs)` (chemists' notation) over the functions of a
/// [`SymmetryAdaptedBasis`], without those that vanish by symmetry.
///
/// An integral vanishes unless the product of the [`Irrep`]s of all four functions is
/// [`Irrep::IDENTITY`]. The functions can be of two kinds.
///
/// # Real functions
///
/// [`compute`](Self::compute) gives the integrals over the adapted functions themselves. They are
/// real, so the product of the irreps of `p` and `q` has to be that of `r` and `s`. With `n` irreps
/// of similar size, `1/n` of the integrals of an [`EriTensor`](crate::EriTensor) is left: a half for
/// a planar molecule, a quarter for a linear one, and an eighth with an inversion centre.
///
/// # Functions with a definite angular momentum
///
/// For linear molecules, [`compute_axial`](Self::compute_axial) combines the adapted functions `c`
/// and `s`, which go as `cos(mφ)` and `sin(mφ)` with the azimuth `φ` about the axis, into
///
/// `χ_m = (c + i s)/√2` and `χ_−m = (c − i s)/√2`,
///
/// which go as `exp(±imφ)`. In all indices `χ_m` has the place of `c` and `χ_−m` that of `s`, see
/// [`SymmetryLabel::axial_irrep`](qc_symmetry::SymmetryLabel::axial_irrep). Functions with `m = 0`
/// stay as they are. The integrals are without complex conjugation,
///
/// `(pq|rs) = ∫∫ χ_p(r₁) χ_q(r₁) χ_r(r₂) χ_s(r₂) / r₁₂ dr₁ dr₂`.
///
/// They are real, and all exchanges of indices that hold for real functions hold for them too. They
/// vanish unless the `m` of the four functions add up to zero, and don't change if all functions
/// are replaced by their conjugates, with `−m`. So fewer integrals are left than for real
/// functions: about half as many for diatomic molecules in basis sets with d or f functions.
///
/// # Order of the elements
///
/// The functions are sorted by their irreps, keeping the order of the adapted basis within an irrep
/// (see [`IndexSpace::from_irreps`](qc_tensor::IndexSpace::from_irreps)). Only pairs `pq` with
/// `p ≥ q` in this order are stored, sorted by the product of their irreps, then by the irrep of
/// `p`. Those with the same irreps of `p` and `q` follow each other with `q` running fastest, up to
/// `p` if both irreps are the same.
///
/// The integrals between the pairs with the same product are the lower triangle of a symmetric
/// matrix, one row after the other. The triangles of the products follow each other in
/// [`as_slice`](Self::as_slice). With a single irrep this is the order of an
/// [`EriTensor`](crate::EriTensor).
///
/// For functions with a definite angular momentum there are two differences:
///
/// - The element of the pairs `pq` and `rs` is the integral `(pq|r̄s̄)` with the conjugates of `r`
///   and `s`, which doesn't vanish if both products of irreps are the same. For real functions this
///   is `(pq|rs)`.
/// - Only pairs whose `m` add up to `M ≥ 0` are stored. Those with `M < 0` are the conjugates of
///   pairs with `M > 0`, and have the same integrals.
///
/// # Screening
///
/// As in an [`EriTensor`](crate::EriTensor), shell quartets with a Schwarz bound below the threshold
/// `τ` are left out. With an inversion centre an element is a sum over the functions on equivalent
/// atoms, and with a definite angular momentum also over `c` and `s`, so its error can be a few
/// times `τ`.
///
/// # Memory
///
/// The elements are reserved from a [`MemoryBudget`] and held for the lifetime of the tensor. The
/// type is deliberately not `Clone`: a copy would double the memory outside the budget.
#[derive(Debug)]
pub struct EriBlocks<'a> {
    adapted: &'a SymmetryAdaptedBasis<'a>,
    pairs: FunctionPairs,
    /// The position of the first element for each product of irreps.
    starts: Vec<usize>,
    values: Vec<f64>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

impl<'a> EriBlocks<'a> {
    /// Computes the integrals over the real functions of `adapted`, leaving out shell quartets
    /// whose Schwarz bound is below `screening_threshold` (see [Screening](#screening)).
    ///
    /// A threshold of 0 computes every quartet with all primitives, and
    /// [`EriTensor::DEFAULT_SCREENING_THRESHOLD`](crate::EriTensor::DEFAULT_SCREENING_THRESHOLD) is a good value otherwise. The memory is reserved
    /// from `budget` before any integral is computed.
    ///
    /// # Method
    ///
    /// The kernel computes the integrals directly over the
    /// [functions of the shells](SymmetryAdaptedBasis::shell_functions) with definite irreps except
    /// for the inversion. They are added to all adapted functions that contain them, so there is no
    /// transformation of the finished integrals and no intermediate storage.
    ///
    /// The inversion maps a shell quartet onto one with the same contributions to all integrals
    /// that don't vanish. Only one of the two is computed and counted twice, which saves up to half
    /// of the quartets. The other symmetry operations map every shell onto itself, so they save
    /// none.
    ///
    /// The `threads` share the shell quartets. The result is the same for any number of them.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the elements don't fit in `budget` or can't be allocated.
    ///
    /// # Panics
    ///
    /// Panics if `screening_threshold` is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::{
    ///     EriBlocks,
    ///     EriTensor,
    /// };
    /// use qc_parallel::Threads;
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_symmetry::{
    ///     PlanarSymmetry,
    ///     Symmetry,
    ///     SymmetryAdaptedBasis,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// // A p shell in the plane z = 0: two functions are even (a′), and one is odd (a″).
    /// let p = Shell::new([0.0; 3], 1, ShellKind::Spherical, vec![0.8], vec![1.0])?;
    /// let basis = AoBasis::new(vec![p]);
    /// let plane = PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]);
    /// let adapted = SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis);
    /// let budget = MemoryBudget::unlimited();
    /// let eri = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial())?;
    ///
    /// // Three pairs a′a′ and one a″a″ are even, two pairs are odd: 4 · 5 / 2 + 2 · 3 / 2 elements.
    /// assert_eq!(eri.as_slice().len(), 13);
    /// let plain = EriTensor::compute(&basis, 0.0, &budget)?;
    /// assert!((eri.get(2, 2, 2, 2) - plain.get(2, 2, 2, 2)).abs() < 1e-14);
    /// assert_eq!(eri.get(0, 0, 0, 2), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compute(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        screening_threshold: f64,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        Self::compute_over(FunctionKind::Real, adapted, screening_threshold, budget, threads)
    }

    /// Computes the integrals over [functions with a definite angular
    /// momentum](#functions-with-a-definite-angular-momentum) about the axis of a linear molecule.
    ///
    /// Without a linear symmetry, the result is that of [`compute`](Self::compute). The threshold,
    /// the memory and the threads are also as described there.
    ///
    /// # Method
    ///
    /// The kernel computes the same integrals over real functions as in
    /// [`compute`](Self::compute). A product of two functions `χ` whose `m` add up to `M` goes as
    /// `exp(iMφ)`. Its real and its imaginary part have the same Coulomb integrals, so only the
    /// products of shell functions in the real part are needed.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the elements don't fit in `budget` or can't be allocated.
    ///
    /// # Panics
    ///
    /// Panics if `screening_threshold` is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_basis::test_utils::molecule;
    /// use qc_integral::EriBlocks;
    /// use qc_parallel::Threads;
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_symmetry::{
    ///     Symmetry,
    ///     SymmetryAdaptedBasis,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// // An atom is linear about the z axis. The adapted functions of a p shell are σu, πux and πuy,
    /// // whose places have the functions with m = 0, 1 and −1.
    /// let p = Shell::new([0.0; 3], 1, ShellKind::Spherical, vec![0.8], vec![1.0])?;
    /// let basis = AoBasis::new(vec![p]);
    /// let symmetry = Symmetry::detect(&molecule(&[("He", [0.0; 3])], 0, 1), &basis);
    /// let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    /// let budget = MemoryBudget::unlimited();
    /// let real = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial())?;
    /// let axial = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial())?;
    ///
    /// // χ₁ χ₋₁ = (x² + y²)/2
    /// let expected = (real.get(1, 1, 1, 1) + real.get(1, 1, 2, 2)) / 2.0;
    /// assert!((axial.get(1, 2, 1, 2) - expected).abs() < 1e-14);
    /// // The angular momenta add up to 4.
    /// assert_eq!(axial.get(1, 1, 1, 1), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compute_axial(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        screening_threshold: f64,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        Self::compute_over(FunctionKind::Axial, adapted, screening_threshold, budget, threads)
    }

    fn compute_over(
        kind: FunctionKind,
        adapted: &'a SymmetryAdaptedBasis<'a>,
        screening_threshold: f64,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        assert!(
            screening_threshold.is_finite() && screening_threshold >= 0.0,
            "the screening threshold must be finite and non-negative, got {screening_threshold}"
        );
        let pairs = FunctionPairs::new(adapted, kind);
        let starts = function_offsets(pairs.n_pairs.iter().map(|&n| triangle_len(n)));
        let len = pairs.n_pairs.iter().map(|&n| triangle_len(n)).sum();
        let (mut values, reservation) = budget.filled_vec(len, 0.0, "electron-repulsion tensor")?;

        let primitive_threshold = PRIMITIVE_THRESHOLD_FACTOR * screening_threshold;
        let screened = ScreenedPairs::from_groups(&adapted_groups(adapted), primitive_threshold, threads);
        let maps = threads.map(screened.pairs(), |pair| PairMap::new(pair, adapted, &pairs));
        let images = PairImages::new(screened.pairs(), adapted);
        let sets = PairSet::split(screened.pairs(), &maps, adapted, &pairs);
        // The pairs of functions of a set are in no other one, so the integrals between two sets
        // are elements that no other two sets contribute to. An item of the work is a set with
        // itself and all earlier ones. The last items take the longest, so they come first.
        let sums = SharedSums::new(&mut values);
        threads.map_with(&mut screened.kernels(threads), (0..sets.len()).rev(), |kernel, index| {
            let (set, earlier) = sets[..=index].split_last().expect("the set itself is one of them");
            let mut add = |quartet| {
                let count = images.quartet_count(quartet);
                if count > 0 && !screened.is_negligible(quartet, screening_threshold) {
                    let ([bra, ket], block) = screened.integrals(kernel, quartet);
                    add_block(sums, &starts, block, [&maps[bra], &maps[ket]], bra == ket, count as f64);
                }
            };
            for (n, &first) in set.members.iter().enumerate() {
                let others = earlier.iter().flat_map(|other| &other.members);
                others.chain(&set.members[..=n]).for_each(|&second| add([first, second]));
            }
        });
        Ok(Self {
            adapted,
            pairs,
            starts,
            values,
            _reservation: reservation,
        })
    }

    /// Returns the adapted functions that the indices refer to. For functions with a definite
    /// angular momentum, `χ_m` and `χ_−m` have the indices of the functions `c` and `s` they are
    /// made of.
    pub fn adapted_basis(&self) -> &'a SymmetryAdaptedBasis<'a> {
        self.adapted
    }

    /// Returns whether all functions are real, so that the integrals are over the adapted functions
    /// themselves.
    ///
    /// This is so for [`compute`](Self::compute), and for [`compute_axial`](Self::compute_axial) if
    /// no function has an angular momentum about an axis of the molecule.
    pub fn has_real_functions(&self) -> bool {
        self.pairs.has_real_functions()
    }

    /// Returns `(pq|rs)`, without complex conjugation, for any order of the indices, 0 if it
    /// vanishes by symmetry.
    ///
    /// The indices are those of the adapted functions, the columns of
    /// [`SymmetryAdaptedBasis::transform`].
    ///
    /// # Panics
    ///
    /// Panics if an index is not below the number of functions.
    pub fn get(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let position = |p, q| self.pairs.position(p, q);
        let conjugate = |p| self.pairs.conjugate(p);
        // An element is stored for a pair and the conjugate of the other one. The conjugate of all
        // four functions has the same integral.
        let (bra, ket) = match position(p, q) {
            Some(bra) => (Some(bra), position(conjugate(r), conjugate(s))),
            None => (position(conjugate(p), conjugate(q)), position(r, s)),
        };
        match (bra, ket) {
            (Some(bra), Some(ket)) if bra.product == ket.product => {
                self.values[self.starts[bra.product] + symmetric_index(bra.index, ket.index)]
            }
            _ => 0.0,
        }
    }

    /// Returns the stored elements (see [Order of the elements](#order-of-the-elements)).
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Returns the irreps of the functions in the order of the storage, each with the indices of
    /// its functions in this order.
    pub fn irreps(&self) -> &[(Irrep, Vec<usize>)] {
        &self.pairs.irreps
    }

    /// Returns the triangles of integrals between the pairs with the same product of irreps, in the
    /// order of the storage.
    pub fn triangles(&self) -> impl Iterator<Item = EriTriangle<'_>> {
        let pairs = self.pairs.blocks.iter().zip(&self.pairs.n_pairs);
        pairs.zip(&self.starts).map(|((blocks, &n_pairs), &start)| EriTriangle {
            pair_blocks: blocks,
            n_pairs,
            values: &self.values[start..][..triangle_len(n_pairs)],
        })
    }
}

/// The integrals of an [`EriBlocks`] between all pairs whose irreps have the same product, see
/// [`EriBlocks::triangles`].
///
/// The element of the pairs `pq` and `rs` is `(pq|r̄s̄)` with the complex conjugates of `r` and `s`,
/// so `(pq|rs)` for real functions.
#[derive(Clone, Copy, Debug)]
pub struct EriTriangle<'a> {
    /// The pairs, grouped by the irreps of their functions, in ascending [`start`](PairBlock::start)
    /// without gaps.
    pub pair_blocks: &'a [PairBlock],
    /// The number of pairs.
    pub n_pairs: usize,
    /// The elements with `pq ≥ rs`: row `pq` has `pq + 1` of them and begins at `pq(pq + 1)/2`.
    pub values: &'a [f64],
}

/// Adds the integrals between two pairs of shell groups, `count` times, to the elements that
/// contain them.
///
/// `block` has a row for each product of functions of the first pair and a column for each one of
/// the second. It also stands for the integrals with the two pairs exchanged, unless they are the
/// `same_pair`: then these are in the block, and each element is only counted in its own order.
fn add_block(sums: SharedSums<'_>, starts: &[usize], block: &[f64], [bra, ket]: [&PairMap; 2], same_pair: bool, count: f64) {
    for ((bra_entries, ket_entries), &start) in bra.entries.iter().zip(&ket.entries).zip(starts) {
        for bra_entry in bra_entries {
            let row = &block[bra_entry.source * ket.n_functions..][..ket.n_functions];
            let bra_factor = count * bra_entry.factor;
            for ket_entry in ket_entries {
                let value = bra_factor * ket_entry.factor * row[ket_entry.source];
                let (pq, rs) = (bra_entry.target, ket_entry.target);
                if same_pair {
                    if pq >= rs {
                        sums.add(start + symmetric_index(pq, rs), value);
                    }
                } else {
                    let value = if pq == rs { 2.0 * value } else { value };
                    sums.add(start + symmetric_index(pq, rs), value);
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::num::NonZeroUsize;

    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_matrix::Matrix;
    use qc_shell::{
        AoBasis,
        ShellKind,
    };
    use qc_symmetry::{
        Component,
        LinearLabel,
        Symmetry,
        SymmetryLabel,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::EriTensor;
    use crate::test_utils::{
        CO_TILTED,
        CO2,
        H2O,
        HNO_TILTED,
        INTERLEAVED,
        N2,
        N2_TILTED,
        interleaved_basis,
    };

    pub(crate) const KINDS: [FunctionKind; 2] = [FunctionKind::Real, FunctionKind::Axial];

    /// Returns the label of each function of `adapted`.
    fn labels(adapted: &SymmetryAdaptedBasis<'_>) -> Vec<SymmetryLabel> {
        let blocks = adapted.blocks().iter();
        blocks.flat_map(|block| block.functions().map(|_| block.label())).collect()
    }

    /// Returns the irrep of each function of `kind` over `adapted`.
    fn irreps(adapted: &SymmetryAdaptedBasis<'_>, kind: FunctionKind) -> Vec<Irrep> {
        let irrep = match kind {
            FunctionKind::Real => SymmetryLabel::irrep,
            FunctionKind::Axial => SymmetryLabel::axial_irrep,
        };
        labels(adapted).into_iter().map(irrep).collect()
    }

    /// Returns the real and the imaginary part of the coefficients of the functions
    /// `χ_±m = (c ± i s)/√2` in the adapted functions.
    pub(crate) fn axial_transform(adapted: &SymmetryAdaptedBasis<'_>) -> [Matrix; 2] {
        let labels = labels(adapted);
        let n = labels.len();
        let [mut re, mut im] = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
        let half = 0.5_f64.sqrt();
        for (c, &label) in labels.iter().enumerate() {
            match label {
                SymmetryLabel::Linear(LinearLabel {
                    component: Some(Component::Y),
                    ..
                }) => {}
                SymmetryLabel::Linear(
                    pair @ LinearLabel {
                        component: Some(Component::X),
                        ..
                    },
                ) => {
                    // The function with the same index among those with the label of s.
                    let s_label = SymmetryLabel::Linear(LinearLabel {
                        component: Some(Component::Y),
                        ..pair
                    });
                    let first = |label| labels.iter().position(|&other| other == label).unwrap();
                    let s = first(s_label) + c - first(label);
                    for (chi, sign) in [(c, 1.0), (s, -1.0)] {
                        re[(c, chi)] = half;
                        im[(s, chi)] = sign * half;
                    }
                }
                _ => re[(c, c)] = 1.0,
            }
        }
        [re, im]
    }

    /// Returns `Σ_i U_ip T_ijkl` for a tensor with the first index running fastest, with `p` as the
    /// last index.
    fn transform_first_index(values: &[f64], u: &Matrix) -> Vec<f64> {
        let n = u.nrows();
        let matrix = Matrix::from_column_major(n, n.pow(3), values.to_vec());
        (matrix.transpose() * u).as_slice().to_vec()
    }

    /// Returns the real and the imaginary part of the integrals over the functions `χ`, without
    /// conjugation, from those over the adapted functions.
    fn axial_integrals(real: &[f64], [u_re, u_im]: &[Matrix; 2]) -> [Vec<f64>; 2] {
        let mut re = real.to_vec();
        let mut im = vec![0.0; re.len()];
        let combine = |a: Vec<f64>, b: Vec<f64>, sign: f64| a.iter().zip(&b).map(|(a, b)| a + sign * b).collect();
        for _ in 0..4 {
            let product = transform_first_index;
            (re, im) = (
                combine(product(&re, u_re), product(&im, u_im), -1.0),
                combine(product(&re, u_im), product(&im, u_re), 1.0),
            );
        }
        [re, im]
    }

    /// Returns `Σ_ijkl U_ip U_jq U_kr U_ls (ij|kl)` for all indices, the first one running fastest,
    /// from the integrals over basis functions.
    fn transformed(eri: &EriTensor<'_>, u: &Matrix) -> Vec<f64> {
        let n = eri.n_functions();
        let indices = |mut position: usize| {
            [(); 4].map(|()| {
                let index = position % n;
                position /= n;
                index
            })
        };
        let mut values: Vec<f64> = (0..n.pow(4))
            .map(|position| {
                let [i, j, k, l] = indices(position);
                eri.get(i, j, k, l)
            })
            .collect();
        for _ in 0..4 {
            values = transform_first_index(&values, u);
        }
        values
    }

    /// Compares all integrals with the transformed ones over basis functions, see [`check_basis`].
    fn check(
        atoms: &[(&str, [f64; 3])],
        basis_set: &str,
        kind: ShellKind,
        symmetry: Option<Symmetry>,
        n_irreps: [usize; 2],
    ) {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, kind);
        let symmetry = symmetry.unwrap_or_else(|| Symmetry::detect(&molecule, &basis));
        check_basis(&format!("{atoms:?}, {kind:?}"), &basis, &symmetry, n_irreps);
    }

    /// Compares all integrals over real functions and those with a definite angular momentum with
    /// the transformed ones over the functions of `basis`. `n_irreps` are the numbers of irreps of
    /// the two kinds.
    fn check_basis(name: &str, basis: &AoBasis, symmetry: &Symmetry, n_irreps: [usize; 2]) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let budget = MemoryBudget::unlimited();
        let reference = transformed(&EriTensor::compute(basis, 0.0, &budget).unwrap(), adapted.transform());

        let blocks = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
        assert_eq!(blocks.irreps().len(), n_irreps[0]);
        assert!(blocks.has_real_functions());
        check_elements(name, &blocks, &irreps(&adapted, FunctionKind::Real), &reference);

        let blocks = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
        assert_eq!(blocks.irreps().len(), n_irreps[1]);
        assert_eq!(blocks.has_real_functions(), !matches!(symmetry, Symmetry::Linear(_)));
        let [re, im] = axial_integrals(&reference, &axial_transform(&adapted));
        assert_approx_eq!(abs iter => &im, &vec![0.0; im.len()], 2e-14, "{name}: imaginary part");
        check_elements(name, &blocks, &irreps(&adapted, FunctionKind::Axial), &re);
    }

    /// Compares all integrals in `blocks` with `reference`, which has the first index running
    /// fastest, and checks that those that vanish by the `irreps` of the functions are zero.
    fn check_elements(name: &str, blocks: &EriBlocks<'_>, irreps: &[Irrep], reference: &[f64]) {
        let n = irreps.len();
        let mut largest_error = 0.0_f64;
        for (position, expected) in reference.iter().enumerate() {
            let [p, q, r, s] = [1, n, n * n, n.pow(3)].map(|stride| position / stride % n);
            let value = blocks.get(p, q, r, s);
            if irreps[p] * irreps[q] * irreps[r] * irreps[s] != Irrep::IDENTITY {
                assert_eq!(value, 0.0, "({p} {q}|{r} {s}) vanishes by symmetry");
            }
            largest_error = largest_error.max((value - expected).abs());
        }
        assert!(largest_error < 2e-14, "{name}: {largest_error:e}");
    }

    #[test]
    fn test_symmetries_of_molecules() {
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            check(&N2, CC_PVDZ_HCNO, kind, None, [8, 10]);
            check(&N2_TILTED, CC_PVDZ_HCNO, kind, None, [8, 10]);
            check(&CO_TILTED, CC_PVDZ_HCNO, kind, None, [4, 5]);
            check(&H2O, CC_PVDZ_HCNO, kind, None, [2, 2]);
            check(&H2O, CC_PVDZ_HCNO, kind, Some(Symmetry::None), [1, 1]);
        }
    }

    #[test]
    fn test_symmetries_of_larger_molecules() {
        // An atom on the inversion centre beside two that are exchanged, and a tilted plane.
        check(&CO2, CC_PVDZ_HCNO, ShellKind::Spherical, None, [8, 10]);
        check(&HNO_TILTED, CC_PVDZ_HCNO, ShellKind::Spherical, None, [2, 2]);
    }

    #[test]
    fn test_groups_without_an_image() {
        let basis = interleaved_basis();
        let symmetry = Symmetry::detect(&molecule(&INTERLEAVED, 0, 1), &basis);
        check_basis("interleaved", &basis, &symmetry, [8, 14]);
    }

    #[test]
    fn test_one_irrep_has_the_order_of_the_tensor() {
        let molecule = molecule(&H2O, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let budget = MemoryBudget::unlimited();
        for threshold in [0.0, EriTensor::DEFAULT_SCREENING_THRESHOLD] {
            let blocks = EriBlocks::compute(&adapted, threshold, &budget, &Threads::serial()).unwrap();
            let tensor = EriTensor::compute(&basis, threshold, &budget).unwrap();
            assert_eq!(blocks.as_slice().len(), tensor.as_slice().len());
            assert_approx_eq!(abs iter => blocks.as_slice(), tensor.as_slice(), 1e-15);
        }
    }

    #[test]
    fn test_documented_order() {
        // The pairs of functions in the documented order, from the irreps of the functions.
        let molecule = molecule(&N2, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        for kind in KINDS {
            let blocks =
                EriBlocks::compute_over(kind, &adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
            let conjugates = conjugates(&adapted, kind);
            let mut functions: Vec<(Irrep, usize)> = irreps(&adapted, kind).into_iter().zip(0..).collect();
            functions.sort();
            let mut pairs = Vec::new();
            for (p, &(irrep_p, function_p)) in functions.iter().enumerate() {
                for &(irrep_q, function_q) in &functions[..=p] {
                    let product = irrep_p * irrep_q;
                    // The inverse of an irrep with M < 0 comes before it.
                    if product <= product.inverse() {
                        pairs.push((product, irrep_p, irrep_q, function_p, function_q));
                    }
                }
            }
            // Stable, so p and q stay in order, q running fastest.
            pairs.sort_by_key(|&(product, p, q, _, _)| (product, p, q));
            let mut stored = blocks.as_slice().iter();
            for equal in pairs.chunk_by(|x, y| x.0 == y.0) {
                for (pq, &(_, _, _, p, q)) in equal.iter().enumerate() {
                    for &(_, _, _, r, s) in &equal[..=pq] {
                        assert_eq!(stored.next(), Some(&blocks.get(p, q, conjugates[r], conjugates[s])));
                    }
                }
            }
            assert_eq!(stored.next(), None);
        }
    }

    /// Returns the index of the complex conjugate of each function of `kind` over `adapted`.
    fn conjugates(adapted: &SymmetryAdaptedBasis<'_>, kind: FunctionKind) -> Vec<usize> {
        let n = adapted.basis().n_functions();
        if kind == FunctionKind::Real {
            return (0..n).collect();
        }
        // χ* has the same coefficients of c and the opposite ones of s.
        let [re, im] = axial_transform(adapted);
        let is_conjugate = |p, q| (0..n).all(|u| re[(u, p)] == re[(u, q)] && im[(u, p)] == -im[(u, q)]);
        (0..n).map(|p| (0..n).find(|&q| is_conjugate(p, q)).unwrap()).collect()
    }

    #[test]
    fn test_triangles() {
        // The pairs of functions of the blocks, in their documented order, give the elements in the
        // order of the storage.
        let molecule = molecule(&N2, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let detected = Symmetry::detect(&molecule, &basis);
        for (symmetry, kind) in [
            (&detected, FunctionKind::Real),
            (&detected, FunctionKind::Axial),
            (&Symmetry::None, FunctionKind::Real),
        ] {
            let adapted = SymmetryAdaptedBasis::new(symmetry, &basis);
            let conjugates = conjugates(&adapted, kind);
            let blocks =
                EriBlocks::compute_over(kind, &adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
            let irreps = blocks.irreps();
            assert!(irreps.is_sorted_by_key(|(irrep, _)| *irrep));
            let mut stored = blocks.as_slice().iter();
            for triangle in blocks.triangles() {
                let mut pairs = Vec::new();
                for block in triangle.pair_blocks {
                    assert_eq!(block.start, pairs.len());
                    let [p_functions, q_functions] = [block.p, block.q].map(|irrep| &irreps[irrep].1);
                    for (n, &p) in p_functions.iter().enumerate() {
                        let n_q = if block.p == block.q { n + 1 } else { q_functions.len() };
                        pairs.extend(q_functions[..n_q].iter().map(|&q| (p, q)));
                    }
                }
                let mut values = triangle.values.iter();
                for (pq, &(p, q)) in pairs.iter().enumerate() {
                    for &(r, s) in &pairs[..=pq] {
                        let element = values.next();
                        assert_eq!(element, Some(&blocks.get(p, q, conjugates[r], conjugates[s])));
                        assert_eq!(element, stored.next());
                    }
                }
                assert_eq!(values.next(), None);
                assert_eq!(triangle.n_pairs, pairs.len());
            }
            assert_eq!(stored.next(), None);
        }
    }

    #[test]
    fn test_screening() {
        // Two molecules of hydrogen on one axis, far enough apart that many quartets are left out.
        let atoms = [-10.7, -9.3, 9.3, 10.7].map(|z| ("H", [0.0, 0.0, z]));
        let molecule = molecule(&atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        for kind in KINDS {
            let compute = |threshold| {
                EriBlocks::compute_over(kind, &adapted, threshold, &MemoryBudget::unlimited(), &Threads::serial()).unwrap()
            };
            let full = compute(0.0);
            for threshold in [1e-12, 1e-6, 1e-3] {
                let screened = compute(threshold);
                let errors = screened.as_slice().iter().zip(full.as_slice()).map(|(x, y)| (x - y).abs());
                let largest = errors.fold(0.0, f64::max);
                assert!(
                    largest > 0.0 && largest < 4.0 * threshold,
                    "{kind:?}, {threshold:e}: {largest:e}"
                );
            }
        }
    }

    #[test]
    fn test_same_for_any_number_of_threads() {
        // With an inversion centre, several quartets contribute to the same element.
        for atoms in [&CO2[..], &HNO_TILTED] {
            let molecule = molecule(atoms, 0, 1);
            let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
            let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
            for kind in KINDS {
                let [one, four] = [1, 4].map(|n| {
                    let threads = Threads::new(NonZeroUsize::new(n).unwrap()).unwrap();
                    EriBlocks::compute_over(kind, &adapted, 1e-12, &MemoryBudget::unlimited(), &threads).unwrap()
                });
                assert!(one.as_slice() == four.as_slice(), "{atoms:?}, {kind:?}");
            }
        }
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        // H2O STO-3G has 6 even functions and 1 odd one: 22 even and 6 odd pairs.
        let molecule = molecule(&H2O, 0, 1);
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        let bytes = (22 * 23 / 2 + 6 * 7 / 2) * size_of::<f64>();
        let budget = MemoryBudget::new(bytes);
        let blocks = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
        assert!(std::ptr::eq(blocks.adapted_basis(), &adapted));
        assert_eq!(budget.used(), bytes);
        drop(blocks);
        assert_eq!(budget.used(), 0);
        let error = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::new(bytes - 1), &Threads::serial()).unwrap_err();
        assert!(matches!(error, MemoryError::ExceedsBudget { .. }), "{error:?}");
    }
}
