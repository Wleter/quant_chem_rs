//! Partially spin-restricted CCSD for open shells, over one set of spatial orbitals.
//!
//! The amplitudes are restricted to those with `S₊ T|0⟩ = 0`, where `S₊` raises the spin of an
//! electron and `|0⟩` is the determinant of restricted open-shell orbitals (Knowles, Hampel and
//! Werner, <https://doi.org/10.1063/1.465990>). The equations are projected on the same space, so
//! that there are as many as amplitudes.
//!
//! # Orbitals
//!
//! An open orbital is occupied for spin up and empty for spin down. All tensors have one set of
//! occupied orbitals, first the closed and then the open ones, and one set of empty orbitals, first
//! the open and then the others. Integrals are then the same for both spins, and only the
//! amplitudes and what is made of them depend on the spins.
//!
//! Amplitudes that would excite from an open orbital with spin down, or to one with spin up, are
//! stored as zeros. Every sum over an orbital in the equations has an amplitude as one factor, so
//! these zeros leave out the orbitals that don't belong to the sum. Results for such excitations
//! have no meaning and are dropped.
//!
//! All quantities are totally symmetric, and only their elements that don't vanish by symmetry are
//! stored. The orbitals of a set are sorted by irrep first, and within an irrep as above. The order
//! of the indices of a tensor is given by their names, with a bar between those of the rows and
//! those of the columns (see [`BlockTensor`]).
//!
//! The orbitals can have a definite angular momentum about the axis of a linear molecule, and those
//! with `m` and `−m` can be different ones. The stars in the names of the indices are explained in
//! [`spatial_blocks`](crate::spatial_blocks#orbitals-without-their-conjugates).

use qc_matrix::Matrix;
use qc_operator::{
    OperatorMatrix,
    overlap,
};
use qc_orbital_integrals::{
    BlockSource,
    CorrelatedOrbitals,
};
use qc_parallel::Threads;
use qc_symmetry::Irrep;
use qc_tensor::BlockTensor;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::ccsd::Equations;
use crate::integrals::TriplesIntegrals;
use crate::open_shell_triples::{
    OpenShellTriples,
    OpenShellTriplesSource,
};
use crate::spatial_blocks::{
    BlockIntegrals,
    OrbitalSpaces,
    PURPOSE,
    add_trace,
    divide_by_energies,
};
use crate::spin_tensor::{
    Spin,
    SpinSpaces,
    SpinTensor,
    arranged,
};

mod amplitudes;
mod projection;

use amplitudes::OpenShellSpaces;
pub(crate) use amplitudes::RestrictedOpenAmplitudes;
use projection::project;

/// Upper limit of the energy differences `ε_i − ε_a` and `ε_i + ε_j − ε_a − ε_b` in Eₕ by which the
/// equations are divided.
///
/// The solution doesn't depend on them as long as they are negative. With the mean energies of both
/// spins they can be close to zero or positive for open orbitals.
const LARGEST_DIFFERENCE: f64 = -0.3;

/// The combinations of spins of two electrons, in the order in which their amplitudes are stored.
const SPIN_PAIRS: [[Spin; 2]; 3] = [
    [Spin::Alpha, Spin::Alpha],
    [Spin::Alpha, Spin::Beta],
    [Spin::Beta, Spin::Beta],
];

/// The CCSD equations for restricted open-shell orbitals, projected on amplitudes `T` with
/// `S₊ T|0⟩ = 0`.
#[derive(Debug)]
pub(crate) struct RestrictedOpenShellEquations<'a> {
    integrals: BlockIntegrals,
    /// The Fock matrices of spin up and spin down.
    focks: [Fock; 2],
    /// The orbitals of spin up and of spin down.
    orbitals: [CorrelatedOrbitals; 2],
    spaces: OpenShellSpaces<'a>,
}

/// The Fock matrix of one spin over the occupied and empty orbitals, or what the single excitations
/// and the pairs change it to.
#[derive(Debug)]
struct Fock {
    /// `f_kc` in the order `k|c`.
    ov: BlockTensor,
    /// `f_kj` in the order `k|j`.
    oo: BlockTensor,
    /// `f_bc` in the order `b|c`.
    vv: BlockTensor,
}

impl<'a> RestrictedOpenShellEquations<'a> {
    /// Computes the integrals over the orbitals from the integrals `eri` over the basis functions
    /// or over symmetry-adapted ones. Integrals given by vectors are assembled completely.
    ///
    /// The orbitals of spin up and spin down must be the same spatial orbitals with the same
    /// energies, in the order of
    /// [`RestrictedOpenOrbitals::of_spins`](qc_orbital_integrals::RestrictedOpenOrbitals::of_spins).
    /// `focks` are the Fock matrices of both spins over the basis functions.
    pub(crate) fn new(
        alpha: &CorrelatedOrbitals,
        beta: &CorrelatedOrbitals,
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        // Sorting by irrep keeps the order of the closed, open and empty orbitals within an irrep.
        let mut orbitals = arranged([alpha, beta], eri);
        share_open_orbitals(&mut orbitals);
        Self::from_arranged(orbitals, focks, eri, budget, threads)
    }

    /// Does the same as [`new`](Self::new) for orbitals of spin up and spin down that are already
    /// [arranged](BlockSource::arranged) for `eri`. Orbitals with the angular momenta `m` and `−m`
    /// about the axis may have different coefficients and energies, or only one of them may be
    /// there.
    fn from_arranged(
        orbitals: [CorrelatedOrbitals; 2],
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        let [alpha, beta] = &orbitals;
        let spaces = OpenShellSpaces::new([alpha, beta], budget, threads);
        let (o, v) = (&alpha.occupied, &beta.empty);
        let fock = |fock: &Matrix| {
            let elements = |labels, sets| spaces.all.tensor_from_matrix(labels, &eri.operator_elements(fock, sets));
            Ok::<_, MemoryError>(Fock {
                ov: elements("k|c", [o, v])?,
                oo: elements("k|j", [o, o])?,
                vv: elements("b|c", [v, v])?,
            })
        };
        Ok(Self {
            integrals: BlockIntegrals::new(eri, &alpha.occupied, &beta.empty, &spaces.all)?,
            focks: [fock(focks[0])?, fock(focks[1])?],
            spaces,
            orbitals,
        })
    }

    /// Returns the change of the amplitudes from what is left of the equations, given as in
    /// [`project`].
    ///
    /// All amplitudes that the restriction relates have the same energy difference, because the
    /// orbital energies are the same for both spins. Dividing by them therefore keeps the
    /// restriction.
    fn step(
        &self,
        singles: &[BlockTensor; 2],
        doubles: &[BlockTensor; 3],
    ) -> Result<RestrictedOpenAmplitudes<'a>, MemoryError> {
        let mut change = project(&self.spaces, singles, doubles)?;
        let [occupied, empty] = [
            self.orbitals.each_ref().map(|orbitals| &orbitals.occupied),
            self.orbitals.each_ref().map(|orbitals| &orbitals.empty),
        ];
        for (singles, s) in change.singles.iter_mut().zip(Spin::BOTH) {
            divide_by_energies(singles, &[occupied[s as usize], empty[s as usize]], LARGEST_DIFFERENCE);
        }
        for (doubles, spins) in change.doubles.iter_mut().zip(SPIN_PAIRS) {
            let [s, r] = spins.map(|spin| spin as usize);
            divide_by_energies(doubles, &[occupied[s], occupied[r], empty[s], empty[r]], LARGEST_DIFFERENCE);
        }
        Ok(change)
    }

    /// Returns the T₁ diagnostic `½ √(S / N)` of the `amplitudes` for `N` electrons, see
    /// [`CcsdResult::t1_diagnostic`](crate::CcsdResult::t1_diagnostic).
    pub(crate) fn t1_diagnostic(&self, amplitudes: &RestrictedOpenAmplitudes<'_>) -> Result<f64, MemoryError> {
        let [alpha, beta] = self.spaces.singles_with_zeros(amplitudes)?;
        let mut sum = 0.0;
        for (up, down) in alpha.sub_blocks().zip(beta.sub_blocks()) {
            let (n_closed, n_open) = (self.spaces.n_closed[up.irreps[0]], self.spaces.n_open[up.irreps[1]]);
            for a in 0..up.dims[1] {
                for i in 0..up.dims[0] {
                    // Both tensors have the same order.
                    let position = i * up.strides[0] + a * up.strides[1];
                    let (up, down) = (up.values[position], down.values[position]);
                    sum += if i < n_closed && a >= n_open {
                        (up + down).powi(2)
                    } else {
                        // Only one of the spins has this excitation.
                        2.0 * (up.powi(2) + down.powi(2))
                    };
                }
            }
        }
        // Without electrons there are no amplitudes either.
        Ok(0.5 * (sum / self.n_electrons().max(1) as f64).sqrt())
    }

    /// Returns the sum for the excitations of three electrons, for `amplitudes` that solve the
    /// equations.
    ///
    /// It needs orbitals that diagonalise the Fock matrix of their spin within the occupied and
    /// within the empty ones. `semicanonical` are such combinations of the orbitals of the
    /// equations, for spin up and spin down. The amplitudes are rotated to them, and the integrals
    /// are computed from `eri` once more, because both spins now have different spatial orbitals.
    /// `focks` are the Fock matrices of both spins over the basis functions.
    ///
    /// The integrals of the equations are freed before.
    pub(crate) fn into_triples(
        self,
        amplitudes: RestrictedOpenAmplitudes<'a>,
        semicanonical: [&CorrelatedOrbitals; 2],
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
    ) -> Result<OpenShellTriples<'a>, MemoryError> {
        let Self {
            integrals,
            focks: over_orbitals,
            orbitals,
            spaces,
        } = self;
        drop((integrals, over_orbitals));
        let (budget, threads) = (spaces.budget(), spaces.all.threads);
        let semicanonical = arranged(semicanonical, eri);
        let (old, new) = (orbitals.each_ref(), semicanonical.each_ref());
        let spaces = SpinSpaces::new(new);
        let overlap = eri.basis().matrix(&overlap());
        let overlaps = |labels, sets| SpinTensor::of_operator(labels, [&overlap; 2], sets, eri, budget);
        let amplitudes = amplitudes.over_spin_orbitals(&spaces)?.rotated(
            &overlaps("im", [new, old])?,
            &overlaps("ea", [old, new])?,
            &spaces,
        )?;
        let source = OpenShellTriplesSource {
            singles: amplitudes.singles,
            doubles: amplitudes.doubles,
            coupling: SpinTensor::of_operator("ia", focks, [new; 2], eri, budget)?,
            integrals: TriplesIntegrals::new(eri, new, &spaces, budget, threads)?,
        };
        OpenShellTriples::new(source, new, budget)
    }

    fn tensor(&self, labels: &str) -> Result<BlockTensor, MemoryError> {
        self.spaces.all.tensor(labels)
    }

    fn copy(&self, tensor: &BlockTensor) -> Result<BlockTensor, MemoryError> {
        tensor.try_clone(self.spaces.budget(), PURPOSE)
    }
}

/// Gives each open orbital the same coefficients as an empty orbital of spin down that it has as an
/// occupied orbital of spin up, for arranged `orbitals` of spin up and spin down.
///
/// Each set is arranged on its own. If only one of the two has equal orbitals for `m` and `−m`, the
/// sign of an open orbital can differ between them.
fn share_open_orbitals([alpha, beta]: &mut [CorrelatedOrbitals; 2]) {
    let n = alpha.occupied.coefficients.nrows();
    let with_irrep = |irreps: &[Irrep], irrep: Irrep| {
        let start = irreps.partition_point(|&other| other < irrep);
        start..start + irreps[start..].partition_point(|&other| other == irrep)
    };
    for irreps in alpha.occupied.irreps.chunk_by(|irrep, next| irrep == next) {
        let irrep = irreps[0];
        // Within an irrep, the closed orbitals come before the open ones, and these before the
        // empty ones.
        let n_closed = with_irrep(&beta.occupied.irreps, irrep).len();
        let n_open = irreps.len() - n_closed;
        let occupied = with_irrep(&alpha.occupied.irreps, irrep).start + n_closed;
        let empty = with_irrep(&beta.empty.irreps, irrep).start;
        let open = &alpha.occupied.coefficients.as_slice()[occupied * n..][..n_open * n];
        beta.empty.coefficients.as_mut_slice()[empty * n..][..n_open * n].copy_from_slice(open);
    }
}

impl<'a> Equations for RestrictedOpenShellEquations<'a> {
    type Amplitudes = RestrictedOpenAmplitudes<'a>;

    fn n_electrons(&self) -> usize {
        self.orbitals.iter().map(|orbitals| orbitals.occupied.len()).sum()
    }

    /// Returns the first change of amplitudes that are zero. Their energy is not that of MP2 for
    /// open shells, because the Fock matrices are not diagonal.
    fn first_order_amplitudes(&self) -> Result<Self::Amplitudes, MemoryError> {
        let (spaces, ovov) = (&self.spaces.all, &self.integrals.ovov);
        let mut doubles = [self.tensor("ij|ab")?, self.tensor("ij|ab")?, self.tensor("ij|ab")?];
        for (doubles, [s, r]) in doubles.iter_mut().zip(SPIN_PAIRS) {
            spaces.add_permuted((doubles, "i*j*ab"), 1.0, (ovov, "i*aj*b"));
            if s == r {
                spaces.add_permuted((doubles, "i*j*ab"), -1.0, (ovov, "i*bj*a"));
            }
        }
        let singles = [self.copy(&self.focks[0].ov)?, self.copy(&self.focks[1].ov)?];
        self.step(&singles, &doubles)
    }

    /// Returns `Σ_ia f_ia t_i^a + Σ_ijab τ_ij^ab (ia|jb)`, where the first sum is over both spins
    /// and the second one over the pairs of spins, with a factor 1/2 for equal spins.
    fn energy(&self, amplitudes: &Self::Amplitudes) -> Result<f64, MemoryError> {
        let spaces = &self.spaces.all;
        let (t1, mut tau) = self.spaces.with_zeros(amplitudes)?;
        self.add_singles_to_pairs(&mut tau, &t1)?;
        let mut pairs = self.tensor("i*a|j*b")?;
        for (tau, [s, r]) in tau.iter().zip(SPIN_PAIRS) {
            let factor = if s == r { 0.5 } else { 1.0 };
            spaces.add_permuted((&mut pairs, "i*aj*b"), factor, (tau, "i*j*ab"));
        }
        let mut energy = self.tensor("|")?;
        spaces.add((&mut energy, ""), 1.0, (&pairs, "i*aj*b"), (&self.integrals.ovov, "i*aj*b"))?;
        for (t, fock) in t1.iter().zip(&self.focks) {
            spaces.add((&mut energy, ""), 1.0, (t, "i*a"), (&fock.ov, "i*a"))?;
        }
        Ok(energy.as_slice()[0])
    }

    fn updated(&self, amplitudes: &Self::Amplitudes) -> Result<Self::Amplitudes, MemoryError> {
        let (singles, doubles) = self.residuals(amplitudes)?;
        let mut updated = self.step(&singles, &doubles)?;
        updated.add_scaled(1.0, amplitudes);
        Ok(updated)
    }
}

/// The amplitudes of the double excitations as matrices over pairs of an occupied and an empty
/// orbital.
#[derive(Debug)]
struct PairAmplitudes {
    /// `t_ij^ab` in the order `i*a|j*b`, for the [`SPIN_PAIRS`] of `ia` and `jb`.
    direct: [BlockTensor; 3],
    /// `t_ij^ab` for `i`, `a` of spin up and `j`, `b` of spin down, in the order `i*b|j*a`.
    crossed: BlockTensor,
    /// `Σ t_ki^ca` over both spins of `kc`, in the order `k*c|i*a`, for each spin of `ia`.
    summed: [BlockTensor; 2],
}

impl PairAmplitudes {
    /// Returns the matrices of `doubles`, the `t_ij^ab` in the order `ij|ab`.
    fn new(spaces: &OrbitalSpaces<'_>, doubles: &[BlockTensor; 3]) -> Result<Self, MemoryError> {
        let ordered = |doubles: &BlockTensor, labels: &str| {
            let mut pairs = spaces.tensor("i*a|j*b")?;
            spaces.add_permuted((&mut pairs, labels), 1.0, (doubles, "i*j*ab"));
            Ok::<_, MemoryError>(pairs)
        };
        let [same_alpha, opposite, same_beta] = doubles;
        let direct = [
            ordered(same_alpha, "i*aj*b")?,
            ordered(opposite, "i*aj*b")?,
            ordered(same_beta, "i*aj*b")?,
        ];
        let sum = |same: &BlockTensor, labels: &str| {
            let mut summed = same.try_clone(spaces.budget, PURPOSE)?;
            spaces.add_permuted((&mut summed, "k*ci*a"), 1.0, (opposite, labels));
            Ok::<_, MemoryError>(summed)
        };
        Ok(Self {
            summed: [sum(&direct[0], "i*k*ac")?, sum(&direct[2], "k*i*ca")?],
            crossed: ordered(opposite, "i*bj*a")?,
            direct,
        })
    }

    /// Returns the amplitudes with the pair `row` of spin `s` and the pair `column` of spin `r`,
    /// and the names of their indices.
    fn of_spins(&self, (s, row): (Spin, &str), (r, column): (Spin, &str)) -> (&BlockTensor, String) {
        match (s, r) {
            (Spin::Alpha, Spin::Alpha) => (&self.direct[0], format!("{row}{column}")),
            (Spin::Alpha, Spin::Beta) => (&self.direct[1], format!("{row}{column}")),
            (Spin::Beta, Spin::Alpha) => (&self.direct[1], format!("{column}{row}")),
            (Spin::Beta, Spin::Beta) => (&self.direct[2], format!("{row}{column}")),
        }
    }
}

/// Quantities for one spin that the equations of single and double excitations need, with the names
/// of [`residuals`](RestrictedOpenShellEquations::residuals).
#[derive(Debug)]
struct Dressed {
    /// `Y_iakc = t_i^d (ad|kc)` in the order `ia*|k*c`.
    y: BlockTensor,
    /// `t_i^d (da|kc)` in the order `i*a|k*c`. `None` if it is `y`, because the sets of orbitals
    /// have all conjugates.
    y_exchanged: Option<BlockTensor>,
    /// `F_kc`, `F_kj` and `F_bc`
    fock: Fock,
    /// `(ki|lc)~` in the order `l*c|k*i`, where only `i` is changed.
    ooov: BlockTensor,
}

/// The amplitudes and what is made of them, with the index of the spin in arrays of two and the
/// [`SPIN_PAIRS`] in arrays of three.
#[derive(Debug)]
struct Intermediates {
    /// `t_i^a` in the order `i|a`.
    t1: [BlockTensor; 2],
    t2: PairAmplitudes,
    /// `τ_ij^ab` in the order `ij|ab`.
    tau: [BlockTensor; 3],
    dressed: [Dressed; 2],
    /// `(ki|ac) + t_i^d (kd|ac)` in the order `a*ck*|i`, for each spin of `i`.
    vvoo: [BlockTensor; 2],
    /// `τ_ij^cd (kc|bd)` in the order `i*j*|kb`, for the spin of `i` and `k`, and then that of `j`
    /// and `b`.
    ladders: [[BlockTensor; 2]; 2],
}

impl<'a> RestrictedOpenShellEquations<'a> {
    /// Returns all terms of the equations, which are zero for a solution without the restriction:
    /// those of the single excitations in the order `i|a` for both spins, and those of the double
    /// excitations in the order `ij|ab` for the [`SPIN_PAIRS`].
    ///
    /// Only their [projection](project) is meaningful, because the sums over pairs of empty
    /// orbitals are put where they need the fewest operations (see
    /// [`BlockLadder::add_to_projected`](crate::block_ladder::BlockLadder::add_to_projected)).
    ///
    /// # Method
    ///
    /// As for a closed shell, the equations have the form without singles, in which these only
    /// change the orbitals of the integrals (Koch et al.,
    /// <https://doi.org/10.1016/0009-2614(94)00898-1>). An integral with changed orbitals has a
    /// tilde, `(pq|rs)~`. In it, the first index of each pair stands for the orbital into which an
    /// electron is excited, and the second one for that which it leaves:
    ///
    /// - an empty orbital `a` as first index is `a − Σ_k t_k^a k`,
    /// - an occupied orbital `i` as second index is `i + Σ_c t_i^c c`,
    /// - the others are unchanged.
    ///
    /// The amplitudes `t_i^a` are those of the spin of the electron, so the change depends on it.
    /// The changed integrals over three and four empty orbitals are not computed.
    ///
    /// Sums over repeated indices are left out in the comments. `s` is the spin of the pair `ia`,
    /// `r` that of `jb`, and `N_kc,ia` is the sum of `t_ki^ca` over both spins of `kc`. For two
    /// electrons with the same spin, `τ_ij^ab = t_ij^ab + t_i^a t_j^b − t_i^b t_j^a`, for different
    /// spins the last term is zero.
    fn residuals(
        &self,
        amplitudes: &RestrictedOpenAmplitudes<'_>,
    ) -> Result<([BlockTensor; 2], [BlockTensor; 3]), MemoryError> {
        let (t1, mut tau) = self.spaces.with_zeros(amplitudes)?;
        let t2 = PairAmplitudes::new(&self.spaces.all, &tau)?;
        self.add_singles_to_pairs(&mut tau, &t1)?;
        let mut sum = self.copy(&t1[0])?;
        self.spaces.all.add_permuted((&mut sum, "i*a"), 1.0, (&t1[1], "i*a"));
        // X_acki = t_i^d (ac|kd)
        let x = |t: &BlockTensor| {
            let mut x = self.tensor("a*ck*|i")?;
            let vvov = &self.integrals.vvov_by_last;
            self.spaces.all.add((&mut x, "a*ck*i"), 1.0, (t, "i*d"), (vvov, "a*ck*d"))?;
            Ok::<_, MemoryError>(x)
        };
        let mut vvoo = [x(&t1[0])?, x(&t1[1])?];
        let ladder = |s: Spin, r: Spin| {
            let (tau, labels) = match (s, r) {
                (Spin::Alpha, Spin::Alpha) => (&tau[0], "i*j*cd"),
                (Spin::Alpha, Spin::Beta) => (&tau[1], "i*j*cd"),
                (Spin::Beta, Spin::Alpha) => (&tau[1], "j*i*dc"),
                (Spin::Beta, Spin::Beta) => (&tau[2], "i*j*cd"),
            };
            let mut ladder = self.tensor("i*j*|kb")?;
            let vvov = &self.integrals.vvov_exchanged;
            self.spaces
                .all
                .add((&mut ladder, "i*j*kb"), 1.0, (tau, labels), (vvov, "cdk*b*"))?;
            Ok::<_, MemoryError>(ladder)
        };
        let of_spin = |s: Spin| Ok::<_, MemoryError>([ladder(s, Spin::Alpha)?, ladder(s, Spin::Beta)?]);
        let ladders = [of_spin(Spin::Alpha)?, of_spin(Spin::Beta)?];
        let mut dressed = [
            self.dressed(Spin::Alpha, &t1[0], &sum, &t2)?,
            self.dressed(Spin::Beta, &t1[1], &sum, &t2)?,
        ];
        let singles = [
            self.singles(Spin::Alpha, &sum, &t1[0], &t2, &dressed, &ladders)?,
            self.singles(Spin::Beta, &sum, &t1[1], &t2, &dressed, &ladders)?,
        ];
        // F_bc is completed by (t_k^d of both spins) (bc|kd) − t_k^d (bd|kc).
        for Dressed { y, fock, .. } in &mut dressed {
            for x in &vvoo {
                add_trace((&mut fock.vv, "b*c"), 1.0, (x, "b*ck*k"));
            }
            add_trace((&mut fock.vv, "b*c"), -1.0, (y, "kb*k*c"));
        }
        for x in &mut vvoo {
            let vvoo = &self.integrals.vvoo;
            self.spaces.all.add_permuted((x, "a*ck*i"), 1.0, (vvoo, "a*ck*i"));
        }
        let quantities = Intermediates {
            t1,
            t2,
            tau,
            dressed,
            vvoo,
            ladders,
        };
        Ok((singles, self.doubles(quantities)?))
    }

    /// Returns the quantities for the spin `s` from its amplitudes `t` and the `sum` of those of
    /// both spins. `F_bc` is without the terms with integrals over three empty orbitals.
    fn dressed(&self, s: Spin, t: &BlockTensor, sum: &BlockTensor, t2: &PairAmplitudes) -> Result<Dressed, MemoryError> {
        let spaces = &self.spaces.all;
        let BlockIntegrals {
            ovoo,
            ovov,
            ovov_exchanged,
            ..
        } = &self.integrals;
        let (fock, summed) = (&self.focks[s as usize], &t2.summed[s as usize]);

        // Y_iakc = t_i^d (ad|kc)
        let mut y = self.tensor("ia*|k*c")?;
        spaces.add(
            (&mut y, "ia*k*c"),
            1.0,
            (t, "i*d"),
            (self.integrals.vvov_by_first(), "da*k*c"),
        )?;
        // t_i^d (da|kc)
        let y_exchanged = if spaces.self_conjugate {
            None
        } else {
            let mut y = self.tensor("i*a|k*c")?;
            spaces.add((&mut y, "i*ak*c"), 1.0, (t, "i*d"), (&self.integrals.vvov_by_last, "d*ak*c"))?;
            Some(y)
        };
        // F_kc = f_kc + (t_l^d of both spins) (kc|ld) − t_l^d (kd|lc)
        let mut ov = self.copy(&fock.ov)?;
        spaces.add((&mut ov, "k*c"), 1.0, (sum, "l*d"), (ovov, "k*cl*d"))?;
        spaces.add((&mut ov, "k*c"), -1.0, (t, "l*d"), (ovov_exchanged, "k*cl*d"))?;
        // F_kj = f_kj + (t_l^c of both spins) (kj|lc) − t_l^c (kc|lj) + t_j^c F_kc + N_lc,jd
        // (kd|lc)
        let mut oo = self.copy(&fock.oo)?;
        spaces.add((&mut oo, "k*j"), 1.0, (sum, "l*c"), (ovoo, "l*ck*j"))?;
        spaces.add((&mut oo, "k*j"), -1.0, (t, "l*c"), (ovoo, "k*cl*j"))?;
        spaces.add((&mut oo, "k*j"), 1.0, (&ov, "k*c"), (t, "j*c"))?;
        spaces.add((&mut oo, "k*j"), 1.0, (summed, "l*cj*d"), (ovov, "l*ck*d"))?;
        // f_bc − N_ld,kb (ld|kc). The other terms of F_bc are (t_k^d of both spins) (bc|kd) −
        // t_k^d (bd|kc), and −t_k^b F_kc is left out.
        let mut vv = self.copy(&fock.vv)?;
        spaces.add((&mut vv, "b*c"), -1.0, (summed, "l*dk*b"), (ovov, "l*dk*c"))?;
        // (ki|lc)~ = (ki|lc) + t_i^d (kd|lc)
        let mut ooov = self.copy(ovoo)?;
        spaces.add((&mut ooov, "l*ck*i"), 1.0, (ovov, "l*ck*d"), (t, "i*d"))?;
        Ok(Dressed {
            y,
            y_exchanged,
            fock: Fock { ov, oo, vv },
            ooov,
        })
    }

    /// Returns the terms of the equations of the single excitations with spin `s` from its
    /// amplitudes `t` and the `sum` of those of both spins. `dressed` is as made by
    /// [`dressed`](Self::dressed), `ladders` as in [`Intermediates`].
    fn singles(
        &self,
        s: Spin,
        sum: &BlockTensor,
        t: &BlockTensor,
        t2: &PairAmplitudes,
        dressed: &[Dressed; 2],
        ladders: &[[BlockTensor; 2]; 2],
    ) -> Result<BlockTensor, MemoryError> {
        let spaces = &self.spaces.all;
        let BlockIntegrals { ovoo, vvoo, .. } = &self.integrals;
        let summed = &t2.summed[s as usize];
        let fock = &dressed[s as usize].fock;

        // f_ia + (t_k^c of both spins) (ai|kc) − t_k^c (ac|ki) + t_i^c F_ac − t_k^a F_ki,
        // where F_ac is only the part in `dressed`
        let mut singles = self.copy(&self.focks[s as usize].ov)?;
        spaces.add((&mut singles, "i*a"), 1.0, (sum, "k*c"), (self.integrals.voov(), "ia*k*c"))?;
        spaces.add((&mut singles, "i*a"), -1.0, (t, "k*c"), (vvoo, "a*ck*i"))?;
        spaces.add((&mut singles, "i*a"), 1.0, (t, "i*c"), (&fock.vv, "a*c"))?;
        spaces.add((&mut singles, "i*a"), -1.0, (&fock.oo, "k*i"), (t, "k*a"))?;
        // + t_ik^ac F_kc for both spins of kc
        for q in Spin::BOTH {
            let (amplitudes, labels) = t2.of_spins((s, "i*a"), (q, "k*c"));
            let f_ov = &dressed[q as usize].fock.ov;
            spaces.add((&mut singles, "i*a"), 1.0, (amplitudes, &labels), (f_ov, "k*c"))?;
        }
        // + τ_ki^cd (ad|kc) for both spins of kc − N_lc,ka (ki|lc). The first term is
        // N_kc,id (ad|kc) and the rest of t_i^c F_ac. The parts of (ad|kc)~ and (ki|lc)~ with t_l^a
        // and t_i^d are the terms of F_ki and F_ac with N.
        for of_k in ladders {
            add_trace((&mut singles, "i*a"), 1.0, (&of_k[s as usize], "k*i*ka"));
        }
        spaces.add((&mut singles, "i*a"), -1.0, (summed, "l*ck*a"), (ovoo, "l*ck*i"))?;
        Ok(singles)
    }

    /// Returns the terms of the equations of the double excitations for the [`SPIN_PAIRS`] in the
    /// order `ij|ab`.
    fn doubles(&self, quantities: Intermediates) -> Result<[BlockTensor; 3], MemoryError> {
        let spaces = &self.spaces.all;
        let BlockIntegrals {
            ovoo, oooo, ovov, vvvv, ..
        } = &self.integrals;
        let mut doubles = [self.tensor("ij|ab")?, self.tensor("ij|ab")?, self.tensor("ij|ab")?];
        let Intermediates { t1, tau, .. } = &quantities;
        // τ_ij^cd (ac|bd)
        let OpenShellSpaces { n_closed, n_open, .. } = &self.spaces;
        vvvv.add_to_projected(
            &mut doubles,
            tau,
            (&spaces.occupied, n_closed),
            n_open,
            spaces.budget,
            spaces.threads,
        )?;
        for ((doubles, tau), [s, r]) in doubles.iter_mut().zip(tau).zip(SPIN_PAIRS) {
            // τ_kl^ab B_klij with B_klij = (ki|lj)~ + ½ t_ij^cd (kc|ld) for the same spin, which is
            // (ki|lj) + t_i^c (kc|lj) + t_j^c (ki|lc) + ½ τ_ij^cd (kc|ld). For different spins the
            // factor is 1.
            let factor = if s == r { 0.5 } else { 1.0 };
            let mut b = self.tensor("k*l*|ij")?;
            spaces.add_permuted((&mut b, "k*l*ij"), 1.0, (oooo, "k*il*j"));
            spaces.add((&mut b, "k*l*ij"), 1.0, (&t1[s as usize], "i*c"), (ovoo, "k*cl*j"))?;
            spaces.add((&mut b, "k*l*ij"), 1.0, (&t1[r as usize], "j*c"), (ovoo, "l*ck*i"))?;
            spaces.add((&mut b, "k*l*ij"), factor, (tau, "i*j*cd"), (ovov, "k*cl*d"))?;
            spaces.add((doubles, "i*j*ab"), 1.0, (&b, "k*l*ij"), (tau, "k*l*ab"))?;
        }

        // The other terms are X_ij^ab + X_ji^ba for different spins, where X depends on the spins
        // of both pairs, and X_ij^ab − X_ij^ba − X_ji^ab + X_ji^ba for the same spin.
        let [same_alpha, opposite, same_beta] = &mut doubles;
        for s in Spin::BOTH {
            let [same, other] = self.halves_of_doubles(s, &quantities)?;
            let target = match s {
                Spin::Alpha => &mut *same_alpha,
                Spin::Beta => &mut *same_beta,
            };
            for (sign, labels) in [(1.0, "i*aj*b"), (-1.0, "i*bj*a"), (-1.0, "j*ai*b"), (1.0, "j*bi*a")] {
                spaces.add_permuted((target, "i*j*ab"), sign, (&same, labels));
            }
            let labels = match s {
                Spin::Alpha => "i*aj*b",
                Spin::Beta => "j*bi*a",
            };
            spaces.add_permuted((opposite, "i*j*ab"), 1.0, (&other, labels));
        }
        let crossed = self.crossed_rings(quantities)?;
        spaces.add_permuted((opposite, "i*j*ab"), 1.0, (&crossed, "i*bj*a"));
        Ok(doubles)
    }

    /// Returns `X_ij^ab` of [`doubles`](Self::doubles) in the order `i*a|j*b`, for `ia` of spin `s` and
    /// `jb` of the same and of the other spin.
    ///
    /// The integrals of each pair `jb` or `kc` with `ia` are changed only by the amplitudes of
    /// spin `s`, apart from those in `Z_kbij`.
    fn halves_of_doubles(&self, s: Spin, quantities: &Intermediates) -> Result<[BlockTensor; 2], MemoryError> {
        let spaces = &self.spaces.all;
        let BlockIntegrals { ovoo, vvoo, ovov, .. } = &self.integrals;
        let Intermediates {
            t1,
            t2,
            dressed,
            ladders,
            ..
        } = quantities;
        let Dressed {
            y, y_exchanged, fock, ..
        } = &dressed[s as usize];
        let t = &t1[s as usize];
        let w = self.ring_intermediates(s, quantities)?;
        // F_ac − t_k^a F_kc
        let mut f_vv = self.copy(&fock.vv)?;
        spaces.add((&mut f_vv, "a*c"), -1.0, (t, "k*a"), (&fock.ov, "k*c"))?;

        let half = |r: Spin| {
            // Terms that are already antisymmetric in one of the pairs occur twice for the same
            // spin.
            let factor = if s == r { 0.5 } else { 1.0 };
            // ½ (ia|jb) + t_i^c (ca|jb)
            let mut half = self.tensor("i*a|j*b")?;
            let y = y_exchanged.as_ref().unwrap_or(y);
            spaces.add_permuted((&mut half, "i*aj*b"), 0.5, (ovov, "i*aj*b"));
            spaces.add_permuted((&mut half, "i*aj*b"), 1.0, (y, "i*aj*b"));
            // t_ij^cb (F_ac − t_k^a F_kc) − t_kj^ab F_ki
            let (amplitudes, labels) = t2.of_spins((s, "i*c"), (r, "j*b"));
            spaces.add((&mut half, "i*aj*b"), factor, (&f_vv, "a*c"), (amplitudes, &labels))?;
            let (amplitudes, labels) = t2.of_spins((s, "k*a"), (r, "j*b"));
            spaces.add((&mut half, "i*aj*b"), -factor, (&fock.oo, "k*i"), (amplitudes, &labels))?;
            // W_iakc t_kj^cb for both spins of kc
            for q in Spin::BOTH {
                let (amplitudes, labels) = t2.of_spins((q, "k*c"), (r, "j*b"));
                spaces.add((&mut half, "i*aj*b"), 1.0, (&w[q as usize], "ia*k*c"), (amplitudes, &labels))?;
            }
            // −t_k^a Z_kbij with Z_kbij = (ki|bj) + t_i^c (kc|bj) + t_j^d (ki|bd) + τ_ij^cd (kc|bd)
            let mut z = self.tensor("i*j*|kb")?;
            spaces.add_permuted((&mut z, "i*j*kb"), 1.0, (ovoo, "j*bi*k"));
            spaces.add((&mut z, "i*j*kb"), 1.0, (t, "i*c"), (self.integrals.voov(), "kc*j*b"))?;
            spaces.add((&mut z, "i*j*kb"), 1.0, (&t1[r as usize], "j*d"), (vvoo, "b*dk*i"))?;
            let ladder = &ladders[s as usize][r as usize];
            spaces.add_permuted((&mut z, "i*j*kb"), factor, (ladder, "i*j*kb"));
            spaces.add((&mut half, "i*aj*b"), -1.0, (t, "k*a"), (&z, "i*j*kb"))?;
            Ok(half)
        };
        Ok(match s {
            Spin::Alpha => [half(Spin::Alpha)?, half(Spin::Beta)?],
            Spin::Beta => [half(Spin::Beta)?, half(Spin::Alpha)?],
        })
    }

    /// Returns `W_iakc` in the order `ia*|k*c` for `ia` of spin `s` and each spin of `kc`:
    /// `(ai|kc)~ + ½ N_ld,ia (ld|kc) − ½ t_il^ad (kd|lc)`, and `−(ki|ac)~` if the spins are equal.
    fn ring_intermediates(&self, s: Spin, quantities: &Intermediates) -> Result<[BlockTensor; 2], MemoryError> {
        let spaces = &self.spaces.all;
        let BlockIntegrals {
            ovov, ovov_exchanged, ..
        } = &self.integrals;
        let Intermediates { t1, t2, dressed, .. } = quantities;
        let Dressed { y, ooov, .. } = &dressed[s as usize];

        // (ai|kc)~ = (ai|kc) + Y_iakc − t_l^a (li|kc)~
        let mut direct = self.tensor("ia*|k*c")?;
        spaces.add_permuted((&mut direct, "ia*k*c"), 1.0, (self.integrals.voov(), "ia*k*c"));
        spaces.add_permuted((&mut direct, "ia*k*c"), 1.0, (y, "ia*k*c"));
        spaces.add((&mut direct, "ia*k*c"), -1.0, (&t1[s as usize], "l*a"), (ooov, "k*cl*i"))?;
        spaces.add(
            (&mut direct, "ia*k*c"),
            0.5,
            (&t2.summed[s as usize], "l*di*a"),
            (ovov, "l*dk*c"),
        )?;

        let other = self.copy(&direct)?;
        let mut w = match s {
            Spin::Alpha => [direct, other],
            Spin::Beta => [other, direct],
        };
        for q in Spin::BOTH {
            let (amplitudes, labels) = t2.of_spins((s, "i*a"), (q, "l*d"));
            spaces.add(
                (&mut w[q as usize], "ia*k*c"),
                -0.5,
                (amplitudes, &labels),
                (ovov_exchanged, "l*dk*c"),
            )?;
        }
        let exchange = self.exchange_integrals([s, s], quantities)?;
        spaces.add_permuted((&mut w[s as usize], "ia*k*c"), -1.0, (&exchange, "a*ck*i"));
        Ok(w)
    }

    /// Returns `(ki|ac)~ = (ki|ac) + t_i^d (kd|ac) − t_l^a (ki|lc)~` in the order `a*ck*|i`, for
    /// `i` and `a` of the given spins.
    fn exchange_integrals(&self, [i, a]: [Spin; 2], quantities: &Intermediates) -> Result<BlockTensor, MemoryError> {
        let spaces = &self.spaces.all;
        let Intermediates { t1, dressed, vvoo, .. } = quantities;
        let mut changed = self.copy(&vvoo[i as usize])?;
        let ooov = &dressed[i as usize].ooov;
        spaces.add((&mut changed, "a*ck*i"), -1.0, (&t1[a as usize], "l*a"), (ooov, "l*ck*i"))?;
        Ok(changed)
    }

    /// Returns the terms for `i`, `a` of spin up and `j`, `b` of spin down in which an electron
    /// changes its spin in each of the pairs `ib` and `ja`, in the order `i*b|j*a`:
    ///
    /// `−(ki|bc)~ t_kj^ac − t_ik^cb (kj|ac)~ + t_il^db (kd|lc) t_kj^ac`
    fn crossed_rings(&self, quantities: Intermediates) -> Result<BlockTensor, MemoryError> {
        let spaces = &self.spaces.all;
        use Spin::{
            Alpha,
            Beta,
        };
        let of_i = self.exchange_integrals([Alpha, Beta], &quantities)?;
        let of_j = self.exchange_integrals([Beta, Alpha], &quantities)?;
        let t = &quantities.t2.crossed;
        let mut w = self.tensor("ib*|k*c")?;
        spaces.add_permuted((&mut w, "ib*k*c"), -1.0, (&of_i, "b*ck*i"));
        spaces.add(
            (&mut w, "ib*k*c"),
            1.0,
            (t, "i*bl*d"),
            (&self.integrals.ovov_exchanged, "l*dk*c"),
        )?;
        let mut rings = self.tensor("i*b|j*a")?;
        spaces.add((&mut rings, "i*bj*a"), 1.0, (&w, "ib*k*c"), (t, "k*cj*a"))?;
        spaces.add((&mut rings, "i*bj*a"), -1.0, (t, "i*bk*c"), (&of_j, "a*ck*j"))?;
        Ok(rings)
    }

    /// Adds `t_i^a t_j^b`, and `−t_i^b t_j^a` for two electrons with the same spin, to `doubles`,
    /// the amplitudes for the [`SPIN_PAIRS`] in the order `ij|ab`.
    fn add_singles_to_pairs(&self, doubles: &mut [BlockTensor; 3], t1: &[BlockTensor; 2]) -> Result<(), MemoryError> {
        let spaces = &self.spaces.all;
        for (doubles, [s, r]) in doubles.iter_mut().zip(SPIN_PAIRS) {
            let (t, u) = (&t1[s as usize], &t1[r as usize]);
            spaces.add((doubles, "i*j*ab"), 1.0, (t, "i*a"), (u, "j*b"))?;
            if s == r {
                spaces.add((doubles, "i*j*ab"), -1.0, (t, "i*b"), (u, "j*a"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::ops::Range;

    use qc_integral::EriTensor;
    use qc_iteration::DiisVector;
    use qc_operator::{
        OperatorMatrix,
        kinetic,
        overlap,
    };
    use qc_orbital_integrals::OrbitalSet;
    use qc_symmetry::Parity;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::ccsd::CcsdAmplitudes;
    use crate::equations::tests::{
        arranged_equations,
        axial_orbitals,
        basis,
        orbital_set,
    };
    use crate::equations::{
        Amplitudes,
        CcsdEquations,
    };
    use crate::spatial_blocks::tests::{
        all_orbitals,
        for_each_linear_molecule,
        for_each_symmetry,
    };
    use crate::spin_tensor::tests::irregular;
    use crate::spin_tensor::{
        SpinSpaces,
        SpinSum,
        SpinTensor,
    };

    /// Irregular orbitals over the functions of [`basis`] for spin up and spin down, which are the
    /// same `n_closed`, `n_open` and `n_empty` spatial ones. The equations hold for any orbitals,
    /// they need not be orthogonal.
    fn orbitals([n_closed, n_open, n_empty]: [usize; 3]) -> [CorrelatedOrbitals; 2] {
        let correlated = |n_occupied: usize| {
            let set = |orbitals: Range<usize>| {
                let coefficient = |i: usize, p: usize| (0.4 + 1.3 * i as f64 + 2.9 * (orbitals.start + p) as f64).sin();
                let energies = orbitals.clone().map(|p| 0.37 * p as f64 - 1.0).collect();
                orbital_set(Matrix::from_fn(5, orbitals.len(), coefficient), energies)
            };
            CorrelatedOrbitals {
                occupied: set(0..n_occupied),
                empty: set(n_occupied..n_closed + n_open + n_empty),
            }
        };
        [correlated(n_closed + n_open), correlated(n_closed)]
    }

    /// Returns all terms of the equations over spin orbitals. Those for spin up and spin down have
    /// separate integrals there.
    fn residuals_over_spin_orbitals<'a>(
        equations: &CcsdEquations<'a>,
        amplitudes: &Amplitudes<'a>,
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
        spaces: &SpinSpaces,
    ) -> Amplitudes<'a> {
        let mut residuals = equations.numerators(amplitudes).unwrap();
        // The elements of the Fock matrices that `equations` takes to be orbital energies.
        let [f_oo, f_vv] = ["mi", "ae"].map(|labels| equations.fock_elements(labels, focks, eri).unwrap());
        let (t1, t2) = (&amplitudes.singles, &amplitudes.doubles);
        let mut singles = SpinSum::new("ia", spaces, amplitudes.budget, amplitudes.threads).unwrap();
        singles.add_product("", 1.0, (t1, "ie"), (&f_vv, "ae")).unwrap();
        singles.add_product("", -1.0, (t1, "ma"), (&f_oo, "mi")).unwrap();
        let mut doubles = SpinSum::new("ijab", spaces, amplitudes.budget, amplitudes.threads).unwrap();
        doubles.add_product("ab", 1.0, (t2, "ijae"), (&f_vv, "be")).unwrap();
        doubles.add_product("ij", -1.0, (t2, "mjab"), (&f_oo, "mi")).unwrap();
        residuals.add_scaled(
            1.0,
            &Amplitudes {
                singles: singles.finish(),
                doubles: doubles.finish(),
                budget: amplitudes.budget,
                threads: amplitudes.threads,
            },
        );
        residuals
    }

    /// The same amplitudes in the form of `equations`.
    fn with_same_elements<'a>(
        equations: &RestrictedOpenShellEquations<'a>,
        amplitudes: &Amplitudes<'a>,
    ) -> RestrictedOpenAmplitudes<'a> {
        // Both have the same spaces, and the pairs ij as rows.
        let block = |spins: &[Spin], tensor: &SpinTensor, index: usize| {
            let mut result = equations.spaces.tensor_of_spins(spins, |_, _| ()).unwrap();
            assert_eq!(tensor.blocks[index].spins[..spins.len()], *spins);
            result.as_mut_slice().copy_from_slice(tensor.blocks[index].tensor.as_slice());
            result
        };
        RestrictedOpenAmplitudes {
            singles: [0, 1].map(|s| block(&[Spin::BOTH[s]], &amplitudes.singles, s)),
            doubles: [0, 1, 2].map(|index| block(&SPIN_PAIRS[index], &amplitudes.doubles, index)),
            budget: amplitudes.budget,
            threads: amplitudes.threads,
        }
    }

    #[test]
    fn test_equations_vs_spin_orbitals() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let fock = |seed: f64| Matrix::from_fn(5, 5, |p, q| (seed + 1.1 * (p + q) as f64 + 0.7 * (p * q) as f64).sin());
        let (fock_alpha, fock_beta) = (fock(0.3), fock(1.9));
        let focks = [&fock_alpha, &fock_beta];
        for numbers in [
            [2, 1, 2],
            [1, 2, 2],
            [3, 1, 1],
            [1, 1, 3],
            [2, 0, 3],
            [0, 2, 3],
            [2, 2, 0],
            [0, 1, 0],
        ] {
            let [alpha, beta] = &orbitals(numbers);
            let equations = RestrictedOpenShellEquations::new(alpha, beta, focks, (&eri).into(), &budget, &threads).unwrap();
            let reference = CcsdEquations::with_coupling(alpha, beta, focks, (&eri).into(), &budget, &threads).unwrap();
            assert_eq!(equations.n_electrons(), 2 * numbers[0] + numbers[1]);
            check_equations(&equations, &reference, focks, (&eri).into(), 1e-12, &format!("{numbers:?}"));
        }
    }

    /// Compares all terms of the equations with those over spin orbitals, for arbitrary amplitudes.
    /// Both must have the same orbitals in the same order.
    fn check_equations(
        equations: &RestrictedOpenShellEquations<'_>,
        reference: &CcsdEquations<'_>,
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
        tolerance: f64,
        case: &str,
    ) {
        assert_eq!(equations.n_electrons(), reference.n_electrons());
        let step = |residuals: &Amplitudes<'_>| {
            let (singles, doubles) = equations
                .spaces
                .with_zeros(&with_same_elements(equations, residuals))
                .unwrap();
            equations.step(&singles, &doubles).unwrap()
        };
        let compare = |computed: &RestrictedOpenAmplitudes<'_>, expected: &RestrictedOpenAmplitudes<'_>, name: &str| {
            for ((_, computed), (_, expected)) in computed.blocks().into_iter().zip(expected.blocks()) {
                assert_approx_eq!(abs iter => computed, expected, tolerance, "{case}, {name}");
            }
        };

        // Without the restriction, which the equations don't make use of.
        let spaces = SpinSpaces::new(reference.orbitals());
        let over_spin_orbitals = Amplitudes {
            singles: irregular("ia", &spaces, 0.7),
            doubles: irregular("ijab", &spaces, 1.2),
            budget: equations.spaces.budget(),
            threads: equations.spaces.all.threads,
        };
        let amplitudes = with_same_elements(equations, &over_spin_orbitals);
        assert_approx_eq!(
            abs => equations.energy(&amplitudes).unwrap(), reference.energy(&over_spin_orbitals).unwrap(), tolerance,
            "{case}"
        );
        assert_approx_eq!(abs => amplitudes.norm(), over_spin_orbitals.norm(), 1e-13, "{case}");
        let (singles, doubles) = equations.residuals(&amplitudes).unwrap();
        let expected = residuals_over_spin_orbitals(reference, &over_spin_orbitals, focks, eri, &spaces);
        compare(&equations.step(&singles, &doubles).unwrap(), &step(&expected), "all terms");
        compare(
            &equations.first_order_amplitudes().unwrap(),
            &step(&reference.first_order_numerators().unwrap()),
            "first order",
        );
    }

    /// Returns the orbitals of both spins, the same spatial ones as `orbitals`. The last occupied
    /// one of every second irrep is open, where an irrep and its inverse count as one and have the
    /// same orbitals.
    fn restricted_open(orbitals: &CorrelatedOrbitals) -> [CorrelatedOrbitals; 2] {
        let occupied = &orbitals.occupied;
        let of_pair = |irrep: Irrep| irrep.min(irrep.inverse());
        let pairs: BTreeSet<Irrep> = occupied.irreps.iter().map(|&irrep| of_pair(irrep)).collect();
        let mut open = Vec::new();
        for pair in pairs.into_iter().step_by(2) {
            for irrep in BTreeSet::from([pair, pair.inverse()]) {
                open.extend(occupied.irreps.iter().rposition(|&other| other == irrep));
            }
        }
        let closed: Vec<usize> = (0..occupied.len()).filter(|i| !open.contains(i)).collect();
        let all = all_orbitals(orbitals);
        let empty: Vec<usize> = (occupied.len()..all.irreps.len()).collect();
        [
            CorrelatedOrbitals {
                occupied: all.select(&[closed.as_slice(), &open].concat()),
                empty: all.select(&empty),
            },
            CorrelatedOrbitals {
                occupied: all.select(&closed),
                empty: all.select(&[open, empty].concat()),
            },
        ]
    }

    /// Returns `value` for the irregular elements of a tensor whose indices are orbitals with the
    /// given irreps, zero if it vanishes by symmetry.
    fn if_symmetric(irreps: &[Irrep], value: f64) -> f64 {
        let product = irreps.iter().fold(Irrep::IDENTITY, |product, &irrep| product * irrep);
        if product == Irrep::IDENTITY { value } else { 0.0 }
    }

    #[test]
    fn test_blocks_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_symmetry(|name, sources, orbitals| {
            let [alpha, beta] = &restricted_open(orbitals);
            let (o, v) = (&alpha.occupied.irreps, &beta.empty.irreps);
            let (n_o, n_v) = (o.len(), v.len());
            let BlockSource::Plain(plain) = sources[1] else {
                panic!("the second integrals are over the basis functions")
            };
            // Any totally symmetric matrices.
            let focks = [plain.basis().matrix(&kinetic()), plain.basis().matrix(&overlap())];

            let results = sources.map(|eri| {
                // The positions of the orbitals before they are arranged.
                let order = |irreps: &[Irrep]| {
                    let mut order: Vec<usize> = (0..irreps.len()).collect();
                    if !matches!(eri, BlockSource::Plain(_)) {
                        order.sort_by_key(|&p| irreps[p]);
                    }
                    order
                };
                let (occupied, empty) = (order(o), order(v));
                let equations =
                    RestrictedOpenShellEquations::new(alpha, beta, focks.each_ref(), eri, &budget, &threads).unwrap();
                let spaces = &equations.spaces;

                let singles = [0.7, 1.6].map(|seed: f64| {
                    spaces.all.tensor_from_fn("i|a", |indices| {
                        let (i, a) = (occupied[indices[0]], empty[indices[1]]);
                        if_symmetric(&[o[i], v[a]], (seed + 1.7 * i as f64 + 0.6 * a as f64).sin())
                    })
                });
                let doubles = [1.3, 2.1, 3.2].map(|seed: f64| {
                    let value = |i: usize, j: usize, a: usize, b: usize| {
                        (seed + 1.7 * i as f64 + 0.6 * j as f64 + (2.3 + i as f64) * a as f64 + 0.8 * b as f64).sin()
                    };
                    spaces.all.tensor_from_fn("ij|ab", |indices| {
                        let [i, j, a, b] = indices[..] else { unreachable!() };
                        let (i, j, a, b) = (occupied[i], occupied[j], empty[a], empty[b]);
                        let value = if seed == 2.1 {
                            value(i, j, a, b)
                        } else {
                            value(i, j, a, b) - value(j, i, a, b) - value(i, j, b, a) + value(j, i, b, a)
                        };
                        if_symmetric(&[o[i], o[j], v[a], v[b]], value)
                    })
                });
                let amplitudes = project(spaces, &singles, &doubles).unwrap();

                let numbers = vec![
                    equations.energy(&amplitudes).unwrap(),
                    amplitudes.norm(),
                    amplitudes.singles_norm(),
                    equations.t1_diagnostic(&amplitudes).unwrap(),
                ];
                let mut results = vec![("numbers", numbers)];
                for (kind, amplitudes) in [
                    ("projected", &amplitudes),
                    ("first order", &equations.first_order_amplitudes().unwrap()),
                    ("updated", &equations.updated(&amplitudes).unwrap()),
                ] {
                    let (singles, doubles) = spaces.with_zeros(amplitudes).unwrap();
                    let mut all = Vec::new();
                    for singles in &singles {
                        let elements = spaces.all.all_elements(singles, "i|a");
                        let mut reordered = vec![0.0; elements.len()];
                        for (number, element) in elements.into_iter().enumerate() {
                            reordered[occupied[number % n_o] + n_o * empty[number / n_o]] = element;
                        }
                        all.extend(reordered);
                    }
                    for doubles in &doubles {
                        let elements = spaces.all.all_elements(doubles, "ij|ab");
                        let mut reordered = vec![0.0; elements.len()];
                        for (number, element) in elements.into_iter().enumerate() {
                            let (ij, ab) = (number % (n_o * n_o), number / (n_o * n_o));
                            let ij = occupied[ij % n_o] + n_o * occupied[ij / n_o];
                            let ab = empty[ab % n_v] + n_v * empty[ab / n_v];
                            reordered[ij + n_o * n_o * ab] = element;
                        }
                        all.extend(reordered);
                    }
                    results.push((kind, all));
                }
                results
            });
            let [blocks, expected, vectors] = results;
            for (form, computed, tolerance) in [("exact", blocks, 1e-11), ("vectors", vectors, 1e-10)] {
                for ((kind, computed), (_, expected)) in computed.iter().zip(&expected) {
                    assert!(expected.iter().any(|x| x.abs() > 1e-3), "{name}, {kind}");
                    assert_approx_eq!(abs iter => computed, expected, tolerance, "{name}, {form}, {kind}");
                }
            }
        });
    }
    #[test]
    fn test_axial_orbitals_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_linear_molecule(|name, sources, orbitals| {
            let [alpha, beta] = &restricted_open(orbitals);
            let basis = sources[1].basis();
            let focks = [basis.matrix(&kinetic()), basis.matrix(&overlap())];
            // The complex orbitals are not those of the single block, so only numbers that don't
            // depend on their choice are compared.
            let [blocks, expected, vectors] = sources.map(|eri| {
                let equations =
                    RestrictedOpenShellEquations::new(alpha, beta, focks.each_ref(), eri, &budget, &threads).unwrap();
                let mut amplitudes = equations.first_order_amplitudes().unwrap();
                let mut numbers = Vec::new();
                for _ in 0..3 {
                    numbers.extend([
                        equations.energy(&amplitudes).unwrap(),
                        amplitudes.norm(),
                        amplitudes.singles_norm(),
                        equations.t1_diagnostic(&amplitudes).unwrap(),
                    ]);
                    amplitudes = equations.updated(&amplitudes).unwrap();
                    // Of similar size in each step, so that all terms matter.
                    let factor = 0.5 / amplitudes.norm();
                    for block in amplitudes.blocks_mut() {
                        block.iter_mut().for_each(|x| *x *= factor);
                    }
                }
                numbers
            });
            assert!(expected.iter().all(|x| x.abs() > 1e-3), "{name}: {expected:?}");
            for (form, computed, tolerance) in [("exact", blocks, 1e-11), ("vectors", vectors, 1e-10)] {
                assert_approx_eq!(iter => &computed, &expected, tolerance, "{name}, {form}");
            }
        });
    }

    #[test]
    fn test_different_orbitals_of_opposite_angular_momentum_vs_spin_orbitals() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let mut n_cases = 0;
        for_each_linear_molecule(|name, [axial, plain, factors], orbitals| {
            // The orbitals from which others are made, with several for each irrep.
            let all = all_orbitals(orbitals);
            let n_with = |irrep| all.irreps.iter().filter(|&&other| other == irrep).count();
            let has_inversion = name.contains("N2");
            let parity = has_inversion.then_some(Parity::Ungerade);
            let [sigma, plus, minus] = [0, 1, -1].map(|m| Irrep::axial(m, parity));
            let delta = Irrep::axial(-2, has_inversion.then_some(Parity::Gerade));
            if n_with(sigma) == 0 || n_with(plus) < 2 || n_with(delta) == 0 {
                return;
            }
            let basis = plain.basis();
            let focks = [basis.matrix(&kinetic()), basis.matrix(&overlap())];
            // Closed, open and empty orbitals: pairs of different ones, and some without the
            // opposite angular momentum.
            let cases: [[&[Irrep]; 3]; 3] = [
                [&[sigma, plus, minus], &[plus], &[sigma, plus, minus, delta]],
                [&[sigma, minus], &[plus, minus], &[plus, minus]],
                [&[plus], &[sigma], &[plus, plus]],
            ];
            for (number, irreps) in cases.into_iter().enumerate() {
                n_cases += 1;
                let [closed, open, empty] = [0, 1, 2].map(|kind| {
                    let mut irreps = irreps[kind].to_vec();
                    irreps.sort_unstable();
                    axial_orbitals(&all, &irreps, 0.9 * kind as f64 - 2.1).0
                });
                // Sorting by irrep keeps the order of the kinds.
                let together = |first: &OrbitalSet, second: &OrbitalSet| {
                    let orbitals = CorrelatedOrbitals {
                        occupied: first.clone(),
                        empty: second.clone(),
                    };
                    all_orbitals(&orbitals).sorted_by_irrep()
                };
                let orbitals = || {
                    [
                        CorrelatedOrbitals {
                            occupied: together(&closed, &open),
                            empty: empty.clone(),
                        },
                        CorrelatedOrbitals {
                            occupied: closed.clone(),
                            empty: together(&open, &empty),
                        },
                    ]
                };
                for (form, eri, tolerance) in [("exact", axial, 1e-11), ("vectors", factors, 1e-10)] {
                    let focks = focks.each_ref();
                    let equations =
                        RestrictedOpenShellEquations::from_arranged(orbitals(), focks, eri, &budget, &threads).unwrap();
                    assert!(!equations.spaces.all.self_conjugate);
                    let reference = arranged_equations(orbitals(), focks, eri, &budget, &threads);
                    check_equations(
                        &equations,
                        &reference,
                        focks,
                        eri,
                        tolerance,
                        &format!("{name}, {form}, {number}"),
                    );
                }
            }
        });
        assert!(n_cases >= 6, "{n_cases} cases");
    }
}
