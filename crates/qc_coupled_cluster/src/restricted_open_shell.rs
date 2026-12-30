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

use qc_matrix::Matrix;
use qc_orbital_integrals::{
    BlockSource,
    CorrelatedOrbitals,
};
use qc_tensor::{
    BlockTensor,
    add_block_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::ccsd::{
    Equations,
    assert_real_functions,
};
use crate::spatial_blocks::{
    BlockIntegrals,
    OrbitalSpaces,
    PURPOSE,
    add_trace,
    divide_by_energies,
};
use crate::spin_tensor::Spin;

mod amplitudes;
mod projection;

use amplitudes::{
    OpenShellSpaces,
    RestrictedOpenAmplitudes,
};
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
    ) -> Result<Self, MemoryError> {
        assert_real_functions(eri);
        // Sorting by irrep keeps the order of the closed, open and empty orbitals within an irrep.
        let orbitals = [alpha, beta].map(|orbitals| CorrelatedOrbitals {
            occupied: eri.arranged(&orbitals.occupied),
            empty: eri.arranged(&orbitals.empty),
        });
        let [alpha, beta] = &orbitals;
        let spaces = OpenShellSpaces::new([alpha, beta], budget);
        let (o, v) = (&alpha.occupied.coefficients, &beta.empty.coefficients);
        let fock = |fock: &Matrix| {
            Ok::<_, MemoryError>(Fock {
                ov: spaces.all.tensor_from_matrix("k|c", &(o.transpose() * fock * v))?,
                oo: spaces.all.tensor_from_matrix("k|j", &(o.transpose() * fock * o))?,
                vv: spaces.all.tensor_from_matrix("b|c", &(v.transpose() * fock * v))?,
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

    fn tensor(&self, labels: &str) -> Result<BlockTensor, MemoryError> {
        self.spaces.all.tensor(labels)
    }

    fn copy(&self, tensor: &BlockTensor) -> Result<BlockTensor, MemoryError> {
        tensor.try_clone(self.spaces.budget(), PURPOSE)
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
        let ovov = &self.integrals.ovov;
        let mut doubles = [self.tensor("ij|ab")?, self.tensor("ij|ab")?, self.tensor("ij|ab")?];
        for (doubles, [s, r]) in doubles.iter_mut().zip(SPIN_PAIRS) {
            add_block_permuted(doubles.labelled_mut("ijab"), 1.0, ovov.labelled("iajb"));
            if s == r {
                add_block_permuted(doubles.labelled_mut("ijab"), -1.0, ovov.labelled("ibja"));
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
        let mut pairs = self.tensor("ia|jb")?;
        for (tau, [s, r]) in tau.iter().zip(SPIN_PAIRS) {
            let factor = if s == r { 0.5 } else { 1.0 };
            add_block_permuted(pairs.labelled_mut("iajb"), factor, tau.labelled("ijab"));
        }
        let mut energy = self.tensor("|")?;
        spaces.add((&mut energy, ""), 1.0, (&pairs, "iajb"), (&self.integrals.ovov, "iajb"))?;
        for (t, fock) in t1.iter().zip(&self.focks) {
            spaces.add((&mut energy, ""), 1.0, (t, "ia"), (&fock.ov, "ia"))?;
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
    /// `t_ij^ab` in the order `ia|jb`, for the [`SPIN_PAIRS`] of `ia` and `jb`.
    direct: [BlockTensor; 3],
    /// `t_ij^ab` for `i`, `a` of spin up and `j`, `b` of spin down, in the order `ib|ja`.
    crossed: BlockTensor,
    /// `Σ t_ki^ca` over both spins of `kc`, in the order `kc|ia`, for each spin of `ia`.
    summed: [BlockTensor; 2],
}

impl PairAmplitudes {
    /// Returns the matrices of `doubles`, the `t_ij^ab` in the order `ij|ab`.
    fn new(spaces: &OrbitalSpaces<'_>, doubles: &[BlockTensor; 3]) -> Result<Self, MemoryError> {
        let ordered = |doubles: &BlockTensor, labels: &str| {
            let mut pairs = spaces.tensor("ia|jb")?;
            add_block_permuted(pairs.labelled_mut(labels), 1.0, doubles.labelled("ijab"));
            Ok::<_, MemoryError>(pairs)
        };
        let [same_alpha, opposite, same_beta] = doubles;
        let direct = [
            ordered(same_alpha, "iajb")?,
            ordered(opposite, "iajb")?,
            ordered(same_beta, "iajb")?,
        ];
        let sum = |same: &BlockTensor, labels: &str| {
            let mut summed = same.try_clone(spaces.budget, PURPOSE)?;
            add_block_permuted(summed.labelled_mut("kcia"), 1.0, opposite.labelled(labels));
            Ok::<_, MemoryError>(summed)
        };
        Ok(Self {
            summed: [sum(&direct[0], "ikac")?, sum(&direct[2], "kica")?],
            crossed: ordered(opposite, "ibja")?,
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
    /// `Y_iakc` in the order `ia|kc`.
    y: BlockTensor,
    /// `F_kc`, `F_kj` and `F_bc`
    fock: Fock,
    /// `(ki|lc)~` in the order `lc|ki`, where only `i` is changed.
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
    /// `(ki|ac) + t_i^d (kd|ac)` in the order `ack|i`, for each spin of `i`.
    vvoo: [BlockTensor; 2],
    /// `τ_ij^cd (kc|bd)` in the order `ij|kb`, for the spin of `i` and `k`, and then that of `j`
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
        add_block_permuted(sum.labelled_mut("ia"), 1.0, t1[1].labelled("ia"));
        // X_acki = t_i^d (ac|kd)
        let x = |t: &BlockTensor| {
            let mut x = self.tensor("ack|i")?;
            let vvov = &self.integrals.vvov_by_last;
            self.spaces.all.add((&mut x, "acki"), 1.0, (t, "id"), (vvov, "ackd"))?;
            Ok::<_, MemoryError>(x)
        };
        let mut vvoo = [x(&t1[0])?, x(&t1[1])?];
        let ladder = |s: Spin, r: Spin| {
            let (tau, labels) = match (s, r) {
                (Spin::Alpha, Spin::Alpha) => (&tau[0], "ijcd"),
                (Spin::Alpha, Spin::Beta) => (&tau[1], "ijcd"),
                (Spin::Beta, Spin::Alpha) => (&tau[1], "jidc"),
                (Spin::Beta, Spin::Beta) => (&tau[2], "ijcd"),
            };
            let mut ladder = self.tensor("ij|kb")?;
            let vvov = &self.integrals.vvov_exchanged;
            self.spaces
                .all
                .add((&mut ladder, "ijkb"), 1.0, (tau, labels), (vvov, "cdkb"))?;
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
                add_trace((&mut fock.vv, "bc"), 1.0, (x, "bckk"));
            }
            add_trace((&mut fock.vv, "bc"), -1.0, (y, "kbkc"));
        }
        for x in &mut vvoo {
            add_block_permuted(x.labelled_mut("acki"), 1.0, self.integrals.vvoo.labelled("acki"));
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
        let mut y = self.tensor("ia|kc")?;
        spaces.add((&mut y, "iakc"), 1.0, (t, "id"), (self.integrals.vvov_by_first(), "dakc"))?;
        // F_kc = f_kc + (t_l^d of both spins) (kc|ld) − t_l^d (kd|lc)
        let mut ov = self.copy(&fock.ov)?;
        spaces.add((&mut ov, "kc"), 1.0, (sum, "ld"), (ovov, "kcld"))?;
        spaces.add((&mut ov, "kc"), -1.0, (t, "ld"), (ovov_exchanged, "kcld"))?;
        // F_kj = f_kj + (t_l^c of both spins) (kj|lc) − t_l^c (kc|lj) + t_j^c F_kc + N_lc,jd
        // (kd|lc)
        let mut oo = self.copy(&fock.oo)?;
        spaces.add((&mut oo, "kj"), 1.0, (sum, "lc"), (ovoo, "lckj"))?;
        spaces.add((&mut oo, "kj"), -1.0, (t, "lc"), (ovoo, "kclj"))?;
        spaces.add((&mut oo, "kj"), 1.0, (&ov, "kc"), (t, "jc"))?;
        spaces.add((&mut oo, "kj"), 1.0, (summed, "lcjd"), (ovov, "lckd"))?;
        // f_bc − N_ld,kb (ld|kc). The other terms of F_bc are (t_k^d of both spins) (bc|kd) −
        // t_k^d (bd|kc), and −t_k^b F_kc is left out.
        let mut vv = self.copy(&fock.vv)?;
        spaces.add((&mut vv, "bc"), -1.0, (summed, "ldkb"), (ovov, "ldkc"))?;
        // (ki|lc)~ = (ki|lc) + t_i^d (kd|lc)
        let mut ooov = self.copy(ovoo)?;
        spaces.add((&mut ooov, "lcki"), 1.0, (ovov, "lckd"), (t, "id"))?;
        Ok(Dressed {
            y,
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
        let BlockIntegrals { ovoo, vvoo, ovov, .. } = &self.integrals;
        let summed = &t2.summed[s as usize];
        let fock = &dressed[s as usize].fock;

        // f_ia + (t_k^c of both spins) (ia|kc) − t_k^c (ac|ki) + t_i^c F_ac − t_k^a F_ki,
        // where F_ac is only the part in `dressed`
        let mut singles = self.copy(&self.focks[s as usize].ov)?;
        spaces.add((&mut singles, "ia"), 1.0, (sum, "kc"), (ovov, "kcia"))?;
        spaces.add((&mut singles, "ia"), -1.0, (t, "kc"), (vvoo, "acki"))?;
        spaces.add((&mut singles, "ia"), 1.0, (t, "ic"), (&fock.vv, "ac"))?;
        spaces.add((&mut singles, "ia"), -1.0, (&fock.oo, "ki"), (t, "ka"))?;
        // + t_ik^ac F_kc for both spins of kc
        for q in Spin::BOTH {
            let (amplitudes, labels) = t2.of_spins((s, "ia"), (q, "kc"));
            let f_ov = &dressed[q as usize].fock.ov;
            spaces.add((&mut singles, "ia"), 1.0, (amplitudes, &labels), (f_ov, "kc"))?;
        }
        // + τ_ki^cd (ad|kc) for both spins of kc − N_lc,ka (ki|lc). The first term is
        // N_kc,id (ad|kc) and the rest of t_i^c F_ac. The parts of (ad|kc)~ and (ki|lc)~ with t_l^a
        // and t_i^d are the terms of F_ki and F_ac with N.
        for of_k in ladders {
            add_trace((&mut singles, "ia"), 1.0, (&of_k[s as usize], "kika"));
        }
        spaces.add((&mut singles, "ia"), -1.0, (summed, "lcka"), (ovoo, "lcki"))?;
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
        vvvv.add_to_projected(&mut doubles, tau, (&spaces.occupied, n_closed), n_open, spaces.budget)?;
        for ((doubles, tau), [s, r]) in doubles.iter_mut().zip(tau).zip(SPIN_PAIRS) {
            // τ_kl^ab B_klij with B_klij = (ki|lj)~ + ½ t_ij^cd (kc|ld) for the same spin, which is
            // (ki|lj) + t_i^c (kc|lj) + t_j^c (ki|lc) + ½ τ_ij^cd (kc|ld). For different spins the
            // factor is 1.
            let factor = if s == r { 0.5 } else { 1.0 };
            let mut b = self.tensor("kl|ij")?;
            add_block_permuted(b.labelled_mut("klij"), 1.0, oooo.labelled("kilj"));
            spaces.add((&mut b, "klij"), 1.0, (&t1[s as usize], "ic"), (ovoo, "kclj"))?;
            spaces.add((&mut b, "klij"), 1.0, (&t1[r as usize], "jc"), (ovoo, "lcki"))?;
            spaces.add((&mut b, "klij"), factor, (tau, "ijcd"), (ovov, "kcld"))?;
            spaces.add((doubles, "ijab"), 1.0, (&b, "klij"), (tau, "klab"))?;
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
            for (sign, labels) in [(1.0, "iajb"), (-1.0, "ibja"), (-1.0, "jaib"), (1.0, "jbia")] {
                add_block_permuted(target.labelled_mut("ijab"), sign, same.labelled(labels));
            }
            let labels = match s {
                Spin::Alpha => "iajb",
                Spin::Beta => "jbia",
            };
            add_block_permuted(opposite.labelled_mut("ijab"), 1.0, other.labelled(labels));
        }
        let crossed = self.crossed_rings(quantities)?;
        add_block_permuted(opposite.labelled_mut("ijab"), 1.0, crossed.labelled("ibja"));
        Ok(doubles)
    }

    /// Returns `X_ij^ab` of [`doubles`](Self::doubles) in the order `ia|jb`, for `ia` of spin `s` and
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
        let Dressed { y, fock, .. } = &dressed[s as usize];
        let t = &t1[s as usize];
        let w = self.ring_intermediates(s, quantities)?;
        // F_ac − t_k^a F_kc
        let mut f_vv = self.copy(&fock.vv)?;
        spaces.add((&mut f_vv, "ac"), -1.0, (t, "ka"), (&fock.ov, "kc"))?;

        let half = |r: Spin| {
            // Terms that are already antisymmetric in one of the pairs occur twice for the same
            // spin.
            let factor = if s == r { 0.5 } else { 1.0 };
            // ½ (ia|jb) + t_i^c (ac|jb)
            let mut half = self.tensor("ia|jb")?;
            add_block_permuted(half.labelled_mut("iajb"), 0.5, ovov.labelled("iajb"));
            add_block_permuted(half.labelled_mut("iajb"), 1.0, y.labelled("iajb"));
            // t_ij^cb (F_ac − t_k^a F_kc) − t_kj^ab F_ki
            let (amplitudes, labels) = t2.of_spins((s, "ic"), (r, "jb"));
            spaces.add((&mut half, "iajb"), factor, (&f_vv, "ac"), (amplitudes, &labels))?;
            let (amplitudes, labels) = t2.of_spins((s, "ka"), (r, "jb"));
            spaces.add((&mut half, "iajb"), -factor, (&fock.oo, "ki"), (amplitudes, &labels))?;
            // W_iakc t_kj^cb for both spins of kc
            for q in Spin::BOTH {
                let (amplitudes, labels) = t2.of_spins((q, "kc"), (r, "jb"));
                spaces.add((&mut half, "iajb"), 1.0, (&w[q as usize], "iakc"), (amplitudes, &labels))?;
            }
            // −t_k^a Z_kbij with Z_kbij = (ki|jb) + t_i^c (kc|jb) + t_j^d (ki|bd) + τ_ij^cd (kc|bd)
            let mut z = self.tensor("ij|kb")?;
            add_block_permuted(z.labelled_mut("ijkb"), 1.0, ovoo.labelled("jbki"));
            spaces.add((&mut z, "ijkb"), 1.0, (t, "ic"), (ovov, "kcjb"))?;
            spaces.add((&mut z, "ijkb"), 1.0, (&t1[r as usize], "jd"), (vvoo, "bdki"))?;
            let ladder = &ladders[s as usize][r as usize];
            add_block_permuted(z.labelled_mut("ijkb"), factor, ladder.labelled("ijkb"));
            spaces.add((&mut half, "iajb"), -1.0, (t, "ka"), (&z, "ijkb"))?;
            Ok(half)
        };
        Ok(match s {
            Spin::Alpha => [half(Spin::Alpha)?, half(Spin::Beta)?],
            Spin::Beta => [half(Spin::Beta)?, half(Spin::Alpha)?],
        })
    }

    /// Returns `W_iakc` in the order `ia|kc` for `ia` of spin `s` and each spin of `kc`:
    /// `(ai|kc)~ + ½ N_ld,ia (ld|kc) − ½ t_il^ad (kd|lc)`, and `−(ki|ac)~` if the spins are equal.
    fn ring_intermediates(&self, s: Spin, quantities: &Intermediates) -> Result<[BlockTensor; 2], MemoryError> {
        let spaces = &self.spaces.all;
        let BlockIntegrals {
            ovov, ovov_exchanged, ..
        } = &self.integrals;
        let Intermediates { t1, t2, dressed, .. } = quantities;
        let Dressed { y, ooov, .. } = &dressed[s as usize];

        // (ai|kc)~ = (ai|kc) + Y_iakc − t_l^a (li|kc)~
        let mut direct = self.tensor("ia|kc")?;
        add_block_permuted(direct.labelled_mut("iakc"), 1.0, ovov.labelled("iakc"));
        add_block_permuted(direct.labelled_mut("iakc"), 1.0, y.labelled("iakc"));
        spaces.add((&mut direct, "iakc"), -1.0, (&t1[s as usize], "la"), (ooov, "kcli"))?;
        spaces.add((&mut direct, "iakc"), 0.5, (&t2.summed[s as usize], "ldia"), (ovov, "ldkc"))?;

        let other = self.copy(&direct)?;
        let mut w = match s {
            Spin::Alpha => [direct, other],
            Spin::Beta => [other, direct],
        };
        for q in Spin::BOTH {
            let (amplitudes, labels) = t2.of_spins((s, "ia"), (q, "ld"));
            spaces.add(
                (&mut w[q as usize], "iakc"),
                -0.5,
                (amplitudes, &labels),
                (ovov_exchanged, "ldkc"),
            )?;
        }
        let exchange = self.exchange_integrals([s, s], quantities)?;
        add_block_permuted(w[s as usize].labelled_mut("iakc"), -1.0, exchange.labelled("acki"));
        Ok(w)
    }

    /// Returns `(ki|ac)~ = (ki|ac) + t_i^d (kd|ac) − t_l^a (ki|lc)~` in the order `ack|i`, for `i`
    /// and `a` of the given spins.
    fn exchange_integrals(&self, [i, a]: [Spin; 2], quantities: &Intermediates) -> Result<BlockTensor, MemoryError> {
        let spaces = &self.spaces.all;
        let Intermediates { t1, dressed, vvoo, .. } = quantities;
        let mut changed = self.copy(&vvoo[i as usize])?;
        let ooov = &dressed[i as usize].ooov;
        spaces.add((&mut changed, "acki"), -1.0, (&t1[a as usize], "la"), (ooov, "lcki"))?;
        Ok(changed)
    }

    /// Returns the terms for `i`, `a` of spin up and `j`, `b` of spin down in which an electron
    /// changes its spin in each of the pairs `ib` and `ja`, in the order `ib|ja`:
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
        let mut w = self.tensor("ib|kc")?;
        add_block_permuted(w.labelled_mut("ibkc"), -1.0, of_i.labelled("bcki"));
        spaces.add((&mut w, "ibkc"), 1.0, (t, "ibld"), (&self.integrals.ovov_exchanged, "ldkc"))?;
        let mut rings = self.tensor("ib|ja")?;
        spaces.add((&mut rings, "ibja"), 1.0, (&w, "ibkc"), (t, "kcja"))?;
        spaces.add((&mut rings, "ibja"), -1.0, (t, "ibkc"), (&of_j, "ackj"))?;
        Ok(rings)
    }

    /// Adds `t_i^a t_j^b`, and `−t_i^b t_j^a` for two electrons with the same spin, to `doubles`,
    /// the amplitudes for the [`SPIN_PAIRS`] in the order `ij|ab`.
    fn add_singles_to_pairs(&self, doubles: &mut [BlockTensor; 3], t1: &[BlockTensor; 2]) -> Result<(), MemoryError> {
        let spaces = &self.spaces.all;
        for (doubles, [s, r]) in doubles.iter_mut().zip(SPIN_PAIRS) {
            let (t, u) = (&t1[s as usize], &t1[r as usize]);
            spaces.add((doubles, "ijab"), 1.0, (t, "ia"), (u, "jb"))?;
            if s == r {
                spaces.add((doubles, "ijab"), -1.0, (t, "ib"), (u, "ja"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use qc_integral::EriTensor;
    use qc_iteration::DiisVector;
    use qc_operator::{
        OperatorMatrix,
        kinetic,
        overlap,
    };
    use qc_orbital_integrals::OrbitalSet;
    use qc_symmetry::Irrep;
    use qc_tensor::IndexSpace;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::ccsd::CcsdAmplitudes;
    use crate::equations::tests::{
        basis,
        orbital_set,
    };
    use crate::equations::{
        Amplitudes,
        CcsdEquations,
    };
    use crate::spatial_blocks::tests::for_each_symmetry;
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
        spaces: &SpinSpaces,
    ) -> Amplitudes<'a> {
        let mut residuals = equations.numerators(amplitudes).unwrap();
        // The elements of the Fock matrices that `equations` takes to be orbital energies.
        let [f_oo, f_vv] = ["mi", "ae"].map(|labels| equations.fock_elements(labels, focks).unwrap());
        let (t1, t2) = (&amplitudes.singles, &amplitudes.doubles);
        let mut singles = SpinSum::new("ia", spaces, amplitudes.budget).unwrap();
        singles.add_product("", 1.0, (t1, "ie"), (&f_vv, "ae")).unwrap();
        singles.add_product("", -1.0, (t1, "ma"), (&f_oo, "mi")).unwrap();
        let mut doubles = SpinSum::new("ijab", spaces, amplitudes.budget).unwrap();
        doubles.add_product("ab", 1.0, (t2, "ijae"), (&f_vv, "be")).unwrap();
        doubles.add_product("ij", -1.0, (t2, "mjab"), (&f_oo, "mi")).unwrap();
        residuals.add_scaled(
            1.0,
            &Amplitudes {
                singles: singles.finish(),
                doubles: doubles.finish(),
                budget: amplitudes.budget,
            },
        );
        residuals
    }

    /// The same amplitudes in the form of `equations`, which have a single irrep.
    fn in_one_block<'a>(
        equations: &RestrictedOpenShellEquations<'a>,
        amplitudes: &Amplitudes<'a>,
    ) -> RestrictedOpenAmplitudes<'a> {
        // Both have the elements in the order of a dense tensor.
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
        }
    }

    #[test]
    fn test_equations_vs_spin_orbitals() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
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
            let equations = RestrictedOpenShellEquations::new(alpha, beta, focks, (&eri).into(), &budget).unwrap();
            let reference = CcsdEquations::with_coupling(alpha, beta, focks, (&eri).into(), &budget).unwrap();
            assert_eq!(equations.n_electrons(), 2 * numbers[0] + numbers[1]);
            assert_eq!(equations.n_electrons(), reference.n_electrons());
            let step = |residuals: &Amplitudes<'_>| {
                let (singles, doubles) = equations.spaces.with_zeros(&in_one_block(&equations, residuals)).unwrap();
                equations.step(&singles, &doubles).unwrap()
            };
            let compare = |computed: &RestrictedOpenAmplitudes<'_>, expected: &RestrictedOpenAmplitudes<'_>, name: &str| {
                for ((_, computed), (_, expected)) in computed.blocks().into_iter().zip(expected.blocks()) {
                    assert_approx_eq!(abs iter => computed, expected, 1e-12, "{numbers:?}, {name}");
                }
            };

            // Without the restriction, which the equations don't make use of.
            let spaces = SpinSpaces::new([alpha, beta]);
            let over_spin_orbitals = Amplitudes {
                singles: irregular("ia", &spaces, 0.7),
                doubles: irregular("ijab", &spaces, 1.2),
                budget: &budget,
            };
            let amplitudes = in_one_block(&equations, &over_spin_orbitals);
            assert_approx_eq!(
                abs => equations.energy(&amplitudes).unwrap(), reference.energy(&over_spin_orbitals).unwrap(), 1e-12,
                "{numbers:?}"
            );
            assert_approx_eq!(abs => amplitudes.norm(), over_spin_orbitals.norm(), 1e-13, "{numbers:?}");
            let (singles, doubles) = equations.residuals(&amplitudes).unwrap();
            let expected = residuals_over_spin_orbitals(&reference, &over_spin_orbitals, focks, &spaces);
            compare(&equations.step(&singles, &doubles).unwrap(), &step(&expected), "all terms");
            compare(
                &equations.first_order_amplitudes().unwrap(),
                &step(&reference.first_order_numerators().unwrap()),
                "first order",
            );
        }
    }

    /// Returns the orbitals of both spins, the same spatial ones as `occupied` and `empty`. The
    /// last occupied one of every second irrep is open.
    fn restricted_open(occupied: &OrbitalSet, empty: &OrbitalSet) -> [CorrelatedOrbitals; 2] {
        let mut open = Vec::new();
        for irrep in IndexSpace::from_irreps(&occupied.irreps).blocks().iter().step_by(2) {
            open.extend(occupied.irreps.iter().rposition(|other| *other == irrep.0));
        }
        let closed: Vec<usize> = (0..occupied.len()).filter(|i| !open.contains(i)).collect();
        let columns = [occupied.coefficients.as_slice(), empty.coefficients.as_slice()].concat();
        let all = OrbitalSet {
            coefficients: Matrix::from_column_major(occupied.coefficients.nrows(), occupied.len() + empty.len(), columns),
            energies: [occupied.energies.as_slice(), &empty.energies].concat(),
            irreps: [occupied.irreps.as_slice(), &empty.irreps].concat(),
        };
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
        for_each_symmetry(|name, sources, orbitals| {
            let [alpha, beta] = &restricted_open(&orbitals.occupied, &orbitals.empty);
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
                let equations = RestrictedOpenShellEquations::new(alpha, beta, focks.each_ref(), eri, &budget).unwrap();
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
}
