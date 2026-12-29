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

use std::ops::Range;

use qc_matrix::Matrix;
use qc_orbital_integrals::{
    CorrelatedOrbitals,
    EriSource,
};
use qc_tensor::{
    Tensor4,
    add_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::ccsd::Equations;
use crate::equations::Amplitudes;
use crate::spatial::{
    SpatialEquations,
    SpatialIntegrals,
    subtract_trace,
};
use crate::spin_tensor::{
    OrbitalCounts,
    Spin,
    SpinTensor,
};

mod projection;

use projection::project;

/// Upper limit of the energy differences `ε_i − ε_a` and `ε_i + ε_j − ε_a − ε_b` in Eₕ by which the
/// equations are divided.
///
/// The solution doesn't depend on them as long as they are negative. With the mean energies of both
/// spins they can be close to zero or positive for open orbitals.
const LARGEST_DIFFERENCE: f64 = -0.3;

/// The combinations of spins of two electrons, in the order of the blocks of a [`SpinTensor`].
const SPIN_PAIRS: [[Spin; 2]; 3] = [
    [Spin::Alpha, Spin::Alpha],
    [Spin::Alpha, Spin::Beta],
    [Spin::Beta, Spin::Beta],
];

/// The CCSD equations for restricted open-shell orbitals, projected on amplitudes `T` with
/// `S₊ T|0⟩ = 0`.
#[derive(Debug)]
pub(crate) struct RestrictedOpenShellEquations<'a> {
    integrals: SpatialIntegrals,
    /// The Fock matrices of spin up and spin down.
    focks: [Fock; 2],
    /// The orbitals of spin up and of spin down.
    orbitals: [&'a CorrelatedOrbitals; 2],
    counts: OrbitalCounts,
    budget: &'a MemoryBudget,
}

/// The Fock matrix of one spin over the occupied and empty orbitals, or what the single excitations
/// and the pairs change it to.
#[derive(Debug)]
struct Fock {
    /// `f_kc`
    ov: Matrix,
    /// `f_kj`
    oo: Matrix,
    /// `f_bc`
    vv: Matrix,
}

impl SpatialEquations for RestrictedOpenShellEquations<'_> {
    fn n_orbitals(&self) -> [usize; 2] {
        [self.counts.occupied[0], self.counts.empty[1]]
    }

    fn budget(&self) -> &MemoryBudget {
        self.budget
    }
}

impl<'a> RestrictedOpenShellEquations<'a> {
    /// Computes the integrals over the orbitals from the integrals `eri` over the basis functions.
    /// Integrals given by vectors are assembled completely.
    ///
    /// The orbitals of spin up and spin down must be the same spatial orbitals with the same
    /// energies, in the order of
    /// [`RestrictedOpenOrbitals::of_spins`](qc_orbital_integrals::RestrictedOpenOrbitals::of_spins).
    /// `focks` are the Fock matrices of both spins over the basis functions.
    pub(crate) fn new(
        alpha: &'a CorrelatedOrbitals,
        beta: &'a CorrelatedOrbitals,
        focks: [&Matrix; 2],
        eri: EriSource<'_>,
        budget: &'a MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let (o, v) = (&alpha.occupied, &beta.empty);
        Ok(Self {
            integrals: SpatialIntegrals::new(eri, o, v, budget)?,
            focks: focks.map(|fock| Fock {
                ov: o.transpose() * fock * v,
                oo: o.transpose() * fock * o,
                vv: v.transpose() * fock * v,
            }),
            orbitals: [alpha, beta],
            counts: OrbitalCounts {
                occupied: [o.ncols(), beta.occupied.ncols()],
                empty: [alpha.empty.ncols(), v.ncols()],
            },
            budget,
        })
    }

    /// Returns the change of the amplitudes from what is left of the equations.
    ///
    /// All amplitudes that the restriction relates have the same energy difference, because the
    /// orbital energies are the same for both spins. Dividing by them therefore keeps the
    /// restriction.
    fn step(&self, mut residuals: Amplitudes<'a>) -> Amplitudes<'a> {
        project(&mut residuals, self.counts.occupied[1]);
        residuals.divide_by_energies(self.orbitals, LARGEST_DIFFERENCE);
        residuals
    }
}

impl<'a> Equations for RestrictedOpenShellEquations<'a> {
    type Amplitudes = Amplitudes<'a>;

    fn n_electrons(&self) -> usize {
        self.counts.occupied.iter().sum()
    }

    /// Returns the first change of amplitudes that are zero. Their energy is not that of MP2 for
    /// open shells, because the Fock matrices are not diagonal.
    fn first_order_amplitudes(&self) -> Result<Amplitudes<'a>, MemoryError> {
        let mut doubles = [self.tensor("ijab")?, self.tensor("ijab")?, self.tensor("ijab")?];
        for (doubles, [s, r]) in doubles.iter_mut().zip(SPIN_PAIRS) {
            add_permuted(doubles.labelled_mut("ijab"), 1.0, self.integrals.ovov.labelled("iajb"));
            if s == r {
                add_permuted(doubles.labelled_mut("ijab"), -1.0, self.integrals.ovov.labelled("ibja"));
            }
        }
        let singles = [&self.focks[0].ov, &self.focks[1].ov];
        Ok(self.step(self.without_zeros(singles, &doubles)?))
    }

    /// Returns `Σ_ia f_ia t_i^a + Σ_ijab τ_ij^ab (ia|jb)`, where the first sum is over both spins
    /// and the second one over the pairs of spins, with a factor 1/2 for equal spins.
    fn energy(&self, amplitudes: &Amplitudes<'a>) -> Result<f64, MemoryError> {
        let (t1, mut tau) = self.with_zeros(amplitudes)?;
        self.add_singles_to_pairs(&mut tau, &t1)?;
        let mut pairs = self.tensor("iajb")?;
        for (tau, [s, r]) in tau.iter().zip(SPIN_PAIRS) {
            let factor = if s == r { 0.5 } else { 1.0 };
            add_permuted(pairs.labelled_mut("iajb"), factor, tau.labelled("ijab"));
        }
        let integrals = self.integrals.ovov.as_slice().iter();
        let of_pairs: f64 = pairs.as_slice().iter().zip(integrals).map(|(t, v)| t * v).sum();
        let [alpha, beta] = Spin::BOTH.map(|s| self.focks[s as usize].ov.elementwise_dot(&t1[s as usize]));
        Ok(alpha + beta + of_pairs)
    }

    fn updated(&self, amplitudes: &Amplitudes<'a>) -> Result<Amplitudes<'a>, MemoryError> {
        let mut updated = self.step(self.residuals(amplitudes)?);
        updated.add_scaled(1.0, amplitudes);
        Ok(updated)
    }
}

/// The amplitudes of the double excitations as matrices over pairs of an occupied and an empty
/// orbital.
#[derive(Debug)]
struct PairAmplitudes {
    /// `t_ij^ab` in the order `iajb`, for the [`SPIN_PAIRS`] of `ia` and `jb`.
    direct: [Tensor4; 3],
    /// `t_ij^ab` for `i`, `a` of spin up and `j`, `b` of spin down, in the order `ibja`.
    crossed: Tensor4,
    /// `Σ t_ki^ca` over both spins of `kc`, in the order `kcia`, for each spin of `ia`.
    summed: [Tensor4; 2],
}

impl PairAmplitudes {
    /// Returns the matrices of `doubles`, the `t_ij^ab` in the order `ijab`.
    fn new(equations: &RestrictedOpenShellEquations<'_>, doubles: &[Tensor4; 3]) -> Result<Self, MemoryError> {
        let ordered = |doubles: &Tensor4, labels: &str| {
            let mut pairs = equations.tensor(labels)?;
            add_permuted(pairs.labelled_mut(labels), 1.0, doubles.labelled("ijab"));
            Ok::<_, MemoryError>(pairs)
        };
        let [same_alpha, opposite, same_beta] = doubles;
        let mut summed = [ordered(same_alpha, "iajb")?, ordered(same_beta, "iajb")?];
        add_permuted(summed[0].labelled_mut("kcia"), 1.0, opposite.labelled("ikac"));
        add_permuted(summed[1].labelled_mut("kcia"), 1.0, opposite.labelled("kica"));
        Ok(Self {
            direct: [
                ordered(same_alpha, "iajb")?,
                ordered(opposite, "iajb")?,
                ordered(same_beta, "iajb")?,
            ],
            crossed: ordered(opposite, "ibja")?,
            summed,
        })
    }

    /// Returns the amplitudes with the pair `row` of spin `s` and the pair `column` of spin `r`,
    /// and the names of their indices.
    fn of_spins(&self, (s, row): (Spin, &str), (r, column): (Spin, &str)) -> (&Tensor4, String) {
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
    /// `Y_iakc`
    y: Tensor4,
    /// `F_kc`, `F_kj` and `F_bc`
    fock: Fock,
    /// `(ki|lc)~` in the order `lcki`, where only `i` is changed.
    ooov: Tensor4,
}

/// The amplitudes and what is made of them, with the index of the spin in arrays of two and the
/// [`SPIN_PAIRS`] in arrays of three.
#[derive(Debug)]
struct Intermediates {
    /// `t_i^a`
    t1: [Matrix; 2],
    t2: PairAmplitudes,
    /// `τ_ij^ab` in the order `ijab`.
    tau: [Tensor4; 3],
    dressed: [Dressed; 2],
}

impl<'a> RestrictedOpenShellEquations<'a> {
    /// Returns all terms of the equations, which are zero for a solution without the restriction.
    /// Only their [projection](project) is meaningful, because the sums over pairs of empty
    /// orbitals are put where they need the fewest operations (see
    /// [`Ladder::add_to_projected`](crate::ladder::Ladder::add_to_projected)).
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
    fn residuals(&self, amplitudes: &Amplitudes<'a>) -> Result<Amplitudes<'a>, MemoryError> {
        let (t1, mut tau) = self.with_zeros(amplitudes)?;
        let t2 = PairAmplitudes::new(self, &tau)?;
        self.add_singles_to_pairs(&mut tau, &t1)?;
        let sum = t1[0].clone() + &t1[1];
        let dressed = [
            self.dressed(Spin::Alpha, &t1[0], &sum, &t2)?,
            self.dressed(Spin::Beta, &t1[1], &sum, &t2)?,
        ];
        let quantities = Intermediates { t1, t2, tau, dressed };
        let singles = [
            self.singles(Spin::Alpha, &sum, &quantities)?,
            self.singles(Spin::Beta, &sum, &quantities)?,
        ];
        let doubles = self.doubles(quantities)?;
        self.without_zeros([&singles[0], &singles[1]], &doubles)
    }

    /// Returns the quantities for the spin `s` from its amplitudes `t` and the `sum` of those of
    /// both spins.
    fn dressed(&self, s: Spin, t: &Matrix, sum: &Matrix, t2: &PairAmplitudes) -> Result<Dressed, MemoryError> {
        let SpatialIntegrals {
            ovoo,
            ovov,
            ovov_exchanged,
            vvov,
            ..
        } = &self.integrals;
        let (fock, summed) = (&self.focks[s as usize], &t2.summed[s as usize]);

        // Y_iakc = t_i^d (ad|kc)
        let mut y = self.tensor("iakc")?;
        self.add((&mut y, "iakc"), 1.0, (t, "id"), (vvov, "dakc"))?;
        // F_kc = f_kc + (t_l^d of both spins) (kc|ld) − t_l^d (kd|lc)
        let mut ov = fock.ov.clone();
        self.add((&mut ov, "kc"), 1.0, (sum, "ld"), (ovov, "kcld"))?;
        self.add((&mut ov, "kc"), -1.0, (t, "ld"), (ovov_exchanged, "kcld"))?;
        // F_kj = f_kj + (t_l^c of both spins) (kj|lc) − t_l^c (kc|lj) + t_j^c F_kc + N_lc,jd
        // (kd|lc)
        let mut oo = fock.oo.clone();
        self.add((&mut oo, "kj"), 1.0, (sum, "lc"), (ovoo, "lckj"))?;
        self.add((&mut oo, "kj"), -1.0, (t, "lc"), (ovoo, "kclj"))?;
        self.add((&mut oo, "kj"), 1.0, (&ov, "kc"), (t, "jc"))?;
        self.add((&mut oo, "kj"), 1.0, (summed, "lcjd"), (ovov, "lckd"))?;
        // F_bc = f_bc + (t_k^d of both spins) (bc|kd) − t_k^d (bd|kc) − N_ld,kb (ld|kc),
        // without −t_k^b F_kc
        let mut vv = fock.vv.clone();
        self.add((&mut vv, "bc"), 1.0, (sum, "kd"), (vvov, "bckd"))?;
        subtract_trace(&mut vv, &y);
        self.add((&mut vv, "bc"), -1.0, (summed, "ldkb"), (ovov, "ldkc"))?;
        // (ki|lc)~ = (ki|lc) + t_i^d (kd|lc)
        let mut ooov = self.tensor("lcki")?;
        ooov.as_mut_slice().copy_from_slice(ovoo.as_slice());
        self.add((&mut ooov, "lcki"), 1.0, (ovov, "lckd"), (t, "id"))?;
        Ok(Dressed {
            y,
            fock: Fock { ov, oo, vv },
            ooov,
        })
    }

    /// Returns the terms of the equations of the single excitations with spin `s`. `sum` has the
    /// amplitudes `t_i^a` summed over both spins.
    fn singles(&self, s: Spin, sum: &Matrix, quantities: &Intermediates) -> Result<Matrix, MemoryError> {
        let SpatialIntegrals {
            ovoo,
            vvoo,
            ovov,
            vvov_exchanged,
            ..
        } = &self.integrals;
        let Intermediates { t1, t2, dressed, .. } = quantities;
        let (t, summed) = (&t1[s as usize], &t2.summed[s as usize]);
        let fock = &dressed[s as usize].fock;

        // f_ia + (t_k^c of both spins) (ia|kc) − t_k^c (ac|ki) + t_i^c F_ac − t_k^a F_ki
        let mut singles = self.focks[s as usize].ov.clone();
        self.add((&mut singles, "ia"), 1.0, (sum, "kc"), (ovov, "kcia"))?;
        self.add((&mut singles, "ia"), -1.0, (t, "kc"), (vvoo, "acki"))?;
        self.add((&mut singles, "ia"), 1.0, (t, "ic"), (&fock.vv, "ac"))?;
        self.add((&mut singles, "ia"), -1.0, (&fock.oo, "ki"), (t, "ka"))?;
        // + t_ik^ac F_kc for both spins of kc
        for q in Spin::BOTH {
            let (amplitudes, labels) = t2.of_spins((s, "ia"), (q, "kc"));
            let f_ov = &dressed[q as usize].fock.ov;
            self.add((&mut singles, "ia"), 1.0, (amplitudes, &labels), (f_ov, "kc"))?;
        }
        // + N_kc,id (ad|kc) − N_lc,ka (ki|lc). The parts of (ad|kc)~ and (ki|lc)~ with t_l^a and
        // t_i^d are the terms of F_ki and F_ac with N.
        self.add((&mut singles, "ia"), 1.0, (summed, "kcid"), (vvov_exchanged, "cdka"))?;
        self.add((&mut singles, "ia"), -1.0, (summed, "lcka"), (ovoo, "lcki"))?;
        Ok(singles)
    }

    /// Returns the terms of the equations of the double excitations for the [`SPIN_PAIRS`] in the
    /// order `ijab`.
    fn doubles(&self, quantities: Intermediates) -> Result<[Tensor4; 3], MemoryError> {
        let SpatialIntegrals {
            ovoo, oooo, ovov, vvvv, ..
        } = &self.integrals;
        let mut doubles = [self.tensor("ijab")?, self.tensor("ijab")?, self.tensor("ijab")?];
        let Intermediates { t1, tau, .. } = &quantities;
        // τ_ij^cd (ac|bd)
        vvvv.add_to_projected(&mut doubles, tau, self.counts, self.budget)?;
        for ((doubles, tau), [s, r]) in doubles.iter_mut().zip(tau).zip(SPIN_PAIRS) {
            // τ_kl^ab B_klij with B_klij = (ki|lj)~ + ½ t_ij^cd (kc|ld) for the same spin, which is
            // (ki|lj) + t_i^c (kc|lj) + t_j^c (ki|lc) + ½ τ_ij^cd (kc|ld). For different spins the
            // factor is 1.
            let factor = if s == r { 0.5 } else { 1.0 };
            let mut b = self.tensor("klij")?;
            add_permuted(b.labelled_mut("klij"), 1.0, oooo.labelled("kilj"));
            self.add((&mut b, "klij"), 1.0, (&t1[s as usize], "ic"), (ovoo, "kclj"))?;
            self.add((&mut b, "klij"), 1.0, (&t1[r as usize], "jc"), (ovoo, "lcki"))?;
            self.add((&mut b, "klij"), factor, (tau, "ijcd"), (ovov, "kcld"))?;
            self.add((doubles, "ijab"), 1.0, (&b, "klij"), (tau, "klab"))?;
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
                add_permuted(target.labelled_mut("ijab"), sign, same.labelled(labels));
            }
            let labels = match s {
                Spin::Alpha => "iajb",
                Spin::Beta => "jbia",
            };
            add_permuted(opposite.labelled_mut("ijab"), 1.0, other.labelled(labels));
        }
        let crossed = self.crossed_rings(quantities)?;
        add_permuted(opposite.labelled_mut("ijab"), 1.0, crossed.labelled("ibja"));
        Ok(doubles)
    }

    /// Returns `X_ij^ab` of [`doubles`](Self::doubles) in the order `iajb`, for `ia` of spin `s` and
    /// `jb` of the same and of the other spin.
    ///
    /// The integrals of each pair `jb` or `kc` with `ia` are changed only by the amplitudes of
    /// spin `s`, apart from those in `Z_kbij`.
    fn halves_of_doubles(&self, s: Spin, quantities: &Intermediates) -> Result<[Tensor4; 2], MemoryError> {
        let SpatialIntegrals {
            ovoo,
            vvoo,
            ovov,
            vvov_exchanged,
            ..
        } = &self.integrals;
        let Intermediates { t1, t2, tau, dressed } = quantities;
        let Dressed { y, fock, .. } = &dressed[s as usize];
        let t = &t1[s as usize];
        let w = self.ring_intermediates(s, quantities)?;
        // F_ac − t_k^a F_kc
        let mut f_vv = fock.vv.clone();
        self.add((&mut f_vv, "ac"), -1.0, (t, "ka"), (&fock.ov, "kc"))?;

        let half = |r: Spin| {
            // Terms that are already antisymmetric in one of the pairs occur twice for the same
            // spin.
            let factor = if s == r { 0.5 } else { 1.0 };
            // ½ (ia|jb) + t_i^c (ac|jb)
            let mut half = self.tensor("iajb")?;
            add_permuted(half.labelled_mut("iajb"), 0.5, ovov.labelled("iajb"));
            add_permuted(half.labelled_mut("iajb"), 1.0, y.labelled("iajb"));
            // t_ij^cb (F_ac − t_k^a F_kc) − t_kj^ab F_ki
            let (amplitudes, labels) = t2.of_spins((s, "ic"), (r, "jb"));
            self.add((&mut half, "iajb"), factor, (&f_vv, "ac"), (amplitudes, &labels))?;
            let (amplitudes, labels) = t2.of_spins((s, "ka"), (r, "jb"));
            self.add((&mut half, "iajb"), -factor, (&fock.oo, "ki"), (amplitudes, &labels))?;
            // W_iakc t_kj^cb for both spins of kc
            for q in Spin::BOTH {
                let (amplitudes, labels) = t2.of_spins((q, "kc"), (r, "jb"));
                self.add((&mut half, "iajb"), 1.0, (&w[q as usize], "iakc"), (amplitudes, &labels))?;
            }
            // −t_k^a Z_kbij with Z_kbij = (ki|jb) + t_i^c (kc|jb) + t_j^d (ki|bd) + τ_ij^cd (kc|bd)
            let mut z = self.tensor("ijkb")?;
            add_permuted(z.labelled_mut("ijkb"), 1.0, ovoo.labelled("jbki"));
            self.add((&mut z, "ijkb"), 1.0, (t, "ic"), (ovov, "kcjb"))?;
            self.add((&mut z, "ijkb"), 1.0, (&t1[r as usize], "jd"), (vvoo, "bdki"))?;
            let (tau, labels) = match (s, r) {
                (Spin::Alpha, Spin::Alpha) => (&tau[0], "ijcd"),
                (Spin::Alpha, Spin::Beta) => (&tau[1], "ijcd"),
                (Spin::Beta, Spin::Alpha) => (&tau[1], "jidc"),
                (Spin::Beta, Spin::Beta) => (&tau[2], "ijcd"),
            };
            self.add((&mut z, "ijkb"), factor, (tau, labels), (vvov_exchanged, "cdkb"))?;
            self.add((&mut half, "iajb"), -1.0, (t, "ka"), (&z, "ijkb"))?;
            Ok(half)
        };
        Ok(match s {
            Spin::Alpha => [half(Spin::Alpha)?, half(Spin::Beta)?],
            Spin::Beta => [half(Spin::Beta)?, half(Spin::Alpha)?],
        })
    }

    /// Returns `W_iakc` in the order `iakc` for `ia` of spin `s` and each spin of `kc`:
    /// `(ai|kc)~ + ½ N_ld,ia (ld|kc) − ½ t_il^ad (kd|lc)`, and `−(ki|ac)~` if the spins are equal.
    fn ring_intermediates(&self, s: Spin, quantities: &Intermediates) -> Result<[Tensor4; 2], MemoryError> {
        let SpatialIntegrals {
            ovov, ovov_exchanged, ..
        } = &self.integrals;
        let Intermediates { t1, t2, dressed, .. } = quantities;
        let Dressed { y, ooov, .. } = &dressed[s as usize];

        // (ai|kc)~ = (ai|kc) + Y_iakc − t_l^a (li|kc)~
        let mut direct = self.tensor("iakc")?;
        add_permuted(direct.labelled_mut("iakc"), 1.0, ovov.labelled("iakc"));
        add_permuted(direct.labelled_mut("iakc"), 1.0, y.labelled("iakc"));
        self.add((&mut direct, "iakc"), -1.0, (&t1[s as usize], "la"), (ooov, "kcli"))?;
        self.add((&mut direct, "iakc"), 0.5, (&t2.summed[s as usize], "ldia"), (ovov, "ldkc"))?;

        let mut other = self.tensor("iakc")?;
        other.as_mut_slice().copy_from_slice(direct.as_slice());
        let mut w = match s {
            Spin::Alpha => [direct, other],
            Spin::Beta => [other, direct],
        };
        for q in Spin::BOTH {
            let (amplitudes, labels) = t2.of_spins((s, "ia"), (q, "ld"));
            self.add(
                (&mut w[q as usize], "iakc"),
                -0.5,
                (amplitudes, &labels),
                (ovov_exchanged, "ldkc"),
            )?;
        }
        let exchange = self.exchange_integrals([s, s], quantities)?;
        add_permuted(w[s as usize].labelled_mut("iakc"), -1.0, exchange.labelled("acki"));
        Ok(w)
    }

    /// Returns `(ki|ac)~ = (ki|ac) + t_i^d (kd|ac) − t_l^a (ki|lc)~` in the order `acki`, for `i`
    /// and `a` of the given spins.
    fn exchange_integrals(&self, [i, a]: [Spin; 2], quantities: &Intermediates) -> Result<Tensor4, MemoryError> {
        let SpatialIntegrals { vvoo, vvov, .. } = &self.integrals;
        let Intermediates { t1, dressed, .. } = quantities;
        let mut changed = self.tensor("acki")?;
        changed.as_mut_slice().copy_from_slice(vvoo.as_slice());
        self.add((&mut changed, "acki"), 1.0, (&t1[i as usize], "id"), (vvov, "ackd"))?;
        let ooov = &dressed[i as usize].ooov;
        self.add((&mut changed, "acki"), -1.0, (&t1[a as usize], "la"), (ooov, "lcki"))?;
        Ok(changed)
    }

    /// Returns the terms for `i`, `a` of spin up and `j`, `b` of spin down in which an electron
    /// changes its spin in each of the pairs `ib` and `ja`, in the order `ibja`:
    ///
    /// `−(ki|bc)~ t_kj^ac − t_ik^cb (kj|ac)~ + t_il^db (kd|lc) t_kj^ac`
    fn crossed_rings(&self, quantities: Intermediates) -> Result<Tensor4, MemoryError> {
        use Spin::{
            Alpha,
            Beta,
        };
        let of_i = self.exchange_integrals([Alpha, Beta], &quantities)?;
        let of_j = self.exchange_integrals([Beta, Alpha], &quantities)?;
        let t = &quantities.t2.crossed;
        let mut w = self.tensor("ibkc")?;
        add_permuted(w.labelled_mut("ibkc"), -1.0, of_i.labelled("bcki"));
        self.add((&mut w, "ibkc"), 1.0, (t, "ibld"), (&self.integrals.ovov_exchanged, "ldkc"))?;
        let mut rings = self.tensor("ibja")?;
        self.add((&mut rings, "ibja"), 1.0, (&w, "ibkc"), (t, "kcja"))?;
        self.add((&mut rings, "ibja"), -1.0, (t, "ibkc"), (&of_j, "ackj"))?;
        Ok(rings)
    }

    /// Adds `t_i^a t_j^b`, and `−t_i^b t_j^a` for two electrons with the same spin, to `doubles`,
    /// the amplitudes for the [`SPIN_PAIRS`] in the order `ijab`.
    fn add_singles_to_pairs(&self, doubles: &mut [Tensor4; 3], t1: &[Matrix; 2]) -> Result<(), MemoryError> {
        for (doubles, [s, r]) in doubles.iter_mut().zip(SPIN_PAIRS) {
            let (t, u) = (&t1[s as usize], &t1[r as usize]);
            self.add((doubles, "ijab"), 1.0, (t, "ia"), (u, "jb"))?;
            if s == r {
                self.add((doubles, "ijab"), -1.0, (t, "ib"), (u, "ja"))?;
            }
        }
        Ok(())
    }

    /// Returns `amplitudes` over all occupied and empty orbitals, with zeros for the excitations
    /// that a spin doesn't have: `t_i^a` for both spins, and `t_ij^ab` in the order `ijab` for the
    /// [`SPIN_PAIRS`].
    fn with_zeros(&self, amplitudes: &Amplitudes<'_>) -> Result<([Matrix; 2], [Tensor4; 3]), MemoryError> {
        let mut singles = [self.matrix("ia"), self.matrix("ia")];
        for (all, block) in singles.iter_mut().zip(&amplitudes.singles.blocks) {
            for_each_run(&block.dims, &self.dims::<2>("ia"), |stored, padded| {
                all.as_mut_slice()[padded].copy_from_slice(&block.values[stored]);
            });
        }
        let mut doubles = [self.tensor("ijab")?, self.tensor("ijab")?, self.tensor("ijab")?];
        for (all, block) in doubles.iter_mut().zip(&amplitudes.doubles.blocks) {
            for_each_run(&block.dims, &all.dims(), |stored, padded| {
                all.as_mut_slice()[padded].copy_from_slice(&block.values[stored]);
            });
        }
        Ok((singles, doubles))
    }

    /// The opposite of [`with_zeros`](Self::with_zeros): leaves out the elements for excitations
    /// that a spin doesn't have.
    fn without_zeros(&self, singles: [&Matrix; 2], doubles: &[Tensor4; 3]) -> Result<Amplitudes<'a>, MemoryError> {
        let mut result = Amplitudes {
            singles: SpinTensor::zeros("ia", self.counts, self.budget)?,
            doubles: SpinTensor::zeros("ijab", self.counts, self.budget)?,
            budget: self.budget,
        };
        for (all, block) in singles.into_iter().zip(&mut result.singles.blocks) {
            for_each_run(&block.dims, &self.dims::<2>("ia"), |stored, padded| {
                block.values[stored].copy_from_slice(&all.as_slice()[padded]);
            });
        }
        for (all, block) in doubles.iter().zip(&mut result.doubles.blocks) {
            for_each_run(&block.dims, &all.dims(), |stored, padded| {
                block.values[stored].copy_from_slice(&all.as_slice()[padded]);
            });
        }
        Ok(result)
    }
}

/// Calls `copy` with the positions of each run of elements that follow each other both in the
/// amplitudes of certain spins, with the dimensions `part`, and in those over all orbitals, with
/// the dimensions `all`.
///
/// The dimensions are those of `ia` or `ijab`. The occupied orbitals of a spin are the first ones
/// of all, its empty orbitals the last ones.
fn for_each_run(part: &[usize], all: &[usize], mut copy: impl FnMut(Range<usize>, Range<usize>)) {
    let over_pairs = |dims: &[usize]| match *dims {
        [i, a] => [i, 1, a, 1],
        [i, j, a, b] => [i, j, a, b],
        _ => unreachable!("amplitudes have two or four indices"),
    };
    let ([n_i, n_j, n_a, n_b], [all_i, all_j, all_a, all_b]) = (over_pairs(part), over_pairs(all));
    for b in 0..n_b {
        for a in 0..n_a {
            for j in 0..n_j {
                let stored = n_i * (j + n_j * (a + n_a * b));
                let padded = all_i * (j + all_j * (all_a - n_a + a + all_a * (all_b - n_b + b)));
                copy(stored..stored + n_i, padded..padded + n_i);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_integral::EriTensor;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::CcsdEquations;
    use crate::equations::tests::basis;
    use crate::spin_tensor::SpinSum;
    use crate::spin_tensor::tests::irregular;

    /// Irregular orbitals over the functions of [`basis`] for spin up and spin down, which are the
    /// same `n_closed`, `n_open` and `n_empty` spatial ones. The equations hold for any orbitals,
    /// they need not be orthogonal.
    fn orbitals([n_closed, n_open, n_empty]: [usize; 3]) -> [CorrelatedOrbitals; 2] {
        let correlated = |n_occupied: usize| {
            let set = |orbitals: Range<usize>| {
                let coefficient = |i: usize, p: usize| (0.4 + 1.3 * i as f64 + 2.9 * (orbitals.start + p) as f64).sin();
                let energies = orbitals.clone().map(|p| 0.37 * p as f64 - 1.0).collect();
                (Matrix::from_fn(5, orbitals.len(), coefficient), energies)
            };
            let (occupied, occupied_energies) = set(0..n_occupied);
            let (empty, empty_energies) = set(n_occupied..n_closed + n_open + n_empty);
            CorrelatedOrbitals {
                occupied,
                occupied_energies,
                empty,
                empty_energies,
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
        counts: OrbitalCounts,
    ) -> Amplitudes<'a> {
        let mut residuals = equations.numerators(amplitudes).unwrap();
        // The elements of the Fock matrices that `equations` takes to be orbital energies.
        let [f_oo, f_vv] = ["mi", "ae"].map(|labels| equations.fock_elements(labels, focks).unwrap());
        let (t1, t2) = (&amplitudes.singles, &amplitudes.doubles);
        let mut singles = SpinSum::new("ia", counts, amplitudes.budget).unwrap();
        singles.add_product("", 1.0, (t1, "ie"), (&f_vv, "ae")).unwrap();
        singles.add_product("", -1.0, (t1, "ma"), (&f_oo, "mi")).unwrap();
        let mut doubles = SpinSum::new("ijab", counts, amplitudes.budget).unwrap();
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
            let compare = |mut computed: Amplitudes<'_>, mut expected: Amplitudes<'_>, name: &str| {
                project(&mut computed, numbers[0]);
                project(&mut expected, numbers[0]);
                let blocks = |amplitudes: Amplitudes<'_>| [amplitudes.singles.blocks, amplitudes.doubles.blocks];
                let expected = blocks(expected).into_iter().flatten();
                for (computed, expected) in blocks(computed).into_iter().flatten().zip(expected) {
                    assert_eq!(computed.spins, expected.spins);
                    assert_approx_eq!(
                        abs iter => computed.values, expected.values, 1e-12, "{numbers:?}, {name}, {:?}", expected.spins
                    );
                }
            };

            // Without the restriction, which the equations don't make use of.
            let amplitudes = Amplitudes {
                singles: irregular("ia", equations.counts, 0.7),
                doubles: irregular("ijab", equations.counts, 1.2),
                budget: &budget,
            };
            let energies = [equations.energy(&amplitudes), reference.energy(&amplitudes)].map(Result::unwrap);
            assert_approx_eq!(abs => energies[0], energies[1], 1e-12, "{numbers:?}");
            compare(
                equations.residuals(&amplitudes).unwrap(),
                residuals_over_spin_orbitals(&reference, &amplitudes, focks, equations.counts),
                "all terms",
            );

            let mut first = reference.first_order_numerators().unwrap();
            project(&mut first, numbers[0]);
            first.divide_by_energies([alpha, beta], LARGEST_DIFFERENCE);
            compare(equations.first_order_amplitudes().unwrap(), first, "first order");
        }
    }
}
