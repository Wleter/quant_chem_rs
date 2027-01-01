//! The CCSD equations of a closed shell over spatial orbitals.
//!
//! In a closed shell all amplitudes follow from those of one electron with spin up and one with
//! spin down, `t_ij^ab` for the excitation of `i↑` to `a↑` and `j↓` to `b↓`. They are unchanged if
//! both pairs are exchanged, `t_ij^ab = t_ji^ba`, and those of two electrons with the same spin are
//! `t_ij^ab − t_ij^ba`. After the sums over spin only the spatial orbitals are left.
//!
//! Integrals are in chemists' notation, `(pq|rs)`. All quantities are totally symmetric, and only
//! their elements that don't vanish by symmetry are stored. The order of the indices of a tensor is
//! given by their names, with a bar between those of the rows and those of the columns (see
//! [`BlockTensor`]).
//!
//! The equations are written for real orbitals. For those with a definite angular momentum about
//! the axis of a linear molecule they are the same, see [`spatial_blocks`](crate::spatial_blocks).

use qc_iteration::DiisVector;
use qc_orbital_integrals::{
    BlockSource,
    CorrelatedOrbitals,
    OrbitalSet,
};
use qc_parallel::Threads;
use qc_tensor::{
    BlockTensor,
    add_block_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::CcsdError;
use crate::block_ladder::four;
use crate::ccsd::{
    CcsdAmplitudes,
    Equations,
};
use crate::spatial_blocks::{
    BlockIntegrals,
    OrbitalSpaces,
    PURPOSE,
    add_trace,
    divide_by_energies,
};
use crate::triples::Triples;

/// The amplitudes of the excitations of one and two electrons of a closed shell.
#[derive(Debug)]
pub(crate) struct ClosedShellAmplitudes<'a> {
    /// `t_i^a` in the order `i|a`.
    singles: BlockTensor,
    /// `t_ij^ab` in the order `ij|ab`.
    doubles: BlockTensor,
    /// The budget from which copies are reserved.
    budget: &'a MemoryBudget,
}

impl CcsdAmplitudes for ClosedShellAmplitudes<'_> {
    fn subtract(&mut self, other: &Self) {
        for (block, (_, other)) in self.blocks_mut().into_iter().zip(other.blocks()) {
            for (x, y) in block.iter_mut().zip(other) {
                *x -= y;
            }
        }
    }

    fn norm(&self) -> f64 {
        // The pairs of equal spins, Σ_{i<j, a<b} (t_ij^ab − t_ij^ba)² for each spin, and those of
        // different spins, Σ_ijab (t_ij^ab)², are together Σ_ijab t_ij^ab (2 t_ij^ab − t_ij^ba).
        let mut doubles = 0.0;
        for direct in self.doubles.sub_blocks() {
            let [i, j, a, b] = four(&direct.irreps);
            let exchanged = self.doubles.sub_block(&[i, j, b, a]);
            let [n_i, n_j, n_a, n_b] = four(&direct.dims);
            // The pairs ij of these irreps are the same consecutive rows for ab and ba.
            for b in 0..n_b {
                for a in 0..n_a {
                    let direct = &direct.values[a * direct.strides[2] + b * direct.strides[3]..];
                    let exchanged = &exchanged.values[b * exchanged.strides[2] + a * exchanged.strides[3]..];
                    let terms = direct.iter().zip(exchanged).map(|(x, y)| x * (2.0 * x - y));
                    doubles += terms.take(n_i * n_j).sum::<f64>();
                }
            }
        }
        (self.singles_norm().powi(2) + doubles).sqrt()
    }

    /// Returns `√(2 Σ_ia (t_i^a)²)`.
    fn singles_norm(&self) -> f64 {
        let singles = self.singles.as_slice();
        (2.0 * singles.iter().map(|x| x * x).sum::<f64>()).sqrt()
    }
}

/// Scalar products count the single excitations of both spins and the double excitations of two
/// electrons with different spins, which determine all others.
impl DiisVector for ClosedShellAmplitudes<'_> {
    type Error = CcsdError;

    fn try_clone(&self) -> Result<Self, CcsdError> {
        let purpose = "DIIS history of the coupled-cluster amplitudes";
        Ok(Self {
            singles: self.singles.try_clone(self.budget, purpose)?,
            doubles: self.doubles.try_clone(self.budget, purpose)?,
            budget: self.budget,
        })
    }

    fn blocks(&self) -> Vec<(f64, &[f64])> {
        vec![(2.0, self.singles.as_slice()), (1.0, self.doubles.as_slice())]
    }

    fn blocks_mut(&mut self) -> Vec<&mut [f64]> {
        vec![self.singles.as_mut_slice(), self.doubles.as_mut_slice()]
    }
}

/// The CCSD equations of a closed shell, for orbitals that hold two electrons each and diagonalise
/// the Fock matrix.
#[derive(Debug)]
pub(crate) struct ClosedShellEquations<'a> {
    integrals: BlockIntegrals,
    /// `2 (kc|ld) − (kd|lc)` in the order `kc|ld`.
    ovov_combined: BlockTensor,
    occupied: OrbitalSet,
    empty: OrbitalSet,
    spaces: OrbitalSpaces<'a>,
}

impl<'a> ClosedShellEquations<'a> {
    /// Computes the integrals over `orbitals` from the integrals `eri` over the basis functions or
    /// over symmetry-adapted ones. Integrals given by vectors are assembled completely.
    pub(crate) fn new(
        orbitals: &CorrelatedOrbitals,
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        // The equations need the conjugate of each orbital. Orbitals of equal energy in an irrep
        // can be chosen differently for m and −m, so this doesn't follow from the closed shell
        // alone.
        let [occupied, empty] = [&orbitals.occupied, &orbitals.empty].map(|set| eri.arranged(set).with_equal_pairs());
        let spaces = OrbitalSpaces::new(&occupied, &empty, budget, threads);
        let integrals = BlockIntegrals::new(eri, &occupied, &empty, &spaces)?;
        let mut ovov_combined = spaces.tensor("kc|ld")?;
        for (factor, source) in [(2.0, &integrals.ovov), (-1.0, &integrals.ovov_exchanged)] {
            add_block_permuted(
                ovov_combined.labelled_mut("kcld"),
                factor,
                source.labelled("kcld"),
                spaces.threads,
            );
        }
        Ok(Self {
            integrals,
            ovov_combined,
            occupied,
            empty,
            spaces,
        })
    }

    /// Returns `t_ij^ab + t_i^a t_j^b`.
    fn pair_amplitudes(&self, amplitudes: &ClosedShellAmplitudes<'_>) -> Result<BlockTensor, MemoryError> {
        let spaces = &self.spaces;
        let ClosedShellAmplitudes { singles, doubles, .. } = amplitudes;
        let mut tau = doubles.try_clone(spaces.budget, PURPOSE)?;
        spaces.add((&mut tau, "ijab"), 1.0, (singles, "ia"), (singles, "jb"))?;
        Ok(tau)
    }

    /// Returns the sum for the excitations of three electrons, for `amplitudes` that solve the
    /// equations.
    ///
    /// All integrals and amplitudes that it doesn't need are freed.
    pub(crate) fn into_triples(self, amplitudes: ClosedShellAmplitudes<'a>) -> Result<Triples<'a>, MemoryError> {
        let Self {
            integrals,
            occupied,
            empty,
            spaces,
            ovov_combined,
        } = self;
        drop(ovov_combined);
        let ClosedShellAmplitudes { singles, doubles, .. } = amplitudes;
        let source = integrals.into_triples_source(singles, doubles);
        Triples::new(source, [&occupied, &empty], &spaces)
    }

    /// Returns the amplitudes with the given products of amplitudes and differences of orbital
    /// energies.
    fn divided(&self, mut singles: BlockTensor, mut doubles: BlockTensor) -> ClosedShellAmplitudes<'a> {
        let (i, a) = (&self.occupied, &self.empty);
        divide_by_energies(&mut singles, &[i, a], f64::INFINITY);
        divide_by_energies(&mut doubles, &[i, i, a, a], f64::INFINITY);
        ClosedShellAmplitudes {
            singles,
            doubles,
            budget: self.spaces.budget,
        }
    }
}

impl<'a> Equations for ClosedShellEquations<'a> {
    type Amplitudes = ClosedShellAmplitudes<'a>;

    fn n_electrons(&self) -> usize {
        2 * self.occupied.len()
    }

    /// Returns `t_i^a = 0` and `t_ij^ab = (ia|jb) / (ε_i + ε_j − ε_a − ε_b)`.
    fn first_order_amplitudes(&self) -> Result<Self::Amplitudes, MemoryError> {
        let spaces = &self.spaces;
        let mut doubles = spaces.tensor("ij|ab")?;
        add_block_permuted(
            doubles.labelled_mut("ijab"),
            1.0,
            self.integrals.ovov.labelled("iajb"),
            spaces.threads,
        );
        Ok(self.divided(spaces.tensor("i|a")?, doubles))
    }

    /// Returns `Σ_ijab (t_ij^ab + t_i^a t_j^b) (2 (ia|jb) − (ib|ja))`.
    fn energy(&self, amplitudes: &Self::Amplitudes) -> Result<f64, MemoryError> {
        let spaces = &self.spaces;
        let tau = self.pair_amplitudes(amplitudes)?;
        let mut energy = spaces.tensor("|")?;
        spaces.add((&mut energy, ""), 1.0, (&tau, "ijab"), (&self.ovov_combined, "iajb"))?;
        Ok(energy.as_slice()[0])
    }

    /// The equations have the form without singles, in which these only change the orbitals of the
    /// integrals (Koch et al., <https://doi.org/10.1016/0009-2614(94)00898-1>). An integral with
    /// changed orbitals has a tilde, `(pq|rs)~`. In it, the first index of each pair stands for the
    /// orbital into which an electron is excited, and the second one for that which it leaves:
    ///
    /// - an empty orbital `a` as first index is `a − Σ_k t_k^a k`,
    /// - an occupied orbital `i` as second index is `i + Σ_c t_i^c c`,
    /// - the others are unchanged.
    ///
    /// Sums over repeated indices are left out in the comments, and `u_ij^ab = 2 t_ij^ab −
    /// t_ij^ba`. Elements of the Fock matrix are without the orbital energies, whose terms are on
    /// the other side of the equations.
    ///
    /// The changed integrals over three and four empty orbitals are not computed. Their parts are
    /// multiplied with the amplitudes one by one, and those with the same integrals are collected
    /// in `τ_ij^ab = t_ij^ab + t_i^a t_j^b`, `X_acki`, `Y_iakc` and `Z_kbij`.
    ///
    /// Quantities with two occupied and two empty orbitals are matrices with the pairs `ia` and
    /// `jb` as far as possible, because most sums over them are then products without reordered
    /// copies.
    fn updated(&self, amplitudes: &Self::Amplitudes) -> Result<Self::Amplitudes, MemoryError> {
        let spaces = &self.spaces;
        let ClosedShellAmplitudes {
            singles: t1,
            doubles: t2,
            ..
        } = amplitudes;
        let BlockIntegrals {
            ovoo,
            oooo,
            vvoo,
            ovov,
            vvov_by_last,
            vvov_exchanged,
            vvvv,
            ..
        } = &self.integrals;
        let pairs = PairAmplitudes::new(spaces, t2)?;
        let u = &pairs.combined;
        let tau = self.pair_amplitudes(amplitudes)?;

        // X_acki = t_i^d (ac|kd), Y_iakc = t_i^d (ad|kc), and the last part of Z_kbij,
        // τ_ij^cd (kc|bd)
        let mut x = spaces.tensor("ack|i")?;
        spaces.add((&mut x, "acki"), 1.0, (t1, "id"), (vvov_by_last, "ackd"))?;
        let mut y = spaces.tensor("ia|kc")?;
        spaces.add((&mut y, "iakc"), 1.0, (t1, "id"), (self.integrals.vvov_by_first(), "dakc"))?;
        let mut z = spaces.tensor("ij|kb")?;
        spaces.add((&mut z, "ijkb"), 1.0, (&tau, "ijcd"), (vvov_exchanged, "cdkb"))?;

        // F_kc = t_l^d (2 (kc|ld) − (kd|lc))
        let mut f_ov = spaces.tensor("k|c")?;
        spaces.add((&mut f_ov, "kc"), 1.0, (t1, "ld"), (&self.ovov_combined, "kcld"))?;
        // F_kj = t_l^c (2 (kj|lc) − (kc|lj)) + t_j^c F_kc + u_lj^cd (kd|lc)
        let mut f_oo = spaces.tensor("k|j")?;
        spaces.add((&mut f_oo, "kj"), 2.0, (t1, "lc"), (ovoo, "lckj"))?;
        spaces.add((&mut f_oo, "kj"), -1.0, (t1, "lc"), (ovoo, "kclj"))?;
        spaces.add((&mut f_oo, "kj"), 1.0, (&f_ov, "kc"), (t1, "jc"))?;
        spaces.add((&mut f_oo, "kj"), 1.0, (u, "jdlc"), (ovov, "kdlc"))?;
        // The part −u_kl^bd (ld|kc) of F_bc
        let mut f_vv = spaces.tensor("b|c")?;
        spaces.add((&mut f_vv, "bc"), -1.0, (u, "ldkb"), (ovov, "ldkc"))?;

        // t_k^c (2 (ia|kc) − (ac|ki)) + t_i^c F_ac − t_k^a F_ki + u_ik^ac F_kc, where F_ac is only
        // the part above
        let mut singles = spaces.tensor("i|a")?;
        spaces.add((&mut singles, "ia"), 2.0, (t1, "kc"), (ovov, "kcia"))?;
        spaces.add((&mut singles, "ia"), -1.0, (t1, "kc"), (vvoo, "acki"))?;
        spaces.add((&mut singles, "ia"), 1.0, (t1, "ic"), (&f_vv, "ac"))?;
        spaces.add((&mut singles, "ia"), -1.0, (&f_oo, "ki"), (t1, "ka"))?;
        spaces.add((&mut singles, "ia"), 1.0, (u, "iakc"), (&f_ov, "kc"))?;
        // + (2 τ_ki^cd − τ_ik^cd) (ad|kc) − u_kl^ac (ki|lc). The first term is u_ki^cd (ad|kc) and
        // the rest of t_i^c F_ac. The parts of (ad|kc)~ and (ki|lc)~ with t_l^a and t_i^d are the
        // terms of F_ki and F_ac with u.
        add_trace((&mut singles, "ia"), 2.0, (&z, "kika"));
        add_trace((&mut singles, "ia"), -1.0, (&z, "ikka"));
        spaces.add((&mut singles, "ia"), -1.0, (u, "lcka"), (ovoo, "lcki"))?;

        // F_bc = t_k^d (2 (bc|kd) − (bd|kc)) − u_kl^bd (ld|kc), without −t_k^b F_kc
        add_trace((&mut f_vv, "bc"), 2.0, (&x, "bckk"));
        add_trace((&mut f_vv, "bc"), -1.0, (&y, "kbkc"));

        let mut doubles = spaces.tensor("ij|ab")?;
        // (ia|jb) + τ_ij^cd (ac|bd)
        add_block_permuted(doubles.labelled_mut("ijab"), 1.0, ovov.labelled("iajb"), spaces.threads);
        vvvv.add_to(&mut doubles, &tau, &spaces.occupied, spaces.budget, spaces.threads)?;
        // τ_kl^ab B_klij with B_klij = (ki|lj)~ + t_ij^cd (kc|ld)
        let mut b = spaces.tensor("kl|ij")?;
        add_block_permuted(b.labelled_mut("klij"), 1.0, oooo.labelled("kilj"), spaces.threads);
        spaces.add((&mut b, "klij"), 1.0, (t1, "ic"), (ovoo, "kclj"))?;
        spaces.add((&mut b, "klij"), 1.0, (t1, "jc"), (ovoo, "lcki"))?;
        spaces.add((&mut b, "klij"), 1.0, (&tau, "ijcd"), (ovov, "kcld"))?;
        spaces.add((&mut doubles, "ijab"), 1.0, (&b, "klij"), (&tau, "klab"))?;
        drop(b);
        drop(tau);

        // The other terms are added with both pairs in either order, X_ij^ab + X_ji^ba.
        let half = self.half_of_doubles(t1, &pairs, [x, y, z], [&f_ov, &f_oo, &f_vv])?;
        add_block_permuted(doubles.labelled_mut("ijab"), 1.0, half.labelled("iajb"), spaces.threads);
        add_block_permuted(doubles.labelled_mut("ijab"), 1.0, half.labelled("jbia"), spaces.threads);
        drop(half);
        Ok(self.divided(singles, doubles))
    }
}

impl ClosedShellEquations<'_> {
    /// Returns the terms `X_ij^ab` that enter the equations of the doubles as `X_ij^ab + X_ji^ba`,
    /// in the order `ia|jb`. The arguments are named as in [`updated`](Self::updated), and `Z_kbij` has
    /// only its last part.
    fn half_of_doubles(
        &self,
        t1: &BlockTensor,
        pairs: &PairAmplitudes,
        [x, y, mut z]: [BlockTensor; 3],
        [f_ov, f_oo, f_vv]: [&BlockTensor; 3],
    ) -> Result<BlockTensor, MemoryError> {
        let spaces = &self.spaces;
        let BlockIntegrals {
            ovoo,
            vvoo,
            ovov,
            ovov_exchanged,
            ..
        } = &self.integrals;
        let PairAmplitudes {
            direct,
            exchanged,
            combined: u,
        } = pairs;

        // (ki|lc)~ = (ki|lc) + t_i^d (kd|lc)
        let mut ooov = ovoo.try_clone(spaces.budget, PURPOSE)?;
        spaces.add((&mut ooov, "lcki"), 1.0, (ovov, "lckd"), (t1, "id"))?;
        // W_kiac = (ki|ac)~ = (ki|ac) + t_i^d (kd|ac) − t_l^a (ki|lc)~
        let mut vvoo_changed = x;
        add_block_permuted(vvoo_changed.labelled_mut("acki"), 1.0, vvoo.labelled("acki"), spaces.threads);
        spaces.add((&mut vvoo_changed, "acki"), -1.0, (t1, "la"), (&ooov, "lcki"))?;
        let mut w = spaces.tensor("ia|kc")?;
        add_block_permuted(w.labelled_mut("iakc"), 1.0, vvoo_changed.labelled("acki"), spaces.threads);
        drop(vvoo_changed);
        // D_aikc = 2 (ai|kc)~ − (ki|ac)~ + ½ u_il^ad (2 (ld|kc) − (lc|kd))
        // with (ai|kc)~ = (ai|kc) + Y_iakc − t_l^a (li|kc)~
        let mut d = spaces.tensor("ia|kc")?;
        add_block_permuted(d.labelled_mut("iakc"), 2.0, ovov.labelled("iakc"), spaces.threads);
        add_block_permuted(d.labelled_mut("iakc"), 2.0, y.labelled("iakc"), spaces.threads);
        spaces.add((&mut d, "iakc"), -2.0, (t1, "la"), (&ooov, "kcli"))?;
        add_block_permuted(d.labelled_mut("iakc"), -1.0, w.labelled("iakc"), spaces.threads);
        spaces.add((&mut d, "iakc"), 0.5, (u, "iald"), (&self.ovov_combined, "ldkc"))?;
        drop(ooov);

        // t_i^c (ac|jb) = Y_iajb
        let mut half = y;
        // ½ u_jk^bc D_aikc
        spaces.add((&mut half, "iajb"), 0.5, (&d, "iakc"), (u, "kcjb"))?;
        drop(d);
        // −(½ C_ij^ab + C_ji^ab) with C_ij^ab = t_kj^bc (W_kiac − ½ t_li^ad (kd|lc))
        spaces.add((&mut w, "iakc"), -0.5, (exchanged, "iald"), (ovov_exchanged, "ldkc"))?;
        let mut c = spaces.tensor("ia|jb")?;
        spaces.add((&mut c, "iajb"), 1.0, (&w, "iakc"), (exchanged, "kcjb"))?;
        drop(w);
        add_block_permuted(half.labelled_mut("iajb"), -0.5, c.labelled("iajb"), spaces.threads);
        add_block_permuted(half.labelled_mut("iajb"), -1.0, c.labelled("jaib"), spaces.threads);
        drop(c);

        // −t_k^a Z_kbij with Z_kbij = (ki|jb) + t_i^c (kc|jb) + t_j^d (ki|bd) + τ_ij^cd (kc|bd),
        // whose last part is already in z.
        add_block_permuted(z.labelled_mut("ijkb"), 1.0, ovoo.labelled("jbki"), spaces.threads);
        spaces.add((&mut z, "ijkb"), 1.0, (t1, "ic"), (ovov, "kcjb"))?;
        spaces.add((&mut z, "ijkb"), 1.0, (t1, "jd"), (vvoo, "bdki"))?;
        spaces.add((&mut half, "iajb"), -1.0, (t1, "ka"), (&z, "ijkb"))?;
        drop(z);

        // t_ij^ac (F_bc − t_k^b F_kc) − t_kj^ab F_ki
        let mut dressed = f_vv.try_clone(spaces.budget, PURPOSE)?;
        spaces.add((&mut dressed, "bc"), -1.0, (t1, "kb"), (f_ov, "kc"))?;
        spaces.add((&mut half, "iajb"), 1.0, (direct, "iajc"), (&dressed, "bc"))?;
        spaces.add((&mut half, "iajb"), -1.0, (f_oo, "ki"), (direct, "kajb"))?;
        Ok(half)
    }
}

/// The amplitudes of the double excitations as symmetric matrices over pairs of an occupied and an
/// empty orbital, in the order `ia|jb`.
#[derive(Debug)]
struct PairAmplitudes {
    /// `t_ij^ab`
    direct: BlockTensor,
    /// `t_ij^ba = t_ji^ab`
    exchanged: BlockTensor,
    /// `u_ij^ab = 2 t_ij^ab − t_ij^ba`
    combined: BlockTensor,
}

impl PairAmplitudes {
    /// Returns the matrices of `doubles`, the `t_ij^ab` in the order `ij|ab`.
    fn new(spaces: &OrbitalSpaces<'_>, doubles: &BlockTensor) -> Result<Self, MemoryError> {
        let mut direct = spaces.tensor("ia|jb")?;
        add_block_permuted(direct.labelled_mut("iajb"), 1.0, doubles.labelled("ijab"), spaces.threads);
        let mut exchanged = spaces.tensor("ia|jb")?;
        add_block_permuted(exchanged.labelled_mut("iajb"), 1.0, doubles.labelled("ijba"), spaces.threads);
        let mut combined = spaces.tensor("ia|jb")?;
        add_block_permuted(combined.labelled_mut("iajb"), 2.0, direct.labelled("iajb"), spaces.threads);
        add_block_permuted(
            combined.labelled_mut("iajb"),
            -1.0,
            exchanged.labelled("iajb"),
            spaces.threads,
        );
        Ok(Self {
            direct,
            exchanged,
            combined,
        })
    }
}

#[cfg(test)]
mod tests {
    use qc_integral::EriTensor;
    use qc_symmetry::Irrep;
    use qc_tensor::{
        Labelled,
        LabelledMut,
        add_permuted,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::tests::{
        basis,
        orbitals,
    };
    use crate::equations::{
        Amplitudes,
        CcsdEquations,
    };
    use crate::spatial_blocks::tests::{
        for_each_linear_molecule,
        for_each_symmetry,
        irregular_doubles,
    };
    use crate::spin_tensor::Spin;

    /// Irregular amplitudes with `t_ij^ab = t_ji^ba`, zero where they are not totally symmetric for
    /// the irreps of `orbitals`. These have the order in which `equations` has them.
    fn irregular<'a>(equations: &ClosedShellEquations<'a>, orbitals: &CorrelatedOrbitals) -> ClosedShellAmplitudes<'a> {
        let (occupied, empty) = (&orbitals.occupied.irreps, &orbitals.empty.irreps);
        ClosedShellAmplitudes {
            singles: equations.spaces.tensor_from_fn("i|a", |indices| {
                let [i, a] = indices[..] else { unreachable!() };
                let is_symmetric = occupied[i] * empty[a] == Irrep::IDENTITY;
                if is_symmetric {
                    (0.9 + 2.1 * i as f64 + 1.3 * a as f64).cos()
                } else {
                    0.0
                }
            }),
            doubles: irregular_doubles(&equations.spaces, orbitals),
            budget: equations.spaces.budget,
        }
    }

    /// The same amplitudes over spin orbitals.
    fn over_spin_orbitals<'a>(amplitudes: &ClosedShellAmplitudes<'a>, equations: &CcsdEquations<'a>) -> Amplitudes<'a> {
        let mut result = equations.first_order_amplitudes().unwrap();
        // Without symmetry the only block has the order of a dense tensor.
        for block in &mut result.singles.blocks {
            block.tensor.as_mut_slice().copy_from_slice(amplitudes.singles.as_slice());
        }
        let dims = four(&amplitudes.doubles.sub_blocks().next().unwrap().dims);
        for block in &mut result.doubles.blocks {
            block.tensor.as_mut_slice().fill(0.0);
            let source = |labels| Labelled::new(amplitudes.doubles.as_slice(), &dims, labels);
            let target = LabelledMut::new(block.tensor.as_mut_slice(), &dims, "ijab");
            add_permuted(target, 1.0, source("ijab"));
            if block.spins[0] == block.spins[1] {
                let target = LabelledMut::new(block.tensor.as_mut_slice(), &dims, "ijab");
                add_permuted(target, -1.0, source("ijba"));
            }
        }
        result
    }

    #[test]
    fn test_equations_vs_spin_orbitals() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        for n_occupied in [1, 2, 3] {
            let orbitals = orbitals(n_occupied, 0.2);
            let equations = ClosedShellEquations::new(&orbitals, (&eri).into(), &budget, &threads).unwrap();
            let reference = CcsdEquations::unrestricted(&orbitals, &orbitals, (&eri).into(), &budget, &threads).unwrap();
            assert_eq!(equations.n_electrons(), reference.n_electrons());

            let first = equations.first_order_amplitudes().unwrap();
            let irregular = irregular(&equations, &orbitals);
            for (name, amplitudes) in [("first order", first), ("irregular", irregular)] {
                let expected = over_spin_orbitals(&amplitudes, &reference);
                assert_approx_eq!(amplitudes.norm(), expected.norm(), 1e-14, "{n_occupied}, {name}");
                assert_approx_eq!(
                    amplitudes.singles_norm(),
                    expected.singles_norm(),
                    1e-14,
                    "{n_occupied}, {name}"
                );
                let energies = [equations.energy(&amplitudes), reference.energy(&expected)].map(Result::unwrap);
                assert_approx_eq!(energies[0], energies[1], 1e-13, "{n_occupied}, {name}");

                let updated = over_spin_orbitals(&equations.updated(&amplitudes).unwrap(), &reference);
                let expected = reference.updated(&expected).unwrap();
                for (computed, expected) in [(&updated.singles, &expected.singles), (&updated.doubles, &expected.doubles)] {
                    assert_eq!(computed.blocks[0].spins[0], Spin::Alpha);
                    for (computed, expected) in computed.blocks.iter().zip(&expected.blocks) {
                        let [computed, expected] = [computed, expected].map(|block| block.tensor.as_slice());
                        assert_approx_eq!(abs iter => computed, expected, 1e-13, "{n_occupied}, {name}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_axial_orbitals_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_linear_molecule(|name, sources, orbitals| {
            // The amplitudes over other orbitals are different, but not these numbers. Every term
            // of the equations enters them, because the orbitals are irregular.
            let [axial, expected, factors] = sources.map(|eri| {
                let equations = ClosedShellEquations::new(orbitals, eri, &budget, &threads).unwrap();
                let mut amplitudes = equations.first_order_amplitudes().unwrap();
                let mut numbers = Vec::new();
                for _ in 0..4 {
                    numbers.extend([
                        equations.energy(&amplitudes).unwrap(),
                        amplitudes.norm(),
                        amplitudes.singles_norm(),
                    ]);
                    amplitudes = equations.updated(&amplitudes).unwrap();
                }
                numbers
            });
            assert!(expected[3..].iter().all(|x| x.abs() > 1e-3), "{name}: {expected:?}");
            assert_approx_eq!(iter => &axial, &expected, 1e-11, "{name}");
            assert_approx_eq!(iter => &factors, &expected, 1e-10, "{name}, vectors");
        });
    }

    #[test]
    fn test_blocks_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_symmetry(|name, sources, orbitals| {
            let equations = sources.map(|eri| ClosedShellEquations::new(orbitals, eri, &budget, &threads).unwrap());
            for is_first_order in [true, false] {
                let [blocks, expected, factors] = equations.each_ref().map(|equations| {
                    let amplitudes = if is_first_order {
                        equations.first_order_amplitudes().unwrap()
                    } else {
                        irregular(equations, orbitals)
                    };
                    let updated = equations.updated(&amplitudes).unwrap();
                    let numbers = [
                        equations.energy(&amplitudes).unwrap(),
                        amplitudes.norm(),
                        amplitudes.singles_norm(),
                        updated.norm(),
                    ];
                    let elements = [(&updated.singles, "ia"), (&updated.doubles, "ijab")]
                        .map(|(tensor, labels)| equations.spaces.all_elements(tensor, labels));
                    (numbers, elements)
                });
                for (form, computed, tolerance) in [("exact", blocks, 1e-12), ("vectors", factors, 1e-11)] {
                    let case = format!("{name}, {form}, first order: {is_first_order}");
                    assert_approx_eq!(iter => &computed.0, &expected.0, tolerance, "{case}");
                    for (computed, expected) in computed.1.iter().zip(&expected.1) {
                        assert!(expected.iter().any(|x| x.abs() > 1e-3), "{case}");
                        assert_approx_eq!(abs iter => computed, expected, tolerance, "{case}");
                    }
                }
            }
        });
    }
}
