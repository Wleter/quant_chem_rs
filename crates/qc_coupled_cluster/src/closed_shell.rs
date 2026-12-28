//! The CCSD equations of a closed shell over spatial orbitals.
//!
//! In a closed shell all amplitudes follow from those of one electron with spin up and one with
//! spin down, `t_ij^ab` for the excitation of `i↑` to `a↑` and `j↓` to `b↓`. They are unchanged if
//! both pairs are exchanged, `t_ij^ab = t_ji^ba`, and those of two electrons with the same spin are
//! `t_ij^ab − t_ij^ba`. After the sums over spin only the spatial orbitals are left.
//!
//! Integrals are in chemists' notation, `(pq|rs)`.

use qc_iteration::DiisVector;
use qc_matrix::Matrix;
use qc_orbital_integrals::{
    CorrelatedOrbitals,
    EriSource,
    transform,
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

use crate::CcsdError;
use crate::ccsd::{
    CcsdAmplitudes,
    Equations,
};
use crate::spin_tensor::Space;

/// What the memory of the tensors is used for, in errors.
const PURPOSE: &str = "coupled-cluster tensors";

/// The amplitudes of the excitations of one and two electrons of a closed shell.
#[derive(Debug)]
pub(crate) struct ClosedShellAmplitudes<'a> {
    /// `t_i^a`, with a row for each occupied orbital.
    singles: Matrix,
    /// `t_ij^ab`, with the indices in the order `ijab`.
    doubles: Tensor4,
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
        let [n_occupied, _, n_empty, _] = self.doubles.dims();
        let pairs = n_occupied * n_occupied;
        let mut doubles = 0.0;
        if pairs > 0 {
            for (ab, block) in self.doubles.as_slice().chunks_exact(pairs).enumerate() {
                let exchanged = self.doubles.as_slice()[pairs * (ab / n_empty + n_empty * (ab % n_empty))..].iter();
                doubles += block.iter().zip(exchanged).map(|(x, y)| x * (2.0 * x - y)).sum::<f64>();
            }
        }
        (self.singles_norm().powi(2) + doubles).sqrt()
    }

    /// Returns `√(2 Σ_ia (t_i^a)²)`.
    fn singles_norm(&self) -> f64 {
        (2.0 * self.singles.elementwise_dot(&self.singles)).sqrt()
    }
}

/// Scalar products count the single excitations of both spins and the double excitations of two
/// electrons with different spins, which determine all others.
impl DiisVector for ClosedShellAmplitudes<'_> {
    type Error = CcsdError;

    fn try_clone(&self) -> Result<Self, CcsdError> {
        let purpose = "DIIS history of the coupled-cluster amplitudes";
        let mut doubles = Tensor4::zeros(self.doubles.dims(), self.budget, purpose)?;
        doubles.as_mut_slice().copy_from_slice(self.doubles.as_slice());
        Ok(Self {
            singles: self.singles.clone(),
            doubles,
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

/// The integrals `(pq|rs)` over spatial orbitals, named by the kinds of `p`, `q`, `r` and `s`: `o`
/// for occupied, `v` for empty (virtual) ones.
#[derive(Debug)]
struct Integrals {
    /// `(kc|ij)` in the order `kcij`.
    ovoo: Tensor4,
    /// `(ki|lj)` in the order `kilj`.
    oooo: Tensor4,
    /// `(ac|ki)` in the order `acki`.
    vvoo: Tensor4,
    /// `(kc|ld)` in the order `kcld`.
    ovov: Tensor4,
    /// `2 (kc|ld) − (kd|lc)` in the order `kcld`.
    ovov_combined: Tensor4,
    /// `(bd|kc)` in the order `cdbk`.
    ///
    /// The equations sum over `c` and `d`, which is fastest over the first indices, here and for
    /// `vvvv`.
    vvov: Tensor4,
    /// `(ac|bd)` in the order `cdab`.
    vvvv: Tensor4,
}

impl Integrals {
    fn new(eri: EriSource<'_>, orbitals: &CorrelatedOrbitals, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let CorrelatedOrbitals {
            occupied: o, empty: v, ..
        } = orbitals;
        let reordered = |integrals: &Tensor4, from: &str, to: &str| {
            let dims = dims(to, o.ncols(), v.ncols());
            let mut tensor = Tensor4::zeros(dims, budget, PURPOSE)?;
            add_permuted(tensor.labelled_mut(to), 1.0, integrals.labelled(from));
            Ok::<_, MemoryError>(tensor)
        };
        // The largest first, because the transformation needs scratch space beside them.
        let vvvv = reordered(&transform(eri, [v, v, v, v], budget)?, "acbd", "cdab")?;
        let vvov = reordered(&transform(eri, [v, v, o, v], budget)?, "bdkc", "cdbk")?;
        let ovov = transform(eri, [o, v, o, v], budget)?;
        let mut ovov_combined = Tensor4::zeros(ovov.dims(), budget, PURPOSE)?;
        add_permuted(ovov_combined.labelled_mut("kcld"), 2.0, ovov.labelled("kcld"));
        add_permuted(ovov_combined.labelled_mut("kcld"), -1.0, ovov.labelled("kdlc"));
        Ok(Self {
            ovoo: transform(eri, [o, v, o, o], budget)?,
            oooo: transform(eri, [o, o, o, o], budget)?,
            vvoo: transform(eri, [v, v, o, o], budget)?,
            ovov,
            ovov_combined,
            vvov,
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

/// The CCSD equations of a closed shell, for orbitals that hold two electrons each and diagonalise
/// the Fock matrix.
#[derive(Debug)]
pub(crate) struct ClosedShellEquations<'a> {
    integrals: Integrals,
    orbitals: &'a CorrelatedOrbitals,
    budget: &'a MemoryBudget,
}

impl<'a> ClosedShellEquations<'a> {
    /// Computes the integrals over `orbitals` from the integrals `eri` over the basis functions.
    /// Integrals given by vectors are assembled completely.
    pub(crate) fn new(
        orbitals: &'a CorrelatedOrbitals,
        eri: EriSource<'_>,
        budget: &'a MemoryBudget,
    ) -> Result<Self, MemoryError> {
        Ok(Self {
            integrals: Integrals::new(eri, orbitals, budget)?,
            orbitals,
            budget,
        })
    }

    /// Returns a matrix of zeros over the orbitals for which `labels` stand (see [`Space::of`]).
    fn matrix(&self, labels: &str) -> Matrix {
        let [rows, columns] = self.dims(labels);
        Matrix::zeros(rows, columns)
    }

    /// Returns a tensor of zeros over the orbitals for which `labels` stand (see [`Space::of`]).
    fn tensor(&self, labels: &str) -> Result<Tensor4, MemoryError> {
        Tensor4::zeros(self.dims(labels), self.budget, PURPOSE)
    }

    fn dims<const N: usize>(&self, labels: &str) -> [usize; N] {
        dims(
            labels,
            self.orbitals.occupied_energies.len(),
            self.orbitals.empty_energies.len(),
        )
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
            self.budget,
        )
    }

    /// Returns `t_ij^ab + t_i^a t_j^b`.
    fn pair_amplitudes(&self, amplitudes: &ClosedShellAmplitudes<'_>) -> Result<Tensor4, MemoryError> {
        let ClosedShellAmplitudes { singles, doubles, .. } = amplitudes;
        let mut tau = self.tensor("ijab")?;
        tau.as_mut_slice().copy_from_slice(doubles.as_slice());
        self.add((&mut tau, "ijab"), 1.0, (singles, "ia"), (singles, "jb"))?;
        Ok(tau)
    }

    /// Returns the amplitudes with the given products of amplitudes and differences of orbital
    /// energies.
    fn divided(&self, mut singles: Matrix, mut doubles: Tensor4) -> ClosedShellAmplitudes<'a> {
        let CorrelatedOrbitals {
            occupied_energies: occupied,
            empty_energies: empty,
            ..
        } = self.orbitals;
        let n = occupied.len();
        if n > 0 {
            for (column, e_a) in singles.as_mut_slice().chunks_exact_mut(n).zip(empty) {
                divide(column, occupied, -e_a);
            }
            let pairs = empty.iter().flat_map(|e_b| empty.iter().map(move |e_a| e_a + e_b));
            for (block, e_ab) in doubles.as_mut_slice().chunks_exact_mut(n * n).zip(pairs) {
                for (column, e_j) in block.chunks_exact_mut(n).zip(occupied) {
                    divide(column, occupied, e_j - e_ab);
                }
            }
        }
        ClosedShellAmplitudes {
            singles,
            doubles,
            budget: self.budget,
        }
    }
}

/// Divides each value by its energy plus `shift`.
fn divide(values: &mut [f64], energies: &[f64], shift: f64) {
    for (value, energy) in values.iter_mut().zip(energies) {
        *value /= energy + shift;
    }
}

impl<'a> Equations for ClosedShellEquations<'a> {
    type Amplitudes = ClosedShellAmplitudes<'a>;

    fn n_electrons(&self) -> usize {
        2 * self.orbitals.occupied_energies.len()
    }

    /// Returns `t_i^a = 0` and `t_ij^ab = (ia|jb) / (ε_i + ε_j − ε_a − ε_b)`.
    fn first_order_amplitudes(&self) -> Result<Self::Amplitudes, MemoryError> {
        let mut doubles = self.tensor("ijab")?;
        add_permuted(doubles.labelled_mut("ijab"), 1.0, self.integrals.ovov.labelled("iajb"));
        Ok(self.divided(self.matrix("ia"), doubles))
    }

    /// Returns `Σ_ijab (t_ij^ab + t_i^a t_j^b) (2 (ia|jb) − (ib|ja))`.
    fn energy(&self, amplitudes: &Self::Amplitudes) -> Result<f64, MemoryError> {
        let tau = self.pair_amplitudes(amplitudes)?;
        let mut energy = [0.0];
        add_contraction(
            LabelledMut::new(&mut energy, &[], ""),
            1.0,
            tau.labelled("ijab"),
            self.integrals.ovov_combined.labelled("iajb"),
            self.budget,
        )?;
        Ok(energy[0])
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
    /// in `τ_ij^ab = t_ij^ab + t_i^a t_j^b` and `Z_kbij`.
    fn updated(&self, amplitudes: &Self::Amplitudes) -> Result<Self::Amplitudes, MemoryError> {
        let ClosedShellAmplitudes {
            singles: t1,
            doubles: t2,
            ..
        } = amplitudes;
        let Integrals {
            ovoo,
            oooo,
            vvoo,
            ovov,
            ovov_combined,
            vvov,
            vvvv,
        } = &self.integrals;
        let mut u = self.tensor("ijab")?;
        add_permuted(u.labelled_mut("ijab"), 2.0, t2.labelled("ijab"));
        add_permuted(u.labelled_mut("ijab"), -1.0, t2.labelled("ijba"));

        // F_kc = t_l^d (2 (kc|ld) − (kd|lc))
        let mut f_ov = self.matrix("kc");
        self.add((&mut f_ov, "kc"), 1.0, (t1, "ld"), (ovov_combined, "kcld"))?;
        // F_kj = t_l^c (2 (kj|lc) − (kc|lj)) + t_j^c F_kc + u_lj^cd (kd|lc)
        let mut f_oo = self.matrix("kj");
        self.add((&mut f_oo, "kj"), 2.0, (t1, "lc"), (ovoo, "lckj"))?;
        self.add((&mut f_oo, "kj"), -1.0, (t1, "lc"), (ovoo, "kclj"))?;
        self.add((&mut f_oo, "kj"), 1.0, (&f_ov, "kc"), (t1, "jc"))?;
        self.add((&mut f_oo, "kj"), 1.0, (&u, "ljcd"), (ovov, "kdlc"))?;
        // F_bc = t_k^d (2 (bc|kd) − (bd|kc)) − u_kl^bd (ld|kc), without −t_k^b F_kc
        let mut f_vv = self.matrix("bc");
        self.add((&mut f_vv, "bc"), 2.0, (t1, "kd"), (vvov, "dcbk"))?;
        self.add((&mut f_vv, "bc"), -1.0, (t1, "kd"), (vvov, "cdbk"))?;
        self.add((&mut f_vv, "bc"), -1.0, (&u, "klbd"), (ovov, "ldkc"))?;

        // t_k^c (2 (ia|kc) − (ac|ki)) + t_i^c F_ac − t_k^a F_ki + u_ik^ac F_kc
        let mut singles = self.matrix("ia");
        self.add((&mut singles, "ia"), 2.0, (t1, "kc"), (ovov, "kcia"))?;
        self.add((&mut singles, "ia"), -1.0, (t1, "kc"), (vvoo, "acki"))?;
        self.add((&mut singles, "ia"), 1.0, (t1, "ic"), (&f_vv, "ac"))?;
        self.add((&mut singles, "ia"), -1.0, (&f_oo, "ki"), (t1, "ka"))?;
        self.add((&mut singles, "ia"), 1.0, (&u, "ikac"), (&f_ov, "kc"))?;
        // + u_ki^cd (ad|kc) − u_kl^ac (ki|lc). The parts of (ad|kc)~ and (ki|lc)~ with t_l^a and
        // t_i^d are the terms of F_ki and F_ac with u.
        self.add((&mut singles, "ia"), 1.0, (&u, "kicd"), (vvov, "cdak"))?;
        self.add((&mut singles, "ia"), -1.0, (&u, "klac"), (ovoo, "lcki"))?;

        let tau = self.pair_amplitudes(amplitudes)?;
        let mut doubles = self.tensor("ijab")?;
        // (ia|jb) + τ_ij^cd (ac|bd)
        add_permuted(doubles.labelled_mut("ijab"), 1.0, ovov.labelled("iajb"));
        self.add((&mut doubles, "ijab"), 1.0, (&tau, "ijcd"), (vvvv, "cdab"))?;
        // τ_kl^ab B_klij with B_klij = (ki|lj)~ + t_ij^cd (kc|ld)
        let mut b = self.tensor("klij")?;
        add_permuted(b.labelled_mut("klij"), 1.0, oooo.labelled("kilj"));
        self.add((&mut b, "klij"), 1.0, (t1, "ic"), (ovoo, "kclj"))?;
        self.add((&mut b, "klij"), 1.0, (t1, "jc"), (ovoo, "lcki"))?;
        self.add((&mut b, "klij"), 1.0, (&tau, "ijcd"), (ovov, "kcld"))?;
        self.add((&mut doubles, "ijab"), 1.0, (&b, "klij"), (&tau, "klab"))?;
        drop(b);

        // The other terms are added with both pairs in either order, X_ij^ab + X_ji^ba.
        let half = self.half_of_doubles(amplitudes, &u, &tau, [&f_ov, &f_oo, &f_vv])?;
        add_permuted(doubles.labelled_mut("ijab"), 1.0, half.labelled("ijab"));
        add_permuted(doubles.labelled_mut("ijab"), 1.0, half.labelled("jiba"));
        drop(half);
        Ok(self.divided(singles, doubles))
    }
}

impl ClosedShellEquations<'_> {
    /// Returns the terms `X_ij^ab` that enter the equations of the doubles as `X_ij^ab + X_ji^ba`.
    /// The arguments are named as in [`updated`](Self::updated).
    fn half_of_doubles(
        &self,
        ClosedShellAmplitudes {
            singles: t1,
            doubles: t2,
            ..
        }: &ClosedShellAmplitudes<'_>,
        u: &Tensor4,
        tau: &Tensor4,
        [f_ov, f_oo, f_vv]: [&Matrix; 3],
    ) -> Result<Tensor4, MemoryError> {
        let Integrals {
            ovoo,
            vvoo,
            ovov,
            ovov_combined,
            vvov,
            ..
        } = &self.integrals;
        let mut half = self.tensor("ijab")?;

        // t_i^c (ac|jb)
        self.add((&mut half, "ijab"), 1.0, (t1, "ic"), (vvov, "bcaj"))?;
        // −t_k^a Z_kbij with Z_kbij = (ki|jb) + t_i^c (kc|jb) + t_j^d (ki|bd) + τ_ij^cd (kc|bd)
        let mut z = self.tensor("kbij")?;
        add_permuted(z.labelled_mut("kbij"), 1.0, ovoo.labelled("jbki"));
        self.add((&mut z, "kbij"), 1.0, (t1, "ic"), (ovov, "kcjb"))?;
        self.add((&mut z, "kbij"), 1.0, (t1, "jd"), (vvoo, "bdki"))?;
        self.add((&mut z, "kbij"), 1.0, (tau, "ijcd"), (vvov, "cdbk"))?;
        self.add((&mut half, "ijab"), -1.0, (t1, "ka"), (&z, "kbij"))?;
        drop(z);

        // t_ij^ac (F_bc − t_k^b F_kc) − t_ik^ab F_kj
        let mut dressed = f_vv.clone();
        self.add((&mut dressed, "bc"), -1.0, (t1, "kb"), (f_ov, "kc"))?;
        self.add((&mut half, "ijab"), 1.0, (t2, "ijac"), (&dressed, "bc"))?;
        self.add((&mut half, "ijab"), -1.0, (t2, "ikab"), (f_oo, "kj"))?;

        // (ki|lc)~ = (ki|lc) + t_i^d (kd|lc)
        let mut y = self.tensor("lcki")?;
        y.as_mut_slice().copy_from_slice(ovoo.as_slice());
        self.add((&mut y, "lcki"), 1.0, (ovov, "lckd"), (t1, "id"))?;
        // W_kiac = (ki|ac)~ = (ki|ac) + t_i^d (kd|ac) − t_l^a (ki|lc)~
        let mut w = self.tensor("kiac")?;
        add_permuted(w.labelled_mut("kiac"), 1.0, vvoo.labelled("acki"));
        self.add((&mut w, "kiac"), 1.0, (t1, "id"), (vvov, "dcak"))?;
        self.add((&mut w, "kiac"), -1.0, (t1, "la"), (&y, "lcki"))?;
        // D_aikc = 2 (ai|kc)~ − (ki|ac)~ + ½ u_il^ad (2 (ld|kc) − (lc|kd))
        // with (ai|kc)~ = (ai|kc) + t_i^d (ad|kc) − t_l^a (li|kc)~
        let mut d = self.tensor("aikc")?;
        add_permuted(d.labelled_mut("aikc"), 2.0, ovov.labelled("iakc"));
        self.add((&mut d, "aikc"), 2.0, (t1, "id"), (vvov, "cdak"))?;
        self.add((&mut d, "aikc"), -2.0, (t1, "la"), (&y, "kcli"))?;
        add_permuted(d.labelled_mut("aikc"), -1.0, w.labelled("kiac"));
        self.add((&mut d, "aikc"), 0.5, (u, "ilad"), (ovov_combined, "ldkc"))?;
        drop(y);
        // ½ u_jk^bc D_aikc
        self.add((&mut half, "ijab"), 0.5, (u, "jkbc"), (&d, "aikc"))?;
        drop(d);
        // −(½ C_ij^ab + C_ji^ab) with C_ij^ab = t_kj^bc (W_kiac − ½ t_li^ad (kd|lc))
        self.add((&mut w, "kiac"), -0.5, (t2, "liad"), (ovov, "kdlc"))?;
        let mut c = self.tensor("ijab")?;
        self.add((&mut c, "ijab"), 1.0, (t2, "kjbc"), (&w, "kiac"))?;
        add_permuted(half.labelled_mut("ijab"), -0.5, c.labelled("ijab"));
        add_permuted(half.labelled_mut("ijab"), -1.0, c.labelled("jiab"));
        Ok(half)
    }
}

/// A matrix or a tensor whose indices can be named by letters.
trait Tensor {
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

#[cfg(test)]
mod tests {
    use qc_integral::EriTensor;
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
    use crate::spin_tensor::Spin;

    /// Irregular amplitudes with `t_ij^ab = t_ji^ba`.
    fn irregular<'a>(equations: &ClosedShellEquations<'a>) -> ClosedShellAmplitudes<'a> {
        let [n_occupied, n_empty] = equations.dims("ia");
        let mut doubles = equations.tensor("ijab").unwrap();
        let value =
            |i: usize, j: usize, a: usize, b: usize| (1.8 + (i + 3 * a) as f64 * 1.7 + (j + 3 * b) as f64 * 0.6).sin();
        for (position, x) in doubles.as_mut_slice().iter_mut().enumerate() {
            let (ij, ab) = (position % (n_occupied * n_occupied), position / (n_occupied * n_occupied));
            let (i, j, a, b) = (ij % n_occupied, ij / n_occupied, ab % n_empty, ab / n_empty);
            *x = 0.5 * (value(i, j, a, b) + value(j, i, b, a));
        }
        ClosedShellAmplitudes {
            singles: Matrix::from_fn(n_occupied, n_empty, |i, a| (0.9 + 2.1 * i as f64 + 1.3 * a as f64).cos()),
            doubles,
            budget: equations.budget,
        }
    }

    /// The same amplitudes over spin orbitals.
    fn over_spin_orbitals<'a>(amplitudes: &ClosedShellAmplitudes<'a>, equations: &CcsdEquations<'a>) -> Amplitudes<'a> {
        let mut result = equations.first_order_amplitudes().unwrap();
        for block in &mut result.singles.blocks {
            block.values.copy_from_slice(amplitudes.singles.as_slice());
        }
        for block in &mut result.doubles.blocks {
            block.values.fill(0.0);
            let target = LabelledMut::new(&mut block.values, &block.dims, "ijab");
            add_permuted(target, 1.0, amplitudes.doubles.labelled("ijab"));
            if block.spins[0] == block.spins[1] {
                let target = LabelledMut::new(&mut block.values, &block.dims, "ijab");
                add_permuted(target, -1.0, amplitudes.doubles.labelled("ijba"));
            }
        }
        result
    }

    #[test]
    fn test_equations_vs_spin_orbitals() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        for n_occupied in [1, 2, 3] {
            let orbitals = orbitals(n_occupied, 0.2);
            let equations = ClosedShellEquations::new(&orbitals, (&eri).into(), &budget).unwrap();
            let reference = CcsdEquations::unrestricted(&orbitals, &orbitals, (&eri).into(), &budget).unwrap();
            assert_eq!(equations.n_electrons(), reference.n_electrons());

            let first = equations.first_order_amplitudes().unwrap();
            let irregular = irregular(&equations);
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
                        assert_approx_eq!(abs iter => computed.values, expected.values, 1e-13, "{n_occupied}, {name}");
                    }
                }
            }
        }
    }
}
