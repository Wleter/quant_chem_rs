//! The CCSD energy and amplitude equations over spin orbitals, for open shells.

use qc_iteration::DiisVector;
use qc_matrix::Matrix;
use qc_orbital_integrals::{
    BlockSource,
    CorrelatedOrbitals,
};
use qc_parallel::Threads;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::CcsdError;
use crate::ccsd::{
    CcsdAmplitudes,
    Equations,
};
use crate::integrals::Integrals;
use crate::open_shell_triples::{
    OpenShellTriples,
    OpenShellTriplesSource,
};
use crate::spin_tensor::{
    SpinSpaces,
    SpinSum,
    SpinTensor,
    arranged,
};

/// The amplitudes of the excitations of one and two electrons.
#[derive(Debug)]
pub(crate) struct Amplitudes<'a> {
    /// `t_i^a`
    pub(crate) singles: SpinTensor,
    /// `t_ij^ab`
    pub(crate) doubles: SpinTensor,
    /// The budget from which copies are reserved.
    pub(crate) budget: &'a MemoryBudget,
    /// The threads that compute products of the amplitudes.
    pub(crate) threads: &'a Threads,
}

impl CcsdAmplitudes for Amplitudes<'_> {
    fn subtract(&mut self, other: &Self) {
        self.add_scaled(-1.0, other);
    }

    /// Returns `√(Σ_ia (t_i^a)² + ¼ Σ_ijab (t_ij^ab)²)` over all spin orbitals.
    fn norm(&self) -> f64 {
        square(self.blocks()).sqrt()
    }

    /// Returns `√(Σ_ia (t_i^a)²)` over all spin orbitals.
    fn singles_norm(&self) -> f64 {
        square(weighted_blocks(&self.singles, 1.0)).sqrt()
    }
}

impl<'a> Amplitudes<'a> {
    /// Returns the amplitudes of the same wave function for other orbitals, which are combinations
    /// of the present occupied ones and of the present empty ones.
    ///
    /// `occupied` has the overlaps `⟨i|m⟩` of the new occupied orbitals `i` with the present ones
    /// `m`, and `empty` the overlaps `⟨e|a⟩` of the present empty orbitals `e` with the new ones
    /// `a`. `spaces` are the spaces of the new orbitals, which are also those of the present ones.
    pub(crate) fn rotated(
        &self,
        occupied: &SpinTensor,
        empty: &SpinTensor,
        spaces: &SpinSpaces,
    ) -> Result<Self, MemoryError> {
        let sum = |labels| SpinSum::new(labels, spaces, self.budget, self.threads);
        let mut half = sum("ie")?;
        half.add_product("", 1.0, (occupied, "im"), (&self.singles, "me"))?;
        let mut singles = sum("ia")?;
        singles.add_product("", 1.0, (&half.finish(), "ie"), (empty, "ea"))?;

        // One index after the other. Between the first and the last step the elements are not
        // antisymmetric, so those for all spins are needed.
        let partly = || SpinSum::in_order("ijab", "ij|ab", spaces, self.budget, self.threads);
        let mut first = partly()?;
        first.add_product("", 1.0, (occupied, "im"), (&self.doubles, "mjab"))?;
        let mut second = partly()?;
        second.add_product("", 1.0, (occupied, "jm"), (&first.finish(), "imab"))?;
        let mut third = partly()?;
        third.add_product("", 1.0, (&second.finish(), "ijeb"), (empty, "ea"))?;
        let mut last = partly()?;
        last.add_product("", 1.0, (&third.finish(), "ijae"), (empty, "eb"))?;
        let mut doubles = sum("ijab")?;
        doubles.add("", 1.0, &last.finish(), "ijab");
        Ok(Self {
            singles: singles.finish(),
            doubles: doubles.finish(),
            budget: self.budget,
            threads: self.threads,
        })
    }

    /// Adds `factor · other`.
    pub(crate) fn add_scaled(&mut self, factor: f64, other: &Self) {
        self.singles.add_scaled(factor, &other.singles);
        self.doubles.add_scaled(factor, &other.doubles);
    }

    /// Divides by `ε_i − ε_a` and `ε_i + ε_j − ε_a − ε_b` with the energies of the `orbitals` of
    /// spin up and spin down.
    fn divide_by_energies(&mut self, orbitals: [&CorrelatedOrbitals; 2]) {
        self.singles.divide_by_energies(orbitals);
        self.doubles.divide_by_energies(orbitals);
    }
}

/// Returns the sum of the squares of all elements of `blocks`, with their weights.
pub(crate) fn square(blocks: Vec<(f64, &[f64])>) -> f64 {
    blocks
        .iter()
        .map(|(weight, block)| weight * block.iter().map(|x| x * x).sum::<f64>())
        .sum()
}

/// Returns the stored elements of `tensor`, each block with `factor` times the number of
/// combinations of spins for which it stands.
fn weighted_blocks(tensor: &SpinTensor, factor: f64) -> Vec<(f64, &[f64])> {
    let weights = tensor.multiplicities().into_iter().map(|n| factor * n as f64);
    weights
        .zip(tensor.blocks.iter().map(|block| block.tensor.as_slice()))
        .collect()
}

/// Scalar products count every distinct amplitude once, so the extrapolation doesn't depend on
/// which of them are stored.
impl DiisVector for Amplitudes<'_> {
    type Error = CcsdError;

    fn try_clone(&self) -> Result<Self, CcsdError> {
        let copy = |tensor: &SpinTensor| tensor.try_clone(self.budget, "DIIS history of the coupled-cluster amplitudes");
        Ok(Self {
            singles: copy(&self.singles)?,
            doubles: copy(&self.doubles)?,
            budget: self.budget,
            threads: self.threads,
        })
    }

    fn blocks(&self) -> Vec<(f64, &[f64])> {
        let mut blocks = weighted_blocks(&self.singles, 1.0);
        blocks.extend(weighted_blocks(&self.doubles, 0.25));
        blocks
    }

    fn blocks_mut(&mut self) -> Vec<&mut [f64]> {
        let tensors = [&mut self.singles, &mut self.doubles];
        let blocks = tensors.into_iter().flat_map(|tensor| &mut tensor.blocks);
        blocks.map(|block| block.tensor.as_mut_slice()).collect()
    }
}

/// The CCSD equations of a molecule for given orbitals.
///
/// The Fock matrix has elements `f_ia` between occupied and empty orbitals if these are not the
/// orbitals of an unrestricted solution. Within the two sets it is diagonal, with the orbital
/// energies.
#[derive(Debug)]
pub(crate) struct CcsdEquations<'a> {
    integrals: Integrals,
    /// The elements `f_ia` of the Fock matrix between occupied and empty orbitals.
    coupling: SpinTensor,
    /// The orbitals of spin up and of spin down, in the order of the tensors.
    orbitals: [CorrelatedOrbitals; 2],
    spaces: SpinSpaces,
    budget: &'a MemoryBudget,
    threads: &'a Threads,
}

impl<'a> CcsdEquations<'a> {
    /// Returns the equations for the given orbitals of spin up and spin down, which have no Fock
    /// matrix elements between occupied and empty ones.
    pub(crate) fn unrestricted(
        alpha: &CorrelatedOrbitals,
        beta: &CorrelatedOrbitals,
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        Self::new([alpha, beta], eri, budget, threads)
    }

    /// Returns the equations for the given orbitals of spin up and spin down, with the Fock
    /// matrices `focks` of both spins over the basis functions. Their elements between occupied and
    /// empty orbitals are taken into account, those within the two sets must be diagonal.
    pub(crate) fn with_coupling(
        alpha: &CorrelatedOrbitals,
        beta: &CorrelatedOrbitals,
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        let mut equations = Self::new([alpha, beta], eri, budget, threads)?;
        equations.coupling = equations.fock_elements("ia", focks, eri)?;
        Ok(equations)
    }

    /// Returns the elements of the Fock matrices `focks` of both spins between the orbitals for
    /// which `labels` stand. `eri` are the integrals for which the orbitals are arranged.
    pub(crate) fn fock_elements(
        &self,
        labels: &str,
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
    ) -> Result<SpinTensor, MemoryError> {
        SpinTensor::of_operator(labels, focks, [self.orbitals(); 2], eri, self.budget)
    }

    fn new(
        orbitals: [&CorrelatedOrbitals; 2],
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        Self::from_arranged(arranged(orbitals, eri), eri, budget, threads)
    }

    /// Returns the equations for orbitals of spin up and spin down that are already
    /// [arranged](BlockSource::arranged) for `eri`. Orbitals with the angular momenta `m` and `−m`
    /// about the axis may have different coefficients and energies, or only one of them may be
    /// there.
    fn from_arranged(
        orbitals: [CorrelatedOrbitals; 2],
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        let spaces = SpinSpaces::new(orbitals.each_ref());
        Ok(Self {
            integrals: Integrals::new(eri, orbitals.each_ref(), &spaces, budget, threads)?,
            coupling: SpinTensor::zeros("ia", &spaces, budget)?,
            orbitals,
            spaces,
            budget,
            threads,
        })
    }

    /// Returns the sum for the excitations of three electrons, for `amplitudes` that solve the
    /// equations.
    ///
    /// All integrals and amplitudes that it doesn't need are freed.
    pub(crate) fn into_triples(self, amplitudes: Amplitudes<'a>) -> Result<OpenShellTriples<'a>, MemoryError> {
        let Amplitudes { singles, doubles, .. } = amplitudes;
        let source = OpenShellTriplesSource {
            singles,
            doubles,
            coupling: self.coupling,
            integrals: self.integrals.into_triples_integrals(),
        };
        OpenShellTriples::new(source, self.orbitals.each_ref(), self.budget)
    }

    /// Returns the orbitals of spin up and of spin down, in the order in which the tensors have
    /// them.
    pub(crate) fn orbitals(&self) -> [&CorrelatedOrbitals; 2] {
        self.orbitals.each_ref()
    }
}

impl<'a> Equations for CcsdEquations<'a> {
    type Amplitudes = Amplitudes<'a>;

    fn n_electrons(&self) -> usize {
        self.orbitals.iter().map(|orbitals| orbitals.occupied.len()).sum()
    }

    /// Returns `f_ia / (ε_i − ε_a)` and `⟨ij‖ab⟩ / (ε_i + ε_j − ε_a − ε_b)`.
    fn first_order_amplitudes(&self) -> Result<Amplitudes<'a>, MemoryError> {
        let mut amplitudes = self.first_order_numerators()?;
        amplitudes.divide_by_energies(self.orbitals());
        Ok(amplitudes)
    }

    /// Returns `Σ_ia f_ia t_i^a + ¼ Σ_ijab ⟨ij‖ab⟩ t_ij^ab + ½ Σ_ijab ⟨ij‖ab⟩ t_i^a t_j^b`.
    fn energy(&self, Amplitudes { singles, doubles, .. }: &Amplitudes<'_>) -> Result<f64, MemoryError> {
        // The two sums over pairs are one over τ.
        let tau = self.pair_amplitudes(1.0, singles, doubles)?;
        Ok(self.coupling.dot(singles) + 0.25 * self.integrals.oovv.dot(&tau))
    }

    fn updated(&self, amplitudes: &Amplitudes<'_>) -> Result<Amplitudes<'a>, MemoryError> {
        let mut updated = self.numerators(amplitudes)?;
        updated.divide_by_energies(self.orbitals());
        Ok(updated)
    }
}

impl<'a> CcsdEquations<'a> {
    /// Returns the numerators of the first-order amplitudes, `f_ia` and `⟨ij‖ab⟩`.
    pub(crate) fn first_order_numerators(&self) -> Result<Amplitudes<'a>, MemoryError> {
        let mut singles = self.sum("ia")?;
        singles.add("", 1.0, &self.coupling, "ia");
        let mut doubles = self.sum("ijab")?;
        doubles.add("", 1.0, &self.integrals.oovv, "ijab");
        Ok(Amplitudes {
            singles: singles.finish(),
            doubles: doubles.finish(),
            budget: self.budget,
            threads: self.threads,
        })
    }

    /// Returns all terms of the equations except those with orbital energies, which are the new
    /// amplitudes multiplied with `ε_i − ε_a` and `ε_i + ε_j − ε_a − ε_b`.
    ///
    /// The equations are those of Stanton, Gauss, Watts and Bartlett
    /// (<https://doi.org/10.1063/1.460620>), with their names of the intermediate quantities. Sums
    /// over repeated indices are left out in the comments. Terms are grouped differently in three
    /// places, which gives the same sums with less work and memory:
    ///
    /// - `W_abef` is not computed, because it is as large as the largest integrals. Its three terms
    ///   are multiplied with `½ τ_ij^ef` one by one. The first one is contracted directly, the
    ///   second one is the last term of `Z_mbij`.
    /// - The third one, `⅛ τ_mn^ab τ_ij^ef ⟨mn‖ef⟩`, is equal to a term from `W_mnij` and is added
    ///   there, where the factor is therefore 1/2 and not 1/4.
    /// - All terms with `t_m^a` and integrals are collected in `Z_mbij`, and the part of `W_mbej`
    ///   with `t_n^b` in `Y_mnej`. Its part `X_mbej = t_j^f ⟨mb‖ef⟩` also gives a term of `F_ae`.
    ///
    /// Sums over an occupied and an empty orbital are products of matrices over such pairs, for
    /// which the tensors are stored in the order of the pairs. Where the names of two indices are
    /// exchanged compared with the paper, the product needs fewer reordered copies.
    pub(crate) fn numerators(&self, amplitudes: &Amplitudes<'_>) -> Result<Amplitudes<'a>, MemoryError> {
        let Amplitudes {
            singles: t1,
            doubles: t2,
            ..
        } = amplitudes;
        let Integrals {
            oooo,
            ooov,
            oovv,
            oovv_pairs,
            ovvo_pairs,
            vvov,
            vvvv,
            ..
        } = &self.integrals;
        let f_ov = &self.coupling;
        let mut t2_pairs = self.sum_in_order("imae", "ia|me")?;
        t2_pairs.add("", 1.0, t2, "imae");
        let t2_pairs = t2_pairs.finish();

        // X_mbej = t_j^f ⟨mb‖ef⟩, with ⟨mb‖ef⟩ = −⟨fe‖mb⟩
        let mut x = self.sum_in_order("mbej", "me|jb")?;
        x.add_product("", -1.0, (t1, "jf"), (self.integrals.vvov_by_first(), "femb"))?;
        let x = x.finish();
        let tau_tilde = self.pair_amplitudes(0.5, t1, t2)?;
        // F_ae = −½ f_me t_m^a + t_m^f ⟨ma‖fe⟩ − ½ τ̃_mn^af ⟨mn‖ef⟩
        let mut f_vv = self.sum("ae")?;
        f_vv.add_product("", -0.5, (f_ov, "me"), (t1, "ma"))?;
        // t_m^f ⟨ma‖fe⟩ = −X_maem
        f_vv.add_trace(-1.0, &x, "maem");
        f_vv.add_product("", -0.5, (&tau_tilde, "mnfa"), (oovv, "mnfe"))?;
        let f_vv = f_vv.finish();
        // F_mi = ½ t_i^e f_me + t_n^e ⟨mn‖ie⟩ + ½ τ̃_in^ef ⟨mn‖ef⟩
        let mut f_oo = self.sum("mi")?;
        f_oo.add_product("", 0.5, (t1, "ie"), (f_ov, "me"))?;
        f_oo.add_product("", 1.0, (t1, "ne"), (ooov, "mnie"))?;
        f_oo.add_product("", 0.5, (&tau_tilde, "inef"), (oovv, "mnef"))?;
        let f_oo = f_oo.finish();
        drop(tau_tilde);
        // F_me = f_me + t_n^f ⟨mn‖ef⟩
        let mut f_me = self.sum("me")?;
        f_me.add("", 1.0, f_ov, "me");
        f_me.add_product("", 1.0, (t1, "nf"), (oovv_pairs, "mnef"))?;
        let f_me = f_me.finish();

        let singles = self.singles_numerators(amplitudes, &t2_pairs, &f_vv, &f_oo, &f_me)?;

        let tau = self.pair_amplitudes(1.0, t1, t2)?;
        let mut doubles = self.sum("ijab")?;
        doubles.add("", 1.0, oovv, "ijab");
        // P(ab) t_ij^ae (F_be − ½ t_m^b F_me)
        let mut dressed = self.sum("be")?;
        dressed.add("", 1.0, &f_vv, "be");
        dressed.add_product("", -0.5, (t1, "mb"), (&f_me, "me"))?;
        doubles.add_product("ab", 1.0, (t2, "ijae"), (&dressed.finish(), "be"))?;
        // −P(ij) t_im^ab (F_mj + ½ t_j^e F_me) = −P(ij) t_mj^ab (F_mi + ½ t_i^e F_me)
        let mut dressed = self.sum("mi")?;
        dressed.add("", 1.0, &f_oo, "mi");
        dressed.add_product("", 0.5, (t1, "ie"), (&f_me, "me"))?;
        doubles.add_product("ij", -1.0, (t2, "mjab"), (&dressed.finish(), "mi"))?;
        // ½ τ_mn^ab W_mnij with W_mnij = ⟨mn‖ij⟩ + P(ij) t_j^e ⟨mn‖ie⟩ + ½ τ_ij^ef ⟨mn‖ef⟩
        let mut w_oooo = self.sum("mnij")?;
        w_oooo.add("", 1.0, oooo, "mnij");
        w_oooo.add_product("ij", 1.0, (t1, "je"), (ooov, "mnie"))?;
        w_oooo.add_product("", 0.5, (&tau, "ijef"), (oovv, "mnef"))?;
        doubles.add_product("", 0.5, (&tau, "mnab"), (&w_oooo.finish(), "mnij"))?;
        // ½ τ_ij^ef ⟨ab‖ef⟩
        vvvv.add_to(&mut doubles, &tau, self.budget, self.threads)?;
        // P(ij) P(ab) t_im^ae W_mbej
        let w = self.ring_intermediate(t1, &t2_pairs, x)?;
        let mut rings = self.sum_in_order("ijab", "ia|jb")?;
        rings.add_product("", 1.0, (&t2_pairs, "imae"), (&w, "mbej"))?;
        drop((t2_pairs, w));
        doubles.add("ijab", 1.0, &rings.finish(), "ijab");
        // P(ij) t_i^e ⟨ab‖ej⟩, with ⟨ab‖ej⟩ = −⟨ab‖je⟩
        doubles.add_product("ij", -1.0, (t1, "ie"), (self.integrals.vvov_by_last(), "abje"))?;
        // −P(ab) t_m^a Z_mbij with Z_mbij = ⟨mb‖ij⟩ + P(ij) t_i^e ⟨mb‖ej⟩ + ½ τ_ij^ef ⟨mb‖ef⟩
        let mut z = self.sum("mbij")?;
        z.add("", 1.0, ooov, "ijmb");
        z.add_product("ij", 1.0, (t1, "ie"), (ovvo_pairs, "mbej"))?;
        z.add_product("", 0.5, (&tau, "ijef"), (vvov, "efmb"))?;
        doubles.add_product("ab", -1.0, (t1, "ma"), (&z.finish(), "mbij"))?;

        Ok(Amplitudes {
            singles: singles.finish(),
            doubles: doubles.finish(),
            budget: self.budget,
            threads: self.threads,
        })
    }

    /// Returns `t_i^a (ε_i − ε_a)` from the equation of the singles. `t2_pairs` has the amplitudes
    /// `t_im^ae` in the order `iame`.
    fn singles_numerators(
        &self,
        Amplitudes {
            singles: t1,
            doubles: t2,
            ..
        }: &Amplitudes<'_>,
        t2_pairs: &SpinTensor,
        f_vv: &SpinTensor,
        f_oo: &SpinTensor,
        f_me: &SpinTensor,
    ) -> Result<SpinSum<'a>, MemoryError> {
        let Integrals { ooov, ovvo_pairs, .. } = &self.integrals;
        let mut singles = self.sum("ia")?;
        singles.add("", 1.0, &self.coupling, "ia");
        singles.add_product("", 1.0, (t1, "ie"), (f_vv, "ae"))?;
        singles.add_product("", -1.0, (t1, "ma"), (f_oo, "mi"))?;
        singles.add_product("", 1.0, (t2_pairs, "imae"), (f_me, "me"))?;
        // −t_n^f ⟨na‖if⟩, with ⟨na‖if⟩ = −⟨na‖fi⟩
        singles.add_product("", 1.0, (t1, "nf"), (ovvo_pairs, "nafi"))?;
        // −½ t_im^ef ⟨ma‖ef⟩
        singles.add_product("", -0.5, (t2, "imef"), (self.integrals.vvov_by_last(), "efma"))?;
        // −½ t_mn^ae ⟨nm‖ei⟩, with ⟨nm‖ei⟩ = ⟨mn‖ie⟩ and t_mn^ae = −t_mn^ea
        singles.add_product("", 0.5, (t2, "mnea"), (ooov, "mnie"))?;
        Ok(singles)
    }

    /// Returns `W_mbej = ⟨mb‖ej⟩ + X_mbej − t_n^b Y_mnej + ½ t_jn^bf ⟨mn‖ef⟩` in the order `mejb`,
    /// with `X_mbej = t_j^f ⟨mb‖ef⟩` and `Y_mnej = ⟨mn‖ej⟩ + t_j^f ⟨mn‖ef⟩`.
    ///
    /// `t2_pairs` has the amplitudes `t_im^ae` in the order `iame`, and `x` is `X_mbej` in the
    /// order `mejb`.
    fn ring_intermediate(&self, t1: &SpinTensor, t2_pairs: &SpinTensor, x: SpinTensor) -> Result<SpinTensor, MemoryError> {
        let Integrals {
            ooov,
            oovv_pairs,
            ovvo_pairs,
            ..
        } = &self.integrals;
        let mut w = self.sum_in_order("mbej", "me|jb")?;
        w.add("", 1.0, ovvo_pairs, "mbej");
        w.add("", 1.0, &x, "mbej");
        drop(x);
        let mut y = self.sum_in_order("mnej", "me|jn")?;
        y.add("", -1.0, ooov, "mnje");
        y.add_product("", 1.0, (t1, "jf"), (oovv_pairs, "mnef"))?;
        w.add_product("", -1.0, (t1, "nb"), (&y.finish(), "mnej"))?;
        w.add_product("", 0.5, (t2_pairs, "jnbf"), (oovv_pairs, "mnef"))?;
        Ok(w.finish())
    }

    /// Returns `t_ij^ab + factor · (t_i^a t_j^b − t_i^b t_j^a)`, which is `τ` for the factor 1 and
    /// `τ̃` for 1/2.
    fn pair_amplitudes(&self, factor: f64, singles: &SpinTensor, doubles: &SpinTensor) -> Result<SpinTensor, MemoryError> {
        let mut tau = self.sum("ijab")?;
        tau.add("", 1.0, doubles, "ijab");
        tau.add_product("ab", factor, (singles, "ia"), (singles, "jb"))?;
        Ok(tau.finish())
    }

    fn sum(&self, labels: &str) -> Result<SpinSum<'a>, MemoryError> {
        SpinSum::new(labels, &self.spaces, self.budget, self.threads)
    }

    /// Returns an empty sum stored in the order `stored`, see [`SpinSum::in_order`].
    fn sum_in_order(&self, labels: &str, stored: &str) -> Result<SpinSum<'a>, MemoryError> {
        SpinSum::in_order(labels, stored, &self.spaces, self.budget, self.threads)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    use qc_integral::EriTensor;
    use qc_matrix::Matrix;
    use qc_operator::{
        OperatorMatrix,
        kinetic,
        overlap,
    };
    use qc_orbital_integrals::{
        EriSource,
        OrbitalForm,
        OrbitalSet,
    };
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_symmetry::{
        Irrep,
        Parity,
    };
    use qc_tensor::IndexSpace;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::spatial_blocks::tests::{
        all_orbitals,
        for_each_linear_molecule,
        for_each_symmetry,
    };
    use crate::spatial_blocks::to_matrix;
    use crate::spin_tensor::Spin;
    use crate::spin_tensor::tests::{
        irregular,
        without_symmetry,
    };

    /// A spin orbital: whether it is empty, its index among the occupied or empty orbitals of its
    /// spin, and the spin.
    type SpinOrbital = (bool, usize, Spin);

    /// Five functions without any symmetry.
    pub(crate) fn basis() -> AoBasis {
        let shell = |center, l, exponent| Shell::new(center, l, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap();
        AoBasis::new(vec![
            shell([0.0, 0.0, 0.0], 0, 0.9),
            shell([0.3, -0.2, 1.4], 0, 0.4),
            shell([-0.5, 0.8, 0.1], 1, 0.7),
        ])
    }

    /// Orbitals without symmetry.
    pub(crate) fn orbital_set(coefficients: Matrix, energies: Vec<f64>) -> OrbitalSet {
        let irreps = vec![Irrep::IDENTITY; energies.len()];
        OrbitalSet {
            coefficients,
            energies,
            irreps,
            form: OrbitalForm::Real,
        }
    }

    /// Orbitals with irregular coefficients and energies. The equations hold for any orbitals, they
    /// need not be orthogonal.
    pub(crate) fn orbitals(n_occupied: usize, seed: f64) -> CorrelatedOrbitals {
        let coefficients = |n, seed: f64| Matrix::from_fn(5, n, |i, p| (seed + 1.3 * i as f64 + 2.9 * p as f64).sin());
        let energies = |n, start: f64| (0..n).map(|p| start + 0.37 * p as f64).collect();
        CorrelatedOrbitals {
            occupied: orbital_set(coefficients(n_occupied, seed), energies(n_occupied, -2.0 - 0.1 * seed)),
            empty: orbital_set(
                coefficients(5 - n_occupied, seed + 0.6),
                energies(5 - n_occupied, 0.4 + 0.1 * seed),
            ),
        }
    }

    /// The CCSD equations as plain sums over spin orbitals, term by term as published.
    struct PlainEquations<'a> {
        occupied: Vec<SpinOrbital>,
        empty: Vec<SpinOrbital>,
        /// `(pq|rs)` over the orbitals of both spins, with the complex conjugates of `p` and `r`.
        eri: &'a dyn Fn(SpinOrbital, SpinOrbital, SpinOrbital, SpinOrbital) -> f64,
        equations: &'a CcsdEquations<'a>,
        /// The amplitudes for all indices in the order of `occupied` and `empty`, the first index
        /// running fastest.
        singles: Vec<f64>,
        doubles: Vec<f64>,
        /// The intermediate quantities computed so far, by the number of their equation.
        intermediates: RefCell<BTreeMap<(usize, Vec<SpinOrbital>), f64>>,
    }

    fn sum(orbitals: &[SpinOrbital], term: impl Fn(SpinOrbital) -> f64) -> f64 {
        orbitals.iter().map(|&p| term(p)).sum()
    }

    fn sum2(first: &[SpinOrbital], second: &[SpinOrbital], term: impl Fn(SpinOrbital, SpinOrbital) -> f64) -> f64 {
        sum(first, |p| sum(second, |q| term(p, q)))
    }

    impl PlainEquations<'_> {
        /// `⟨pq‖rs⟩`
        fn v(&self, p: SpinOrbital, q: SpinOrbital, r: SpinOrbital, s: SpinOrbital) -> f64 {
            (self.eri)(p, r, q, s) - (self.eri)(p, s, q, r)
        }

        fn f(&self, i: SpinOrbital, a: SpinOrbital) -> f64 {
            self.equations.coupling.element(&[(i.1, i.2), (a.1, a.2)])
        }

        /// The position of an orbital in `occupied` or `empty`.
        fn position(&self, (is_empty, k, spin): SpinOrbital) -> usize {
            let CorrelatedOrbitals { occupied, empty } = &self.equations.orbitals[0];
            let n_alpha = if is_empty { empty.len() } else { occupied.len() };
            k + n_alpha * spin as usize
        }

        fn t1(&self, i: SpinOrbital, a: SpinOrbital) -> f64 {
            self.singles[self.position(i) + self.occupied.len() * self.position(a)]
        }

        fn t2(&self, i: SpinOrbital, j: SpinOrbital, a: SpinOrbital, b: SpinOrbital) -> f64 {
            let [i, j, a, b] = [i, j, a, b].map(|p| self.position(p));
            let n = self.occupied.len();
            self.doubles[i + n * (j + n * (a + self.empty.len() * b))]
        }

        fn tau(&self, factor: f64, i: SpinOrbital, j: SpinOrbital, a: SpinOrbital, b: SpinOrbital) -> f64 {
            self.t2(i, j, a, b) + factor * (self.t1(i, a) * self.t1(j, b) - self.t1(i, b) * self.t1(j, a))
        }

        /// Returns the element of the quantity of the given equation, computed once.
        fn intermediate(&self, equation: usize, indices: &[SpinOrbital], compute: impl FnOnce() -> f64) -> f64 {
            let key = (equation, indices.to_vec());
            if let Some(&value) = self.intermediates.borrow().get(&key) {
                return value;
            }
            let value = compute();
            self.intermediates.borrow_mut().insert(key, value);
            value
        }

        fn energy_of(&self, (is_empty, k, spin): SpinOrbital) -> f64 {
            let orbitals = &self.equations.orbitals[spin as usize];
            if is_empty {
                orbitals.empty.energies[k]
            } else {
                orbitals.occupied.energies[k]
            }
        }

        fn energy(&self) -> f64 {
            let (o, v) = (&self.occupied, &self.empty);
            sum2(o, v, |i, a| {
                self.f(i, a) * self.t1(i, a)
                    + sum2(o, v, |j, b| {
                        self.v(i, j, a, b) * (0.25 * self.t2(i, j, a, b) + 0.5 * self.t1(i, a) * self.t1(j, b))
                    })
            })
        }

        // Equation (3)
        fn f_ae(&self, a: SpinOrbital, e: SpinOrbital) -> f64 {
            self.intermediate(3, &[a, e], || {
                let (o, v) = (&self.occupied, &self.empty);
                sum(o, |m| {
                    -0.5 * self.f(m, e) * self.t1(m, a)
                        + sum(v, |f| {
                            self.t1(m, f) * self.v(m, a, f, e)
                                - 0.5 * sum(o, |n| self.tau(0.5, m, n, a, f) * self.v(m, n, e, f))
                        })
                })
            })
        }

        // Equation (4)
        fn f_mi(&self, m: SpinOrbital, i: SpinOrbital) -> f64 {
            self.intermediate(4, &[m, i], || {
                let (o, v) = (&self.occupied, &self.empty);
                sum(v, |e| {
                    0.5 * self.t1(i, e) * self.f(m, e)
                        + sum(o, |n| {
                            self.t1(n, e) * self.v(m, n, i, e)
                                + 0.5 * sum(v, |f| self.tau(0.5, i, n, e, f) * self.v(m, n, e, f))
                        })
                })
            })
        }

        // Equation (5)
        fn f_me(&self, m: SpinOrbital, e: SpinOrbital) -> f64 {
            self.intermediate(5, &[m, e], || {
                self.f(m, e) + sum2(&self.occupied, &self.empty, |n, f| self.t1(n, f) * self.v(m, n, e, f))
            })
        }

        // Equation (6)
        fn w_mnij(&self, m: SpinOrbital, n: SpinOrbital, i: SpinOrbital, j: SpinOrbital) -> f64 {
            self.intermediate(6, &[m, n, i, j], || {
                let v = &self.empty;
                self.v(m, n, i, j)
                    + sum(v, |e| self.t1(j, e) * self.v(m, n, i, e) - self.t1(i, e) * self.v(m, n, j, e))
                    + 0.25 * sum2(v, v, |e, f| self.tau(1.0, i, j, e, f) * self.v(m, n, e, f))
            })
        }

        // Equation (7)
        fn w_abef(&self, a: SpinOrbital, b: SpinOrbital, e: SpinOrbital, f: SpinOrbital) -> f64 {
            self.intermediate(7, &[a, b, e, f], || {
                let o = &self.occupied;
                self.v(a, b, e, f) - sum(o, |m| self.t1(m, b) * self.v(a, m, e, f) - self.t1(m, a) * self.v(b, m, e, f))
                    + 0.25 * sum2(o, o, |m, n| self.tau(1.0, m, n, a, b) * self.v(m, n, e, f))
            })
        }

        // Equation (8)
        fn w_mbej(&self, m: SpinOrbital, b: SpinOrbital, e: SpinOrbital, j: SpinOrbital) -> f64 {
            self.intermediate(8, &[m, b, e, j], || {
                let (o, v) = (&self.occupied, &self.empty);
                self.v(m, b, e, j) + sum(v, |f| self.t1(j, f) * self.v(m, b, e, f))
                    - sum(o, |n| self.t1(n, b) * self.v(m, n, e, j))
                    - sum2(o, v, |n, f| {
                        (0.5 * self.t2(j, n, f, b) + self.t1(j, f) * self.t1(n, b)) * self.v(m, n, e, f)
                    })
            })
        }

        // Equation (1)
        fn new_t1(&self, i: SpinOrbital, a: SpinOrbital) -> f64 {
            let (o, v) = (&self.occupied, &self.empty);
            let numerator = self.f(i, a) + sum(v, |e| self.t1(i, e) * self.f_ae(a, e))
                - sum(o, |m| self.t1(m, a) * self.f_mi(m, i))
                + sum2(o, v, |m, e| {
                    self.t2(i, m, a, e) * self.f_me(m, e)
                        - self.t1(m, e) * self.v(m, a, i, e)
                        - 0.5 * sum(v, |f| self.t2(i, m, e, f) * self.v(m, a, e, f))
                        - 0.5 * sum(o, |n| self.t2(m, n, a, e) * self.v(n, m, e, i))
                });
            numerator / (self.energy_of(i) - self.energy_of(a))
        }

        // Equation (2)
        fn new_t2(&self, [i, j, a, b]: [SpinOrbital; 4]) -> f64 {
            let (o, v) = (&self.occupied, &self.empty);
            let ab = |a, b| {
                sum(v, |e| {
                    self.t2(i, j, a, e) * (self.f_ae(b, e) - 0.5 * sum(o, |m| self.t1(m, b) * self.f_me(m, e)))
                }) - sum(o, |m| self.t1(m, a) * self.v(m, b, i, j))
            };
            let ij = |i, j| {
                sum(v, |e| self.t1(i, e) * self.v(a, b, e, j))
                    - sum(o, |m| {
                        self.t2(i, m, a, b) * (self.f_mi(m, j) + 0.5 * sum(v, |e| self.t1(j, e) * self.f_me(m, e)))
                    })
            };
            let ijab = |i, j, a, b| {
                sum2(o, v, |m, e| {
                    self.t2(i, m, a, e) * self.w_mbej(m, b, e, j) - self.t1(i, e) * self.t1(m, a) * self.v(m, b, e, j)
                })
            };
            let numerator = self.v(i, j, a, b) + ab(a, b) - ab(b, a) + ij(i, j) - ij(j, i)
                + 0.5 * sum2(o, o, |m, n| self.tau(1.0, m, n, a, b) * self.w_mnij(m, n, i, j))
                + 0.5 * sum2(v, v, |e, f| self.tau(1.0, i, j, e, f) * self.w_abef(a, b, e, f))
                + ijab(i, j, a, b)
                - ijab(j, i, a, b)
                - ijab(i, j, b, a)
                + ijab(j, i, b, a);
            numerator / (self.energy_of(i) + self.energy_of(j) - self.energy_of(a) - self.energy_of(b))
        }
    }

    /// Compares the energy and the new amplitudes with plain sums, for arbitrary amplitudes,
    /// orbitals and elements of the Fock matrix.
    ///
    /// `integrals` are `(pq|rs)` over the orbitals of the equations, with the complex conjugates of
    /// `p` and `r`.
    fn check_equations(
        mut equations: CcsdEquations<'_>,
        integrals: &dyn Fn(SpinOrbital, SpinOrbital, SpinOrbital, SpinOrbital) -> f64,
        tolerance: f64,
        case: &str,
    ) {
        let spaces = equations.spaces.clone();
        equations.coupling = irregular("ia", &spaces, 4.2);
        let amplitudes = Amplitudes {
            singles: irregular("ia", &spaces, 0.9),
            doubles: irregular("ijab", &spaces, 1.8),
            budget: equations.budget,
            threads: equations.threads,
        };
        let n_occupied = equations.orbitals().map(|orbitals| orbitals.occupied.len());
        let n_empty = equations.orbitals().map(|orbitals| orbitals.empty.len());
        let spin_orbitals = |is_empty: bool, numbers: [usize; 2]| -> Vec<SpinOrbital> {
            let of_spin = |spin| (0..numbers[spin as usize]).map(move |k| (is_empty, k, spin));
            Spin::BOTH.into_iter().flat_map(of_spin).collect()
        };
        let (occupied, empty) = (spin_orbitals(false, n_occupied), spin_orbitals(true, n_empty));
        let place = |(_, k, spin): SpinOrbital| (k, spin);
        let mut singles = Vec::new();
        for &a in &empty {
            singles.extend(occupied.iter().map(|&i| amplitudes.singles.element(&[place(i), place(a)])));
        }
        let mut doubles = Vec::new();
        for &b in &empty {
            for &a in &empty {
                for &j in &occupied {
                    let element = |&i| amplitudes.doubles.element(&[i, j, a, b].map(place));
                    doubles.extend(occupied.iter().map(element));
                }
            }
        }
        let plain = PlainEquations {
            occupied,
            empty,
            eri: integrals,
            equations: &equations,
            singles,
            doubles,
            intermediates: RefCell::default(),
        };

        assert_approx_eq!(abs => equations.energy(&amplitudes).unwrap(), plain.energy(), tolerance, "{case}");
        let updated = equations.updated(&amplitudes).unwrap();
        for &i in &plain.occupied {
            for &a in &plain.empty {
                let computed = updated.singles.element(&[place(i), place(a)]);
                let expected = if i.2 == a.2 { plain.new_t1(i, a) } else { 0.0 };
                assert_approx_eq!(abs => computed, expected, tolerance, "{case}, {i:?} {a:?}");
            }
        }
        // The other elements follow by exchanging i and j or a and b.
        for (n, &i) in plain.occupied.iter().enumerate() {
            for &j in &plain.occupied[n..] {
                for (n, &a) in plain.empty.iter().enumerate() {
                    for &b in &plain.empty[n..] {
                        let computed = updated.doubles.element(&[i, j, a, b].map(place));
                        let expected = plain.new_t2([i, j, a, b]);
                        assert_approx_eq!(abs => computed, expected, tolerance, "{case}, {i:?} {j:?} {a:?} {b:?}");
                    }
                }
            }
        }
    }

    /// The coefficients of complex orbitals in the basis functions, the occupied ones first.
    struct ComplexOrbitals {
        n_occupied: usize,
        real: Matrix,
        imaginary: Matrix,
    }

    /// Returns the integrals `(pq|rs)` with the complex conjugates of `p` and `r`, which must be
    /// real, over the orbitals of spin up and spin down.
    fn complex_integrals(
        eri: &EriTensor<'_>,
        orbitals: [ComplexOrbitals; 2],
    ) -> impl Fn(SpinOrbital, SpinOrbital, SpinOrbital, SpinOrbital) -> f64 {
        // The real parts of all orbitals, then their imaginary parts.
        let parts = orbitals.each_ref().map(|ComplexOrbitals { real, imaginary, .. }| {
            let columns = [real.as_slice(), imaginary.as_slice()].concat();
            Matrix::from_column_major(real.nrows(), 2 * real.ncols(), columns)
        });
        let transformed = [(0, 0), (0, 1), (1, 1)].map(|(s, t)| {
            let (c, d) = (&parts[s], &parts[t]);
            qc_orbital_integrals::transform(eri, [c, c, d, d], &MemoryBudget::unlimited()).unwrap()
        });
        move |p: SpinOrbital, q: SpinOrbital, r: SpinOrbital, s: SpinOrbital| {
            if p.2 != q.2 || r.2 != s.2 {
                return 0.0;
            }
            // i^k for the numbers of factors i and −i.
            let mut sum = [0.0; 2];
            for combination in 0..16_usize {
                let is_imaginary = [0, 1, 2, 3].map(|k| combination >> k & 1);
                let indices = [p, q, r, s].into_iter().zip(is_imaginary).map(|((is_empty, k, spin), part)| {
                    let ComplexOrbitals { n_occupied, real, .. } = &orbitals[spin as usize];
                    k + if is_empty { *n_occupied } else { 0 } + part * real.ncols()
                });
                let [p_k, q_k, r_k, s_k] = indices.collect::<Vec<_>>().try_into().unwrap();
                let integral = match (p.2, r.2) {
                    (Spin::Alpha, Spin::Alpha) => transformed[0][[p_k, q_k, r_k, s_k]],
                    (Spin::Alpha, Spin::Beta) => transformed[1][[p_k, q_k, r_k, s_k]],
                    (Spin::Beta, Spin::Alpha) => transformed[1][[r_k, s_k, p_k, q_k]],
                    (Spin::Beta, Spin::Beta) => transformed[2][[p_k, q_k, r_k, s_k]],
                };
                let [p, q, r, s] = is_imaginary;
                let power = (3 * (p + r) + q + s) % 4;
                sum[power % 2] += if power < 2 { integral } else { -integral };
            }
            assert!(sum[1].abs() < 1e-12, "the integral has the imaginary part {}", sum[1]);
            sum[0]
        }
    }

    /// Returns the orbitals of the equations as complex ones without imaginary parts.
    fn real_orbitals(orbitals: &CorrelatedOrbitals) -> ComplexOrbitals {
        let real = all_orbitals(orbitals).coefficients;
        ComplexOrbitals {
            n_occupied: orbitals.occupied.len(),
            imaginary: Matrix::zeros(real.nrows(), real.ncols()),
            real,
        }
    }

    #[test]
    fn test_open_shell_vs_plain_sums() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let (alpha, beta) = (orbitals(3, 0.2), orbitals(2, 1.5));
        check_equations(
            CcsdEquations::unrestricted(&alpha, &beta, (&eri).into(), &budget, &threads).unwrap(),
            &complex_integrals(&eri, [&alpha, &beta].map(real_orbitals)),
            1e-13,
            "no symmetry",
        );
    }

    /// Returns orbitals with the given irreps, made of irregular combinations of all `real`
    /// orbitals that allow them, in the form for integrals over functions with a definite angular
    /// momentum and as combinations of basis functions.
    ///
    /// Orbitals with `m` and `−m` are different combinations.
    pub(crate) fn axial_orbitals(real: &OrbitalSet, irreps: &[Irrep], seed: f64) -> (OrbitalSet, [Matrix; 2]) {
        let n = real.coefficients.nrows();
        let [mut coefficients, mut real_parts, mut imaginary_parts] = [(); 3].map(|()| Vec::new());
        for (p, irrep) in irreps.iter().enumerate() {
            // The orbitals that go as cos(mφ) and as sin(mφ), in the same order.
            let combination = |of: Irrep| -> Vec<f64> {
                let columns = (0..real.len()).filter(|&q| real.irreps[q] == of);
                let mut sum = vec![0.0; n];
                for (k, q) in columns.enumerate() {
                    let weight = (seed + 1.9 * p as f64 + 2.3 * k as f64).sin();
                    for (mu, x) in sum.iter_mut().enumerate() {
                        *x += weight * real.coefficients[(mu, q)];
                    }
                }
                sum
            };
            let (first, inverse) = ((*irrep).min(irrep.inverse()), irrep.inverse());
            let cosine = combination(first);
            coefficients.extend_from_slice(&cosine);
            if *irrep == inverse {
                real_parts.extend_from_slice(&cosine);
                imaginary_parts.extend(vec![0.0; n]);
            } else {
                // (c ± i s)/√2
                let factor = 0.5_f64.sqrt();
                let sign = if *irrep == first { factor } else { -factor };
                real_parts.extend(cosine.iter().map(|x| factor * x));
                imaginary_parts.extend(combination(first.inverse()).iter().map(|x| sign * x));
            }
        }
        let matrix = |columns| Matrix::from_column_major(n, irreps.len(), columns);
        let set = OrbitalSet {
            coefficients: matrix(coefficients),
            energies: (0..irreps.len()).map(|p| seed + 0.37 * p as f64).collect(),
            irreps: irreps.to_vec(),
            form: OrbitalForm::Real,
        };
        (set, [matrix(real_parts), matrix(imaginary_parts)])
    }

    /// Returns the equations for [arranged](CcsdEquations::from_arranged) orbitals, with the coupling
    /// of occupied and empty ones by the Fock matrices `focks`.
    pub(crate) fn arranged_equations<'a>(
        orbitals: [CorrelatedOrbitals; 2],
        focks: [&Matrix; 2],
        eri: BlockSource<'_>,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> CcsdEquations<'a> {
        let mut equations = CcsdEquations::from_arranged(orbitals, eri, budget, threads).unwrap();
        equations.coupling = equations.fock_elements("ia", focks, eri).unwrap();
        equations
    }

    #[test]
    fn test_different_orbitals_of_opposite_angular_momentum_vs_plain_sums() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let mut n_cases = 0;
        for_each_linear_molecule(|name, [axial, plain, factors], orbitals| {
            let BlockSource::Plain(EriSource::Exact(eri)) = plain else {
                panic!("the second source has integrals over basis functions");
            };
            // The orbitals from which others are made, with several for each irrep.
            let all = all_orbitals(orbitals);
            let n_with = |irrep| all.irreps.iter().filter(|&&other| other == irrep).count();
            let parity = name.contains("N2").then_some(Parity::Ungerade);
            let [sigma, plus, minus] = [0, 1, -1].map(|m| Irrep::axial(m, parity));
            let delta = Irrep::axial(-2, name.contains("N2").then_some(Parity::Gerade));
            if n_with(sigma) == 0 || n_with(plus) < 2 || n_with(delta) == 0 {
                return;
            }
            n_cases += 1;
            // Pairs of different orbitals, and some without the opposite angular momentum.
            let irreps: [[&[Irrep]; 2]; 2] = [
                [&[sigma, plus, minus], &[sigma, plus, minus, delta]],
                [&[sigma, minus], &[plus, minus, minus]],
            ];
            let mut complex = Vec::new();
            let mut arranged = Vec::new();
            for (spin, [occupied, empty]) in irreps.into_iter().enumerate() {
                let sorted = |irreps: &[Irrep]| {
                    let mut irreps = irreps.to_vec();
                    irreps.sort_unstable();
                    irreps
                };
                let seed = 0.8 * spin as f64;
                let (occupied, occupied_parts) = axial_orbitals(&all, &sorted(occupied), seed - 4.1);
                let (empty, empty_parts) = axial_orbitals(&all, &sorted(empty), seed + 0.6);
                assert!(!empty.is_self_conjugate());
                let [real, imaginary] = [0, 1].map(|part| {
                    let columns = [occupied_parts[part].as_slice(), empty_parts[part].as_slice()].concat();
                    Matrix::from_column_major(occupied_parts[part].nrows(), occupied.len() + empty.len(), columns)
                });
                complex.push(ComplexOrbitals {
                    n_occupied: occupied.len(),
                    real,
                    imaginary,
                });
                arranged.push(CorrelatedOrbitals { occupied, empty });
            }
            let integrals = complex_integrals(eri, complex.try_into().ok().unwrap());
            for (form, eri, tolerance) in [("exact", axial, 1e-11), ("vectors", factors, 1e-10)] {
                let arranged = [0, 1].map(|spin: usize| CorrelatedOrbitals {
                    occupied: arranged[spin].occupied.clone(),
                    empty: arranged[spin].empty.clone(),
                });
                let equations = CcsdEquations::from_arranged(arranged, eri, &budget, &threads).unwrap();
                check_equations(equations, &integrals, tolerance, &format!("{name}, {form}"));
            }
        });
        assert!(n_cases >= 2, "{n_cases} cases");
    }

    #[test]
    fn test_blocks_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_symmetry(|name, sources, orbitals| {
            // Other orbitals for spin down, with other numbers in each irrep.
            let (o, v) = (&orbitals.occupied, &orbitals.empty);
            let part = |n: usize, is_occupied: bool| {
                let indices = (0..n).filter(|p| (p % 3 == 0) == is_occupied);
                v.select(&indices.collect::<Vec<_>>())
            };
            let alpha = CorrelatedOrbitals {
                occupied: o.clone(),
                empty: v.clone(),
            };
            let mut beta = CorrelatedOrbitals {
                occupied: part(v.len(), true),
                empty: part(v.len(), false),
            };
            // Below all empty orbitals.
            beta.occupied.energies.iter_mut().for_each(|energy| *energy -= 10.0);
            // Any totally symmetric matrices.
            let basis = sources[1].basis();
            let focks = [basis.matrix(&kinetic()), basis.matrix(&overlap())];
            let equations = sources
                .map(|eri| CcsdEquations::with_coupling(&alpha, &beta, focks.each_ref(), eri, &budget, &threads).unwrap());
            compare_updates(name, &equations, true);
        });
    }

    #[test]
    fn test_axial_orbitals_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_linear_molecule(|name, sources, CorrelatedOrbitals { occupied, empty }| {
            // Both orbitals of a pair have the same energy, and no others have it.
            let mut energies = empty.energies.clone();
            energies.dedup();
            let part = |is_occupied: bool| {
                let number = |p: usize| energies.iter().position(|&energy| energy == empty.energies[p]).unwrap();
                let indices = (0..empty.len()).filter(|&p| (number(p) % 3 == 0) == is_occupied);
                empty.select(&indices.collect::<Vec<_>>())
            };
            let alpha = CorrelatedOrbitals {
                occupied: occupied.clone(),
                empty: empty.clone(),
            };
            let mut beta = CorrelatedOrbitals {
                occupied: part(true),
                empty: part(false),
            };
            // Below all empty orbitals.
            beta.occupied.energies.iter_mut().for_each(|energy| *energy -= 10.0);
            let basis = sources[1].basis();
            let focks = [basis.matrix(&kinetic()), basis.matrix(&overlap())];
            let equations = sources
                .map(|eri| CcsdEquations::with_coupling(&alpha, &beta, focks.each_ref(), eri, &budget, &threads).unwrap());
            // The complex orbitals are not those of the single block.
            compare_updates(name, &equations, false);
        });
    }

    /// Compares the energies and the norms of the amplitudes in three updates for the same molecule
    /// with exact integrals in symmetry blocks, without symmetry, and with vectors in blocks. If
    /// the orbitals are the `same`, all amplitudes are compared too.
    fn compare_updates(name: &str, [blocks, one_block, vectors]: &[CcsdEquations<'_>; 3], same: bool) {
        assert!(
            blocks.integrals.vvov.blocks[0].tensor.as_slice().len()
                < one_block.integrals.vvov.blocks[0].tensor.as_slice().len()
        );
        for (form, computed, tolerance) in [("exact", blocks, 1e-11), ("vectors", vectors, 1e-10)] {
            // The orbitals have the same order with and without blocks. The amplitudes of the
            // first order have the symmetry of the orbitals, and others follow from them.
            let mut amplitudes = [computed, one_block].map(|equations| equations.first_order_amplitudes().unwrap());
            for step in 0..3 {
                let case = format!("{name}, {form}, step {step}");
                let [numbers, expected] = [0, 1].map(|k| {
                    let (equations, amplitudes) = ([computed, one_block][k], &amplitudes[k]);
                    [
                        equations.energy(amplitudes).unwrap(),
                        amplitudes.norm(),
                        amplitudes.singles_norm(),
                    ]
                });
                assert!(expected.iter().all(|x| x.abs() > 1e-3), "{case}: {expected:?}");
                assert_approx_eq!(iter => &numbers, &expected, tolerance, "{case}");
                if same {
                    let elements = amplitudes.each_ref().map(all_elements);
                    assert_approx_eq!(abs iter => &elements[0], &elements[1], tolerance, "{case}");
                }
                let updated = [0, 1].map(|k| [computed, one_block][k].updated(&amplitudes[k]).unwrap());
                amplitudes = updated;
                // Of similar size in each step, so that all terms matter.
                let factor = 0.5 / amplitudes[1].norm();
                for amplitudes in &mut amplitudes {
                    for block in amplitudes.blocks_mut() {
                        block.iter_mut().for_each(|x| *x *= factor);
                    }
                }
            }
        }
    }

    /// Returns the amplitudes for all spin orbitals, with the zeros.
    fn all_elements(amplitudes: &Amplitudes<'_>) -> Vec<f64> {
        let mut elements = Vec::new();
        let doubles = &amplitudes.doubles;
        for block in &amplitudes.singles.blocks {
            elements.extend_from_slice(to_matrix(&block.tensor).as_slice());
        }
        for block in &doubles.blocks {
            let dims: Vec<usize> = block.tensor.spaces().map(IndexSpace::dim).collect();
            for number in 0..dims.iter().product() {
                let mut rest = number;
                let index: Vec<(usize, Spin)> = dims
                    .iter()
                    .zip(&block.spins)
                    .map(|(dim, &spin)| {
                        let index = rest % dim;
                        rest /= dim;
                        (index, spin)
                    })
                    .collect();
                elements.push(doubles.element(&index));
            }
        }
        elements
    }

    #[test]
    fn test_coupling_from_fock_matrices() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let (alpha, beta) = (orbitals(3, 0.2), orbitals(2, 1.5));
        let focks = [0.7, 2.2].map(|seed| Matrix::from_fn(5, 5, |i, j| (seed + (i * j) as f64 + (i + j) as f64).cos()));
        let [f_alpha, f_beta] = &focks;
        let equations =
            CcsdEquations::with_coupling(&alpha, &beta, [f_alpha, f_beta], (&eri).into(), &budget, &threads).unwrap();
        for (spin, orbitals, fock) in [(Spin::Alpha, &alpha, f_alpha), (Spin::Beta, &beta, f_beta)] {
            let (occupied, empty) = (&orbitals.occupied.coefficients, &orbitals.empty.coefficients);
            for i in 0..occupied.ncols() {
                for a in 0..empty.ncols() {
                    let mut expected = 0.0;
                    for mu in 0..5 {
                        for nu in 0..5 {
                            expected += occupied[(mu, i)] * fock[(mu, nu)] * empty[(nu, a)];
                        }
                    }
                    let computed = equations.coupling.element(&[(i, spin), (a, spin)]);
                    assert_approx_eq!(abs => computed, expected, 1e-13, "{spin:?} {i} {a}");
                }
            }
        }
    }

    #[test]
    fn test_norm_counts_each_amplitude_once() {
        let spaces = without_symmetry([2, 1], [2, 1]);
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let mut ones = Amplitudes {
            singles: SpinSum::new("ia", &spaces, &budget, &threads).unwrap().finish(),
            doubles: SpinSum::new("ijab", &spaces, &budget, &threads).unwrap().finish(),
            budget: &budget,
            threads: &threads,
        };
        // 4 + 1 single and 1 + 4 double excitations.
        for block in &mut ones.singles.blocks {
            block.tensor.as_mut_slice().fill(1.0);
        }
        // t_ij^ab at position i + 2j + 4a + 8b, which changes its sign with i ↔ j and a ↔ b.
        for (position, value) in [(10, 1.0), (9, -1.0), (6, -1.0), (5, 1.0)] {
            ones.doubles.blocks[0].tensor.as_mut_slice()[position] = value;
        }
        ones.doubles.blocks[1].tensor.as_mut_slice().fill(1.0);
        assert_approx_eq!(ones.norm(), 10_f64.sqrt(), 1e-15);
        assert_approx_eq!(ones.singles_norm(), 5_f64.sqrt(), 1e-15);
    }
}
