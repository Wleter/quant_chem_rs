//! MP2 correlation energies.

use std::borrow::Cow;

use qc_hartree_fock::{
    RhfResult,
    RohfReference,
    SpinOrbitals,
    UhfResult,
};
use qc_matrix::Matrix;
use qc_orbital_integrals::{
    BlockHalfTransformed,
    BlockSource,
    CorrelatedOrbitals,
    FrozenCore,
    FrozenCoreError,
    OrbitalSet,
};
use qc_parallel::Threads;
use qc_symmetry::Irrep;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
    SubBlock,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};
use thiserror::Error;

/// The smallest number of integrals for each thread of the sum over pairs. They take some 20 µs,
/// longer than waking a thread.
const MIN_PART: usize = 1 << 14;

/// The MP2 correlation energy in Eₕ, to be added to the Hartree–Fock energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mp2Energy {
    /// The contribution of the pairs of electrons with equal spins, of both spins together.
    pub same_spin: f64,
    /// The contribution of the pairs of electrons with opposite spins.
    pub opposite_spin: f64,
    /// The contribution of excitations of single electrons. It is zero for restricted closed-shell
    /// and unrestricted solutions, whose orbitals are already optimal for each spin.
    pub singles: f64,
}

impl Mp2Energy {
    /// Returns the whole correlation energy, the sum of all contributions.
    pub fn total(&self) -> f64 {
        self.same_spin + self.opposite_spin + self.singles
    }
}

/// Error returned if an MP2 energy cannot be computed.
#[derive(Debug, Error)]
pub enum Mp2Error {
    /// The frozen core doesn't fit the orbitals.
    #[error(transparent)]
    FrozenCore(#[from] FrozenCoreError),
    /// The integrals don't fit in the memory budget.
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

/// Returns the MP2 correlation energy of the restricted Hartree–Fock solution `reference`.
///
/// With the occupied orbitals `i`, `j`, the empty ones `a`, `b` and
/// `D = ε_i + ε_j − ε_a − ε_b`, the contributions are (Szabo and Ostlund, *Modern Quantum
/// Chemistry*, section 6.5)
///
/// - opposite spins: `Σ_ijab (ia|jb)² / D`,
/// - equal spins: `Σ_ijab (ia|jb) [(ia|jb) − (ib|ja)] / D`.
///
/// The orbitals of `core` are left out of the sums over occupied orbitals, [`FrozenCore::none`]
/// correlates all electrons. `eri` must have the integrals over the basis functions of `reference`,
/// normally those of its Hartree–Fock calculation. If they are in symmetry blocks, it has to be the
/// same symmetry as that of `reference`. Orbitals of [definite angular
/// momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) need blocks over functions
/// that have one too, such as those of `EriBlocks::compute_axial`.
///
/// # Accuracy
///
/// The error of the correlation energy is linear in that of the orbitals, while the error of the
/// Hartree–Fock energy is quadratic. `reference` therefore has to be converged to a smaller
/// commutator than the Hartree–Fock energy alone needs.
///
/// With vectors of a Cholesky decomposition or density fitting as `eri`, the energy also has their
/// error. For weak interactions, a Cholesky decomposition with a threshold of `1e-6` Eₕ is
/// recommended: it changes the correlation energy of water in cc-pVDZ by about 1e-6 Eₕ and the
/// interaction energy of He and H2 by less than 1e-8 Eₕ. Auxiliary basis sets for Coulomb and
/// exchange matrices ("JK-fit") are not made for MP2; def2-universal-JKFIT changes the correlation
/// energy of water by 3e-5 Eₕ.
///
/// Perturbation theory assumes that the occupied orbitals lie well below the empty ones. Where they
/// come close, as in stretched bonds, `D` approaches zero and the energy diverges. It is not finite
/// if `D` is exactly zero.
///
/// # Memory
///
/// The integrals `(ia|jb)`, at most `n_occ² n_empty²` numbers, are reserved from `budget`, and also
/// the intermediate quantities of [`BlockSource::transform`]. With integrals in symmetry blocks,
/// those over orbitals that vanish by symmetry are not stored, and if the budget is tight, only
/// some orbitals `j` are taken at a time, or some vectors, which takes longer.
///
/// # Threads
///
/// The integrals and the sum over pairs are computed by the `threads`, except for integrals over
/// basis functions without symmetry blocks, [`BlockSource::Plain`]. The number of threads can
/// change the rounding errors of the energy.
///
/// # Errors
///
/// Returns an [`Mp2Error`] if the integrals don't fit in the budget, or if `core` can't be
/// separated from the other occupied orbitals (see [`CorrelatedOrbitals::new`]).
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions, if the
/// orbitals don't have the symmetry of the blocks of `eri`, or if they have a definite angular
/// momentum and `eri` is over real functions.
///
/// # Examples
///
/// ```
/// use qc_hartree_fock::rhf;
/// use qc_integral::EriTensor;
/// use qc_jk::InCoreJk;
/// use qc_molecule::{
///     Atom,
///     Element,
///     Molecule,
/// };
/// use qc_mp2::rhf_mp2;
/// use qc_operator::CorePotentials;
/// use qc_orbital_integrals::FrozenCore;
/// use qc_parallel::Threads;
/// use qc_scf::{
///     Convergence,
///     ScfSettings,
///     ScfSystem,
/// };
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_symmetry::Symmetry;
/// use qc_utils::memory::MemoryBudget;
///
/// // H2 in STO-3G with a bond length of 1.4 bohr.
/// let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
/// let hydrogen = Element::from_symbol("H").unwrap();
/// let molecule = Molecule::new(positions.map(|r| Atom::new(hydrogen, r)).to_vec(), 0, 1)?;
/// let mut shells = Vec::new();
/// for position in positions {
///     let exponents = vec![3.42525091, 0.62391373, 0.1688554];
///     let coefficients = vec![0.15432897, 0.53532814, 0.44463454];
///     shells.push(Shell::new(
///         position,
///         0,
///         ShellKind::Spherical,
///         exponents,
///         coefficients,
///     )?);
/// }
/// let basis = AoBasis::new(shells);
///
/// let symmetry = Symmetry::detect(&molecule, &basis);
/// let system = ScfSystem::new(
///     &molecule,
///     &basis,
///     &CorePotentials::default(),
///     &symmetry,
///     1e-8,
/// )?;
/// let budget = MemoryBudget::unlimited();
/// let mut jk = InCoreJk::new(EriTensor::compute(&basis, 1e-12, &budget)?);
/// let settings = ScfSettings::new(Convergence {
///     energy: 1e-10,
///     commutator: 1e-9,
///     max_iterations: 100,
/// });
/// let reference = rhf(&system, &mut jk, &settings)?;
/// let correlation = rhf_mp2(
///     &reference,
///     &FrozenCore::none(),
///     jk.eri(),
///     &budget,
///     &Threads::serial(),
/// )?;
///
/// // PySCF gives −0.0131579. The two electrons have opposite spins.
/// assert!((correlation.total() - (-0.0131579)).abs() < 1e-7);
/// assert_eq!(correlation.same_spin, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rhf_mp2<'a>(
    reference: &RhfResult,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<Mp2Energy, Mp2Error> {
    let eri = eri.into();
    let orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, core)?;
    let orbitals = arranged(&orbitals, eri);
    let spins = [Spins::Equal, Spins::Opposite];
    let [same_spin, opposite_spin] = sum_over_parts(&orbitals, &orbitals, spins, eri, budget, threads)?;
    Ok(Mp2Energy {
        // Spin up and spin down contribute equally.
        same_spin: 2.0 * same_spin,
        opposite_spin,
        singles: 0.0,
    })
}

/// Returns the MP2 correlation energy of the unrestricted Hartree–Fock solution `reference`.
///
/// With the occupied orbitals `i`, `j`, the empty ones `a`, `b` and
/// `D = ε_i + ε_j − ε_a − ε_b`, the contributions are (Szabo and Ostlund, *Modern Quantum
/// Chemistry*, section 6.5, with the sums over spin written out)
///
/// - opposite spins: `Σ_ijab (ia|jb)² / D`, where `i`, `a` have spin up and `j`, `b` spin down,
/// - equal spins: `½ Σ_ijab (ia|jb) [(ia|jb) − (ib|ja)] / D` for each spin, with all four orbitals
///   of that spin.
///
/// The orbitals of `core` are left out of the sums over occupied orbitals of both spins. `eri` must
/// have the integrals over the basis functions of `reference`. The energy is that of the solution
/// as it is, including its spin contamination (see [`UhfResult::s_squared`]).
///
/// # Accuracy
///
/// As for [`rhf_mp2`]: `reference` has to be converged to a smaller commutator than the
/// Hartree–Fock energy alone needs, approximate integrals add their error, and the energy diverges
/// where occupied and empty orbitals come close.
///
/// # Memory
///
/// As for [`rhf_mp2`], for the integrals `(ia|jb)` of one combination of spins after the other.
///
/// # Threads
///
/// As for [`rhf_mp2`].
///
/// # Errors
///
/// Returns an [`Mp2Error`] if the integrals don't fit in the budget, or if `core` can't be
/// separated from the other occupied orbitals (see [`CorrelatedOrbitals::new`]).
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions, if the
/// orbitals don't have the symmetry of the blocks of `eri`, or if they have a definite angular
/// momentum and `eri` is over real functions.
pub fn uhf_mp2<'a>(
    reference: &UhfResult,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<Mp2Energy, Mp2Error> {
    let eri = eri.into();
    let correlated = |set: &SpinOrbitals| CorrelatedOrbitals::new(&set.orbitals, &set.occupied, core);
    let (alpha, beta) = (correlated(&reference.alpha)?, correlated(&reference.beta)?);
    let (same_spin, opposite_spin) = pair_energies(&alpha, &beta, eri, budget, threads)?;
    Ok(Mp2Energy {
        same_spin,
        opposite_spin,
        singles: 0.0,
    })
}

/// Returns the MP2 correlation energy of the restricted open-shell Hartree–Fock solution
/// `reference` (see
/// [`RohfResult::with_fock_matrices`](qc_hartree_fock::RohfResult::with_fock_matrices)).
///
/// Several definitions of MP2 exist for such a solution, with different energies. This one is known
/// as RMP2 (Knowles, Andrews, Amos, Handy and Pople, *Chem. Phys. Lett.* **186**, 130 (1991)). The
/// contributions of pairs are those of [`uhf_mp2`] with the semi-canonical orbitals of each spin
/// (see [`CorrelatedOrbitals::semicanonical`]).
/// The Fock matrices `F^σ` have elements between occupied and empty orbitals, so single excitations
/// contribute too:
///
/// - `Σ_σ Σ_ia |F^σ_ia|² / (ε_i − ε_a)`, with `i`, `a` of spin `σ`.
///
/// The orbitals of `core` are left out of all sums over occupied orbitals. They are taken out of
/// the closed orbitals, so they are the same for both spins. `eri` must have the integrals over the
/// basis functions of `reference`. For a closed shell the energy is that of [`rhf_mp2`].
///
/// The Hartree–Fock solution has a definite total spin, so the energy doesn't suffer from the spin
/// contamination that can spoil [`uhf_mp2`].
///
/// # Accuracy
///
/// As for [`rhf_mp2`]: the solution has to be converged to a smaller commutator than the
/// Hartree–Fock energy alone needs, approximate integrals add their error, and the energy diverges
/// where occupied and empty orbitals come close.
///
/// # Memory
///
/// As for [`uhf_mp2`].
///
/// # Threads
///
/// As for [`rhf_mp2`].
///
/// # Errors
///
/// Returns an [`Mp2Error`] if the integrals don't fit in the budget, or if `core` can't be
/// separated from the other closed orbitals (see [`CorrelatedOrbitals::semicanonical`]).
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions, if the
/// orbitals don't have the symmetry of the blocks of `eri`, or if they have a definite angular
/// momentum and `eri` is over real functions.
pub fn rohf_mp2<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<Mp2Energy, Mp2Error> {
    let [alpha, beta] = CorrelatedOrbitals::semicanonical(reference, core)?;
    let (same_spin, opposite_spin) = pair_energies(&alpha, &beta, eri.into(), budget, threads)?;
    Ok(Mp2Energy {
        same_spin,
        opposite_spin,
        singles: singles_energy(&reference.fock_alpha, &alpha) + singles_energy(&reference.fock_beta, &beta),
    })
}

/// Returns `Σ_ia |F_ia|² / (ε_i − ε_a)` over `orbitals` of one spin with the Fock matrix `fock`
/// over the basis functions.
fn singles_energy(fock: &Matrix, orbitals: &CorrelatedOrbitals) -> f64 {
    let coupling = orbitals.occupied.coefficients.transpose() * fock * &orbitals.empty.coefficients;
    let mut sum = 0.0;
    for (a, energy_a) in orbitals.empty.energies.iter().enumerate() {
        for (i, energy_i) in orbitals.occupied.energies.iter().enumerate() {
            sum += coupling[(i, a)].powi(2) / (energy_i - energy_a);
        }
    }
    sum
}

/// Returns the contributions of the pairs of electrons with equal and with opposite spins, given
/// the orbitals of spin up and spin down.
fn pair_energies(
    alpha: &CorrelatedOrbitals,
    beta: &CorrelatedOrbitals,
    eri: BlockSource<'_>,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<(f64, f64), MemoryError> {
    let [alpha, beta] = [alpha, beta].map(|orbitals| arranged(orbitals, eri));
    let mut same_spin = 0.0;
    for orbitals in [&alpha, &beta] {
        // A single electron has no partner of the same spin.
        if orbitals.occupied.len() > 1 {
            let [energy] = sum_over_parts(orbitals, orbitals, [Spins::Equal], eri, budget, threads)?;
            same_spin += energy;
        }
    }
    // The transformation is cheapest with the smaller occupied set, that of spin down, second.
    let [opposite_spin] = sum_over_parts(&alpha, &beta, [Spins::Opposite], eri, budget, threads)?;
    Ok((same_spin, opposite_spin))
}

/// Returns `orbitals` in the order needed for the integrals from `eri`.
fn arranged(orbitals: &CorrelatedOrbitals, eri: BlockSource<'_>) -> CorrelatedOrbitals {
    CorrelatedOrbitals {
        occupied: eri.arranged(&orbitals.occupied),
        empty: eri.arranged(&orbitals.empty),
    }
}

/// Returns the contributions of the pairs of electrons with each of the given `spins`, one electron
/// from `first` and one from `second`, whose integrals are computed once. The orbitals `j` of the
/// integrals `(ia|jb)` are taken in parts that fit in what is left of `budget`.
fn sum_over_parts<const N: usize>(
    first: &CorrelatedOrbitals,
    second: &CorrelatedOrbitals,
    spins: [Spins; N],
    eri: BlockSource<'_>,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<[f64; N], MemoryError> {
    let n = second.occupied.len();
    let part = |start: usize, len: usize| {
        if len >= n {
            // Not a copy, because the transformation of vectors is faster if it finds the same
            // orbitals in both pairs, which it recognises by their address.
            return Cow::Borrowed(&second.occupied);
        }
        let indices: Vec<usize> = (start..n.min(start + len)).collect();
        Cow::Owned(second.occupied.select(&indices))
    };
    // The integrals (īa|j̄b), where a bar marks the complex conjugate, see `energy_of_pairs`.
    let [i, b] = [&first.occupied, &second.empty].map(conjugated);
    let (i, a, b): (&OrbitalSet, _, &OrbitalSet) = (&i, &first.empty, &b);
    let len = match eri {
        BlockSource::Blocks(eri) => {
            let available = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
            let fits = |len: &usize| {
                (0..n).step_by(*len).all(|start| {
                    let occupied = part(start, *len);
                    let half = BlockHalfTransformed::size(eri, [&occupied, b]);
                    let [i, a, j, b] = [i, a, &occupied, b].map(|set| IndexSpace::from_irreps(&set.irreps));
                    half + BlockTensor::size(&[i, a], &[j.inverse(), b.inverse()]) <= available
                })
            };
            // If not even a single orbital fits, the transformation returns the error.
            (1..=n).rev().find(fits).unwrap_or(1)
        }
        // The transformation splits its own work.
        BlockSource::FactorBlocks(_) | BlockSource::Plain(_) => n.max(1),
    };
    let mut sums = [0.0; N];
    for start in (0..n).step_by(len) {
        let occupied = part(start, len);
        let sets = [i, a, &occupied, b];
        let integrals = eri.transform(sets, budget, threads)?;
        for (sum, &spins) in sums.iter_mut().zip(&spins) {
            *sum += energy_of_pairs(&integrals, sets, spins, threads);
        }
    }
    Ok(sums)
}

/// Returns the complex conjugates of `orbitals`, which are the same set if it is self-conjugate.
fn conjugated(orbitals: &OrbitalSet) -> Cow<'_, OrbitalSet> {
    if orbitals.is_self_conjugate() {
        // Not a copy, see `sum_over_parts`.
        Cow::Borrowed(orbitals)
    } else {
        Cow::Owned(orbitals.conjugated())
    }
}

/// The electrons whose pairs contribute to an energy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spins {
    Equal,
    Opposite,
}

/// Returns `½ Σ_ijab (īa|j̄b) [(īa|j̄b) − (īb|j̄a)] / D` for equal spins and `Σ_ijab (īa|j̄b)² / D`
/// for opposite ones. A bar marks the complex conjugate, and real orbitals are their own
/// conjugates. For orbitals with an angular momentum about the axis these are the formulas for
/// complex orbitals, whose integrals are real numbers.
///
/// `integrals` are those over the `sets` `ī`, `a`, `j`, `b̄`, as [`BlockSource::transform`] gives
/// them: the columns are the pairs of the conjugates of the third and the fourth set. For equal
/// spins `a` and `b` are the same orbitals, so `(īb|j̄a)` is an element of the same tensor.
///
/// The `threads` share the orbitals `b`. Their number doesn't change the result.
fn energy_of_pairs(integrals: &BlockTensor, sets: [&OrbitalSet; 4], spins: Spins, threads: &Threads) -> f64 {
    // The orbital energies of each irrep.
    let energies = sets.map(OrbitalSet::energies_by_irrep);
    let space = |index| integrals.spaces().nth(index).expect("the integrals have four indices");
    // For equal spins, the position of each irrep of a among those of b, and the other way round.
    let positions = (spins == Spins::Equal).then(|| [positions(space(1), space(3)), positions(space(3), space(1))]);
    let blocks = integrals.sub_blocks().map(|direct| {
        let irreps = <[usize; 4]>::try_from(direct.irreps.as_slice()).expect("the integrals have four indices");
        let [i, a, j, b] = irreps;
        // (īb|j̄a), with a and b in each other's place.
        let exchange = positions
            .as_ref()
            .map(|[of_a, of_b]| integrals.sub_block(&[i, of_b[b], j, of_a[a]]));
        PairSums {
            direct,
            exchange,
            energies: [0, 1, 2, 3].map(|x| energies[x][irreps[x]]),
        }
    });
    let blocks: Vec<PairSums<'_>> = blocks.collect();
    let parts = blocks.iter().flat_map(|block| {
        let [.., energies_b] = block.energies;
        (0..energies_b.len()).map(move |b| (block, b))
    });
    let parts: Vec<(&PairSums<'_>, usize)> = parts.collect();
    let n_threads = (integrals.as_slice().len() / MIN_PART).clamp(1, threads.n_threads());
    let sums = threads.map_with(&mut vec![(); n_threads], parts, |(), (block, b)| block.sum(b));
    let sum: f64 = sums.iter().sum();
    match spins {
        Spins::Equal => 0.5 * sum,
        Spins::Opposite => sum,
    }
}

/// The integrals for one combination of irreps of `i`, `a`, `j` and `b` in [`energy_of_pairs`].
struct PairSums<'a> {
    /// `(īa|j̄b)`
    direct: SubBlock<'a>,
    /// `(īb|j̄a)`, for equal spins only.
    exchange: Option<SubBlock<'a>>,
    /// The energies of the orbitals `i`, `a`, `j` and `b`.
    energies: [&'a [f64]; 4],
}

impl PairSums<'_> {
    /// Returns the sum over `i`, `a` and `j` for one orbital `b`, without the factor ½.
    fn sum(&self, b: usize) -> f64 {
        let [energies_i, energies_a, energies_j, energies_b] = self.energies;
        let mut sum = 0.0;
        for (j, energy_j) in energies_j.iter().enumerate() {
            for (a, energy_a) in energies_a.iter().enumerate() {
                let others = energy_j - energy_a - energies_b[b];
                let terms = column(&self.direct, [a, j, b]).iter().zip(energies_i);
                sum += match &self.exchange {
                    None => terms.map(|(x, energy_i)| x * x / (energy_i + others)).sum::<f64>(),
                    Some(exchange) => terms
                        .zip(column(exchange, [b, j, a]))
                        .map(|((x, energy_i), y)| x * (x - y) / (energy_i + others))
                        .sum(),
                };
            }
        }
        sum
    }
}

/// Returns the position of each irrep of `space` in `other`, which must have the same orbitals.
fn positions(space: &IndexSpace, other: &IndexSpace) -> Vec<usize> {
    let position = |irrep: Irrep| other.blocks().iter().position(|&(candidate, _)| candidate == irrep);
    let blocks = space.blocks().iter();
    blocks
        .map(|&(irrep, _)| position(irrep).expect("electrons of equal spins have the same orbitals"))
        .collect()
}

/// Returns the elements of `block` for the given last three indices, from the first `i` on.
fn column<'a>(block: &SubBlock<'a>, [a, j, b]: [usize; 3]) -> &'a [f64] {
    &block.values[a * block.strides[1] + j * block.strides[2] + b * block.strides[3]..]
}
