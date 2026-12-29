//! MP2 correlation energies.

use qc_hartree_fock::{
    RhfResult,
    RohfReference,
    SpinOrbitals,
    UhfResult,
};
use qc_matrix::Matrix;
use qc_orbital_integrals::{
    CorrelatedOrbitals,
    EriSource,
    FrozenCore,
    FrozenCoreError,
    transform,
};
use qc_tensor::Tensor4;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};
use thiserror::Error;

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
/// normally those of its Hartree–Fock calculation.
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
/// The integrals `(ia|jb)`, `n_occ² n_empty²` numbers, are reserved from `budget`, and also the
/// scratch space of [`transform`].
///
/// # Errors
///
/// Returns an [`Mp2Error`] if the integrals don't fit in the budget, or if `core` can't be
/// separated from the other occupied orbitals (see [`CorrelatedOrbitals::new`]).
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions.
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
/// let correlation = rhf_mp2(&reference, &FrozenCore::none(), jk.eri(), &budget)?;
///
/// // PySCF gives −0.0131579. The two electrons have opposite spins.
/// assert!((correlation.total() - (-0.0131579)).abs() < 1e-7);
/// assert_eq!(correlation.same_spin, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rhf_mp2<'a>(
    reference: &RhfResult,
    core: &FrozenCore,
    eri: impl Into<EriSource<'a>>,
    budget: &MemoryBudget,
) -> Result<Mp2Energy, Mp2Error> {
    let eri = eri.into();
    let orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, core)?;
    let integrals = integrals(&orbitals, &orbitals, eri, budget)?;
    Ok(Mp2Energy {
        // Spin up and spin down contribute equally.
        same_spin: 2.0 * same_spin_energy(&integrals, &orbitals),
        opposite_spin: opposite_spin_energy(&integrals, &orbitals, &orbitals),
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
/// The integrals `(ia|jb)` of each combination of spins, up to `n_occ² n_empty²` numbers, are
/// reserved from `budget` one combination after the other, and also the scratch space of
/// [`transform`].
///
/// # Errors
///
/// Returns an [`Mp2Error`] if the integrals don't fit in the budget, or if `core` can't be
/// separated from the other occupied orbitals (see [`CorrelatedOrbitals::new`]).
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions.
pub fn uhf_mp2<'a>(
    reference: &UhfResult,
    core: &FrozenCore,
    eri: impl Into<EriSource<'a>>,
    budget: &MemoryBudget,
) -> Result<Mp2Energy, Mp2Error> {
    let eri = eri.into();
    let correlated = |set: &SpinOrbitals| CorrelatedOrbitals::new(&set.orbitals, &set.occupied, core);
    let (alpha, beta) = (correlated(&reference.alpha)?, correlated(&reference.beta)?);
    let (same_spin, opposite_spin) = pair_energies(&alpha, &beta, eri, budget)?;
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
/// # Errors
///
/// Returns an [`Mp2Error`] if the integrals don't fit in the budget, or if `core` can't be
/// separated from the other closed orbitals (see [`CorrelatedOrbitals::semicanonical`]).
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions.
pub fn rohf_mp2<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: impl Into<EriSource<'a>>,
    budget: &MemoryBudget,
) -> Result<Mp2Energy, Mp2Error> {
    let [alpha, beta] = CorrelatedOrbitals::semicanonical(reference, core)?;
    let (same_spin, opposite_spin) = pair_energies(&alpha, &beta, eri.into(), budget)?;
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
    eri: EriSource<'_>,
    budget: &MemoryBudget,
) -> Result<(f64, f64), MemoryError> {
    let mut same_spin = 0.0;
    for orbitals in [alpha, beta] {
        // A single electron has no partner of the same spin.
        if orbitals.occupied.energies.len() > 1 {
            same_spin += same_spin_energy(&integrals(orbitals, orbitals, eri, budget)?, orbitals);
        }
    }
    // The transformation is cheapest with the smaller occupied set, that of spin down, second.
    let opposite_spin = opposite_spin_energy(&integrals(alpha, beta, eri, budget)?, alpha, beta);
    Ok((same_spin, opposite_spin))
}

/// Returns `(ia|jb)` with `i`, `a` from `first` and `j`, `b` from `second`.
fn integrals(
    first: &CorrelatedOrbitals,
    second: &CorrelatedOrbitals,
    eri: EriSource<'_>,
    budget: &MemoryBudget,
) -> Result<Tensor4, MemoryError> {
    transform(
        eri,
        [
            &first.occupied.coefficients,
            &first.empty.coefficients,
            &second.occupied.coefficients,
            &second.empty.coefficients,
        ],
        budget,
    )
}

/// Returns `½ Σ_ijab (ia|jb) [(ia|jb) − (ib|ja)] / D`, given the `integrals` `(ia|jb)` over
/// `orbitals`.
fn same_spin_energy(integrals: &Tensor4, orbitals: &CorrelatedOrbitals) -> f64 {
    0.5 * sum_over_pairs(orbitals, orbitals, |a, j, b| {
        let direct = integrals.column([a, j, b]);
        let exchange = integrals.column([b, j, a]);
        direct
            .iter()
            .zip(exchange)
            .map(|(direct, exchange)| direct * (direct - exchange))
    })
}

/// Returns `Σ_ijab (ia|jb)² / D`, given the `integrals` `(ia|jb)` with `i`, `a` from `alpha` and
/// `j`, `b` from `beta`.
fn opposite_spin_energy(integrals: &Tensor4, alpha: &CorrelatedOrbitals, beta: &CorrelatedOrbitals) -> f64 {
    sum_over_pairs(alpha, beta, |a, j, b| {
        integrals.column([a, j, b]).iter().map(|direct| direct * direct)
    })
}

/// Returns `Σ_ijab n_iajb / (ε_i + ε_j − ε_a − ε_b)` with `i`, `a` from `first` and `j`, `b` from
/// `second`, where `numerators(a, j, b)` gives `n_iajb` for all `i`.
fn sum_over_pairs<I: Iterator<Item = f64>>(
    first: &CorrelatedOrbitals,
    second: &CorrelatedOrbitals,
    numerators: impl Fn(usize, usize, usize) -> I,
) -> f64 {
    let mut sum = 0.0;
    for (b, energy_b) in second.empty.energies.iter().enumerate() {
        for (j, energy_j) in second.occupied.energies.iter().enumerate() {
            for (a, energy_a) in first.empty.energies.iter().enumerate() {
                let others = energy_j - energy_a - energy_b;
                sum += numerators(a, j, b)
                    .zip(&first.occupied.energies)
                    .map(|(numerator, energy_i)| numerator / (energy_i + others))
                    .sum::<f64>();
            }
        }
    }
    sum
}
