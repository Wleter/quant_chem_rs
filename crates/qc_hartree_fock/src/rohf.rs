//! Restricted open-shell Hartree–Fock for high-spin states.

use std::collections::BTreeMap;

use qc_jk::JkBuilder;
use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_scf::{
    Density,
    FilledOrbitals,
    Guess,
    Occupation,
    OccupationError,
    Occupied,
    Orbitals,
    ScfIteration,
    ScfMethod,
    ScfSettings,
    ScfStep,
    ScfSystem,
    Spin,
    SpinOccupation,
    iterate,
};
use qc_symmetry::SymmetryLabel;

use crate::common::{
    check_system,
    energy_and_focks,
    occupied_by,
};
use crate::{
    HartreeFockError,
    SpinOrbitals,
};

/// The least distance in Eₕ between the closed and the open orbitals of one symmetry in iterations
/// that start from a density, see [`separation`].
///
/// He2⁺ with its charge on one atom, where the two cross, converges with 0.1 to 0.5 alike.
const OPEN_SHELL_GAP: f64 = 0.2;

/// The settings of [`rohf`], with an occupation for each spin.
///
/// The spin-down electrons occupy the closed orbitals, the spin-up ones the closed and the open
/// orbitals. With [`Occupation::Aufbau`] for one spin, its orbitals are chosen to fit those of the
/// other: aufbau for spin down closes the lowest orbitals occupied by spin-up electrons, and aufbau
/// for spin up opens the lowest orbitals that are not closed.
pub type RohfSettings = ScfSettings<SpinOccupation>;

/// A converged restricted open-shell Hartree–Fock solution. Energies are in Eₕ.
///
/// It is a state of definite total spin `S = (N_α − N_β)/2`.
#[derive(Clone, Debug)]
pub struct RohfResult {
    /// The total energy, including the nuclear repulsion.
    pub energy: f64,
    /// The energy of the electrons, without the nuclear repulsion.
    pub electronic_energy: f64,
    /// All orbitals, occupied or not.
    ///
    /// The occupied ones give [`density`](Self::density) exactly. The orbitals are eigenfunctions
    /// of the effective Fock matrix that the iterations before the last gave, which agrees with
    /// that of `density` to the precision of the convergence. A level shift is removed from their
    /// energies (see [`Orbitals::remove_level_shift`]).
    ///
    /// The energies are expectation values of `(F^α + F^β)/2`. Those of the open orbitals are not
    /// approximate ionisation energies, and an open orbital can lie below a closed one.
    pub orbitals: Orbitals,
    /// The indices of the orbitals with two electrons, in ascending energy.
    pub closed: Vec<usize>,
    /// The indices of the orbitals with one electron, of spin up, in ascending energy.
    pub open: Vec<usize>,
    /// The density matrices.
    pub density: Density,
    /// The number of iterations.
    pub n_iterations: usize,
    /// Every iteration, in order. The last one has the energy of the result.
    pub history: Vec<ScfIteration>,
    /// How many combinations of basis functions were left out as linearly dependent. A change of
    /// this number between neighbouring geometries makes a small jump in the energy.
    pub n_dropped: usize,
}

impl RohfResult {
    /// Returns the occupation per symmetry species of the converged orbitals, to keep the next
    /// point of a scan in the same configuration (see [`Orbitals::occupation`]).
    pub fn occupation(&self) -> SpinOccupation {
        SpinOccupation {
            alpha: self.orbitals.occupation(&[self.closed.as_slice(), &self.open].concat()),
            beta: self.orbitals.occupation(&self.closed),
        }
    }

    /// Returns the semi-canonical orbitals of the solution, which correlated methods start from.
    ///
    /// They give the same determinant. `system` and `jk` must be those of the calculation. The Fock
    /// matrices of the two spins are built once more, from [`density`](Self::density).
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if a Fock matrix cannot be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if `system`, `jk` and the solution have different numbers of basis functions.
    pub fn semicanonical(
        &self,
        system: &ScfSystem<'_>,
        jk: &mut dyn JkBuilder,
    ) -> Result<SemicanonicalOrbitals, EigenError> {
        let (_, [fock_alpha, fock_beta]) = energy_and_focks(system, jk, &self.density);
        let of_spin = |fock: Matrix, occupied: &[usize]| {
            let (orbitals, occupied) = self.orbitals.semicanonical(&fock, occupied)?;
            Ok(SemicanonicalSpin {
                orbitals: SpinOrbitals { orbitals, occupied },
                fock,
            })
        };
        Ok(SemicanonicalOrbitals {
            alpha: of_spin(fock_alpha, &[self.closed.as_slice(), &self.open].concat())?,
            beta: of_spin(fock_beta, &self.closed)?,
        })
    }
}

/// The orbitals of a restricted open-shell solution, rotated separately for the electrons of each
/// spin so that the Fock matrix of that spin is diagonal within the occupied and within the empty
/// orbitals. Created by [`RohfResult::semicanonical`].
///
/// The open orbitals are occupied for spin up and empty for spin down, so the two spins no longer
/// share their orbitals. Unlike in unrestricted Hartree–Fock, the Fock matrices also have elements
/// between occupied and empty orbitals: the energy is stationary only for rotations that act on
/// both spins alike.
#[derive(Clone, Debug)]
pub struct SemicanonicalOrbitals {
    /// The orbitals of the spin-up electrons.
    pub alpha: SemicanonicalSpin,
    /// The orbitals of the spin-down electrons.
    pub beta: SemicanonicalSpin,
}

/// The [`SemicanonicalOrbitals`] of one spin.
#[derive(Clone, Debug)]
pub struct SemicanonicalSpin {
    /// The orbitals. Their energies are the diagonal elements of [`fock`](Self::fock).
    pub orbitals: SpinOrbitals,
    /// The Fock matrix `F^σ = h + J[P] − K[P^σ]` over the basis functions, in Eₕ.
    pub fock: Matrix,
}

/// Returns the restricted open-shell Hartree–Fock solution of `system` with the highest spin: the
/// closed orbitals hold two electrons each, the open ones one electron each, all with spin up.
///
/// Both spins share one set of orbitals, so unlike the solution of [`uhf`](crate::uhf) this one has
/// no contamination by states of higher spin, at a slightly higher energy. Without open orbitals it
/// is that of [`rhf`](crate::rhf).
///
/// The orbitals are eigenfunctions of one effective Fock matrix (Roothaan, *Rev. Mod. Phys.*
/// **32**, 179 (1960), <https://doi.org/10.1103/RevModPhys.32.179>), found by iteration, see [`iterate`].
/// With the Fock matrices `F^σ = h + J[P] − K[P^σ]` of the two spins it is
///
/// - `F^β` between closed and open orbitals,
/// - `F^α` between open and empty orbitals,
/// - `(F^α + F^β)/2` between closed and empty orbitals and within each of the three groups.
///
/// The elements between the groups vanish when the energy is stationary. Those within the groups
/// change neither the energy nor the density, only the orbitals within each group and their
/// energies.
///
/// An open orbital can lie below a closed one of the same symmetry, for example where the unpaired
/// electron is on another atom than the closed shell, as in He + He⁺. Orbitals chosen by energy
/// alone never give such a solution. With [`Guess::Density`] the energies therefore only decide
/// which orbitals are occupied and how many of each symmetry are closed. Which of them are closed
/// is decided by the overlap with the density before, so such a solution is found from a density
/// close to it. A density with other numbers of electrons in a symmetry, such as that of a closed
/// shell, is no guide there, and the lowest orbitals are closed.
///
/// In a linear molecule, a single electron or hole in a pair of `Λ > 0` orbitals (a Π state such as
/// the ground state of OH) has no cylindrical density, which its symmetry cannot describe.
/// `system` must then be created with a plane through the axis as its only symmetry, or none.
///
/// `jk` supplies the electron repulsion and must use the same basis as `system`. Every iteration is
/// logged at debug level.
///
/// # Errors
///
/// - [`HartreeFockError::BasisTooSmall`] if there are fewer orbitals than spin-up electrons.
/// - [`HartreeFockError::Scf`] if the iterations fail: [`ScfSettings::occupation`] doesn't fit the
///   orbitals or has more spin-down than spin-up electrons in a species, the thresholds of
///   [`ScfSettings::convergence`] are not met in time, the electrons of one spin end up in only one
///   orbital of a degenerate pair, or a Fock matrix cannot be extrapolated or diagonalised.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases, or the density of
/// [`Guess::Density`](qc_scf::Guess::Density) and `system` different numbers of basis functions.
///
/// # Examples
///
/// ```
/// use qc_hartree_fock::{
///     RohfSettings,
///     rohf,
/// };
/// use qc_integral::EriTensor;
/// use qc_jk::InCoreJk;
/// use qc_molecule::{
///     Atom,
///     Element,
///     Molecule,
/// };
/// use qc_operator::CorePotentials;
/// use qc_scf::{
///     Convergence,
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
/// // The H atom with one Gaussian, whose best exponent 8/(9π) gives the energy −4/(3π).
/// let pi = std::f64::consts::PI;
/// let hydrogen = Atom::new(Element::from_symbol("H").unwrap(), [0.0; 3]);
/// let molecule = Molecule::new(vec![hydrogen], 0, 2)?;
/// let shell = Shell::new(
///     [0.0; 3],
///     0,
///     ShellKind::Spherical,
///     vec![8.0 / (9.0 * pi)],
///     vec![1.0],
/// )?;
/// let basis = AoBasis::new(vec![shell]);
///
/// let symmetry = Symmetry::detect(&molecule, &basis);
/// let system = ScfSystem::new(
///     &molecule,
///     &basis,
///     &CorePotentials::default(),
///     &symmetry,
///     1e-8,
/// )?;
/// let mut jk = InCoreJk::new(EriTensor::compute(
///     &basis,
///     1e-12,
///     &MemoryBudget::unlimited(),
/// )?);
/// let settings = RohfSettings::new(Convergence {
///     energy: 1e-10,
///     commutator: 1e-7,
///     max_iterations: 100,
/// });
/// let result = rohf(&system, &mut jk, &settings)?;
/// assert!((result.energy - (-4.0 / (3.0 * pi))).abs() < 1e-12);
/// assert!(result.closed.is_empty());
/// assert_eq!(result.open, [0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rohf(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    settings: &RohfSettings,
) -> Result<RohfResult, HartreeFockError> {
    check_system(system, jk)?;
    let mut method = RestrictedOpen {
        system,
        jk,
        occupation: &settings.occupation,
        from_density: matches!(settings.guess, Guess::Density(_)),
        previous: None,
    };
    let mut solution = iterate(system, &mut method, settings)?;
    let (Some(orbitals), Some(occupied)) = (solution.orbitals.pop(), solution.occupied.pop()) else {
        unreachable!("restricted open-shell Hartree–Fock has one set of orbitals");
    };
    let (orbitals, occupied) = match method.previous.and_then(|previous| previous.separation) {
        Some(separation) => {
            let (unshifted, order) = orbitals.with_energies(&energies_without(&orbitals, &separation));
            (unshifted, occupied.reordered(&order))
        }
        None => (orbitals, occupied),
    };
    Ok(RohfResult {
        energy: solution.energy,
        electronic_energy: solution.electronic_energy,
        orbitals,
        closed: occupied.full,
        open: occupied.half,
        density: solution.density,
        n_iterations: solution.history.len(),
        history: solution.history,
        n_dropped: system.orthogonalization().n_dropped(),
    })
}

/// Restricted open-shell Hartree–Fock as an [`ScfMethod`]: one set of orbitals, each holding up to
/// two electrons.
struct RestrictedOpen<'a> {
    system: &'a ScfSystem<'a>,
    jk: &'a mut dyn JkBuilder,
    occupation: &'a SpinOccupation,
    /// Whether the iterations start from a density.
    from_density: bool,
    /// The last density evaluated, if the iterations start from a density.
    previous: Option<Previous>,
}

/// What the next orbitals are compared with.
struct Previous {
    density: Density,
    /// The matrix of [`separation`] that was added to the Fock matrix of `density`.
    separation: Option<Matrix>,
}

impl ScfMethod for RestrictedOpen<'_> {
    fn n_sets(&self) -> usize {
        1
    }

    fn occupy(&self, orbitals: &[Orbitals]) -> Result<Occupied, OccupationError> {
        let orbitals = &orbitals[0];
        let by_energy =
            |orbitals: &Orbitals| closed_and_open(orbitals, self.occupation, self.system.n_alpha(), self.system.n_beta());
        let filled = match &self.previous {
            Some(Previous {
                density,
                separation: None,
            }) => closed_by_overlap(self.system, orbitals, &by_energy(orbitals)?, density),
            Some(Previous {
                density,
                separation: Some(separation),
            }) => {
                let (unshifted, order) = orbitals.with_energies(&energies_without(orbitals, separation));
                let filled = by_energy(&unshifted)?;
                closed_by_overlap(self.system, &unshifted, &filled, density).map_indices(|i| order[i])
            }
            None => by_energy(orbitals)?,
        };
        let alpha = [filled.full.as_slice(), &filled.half].concat();
        let density = Density::open_shell(
            orbitals.coefficients_of(&alpha).as_ref(),
            orbitals.coefficients_of(&filled.full).as_ref(),
        );
        Ok(Occupied {
            orbitals: vec![filled],
            density,
        })
    }

    fn evaluate(&mut self, density: &Density) -> ScfStep {
        let (electronic_energy, [alpha, beta]) = energy_and_focks(self.system, self.jk, density);
        let mut fock = effective_fock(self.system.overlap(), density, &alpha, &beta);
        if self.from_density {
            let separation = separation(self.system, &fock, density);
            if let Some(separation) = &separation {
                fock.add_scaled(1.0, separation);
            }
            self.previous = Some(Previous {
                density: density.clone(),
                separation,
            });
        }
        let mut half = Matrix::zeros(fock.nrows(), fock.ncols());
        half.add_scaled(0.5, &density.total());
        ScfStep {
            electronic_energy,
            // With P/2, which has the eigenvalues 1, ½ and 0 for closed, open and empty orbitals,
            // the commutator consists of the elements of the effective Fock matrix between these
            // groups, times the difference of the eigenvalues.
            commutators: vec![self.system.commutator(&fock, &half)],
            focks: vec![fock],
        }
    }
}

/// Returns the closed orbitals as the full and the open ones as the half-filled orbitals, for
/// `n_alpha` spin-up and `n_beta` spin-down electrons.
fn closed_and_open(
    orbitals: &Orbitals,
    occupation: &SpinOccupation,
    n_alpha: usize,
    n_beta: usize,
) -> Result<FilledOrbitals, OccupationError> {
    let of_beta = || occupied_by(Spin::Beta, orbitals, &occupation.beta, n_beta);
    let (closed, open) = match (&occupation.alpha, &occupation.beta) {
        (Occupation::Aufbau, _) => {
            let closed = of_beta()?;
            let open = (0..orbitals.len())
                .filter(|i| !closed.contains(i))
                .take(n_alpha - n_beta)
                .collect();
            (closed, open)
        }
        (Occupation::PerSymmetry(_), Occupation::Aufbau) => {
            let mut closed = occupied_by(Spin::Alpha, orbitals, &occupation.alpha, n_alpha)?;
            let open = closed.split_off(n_beta);
            (closed, open)
        }
        (Occupation::PerSymmetry(alpha_counts), Occupation::PerSymmetry(beta_counts)) => {
            let mut open = occupied_by(Spin::Alpha, orbitals, &occupation.alpha, n_alpha)?;
            let closed = of_beta()?;
            for (&symmetry, &beta) in beta_counts {
                let alpha = alpha_counts.get(&symmetry).copied().unwrap_or(0);
                if beta > alpha {
                    return Err(OccupationError::MoreBetaThanAlpha { symmetry, alpha, beta });
                }
            }
            // Both spins occupy the lowest orbitals of each species, so all closed ones are in the
            // list.
            open.retain(|i| !closed.contains(i));
            (closed, open)
        }
    };
    Ok(FilledOrbitals {
        full: closed,
        half: open,
    })
}

/// Returns the occupied orbitals `filled` with the closed ones of each symmetry chosen anew: those
/// that overlap most with the closed orbitals of `density`, as many as in `filled`.
///
/// A symmetry in which `density` has other numbers of electrons than `filled` is left as it is.
fn closed_by_overlap(
    system: &ScfSystem<'_>,
    orbitals: &Orbitals,
    filled: &FilledOrbitals,
    density: &Density,
) -> FilledOrbitals {
    // cᵀ S P^σ S c is the number of electrons of spin σ that `density` has in the orbital c.
    let electrons =
        |of_spin: &Matrix| expectation_values(orbitals.coefficients(), &(system.overlap() * of_spin * system.overlap()));
    let (alpha, beta) = (electrons(density.alpha()), electrons(density.beta()));
    // The closed and the open orbitals of each symmetry.
    let mut groups: BTreeMap<SymmetryLabel, FilledOrbitals> = BTreeMap::new();
    for &i in &filled.full {
        groups.entry(orbitals.labels()[i].symmetry).or_default().full.push(i);
    }
    for &i in &filled.half {
        groups.entry(orbitals.labels()[i].symmetry).or_default().half.push(i);
    }
    let mut chosen = FilledOrbitals::default();
    for (symmetry, FilledOrbitals { full, half }) in groups {
        let n_closed = full.len();
        let mut occupied = [full, half].concat();
        // The electrons in a symmetry aren't an exact integer if `density` is of another geometry.
        let has = |electrons: &[f64], n: usize| {
            let sum: f64 = (0..orbitals.len())
                .filter(|&i| orbitals.labels()[i].symmetry == symmetry)
                .map(|i| electrons[i])
                .sum();
            (sum - n as f64).abs() < 0.5
        };
        if has(&beta, n_closed) && has(&alpha, occupied.len()) {
            occupied.sort_by(|&i, &j| beta[j].total_cmp(&beta[i]));
        }
        chosen.half.extend(occupied.split_off(n_closed));
        chosen.full.extend(occupied);
    }
    chosen.map_indices(|i| i)
}

/// Returns a matrix that raises the open orbitals of `density` where they are less than
/// [`OPEN_SHELL_GAP`] above the closed ones of the same symmetry, or `None` if they are nowhere.
///
/// Closed and open orbitals of nearly equal energy in the effective Fock matrix `fock` would mix
/// strongly in the next iteration, although their order means nothing. With `S c` for each open
/// orbital `c`, the matrix is the sum of `shift S c cᵀ S`, with one shift per symmetry. It commutes
/// with the density in the sense of the convergence test, so it doesn't change the solution.
fn separation(system: &ScfSystem<'_>, fock: &Matrix, density: &Density) -> Option<Matrix> {
    let s = system.overlap();
    // The eigenvalues of P/2 are 1 for closed, ½ for open and 0 for empty orbitals. So large a
    // multiple of it separates the three groups, and `fock` determines the orbitals within each.
    let mut filling = Matrix::zeros(s.nrows(), s.ncols());
    filling.add_scaled(0.5, &(s * density.total() * s));
    let mut separated = fock.clone();
    separated.add_scaled(-100.0 * fock.max_abs(), &filling);
    // A matrix that can't be diagonalised makes the next orbitals fail, which gives the error.
    let orbitals = Orbitals::of(system, &separated).ok()?;
    let c = orbitals.coefficients();
    let (energies, fillings) = (expectation_values(c, fock), expectation_values(c, &filling));

    // The highest closed and the lowest open energy of each symmetry.
    let mut edges: BTreeMap<SymmetryLabel, (f64, f64)> = BTreeMap::new();
    let mut open = Vec::new();
    for (i, (&energy, &filling)) in energies.iter().zip(&fillings).enumerate() {
        let symmetry = orbitals.labels()[i].symmetry;
        let (closed_top, open_bottom) = edges.entry(symmetry).or_insert((f64::NEG_INFINITY, f64::INFINITY));
        if filling > 0.75 {
            *closed_top = closed_top.max(energy);
        } else if filling > 0.25 {
            *open_bottom = open_bottom.min(energy);
            open.push((i, symmetry));
        }
    }
    let raised: Vec<(usize, f64)> = open
        .into_iter()
        .map(|(i, symmetry)| {
            let (closed_top, open_bottom) = edges[&symmetry];
            (i, closed_top + OPEN_SHELL_GAP - open_bottom)
        })
        .filter(|&(_, shift)| shift > 0.0)
        .collect();
    if raised.is_empty() {
        return None;
    }
    let sc = s * c;
    let scaled = Matrix::from_fn(sc.nrows(), raised.len(), |mu, k| {
        let (i, shift) = raised[k];
        shift.sqrt() * sc[(mu, i)]
    });
    Some(&scaled * scaled.transpose())
}

/// Returns the energies of `orbitals` without the matrix `separation` of [`separation`], which was
/// added to their Fock matrix.
fn energies_without(orbitals: &Orbitals, separation: &Matrix) -> Vec<f64> {
    let shifts = expectation_values(orbitals.coefficients(), separation);
    orbitals
        .energies()
        .iter()
        .zip(shifts)
        .map(|(energy, shift)| energy - shift)
        .collect()
}

/// Returns `cᵀ M c` for each column `c` of `coefficients` and the matrix `M`.
fn expectation_values(coefficients: &Matrix, matrix: &Matrix) -> Vec<f64> {
    let product = matrix * coefficients;
    (0..coefficients.ncols())
        .map(|i| {
            (0..coefficients.nrows())
                .map(|mu| coefficients[(mu, i)] * product[(mu, i)])
                .sum()
        })
        .collect()
}

/// Returns the effective Fock matrix described at [`rohf`], from the Fock matrices `alpha` and
/// `beta` of `density`.
fn effective_fock(overlap: &Matrix, density: &Density, alpha: &Matrix, beta: &Matrix) -> Matrix {
    // With Δ = F^α − F^β, the matrix differs from F^c = (F^α + F^β)/2 by −Δ/2 between closed and
    // open orbitals and by Δ/2 between open and empty ones. The projectors on the open, closed and
    // empty orbitals are P^s S, P^β S and 1 − P^α S with the spin density P^s = P^α − P^β, so with
    // the difference of the last two, 1 − P S,
    //
    //     F = F^c + ½ (A + Aᵀ),  A = S P^s Δ (1 − P S).
    let difference = alpha.clone() - beta;
    let open = overlap * density.spin() * difference;
    let a = open.clone() - open * density.total() * overlap;
    let mut fock = Matrix::zeros(alpha.nrows(), alpha.ncols());
    fock.add_scaled(0.5, &(alpha.clone() + beta + &a + &a.transpose().to_owned()));
    fock
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        ao_basis,
        molecule,
    };
    use qc_molecule::Molecule;
    use qc_scf::{
        Active,
        Convergence,
        Damping,
        Guess,
        LevelShift,
        ScfError,
    };
    use qc_shell::{
        AoBasis,
        ShellKind,
    };
    use qc_symmetry::Symmetry;
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        CH_CC_PVDZ,
        CH2_CC_PVDZ,
        H_CC_PVDZ,
        LI_CC_PVTZ,
        N_CC_PVDZ,
        O_CC_PVDZ,
        O2_CC_PVDZ,
        OH_CC_PVDZ,
    };
    use super::*;
    use crate::test_utils::{
        CC_PVDZ_H_HE,
        CC_PVTZ_LI,
        PYSCF_TOLERANCE,
        SUGGESTED,
        TIGHT,
        per_symmetry,
        plane,
        setup,
        setup_with,
    };
    use crate::{
        UhfSettings,
        rhf,
        rohf_follow,
        uhf,
    };

    /// A molecule with its energies.
    pub(super) struct RohfReference {
        /// Symbols and positions in bohr.
        pub(super) atoms: &'static [(&'static str, [f64; 3])],
        pub(super) multiplicity: u32,
        pub(super) energy: f64,
        pub(super) orbital_energies: &'static [f64],
    }

    impl RohfReference {
        fn system(&self, basis_json: &str) -> (Molecule, AoBasis) {
            let molecule = molecule(self.atoms, 0, self.multiplicity);
            let basis = ao_basis(&molecule, basis_json, ShellKind::Spherical);
            (molecule, basis)
        }

        fn check(&self, name: &str, result: &RohfResult) {
            assert_approx_eq!(abs => result.energy, self.energy, PYSCF_TOLERANCE, "{name} total energy");
            assert_approx_eq!(
                abs iter => result.orbitals.energies(), self.orbital_energies, PYSCF_TOLERANCE, "{name} orbital energies"
            );
        }
    }

    #[test]
    fn test_atoms_vs_pyscf() {
        for (name, reference, basis_json) in [
            ("H", &H_CC_PVDZ, CC_PVDZ_HCNO),
            ("Li", &LI_CC_PVTZ, CC_PVTZ_LI),
            ("N", &N_CC_PVDZ, CC_PVDZ_HCNO),
        ] {
            let (atom, basis) = reference.system(basis_json);
            let (system, mut jk) = setup(&atom, &basis);
            let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
            reference.check(name, &result);
        }
    }

    #[test]
    fn test_fixed_configuration_vs_pyscf() {
        // O with the fourth 2p electron in 2pz, which is σu; the three 2p orbitals start
        // degenerate.
        let (atom, basis) = O_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&atom, &basis);
        let occupation = SpinOccupation {
            alpha: per_symmetry(&system, &[("σg", 2), ("σu", 1), ("πu", 1)]),
            beta: per_symmetry(&system, &[("σg", 2), ("σu", 1)]),
        };
        for guess in [Guess::Core, Guess::Sap] {
            let settings = RohfSettings {
                guess,
                occupation: occupation.clone(),
                ..RohfSettings::new(TIGHT)
            };
            let result = rohf(&system, &mut jk, &settings).unwrap();
            O_CC_PVDZ.check("O", &result);
            assert_eq!(result.occupation(), occupation);
        }
    }

    #[test]
    fn test_triplets_vs_pyscf() {
        let (o2, basis) = O2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&o2, &basis);
        let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
        O2_CC_PVDZ.check("O2", &result);
        // … 1πu⁴ 1πg² with both πg electrons spin up.
        let expected = SpinOccupation {
            alpha: per_symmetry(&system, &[("σg", 3), ("σu", 2), ("πu", 1), ("πg", 1)]),
            beta: per_symmetry(&system, &[("σg", 3), ("σu", 2), ("πu", 1)]),
        };
        assert_eq!(result.occupation(), expected);

        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        for symmetry in [Symmetry::detect(&ch2, &basis), Symmetry::None] {
            let (system, mut jk) = setup_with(&ch2, &basis, &symmetry);
            let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
            CH2_CC_PVDZ.check(&format!("CH2, {symmetry:?}"), &result);
        }
    }

    #[test]
    fn test_pi_states_vs_pyscf() {
        for (name, reference) in [("OH", &OH_CC_PVDZ), ("CH", &CH_CC_PVDZ)] {
            let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
            for symmetry in [plane(), Symmetry::None] {
                let (system, mut jk) = setup_with(&molecule, &basis, &symmetry);
                let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
                reference.check(&format!("{name}, {symmetry:?}"), &result);
            }
        }
    }

    #[test]
    fn test_semicanonical_orbitals() {
        for (name, reference, symmetry) in [
            ("O2", &O2_CC_PVDZ, None),
            ("O2 without symmetry", &O2_CC_PVDZ, Some(Symmetry::None)),
            ("OH", &OH_CC_PVDZ, Some(plane())),
        ] {
            let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
            let symmetry = symmetry.unwrap_or_else(|| Symmetry::detect(&molecule, &basis));
            let (system, mut jk) = setup_with(&molecule, &basis, &symmetry);
            let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
            let SemicanonicalOrbitals { alpha, beta } = result.semicanonical(&system, &mut jk).unwrap();

            let mut largest_coupling: f64 = 0.0;
            for (spin, SemicanonicalSpin { orbitals: set, fock }, density) in [
                ("alpha", &alpha, result.density.alpha()),
                ("beta", &beta, result.density.beta()),
            ] {
                let c = set.orbitals.coefficients();
                let n = c.ncols();
                let overlap = c.transpose() * system.overlap() * c;
                assert_approx_eq!(abs mat => overlap, Matrix::identity(n), 1e-12, "{name}, {spin}");
                let occupied = set.orbitals.coefficients_of(&set.occupied);
                assert_approx_eq!(abs mat => &occupied * occupied.transpose(), density, 1e-11, "{name}, {spin}");

                // Diagonal within the occupied and within the empty orbitals, not between them.
                assert!(set.orbitals.energies().is_sorted(), "{name}, {spin}");
                let fock = c.transpose() * fock * c;
                for i in 0..n {
                    for j in 0..n {
                        if set.occupied.contains(&i) != set.occupied.contains(&j) {
                            largest_coupling = largest_coupling.max(fock[(i, j)].abs());
                            continue;
                        }
                        let expected = if i == j { set.orbitals.energies()[i] } else { 0.0 };
                        assert_approx_eq!(abs => fock[(i, j)], expected, 1e-10, "{name}, {spin}, {i}, {j}");
                    }
                }
            }
            assert!(largest_coupling > 1e-3, "{name}: {largest_coupling:e}");
        }
    }

    #[test]
    fn test_half_filled_pair() {
        // The hole of OH and the electron of CH in the π pair, with the full linear symmetry.
        for reference in [&OH_CC_PVDZ, &CH_CC_PVDZ] {
            let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
            let (system, mut jk) = setup(&molecule, &basis);
            let error = rohf(&system, &mut jk, &RohfSettings::new(SUGGESTED)).unwrap_err();
            assert!(
                matches!(error, HartreeFockError::Scf(ScfError::HalfFilledPair { .. })),
                "{error}"
            );
        }
    }

    #[test]
    fn test_singlet_is_rhf() {
        let atoms = [
            ("O", [0.0, -0.1432, 0.0]),
            ("H", [1.638, 1.1365, 0.0]),
            ("H", [-1.638, 1.1365, 0.0]),
        ];
        let water = molecule(&atoms, 0, 1);
        let basis = ao_basis(&water, CC_PVDZ_HCNO, ShellKind::Cartesian);
        let (system, mut jk) = setup(&water, &basis);
        let restricted = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
        let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
        assert_approx_eq!(abs => result.energy, restricted.energy, 1e-11);
        assert_eq!(result.closed, restricted.occupied);
        assert!(result.open.is_empty());
        assert_eq!(result.n_iterations, restricted.n_iterations);
        assert_approx_eq!(abs iter => result.orbitals.energies(), restricted.orbitals.energies(), 1e-9);
    }

    #[test]
    fn test_solution_identities() {
        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&ch2, &basis);
        let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
        let s = system.overlap();
        assert_approx_eq!(abs => result.density.alpha().elementwise_dot(s), 5.0, 1e-12);
        assert_approx_eq!(abs => result.density.beta().elementwise_dot(s), 3.0, 1e-12);
        assert_approx_eq!(abs => result.density.s_squared(s), 2.0, 1e-12, "definite spin");
        assert_approx_eq!(abs => result.energy - result.electronic_energy, ch2.nuclear_repulsion(), 1e-12);
        assert_eq!(result.history.len(), result.n_iterations);

        // The Fock matrices of both spins, built anew, in the orbitals. The energy is stationary,
        // so each vanishes between the groups whose rotation changes the density of its spin.
        let (_, [alpha, beta]) = energy_and_focks(&system, &mut jk, &result.density);
        let c = result.orbitals.coefficients();
        let [alpha, beta] = [alpha, beta].map(|fock| c.transpose() * fock * c);
        let empty: Vec<usize> = (0..result.orbitals.len())
            .filter(|i| !result.closed.contains(i) && !result.open.contains(i))
            .collect();
        for &closed in &result.closed {
            for &open in &result.open {
                assert_approx_eq!(abs => beta[(closed, open)], 0.0, 1e-9, "closed {closed}, open {open}");
            }
            for &empty in &empty {
                let sum = alpha[(closed, empty)] + beta[(closed, empty)];
                assert_approx_eq!(abs => sum, 0.0, 1e-9, "closed {closed}, empty {empty}");
            }
        }
        for &open in &result.open {
            for &empty in &empty {
                assert_approx_eq!(abs => alpha[(open, empty)], 0.0, 1e-9, "open {open}, empty {empty}");
            }
        }
    }

    #[test]
    fn test_above_uhf() {
        // The determinants of UHF include those of ROHF, so its minimum is not higher.
        for reference in [&LI_CC_PVTZ, &N_CC_PVDZ, &CH2_CC_PVDZ] {
            let basis_json = if reference.atoms[0].0 == "Li" {
                CC_PVTZ_LI
            } else {
                CC_PVDZ_HCNO
            };
            let (molecule, basis) = reference.system(basis_json);
            let (system, mut jk) = setup(&molecule, &basis);
            let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(SUGGESTED)).unwrap();
            // From the density of UHF, which is not one of shared orbitals.
            let settings = RohfSettings {
                guess: Guess::Density(unrestricted.density),
                ..RohfSettings::new(TIGHT)
            };
            let result = rohf(&system, &mut jk, &settings).unwrap();
            assert_approx_eq!(abs => result.energy, reference.energy, PYSCF_TOLERANCE);
            assert!(unrestricted.energy < result.energy - 1e-6);
        }
    }

    #[test]
    fn test_aids_vs_pyscf() {
        // The aids change the path, not the solution: energies and orbital energies without shift.
        let (o2, basis) = O2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&o2, &basis);
        let settings = RohfSettings {
            damping: Some(Damping {
                factor: 0.5,
                active: Active::CommutatorAbove(1e-2),
            }),
            level_shift: Some(LevelShift {
                shift: 0.5,
                active: Active::Always,
            }),
            ..RohfSettings::new(TIGHT)
        };
        O2_CC_PVDZ.check("O2", &rohf(&system, &mut jk, &settings).unwrap());
    }

    #[test]
    fn test_density_guess() {
        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&ch2, &basis);
        let converged = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
        let settings = RohfSettings {
            guess: Guess::Density(converged.density.clone()),
            occupation: converged.occupation(),
            ..RohfSettings::new(SUGGESTED)
        };
        // The second iteration is needed for an energy change.
        let restarted = rohf(&system, &mut jk, &settings).unwrap();
        assert_eq!(restarted.n_iterations, 2);
        assert_approx_eq!(abs => restarted.energy, CH2_CC_PVDZ.energy, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_density_with_other_occupation() {
        // The singlet has an a′ orbital closed that the triplet half-fills, and a″ empty.
        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let singlet = molecule(CH2_CC_PVDZ.atoms, 0, 1);
        let (system, mut jk) = setup(&singlet, &basis);
        let closed_shell = rhf(&system, &mut jk, &ScfSettings::new(SUGGESTED)).unwrap();
        let (system, mut jk) = setup(&ch2, &basis);
        let settings = RohfSettings {
            guess: Guess::Density(closed_shell.density),
            ..RohfSettings::new(TIGHT)
        };
        CH2_CC_PVDZ.check("CH2", &rohf(&system, &mut jk, &settings).unwrap());
    }

    #[test]
    fn test_open_orbital_below_closed_one() {
        // He and He⁺ so far apart that they don't interact: the unpaired electron is bound more
        // strongly than the pair.
        let he2 = molecule(&[("He", [0.0, 0.0, -50.0]), ("He", [0.0, 0.0, 50.0])], 1, 2);
        let basis = ao_basis(&he2, CC_PVDZ_H_HE, ShellKind::Spherical);
        let mut separate = 0.0;
        for (charge, multiplicity) in [(0, 1), (1, 2)] {
            let atom = molecule(&[("He", [0.0; 3])], charge, multiplicity);
            let basis = ao_basis(&atom, CC_PVDZ_H_HE, ShellKind::Spherical);
            let (system, mut jk) = setup(&atom, &basis);
            separate += rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap().energy;
        }

        // With the full symmetry the atoms share the charge.
        let (system, mut jk) = setup(&he2, &basis);
        let shared = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
        assert!(shared.energy > separate + 0.01);
        for symmetry in [plane(), Symmetry::None] {
            let (system, mut jk) = setup_with(&he2, &basis, &symmetry);
            let settings = RohfSettings {
                guess: Guess::Density(shared.density.clone()),
                ..RohfSettings::new(TIGHT)
            };
            let shared = rohf(&system, &mut jk, &settings).unwrap();
            let followed = rohf_follow(&system, &mut jk, shared, &settings);
            assert!(
                followed.failure.is_none() && followed.stability.unwrap().is_stable(),
                "{symmetry:?}"
            );
            let localised = followed.solution;
            // What is left is the polarisation of He, 1e-9.
            assert_approx_eq!(abs => localised.energy, separate, 1e-8, "{symmetry:?}");
            assert_eq!((&localised.open, &localised.closed), (&vec![0], &vec![1]), "{symmetry:?}");

            // The orbital energies are those of the effective Fock matrix of the density, in order.
            let energies = localised.orbitals.energies();
            assert!(energies.is_sorted());
            let (_, [alpha, beta]) = energy_and_focks(&system, &mut jk, &localised.density);
            let fock = effective_fock(system.overlap(), &localised.density, &alpha, &beta);
            let expected = expectation_values(localised.orbitals.coefficients(), &fock);
            assert_approx_eq!(abs iter => energies, &expected, 1e-8, "{symmetry:?}");

            // The solution is found again from its density.
            let settings = RohfSettings {
                guess: Guess::Density(localised.density),
                ..settings
            };
            let again = rohf(&system, &mut jk, &settings).unwrap();
            assert_eq!((again.n_iterations, again.open), (2, vec![0]), "{symmetry:?}");
            assert_approx_eq!(abs => again.energy, localised.energy, 1e-10, "{symmetry:?}");
        }
    }

    #[test]
    fn test_closed_and_open() {
        // The SAP orbitals of O2 start with 1σg 1σu 2σg 2σu, then come 3σg, 1πu and 1πg.
        let (o2, basis) = O2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, _) = setup(&o2, &basis);
        let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
        let find = |labels: &[&str]| -> Vec<usize> {
            (0..orbitals.len())
                .filter(|&i| labels.contains(&orbitals.labels()[i].to_string().as_str()))
                .collect()
        };
        let sigma = ["1σg", "1σu", "2σg", "2σu"];
        let with = |others: &[&'static str]| find(&[&sigma, others].concat());
        let alpha = per_symmetry(&system, &[("σg", 3), ("σu", 2), ("πu", 1), ("πg", 1)]);
        // 3σg is open although it lies below 1πg.
        let beta = per_symmetry(&system, &[("σg", 2), ("σu", 2), ("πu", 1), ("πg", 1)]);
        let filled = |alpha: &Occupation, beta: &Occupation, n_alpha, n_beta| {
            let occupation = SpinOccupation {
                alpha: alpha.clone(),
                beta: beta.clone(),
            };
            closed_and_open(&orbitals, &occupation, n_alpha, n_beta)
        };

        let both = filled(&alpha, &beta, 9, 8).unwrap();
        assert_eq!(both.full, with(&["1πux", "1πuy", "1πgx", "1πgy"]));
        assert_eq!(both.half, find(&["3σg"]));
        // Aufbau for α opens the lowest orbital that isn't closed.
        assert_eq!(filled(&Occupation::Aufbau, &beta, 9, 8).unwrap(), both);
        // Aufbau for β closes the lowest orbitals of α.
        let aufbau_beta = filled(&alpha, &Occupation::Aufbau, 9, 7).unwrap();
        assert_eq!(aufbau_beta.full, with(&["3σg", "1πux", "1πuy"]));
        assert_eq!(aufbau_beta.half, find(&["1πgx", "1πgy"]));
        let aufbau = filled(&Occupation::Aufbau, &Occupation::Aufbau, 9, 7).unwrap();
        assert_eq!((aufbau.full, aufbau.half), ((0..7).collect(), vec![7, 8]));
    }

    #[test]
    fn test_errors() {
        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&ch2, &basis);
        // The plane of CH2 is its symmetry; five electrons with spin up, three with spin down.
        let mut error_of = |alpha: &[(&str, usize)], beta: &[(&str, usize)]| {
            let occupation = SpinOccupation {
                alpha: per_symmetry(&system, alpha),
                beta: per_symmetry(&system, beta),
            };
            let settings = RohfSettings {
                occupation,
                ..RohfSettings::new(TIGHT)
            };
            rohf(&system, &mut jk, &settings).unwrap_err()
        };
        let Occupation::PerSymmetry(species) = per_symmetry(&system, &[("a″", 1)]) else {
            unreachable!("counts per symmetry were asked for");
        };
        let more_beta = OccupationError::MoreBetaThanAlpha {
            symmetry: *species.keys().next().unwrap(),
            alpha: 0,
            beta: 1,
        };
        let error = error_of(&[("a′", 5)], &[("a′", 2), ("a″", 1)]);
        assert_eq!(error, HartreeFockError::Scf(more_beta.into()));
        let wrong_total = OccupationError::Spin {
            spin: Spin::Beta,
            source: Box::new(OccupationError::WrongTotal { given: 4, required: 3 }),
        };
        let error = error_of(&[("a′", 4), ("a″", 1)], &[("a′", 4)]);
        assert_eq!(error, HartreeFockError::Scf(wrong_total.into()));

        let limited = RohfSettings::new(Convergence {
            max_iterations: 2,
            ..TIGHT
        });
        let error = rohf(&system, &mut jk, &limited).unwrap_err();
        assert!(matches!(
            error,
            HartreeFockError::Scf(ScfError::NotConverged { iterations: 2, .. })
        ));

        let one_shell = AoBasis::new(basis.shells()[..1].to_vec());
        let (system, mut jk) = setup_with(&ch2, &one_shell, &Symmetry::None);
        let error = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap_err();
        assert_eq!(
            error,
            HartreeFockError::BasisTooSmall {
                n_occupied: 5,
                n_orbitals: 1
            }
        );
    }
}
