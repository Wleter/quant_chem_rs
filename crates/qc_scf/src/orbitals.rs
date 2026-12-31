//! Molecular orbitals as eigenfunctions of a Fock-like matrix.

use std::collections::{
    BTreeMap,
    BTreeSet,
    HashMap,
};
use std::fmt;

use qc_matrix::{
    EigenError,
    Matrix,
    SymmetricEigen,
};
use qc_symmetry::SymmetryLabel;

use crate::{
    FilledOrbitals,
    Occupation,
    OccupationError,
    ScfSystem,
};

/// Orbitals of a one-electron Hamiltonian `F` over the basis of an [`ScfSystem`]: the solutions
/// of `F C = S C ε` with `Cᵀ S C = 1`, in ascending order of `ε`, each with a symmetry label.
///
/// There is one orbital per orthonormal combination of the basis functions, so the number of
/// orbitals is that of the system's [`Orthogonalization`](crate::Orthogonalization), which may be
/// smaller than the number of functions. The orbitals are found per symmetry block of the
/// orthogonalisation, so each has the symmetry of its block, and `F` must have that symmetry.
/// Each orbital is determined up to its sign, and orbitals of equal energy and symmetry up to a
/// rotation among them. Orbitals of equal energy but different symmetry, such as the two of a π
/// pair, come in either order. The signs of the two orbitals of a `Λ > 0` pair match: they go as
/// `f cos(Λφ)` and `f sin(Λφ)` with the same `f`.
///
/// In a linear symmetry [`with_axial_orbitals`](qc_symmetry::LinearSymmetry::with_axial_orbitals),
/// the orbitals go as `f_+ exp(iΛφ)` and `f_− exp(−iΛφ)`, with different energies in general. The
/// coefficients of the former are stored at the functions that go as `cos(Λφ)`, and those of the
/// latter at the ones that go as `sin(Λφ)`. The matrix `F` has the same form.
#[derive(Clone, Debug)]
pub struct Orbitals {
    energies: Vec<f64>,
    coefficients: Matrix,
    labels: Vec<OrbitalLabel>,
}

/// The label of an orbital: its symmetry and its number among the orbitals of that symmetry in
/// ascending energy, displayed as in `2σg` or `3a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OrbitalLabel {
    /// The number, from 1 for the orbital of lowest energy of its symmetry.
    pub number: usize,
    /// The symmetry.
    pub symmetry: SymmetryLabel,
}

impl fmt::Display for OrbitalLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.number, self.symmetry)
    }
}

impl Orbitals {
    /// Computes the orbitals of `fock`, a symmetric matrix over the basis functions of `system`,
    /// such as a Fock matrix or a core Hamiltonian.
    ///
    /// The elements of `fock` between symmetry blocks are not used.
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if the matrix cannot be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if `fock` is not a square matrix over the basis functions of `system`.
    pub fn of(system: &ScfSystem<'_>, fock: &Matrix) -> Result<Self, EigenError> {
        let n = system.n_functions();
        assert_eq!(
            (fock.nrows(), fock.ncols()),
            (n, n),
            "the matrix must be square over the {n} basis functions"
        );
        // In the orthonormal basis of X the equation becomes the ordinary eigenproblem of XᵀFX,
        // which falls apart into one per symmetry block.
        let orthogonalization = system.orthogonalization();
        let x = orthogonalization.matrix();
        let transformed = x.transpose() * fock * x;

        let mut block_coefficients = Vec::with_capacity(orthogonalization.blocks().len());
        // Energy, symmetry, block and column within the block of every orbital.
        let mut found = Vec::with_capacity(x.ncols());
        let mut previous: Option<(SymmetryLabel, Matrix)> = None;
        for (index, block) in orthogonalization.blocks().iter().enumerate() {
            let range = block.functions();
            let block_fock = Matrix::from_fn(range.len(), range.len(), |i, j| {
                transformed[(range.start + i, range.start + j)]
            });
            let SymmetricEigen { values, mut vectors } = block_fock.as_ref().symmetric_eigen()?;
            // The blocks of a pair follow each other, and their functions correspond.
            let pair = block.label().without_component();
            if let Some((_, partner)) = previous.take().filter(|(label, _)| *label == pair) {
                match_signs(&mut vectors, &partner);
            }
            found.extend(
                values
                    .into_iter()
                    .enumerate()
                    .map(|(k, energy)| (energy, block.label(), index, k)),
            );
            block_coefficients.push(x.columns(range) * &vectors);
            previous = Some((pair, vectors));
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut coefficients = Matrix::zeros(n, found.len());
        for (column, &(_, _, index, k)) in found.iter().enumerate() {
            for mu in 0..n {
                coefficients[(mu, column)] = block_coefficients[index][(mu, k)];
            }
        }
        Ok(Self {
            energies: found.iter().map(|&(energy, ..)| energy).collect(),
            coefficients,
            labels: numbered(found.iter().map(|&(_, symmetry, ..)| symmetry)),
        })
    }

    /// Returns these orbitals without a [level shift](crate::LevelShift) `shift`, given that they
    /// are the orbitals of a level-shifted matrix `F + shift (S − S Q S)` and `Q` belongs to the
    /// orbitals `occupied`. Also returns the indices of the same orbitals in the result.
    ///
    /// The orbitals are the same and so is the energy of the full ones; the energies of half-filled
    /// ones are lowered by `shift / 2` and those of empty ones by `shift`, which can change the
    /// order and the numbers of the labels. If `Q` is not exactly that of `occupied`, as in a
    /// converging SCF, the result is the orbitals of `F` only to that precision.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range.
    pub fn remove_level_shift(&self, occupied: &FilledOrbitals, shift: f64) -> (Self, FilledOrbitals) {
        let mut energies = vec![-shift; self.len()];
        for &i in &occupied.half {
            energies[i] = -0.5 * shift;
        }
        for &i in &occupied.full {
            energies[i] = 0.0;
        }
        for (energy, &shifted) in energies.iter_mut().zip(&self.energies) {
            *energy += shifted;
        }
        let (orbitals, order) = self.with_energies(&energies);
        (orbitals, occupied.reordered(&order))
    }

    /// Returns the same orbitals with other `energies`, given in the present order, and for each
    /// orbital of the result its present index.
    ///
    /// The result is in ascending order of the new energies, with the labels numbered accordingly.
    ///
    /// # Panics
    ///
    /// Panics if there is not one energy per orbital.
    pub fn with_energies(&self, energies: &[f64]) -> (Self, Vec<usize>) {
        assert_eq!(energies.len(), self.len(), "one energy per orbital");
        // Stable, so equal energies keep their order.
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.sort_by(|&a, &b| energies[a].total_cmp(&energies[b]));
        let orbitals = Self {
            energies: order.iter().map(|&i| energies[i]).collect(),
            coefficients: self.coefficients_of(&order),
            labels: numbered(order.iter().map(|&i| self.labels[i].symmetry)),
        };
        (orbitals, order)
    }

    /// Returns the number of orbitals.
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// Returns whether there are no orbitals.
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }

    /// Returns the orbital energies `ε` in ascending order.
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Returns the coefficients `C`: element `(μ, i)` belongs to basis function `μ` in orbital
    /// `i`.
    pub fn coefficients(&self) -> &Matrix {
        &self.coefficients
    }

    /// Returns the label of each orbital.
    pub fn labels(&self) -> &[OrbitalLabel] {
        &self.labels
    }

    /// Returns the indices of the orbitals that `n` electrons of one spin occupy in
    /// `occupation`, in ascending energy.
    ///
    /// # Errors
    ///
    /// Returns an [`OccupationError`] if `occupation` has counts per symmetry that don't fit
    /// these orbitals: a count for a label that is not a species, more orbitals of a species than
    /// there are, or a sum other than `n`.
    ///
    /// # Panics
    ///
    /// Panics if `occupation` is [`Occupation::Aufbau`] and there are fewer than `n` orbitals.
    pub fn occupied(&self, occupation: &Occupation, n: usize) -> Result<Vec<usize>, OccupationError> {
        let counts = match occupation {
            Occupation::Aufbau => {
                assert!(n <= self.len(), "{n} orbitals requested, but there are only {}", self.len());
                return Ok((0..n).collect());
            }
            Occupation::PerSymmetry(counts) => counts,
        };
        let mut sizes: HashMap<SymmetryLabel, usize> = HashMap::new();
        for label in &self.labels {
            *sizes.entry(label.symmetry).or_default() += 1;
        }
        let mut given = 0;
        for (&symmetry, &requested) in counts {
            // The species of the orbitals with this Λ and parity: one, or two with an angular
            // momentum.
            let same_pair = sizes
                .keys()
                .filter(|label| label.without_component() == symmetry.without_component());
            let mut species: BTreeSet<SymmetryLabel> = same_pair.map(|label| label.species()).collect();
            if species.is_empty() {
                species.insert(symmetry.species());
            }
            if let Some(&first) = species.first().filter(|_| !species.contains(&symmetry)) {
                return Err(OccupationError::NotSpecies {
                    symmetry,
                    species: first,
                });
            }
            let components = symmetry.components();
            let available = components
                .iter()
                .map(|component| sizes.get(component).copied().unwrap_or(0))
                .min()
                .unwrap_or(0);
            if requested > available {
                return Err(OccupationError::TooFewOrbitals {
                    symmetry,
                    requested,
                    available,
                });
            }
            given += requested * components.len();
        }
        if given != n {
            return Err(OccupationError::WrongTotal { given, required: n });
        }
        // Orbitals are numbered per symmetry in ascending energy, so the lowest `requested` of
        // each have numbers up to `requested`.
        let is_occupied = |label: &OrbitalLabel| {
            counts
                .get(&label.symmetry.species())
                .is_some_and(|&requested| label.number <= requested)
        };
        Ok((0..self.len()).filter(|&i| is_occupied(&self.labels[i])).collect())
    }

    /// Returns the occupation per symmetry species of the orbitals `occupied`, as
    /// [`Occupation::PerSymmetry`] with the species that have occupied orbitals.
    ///
    /// Applied to the same orbitals, the result occupies `occupied` again if those are the lowest
    /// of each species and occupy both functions of every `Λ > 0` pair equally. A pair with only
    /// one function occupied counts as fully occupied, so the result then holds one orbital more
    /// for each such pair.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range.
    pub fn occupation(&self, occupied: &[usize]) -> Occupation {
        let mut counts: BTreeMap<SymmetryLabel, usize> = BTreeMap::new();
        for &i in occupied {
            *counts.entry(self.labels[i].symmetry.species()).or_default() += 1;
        }
        for (symmetry, count) in &mut counts {
            *count = count.div_ceil(symmetry.components().len());
        }
        Occupation::PerSymmetry(counts)
    }

    /// Returns the species of a degenerate pair of which `occupied` contains one orbital more than
    /// of the other, or `None` if every pair is occupied equally.
    pub(crate) fn half_filled_pair(&self, occupied: &[usize]) -> Option<SymmetryLabel> {
        let count = |symmetry| occupied.iter().filter(|&&i| self.labels[i].symmetry == symmetry).count();
        occupied.iter().map(|&i| self.labels[i].symmetry.species()).find(|species| {
            let components = species.components();
            components.iter().any(|&component| count(component) != count(components[0]))
        })
    }

    /// Returns the coefficients of the orbitals `indices`, one column each in the given order.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of range.
    pub fn coefficients_of(&self, indices: &[usize]) -> Matrix {
        Matrix::from_fn(self.coefficients.nrows(), indices.len(), |mu, column| {
            self.coefficients[(mu, indices[column])]
        })
    }
}

/// Changes the signs of the columns of `vectors` that point away from the same column of `partner`.
fn match_signs(vectors: &mut Matrix, partner: &Matrix) {
    for k in 0..vectors.ncols() {
        let overlap: f64 = (0..vectors.nrows()).map(|i| vectors[(i, k)] * partner[(i, k)]).sum();
        if overlap < 0.0 {
            for i in 0..vectors.nrows() {
                vectors[(i, k)] *= -1.0;
            }
        }
    }
}

/// Returns the labels of orbitals of the given symmetries in ascending energy, numbered from 1
/// per symmetry.
fn numbered(symmetries: impl Iterator<Item = SymmetryLabel>) -> Vec<OrbitalLabel> {
    let mut counts: HashMap<SymmetryLabel, usize> = HashMap::new();
    symmetries
        .map(|symmetry| {
            let count = counts.entry(symmetry).or_default();
            *count += 1;
            OrbitalLabel {
                number: *count,
                symmetry,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use qc_molecule::Molecule;
    use qc_operator::CorePotentials;
    use qc_shell::{
        AoBasis,
        ShellKind,
    };
    use qc_symmetry::{
        LinearLabel,
        Parity,
        Symmetry,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::{
        Active,
        Density,
        LevelShift,
    };
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };

    const H2O: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];

    /// The system of `molecule` in `basis` with the symmetry they have.
    fn detected<'a>(molecule: &Molecule, basis: &'a AoBasis) -> ScfSystem<'a> {
        ScfSystem::new(
            molecule,
            basis,
            &CorePotentials::default(),
            &Symmetry::detect(molecule, basis),
            1e-8,
        )
        .unwrap()
    }

    fn label_names(orbitals: &Orbitals) -> Vec<String> {
        orbitals.labels().iter().map(ToString::to_string).collect()
    }

    fn assert_eigenfunctions(system: &ScfSystem<'_>, fock: &Matrix, orbitals: &Orbitals) {
        let (s, c) = (system.overlap(), orbitals.coefficients());
        let n = orbitals.len();
        let energies = Matrix::from_fn(n, n, |i, j| if i == j { orbitals.energies()[i] } else { 0.0 });
        assert_approx_eq!(abs mat => c.transpose() * s * c, Matrix::identity(n), 1e-13, "Cᵀ S C = 1");
        assert_approx_eq!(abs mat => fock * c, s * c * energies, 1e-12, "F C = S C ε");
        assert!(orbitals.energies().is_sorted(), "ascending energies");
    }

    #[test]
    fn test_h2_closed_form() {
        // Two equal s functions: the orbitals are (φ₁ ± φ₂)/√(2(1 ± S₁₂)) with energies
        // (h₁₁ ± h₁₂)/(1 ± S₁₂), the bonding one first.
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = detected(&h2, &basis);
        let (h, s) = (system.core_hamiltonian(), system.overlap()[(0, 1)]);
        let orbitals = Orbitals::of(&system, h).unwrap();

        let expected = [(h[(0, 0)] + h[(0, 1)]) / (1.0 + s), (h[(0, 0)] - h[(0, 1)]) / (1.0 - s)];
        assert_approx_eq!(abs iter => orbitals.energies(), expected, 1e-14);
        assert_eq!(label_names(&orbitals), ["1σg", "1σu"]);
        let c = orbitals.coefficients();
        let bonding = 1.0 / (2.0 * (1.0 + s)).sqrt();
        assert_approx_eq!(abs => c[(0, 0)].abs(), bonding, 1e-14);
        assert_approx_eq!(abs => c[(0, 0)], c[(1, 0)], 1e-14, "bonding orbital symmetric");
        assert_approx_eq!(abs => c[(0, 1)], -c[(1, 1)], 1e-14, "antibonding orbital antisymmetric");
    }

    #[test]
    fn test_eigenfunctions() {
        let water = molecule(&H2O, 0, 1);
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        let system = detected(&water, &basis);
        for fock in [system.core_hamiltonian().clone(), system.sap_hamiltonian()] {
            let orbitals = Orbitals::of(&system, &fock).unwrap();
            assert_eq!((orbitals.len(), orbitals.coefficients().ncols()), (7, 7));
            assert_eigenfunctions(&system, &fock, &orbitals);
            // Water in the yz plane: p_x is the only function odd under the reflection.
            let mut labels = label_names(&orbitals);
            labels.sort();
            assert_eq!(labels, ["1a′", "1a″", "2a′", "3a′", "4a′", "5a′", "6a′"]);

            let occupied = orbitals.coefficients_of(&orbitals.occupied(&Occupation::Aufbau, 5).unwrap());
            assert_eq!((occupied.nrows(), occupied.ncols()), (7, 5));
            assert_eq!(occupied[(3, 4)], orbitals.coefficients()[(3, 4)]);
        }
    }

    #[test]
    fn test_level_shift() {
        // Water's SAP orbitals with the fifth one empty and the sixth occupied: a shift of 2 Eₕ
        // raises the empty ones above all occupied ones, and removing it restores the orbitals.
        // Half-filled orbitals are raised by half of it.
        let water = molecule(&H2O, 0, 1);
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        let system = detected(&water, &basis);
        let fock = system.sap_hamiltonian();
        let orbitals = Orbitals::of(&system, &fock).unwrap();
        let level_shift = LevelShift {
            shift: 2.0,
            active: Active::Always,
        };
        let density = |orbitals: &Orbitals, occupied: &FilledOrbitals| {
            let alpha = [occupied.full.as_slice(), &occupied.half].concat();
            Density::open_shell(
                orbitals.coefficients_of(&alpha).as_ref(),
                orbitals.coefficients_of(&occupied.full).as_ref(),
            )
        };
        for (full, half) in [(vec![0, 1, 2, 3, 5], vec![]), (vec![0, 1, 2, 5], vec![3, 6])] {
            let occupied = FilledOrbitals { full, half };
            let expected = density(&orbitals, &occupied);
            let mut half_total = Matrix::zeros(7, 7);
            half_total.add_scaled(0.5, &expected.total());
            let shifted_fock = fock.clone() + &level_shift.matrix(&system, &half_total);
            let shifted = Orbitals::of(&system, &shifted_fock).unwrap();
            // The shifted energy and the index in `orbitals` of each orbital of `shifted`.
            let mut order: Vec<(f64, usize)> = (0..orbitals.len())
                .map(|i| {
                    let shift = match (occupied.full.contains(&i), occupied.half.contains(&i)) {
                        (true, _) => 0.0,
                        (_, true) => 1.0,
                        _ => 2.0,
                    };
                    (orbitals.energies()[i] + shift, i)
                })
                .collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            let energies: Vec<f64> = order.iter().map(|&(energy, _)| energy).collect();
            assert_approx_eq!(abs iter => shifted.energies(), energies, 1e-12, "shifted, {occupied:?}");

            let in_shifted = |indices: &[usize]| (0..7).filter(|&k| indices.contains(&order[k].1)).collect();
            let occupied_shifted = FilledOrbitals {
                full: in_shifted(&occupied.full),
                half: in_shifted(&occupied.half),
            };
            let (restored, moved) = shifted.remove_level_shift(&occupied_shifted, 2.0);
            assert_eq!(moved, occupied);
            assert_approx_eq!(abs iter => restored.energies(), orbitals.energies(), 1e-12, "restored, {occupied:?}");
            assert_eq!(restored.labels(), orbitals.labels());
            let restored_density = density(&restored, &moved);
            assert_approx_eq!(abs mat => restored_density.alpha(), expected.alpha(), 1e-12, "α, {occupied:?}");
            assert_approx_eq!(abs mat => restored_density.beta(), expected.beta(), 1e-12, "β, {occupied:?}");
            assert_eigenfunctions(&system, &fock, &restored);
        }
    }

    #[test]
    fn test_dropped_functions() {
        // A copy of the p shell adds three functions but no orbitals.
        let water = molecule(&H2O, 0, 1);
        let mut shells = ao_basis(&water, STO_3G, ShellKind::Spherical).shells().to_vec();
        shells.push(shells.iter().find(|shell| shell.l() == 1).unwrap().clone());
        let basis = AoBasis::new(shells);
        let system = detected(&water, &basis);
        let orbitals = Orbitals::of(&system, system.core_hamiltonian()).unwrap();
        assert_eq!((orbitals.coefficients().nrows(), orbitals.len()), (10, 7));
        assert_eigenfunctions(&system, system.core_hamiltonian(), &orbitals);
    }

    #[test]
    fn test_symmetry_blocks() {
        // N2 in general orientation: per block, the same orbitals as without symmetry, with the
        // labels of their blocks. The lowest orbitals are the 1s pair.
        let r = (0.6_f64, 0.48_f64, 0.64_f64);
        let n2 = molecule(
            &[
                ("N", [0.1, 0.2, 0.3]),
                ("N", [0.1 + 2.07 * r.0, 0.2 + 2.07 * r.1, 0.3 + 2.07 * r.2]),
            ],
            0,
            1,
        );
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let system = detected(&n2, &basis);
        let plain = ScfSystem::new(&n2, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
        for (name, fock) in [("core", system.core_hamiltonian().clone()), ("SAP", system.sap_hamiltonian())] {
            let orbitals = Orbitals::of(&system, &fock).unwrap();
            assert_eigenfunctions(&system, &fock, &orbitals);
            let reference = Orbitals::of(&plain, &fock).unwrap();
            assert_approx_eq!(abs iter => orbitals.energies(), reference.energies(), 1e-11);
            // The g/u splitting of the 1s pair is tiny, and its sign differs: the core Hamiltonian
            // puts 1σu lower, SAP 1σg (the RHF order is checked against PySCF in
            // `qc_hartree_fock`).
            let mut lowest = label_names(&orbitals)[..2].to_vec();
            lowest.sort();
            assert_eq!(lowest, ["1σg", "1σu"], "{name}");

            // Every block contributes its size, numbered from 1 in ascending energy.
            for block in system.orthogonalization().blocks() {
                let numbers: Vec<usize> = orbitals
                    .labels()
                    .iter()
                    .filter(|label| label.symmetry == block.label())
                    .map(|label| label.number)
                    .collect();
                assert_eq!(
                    numbers,
                    (1..=block.functions().len()).collect::<Vec<_>>(),
                    "{}",
                    block.label()
                );
            }
        }
    }

    #[test]
    fn test_match_signs() {
        // The second and third column point away from the partner's, the third not exactly.
        let partner = Matrix::from_column_major(2, 3, vec![0.6, -0.8, 0.8, 0.6, 0.0, 1.0]);
        let mut vectors = Matrix::from_column_major(2, 3, vec![0.6, -0.8, -0.8, -0.6, 0.6, -0.8]);
        match_signs(&mut vectors, &partner);
        let expected = Matrix::from_column_major(2, 3, vec![0.6, -0.8, 0.8, 0.6, -0.6, 0.8]);
        assert_eq!(vectors, expected);
    }

    #[test]
    fn test_signs_of_pairs() {
        // The axis of N2 is z, so the coefficients of px in πx are those of py in πy. The p shells
        // have the order x, y, z.
        let orbitals = n2_sap_orbitals();
        let c = orbitals.coefficients();
        let find = |label: &str| label_names(&orbitals).iter().position(|name| name == label).unwrap();
        // The first p shell of the first atom follows its three s functions.
        let (px, py) = (3, 4);
        for species in ["1πu", "2πu", "1πg", "2πg"] {
            let (x, y) = (find(&format!("{species}x")), find(&format!("{species}y")));
            assert_approx_eq!(abs => c[(px, x)].abs(), c[(py, y)].abs(), 1e-10, "{species}");
            assert!(c[(px, x)] * c[(py, y)] > 0.0, "{species}");
        }
    }

    #[test]
    fn test_no_orbitals() {
        let no_electrons = molecule(&[("H", [0.0; 3])], 1, 1);
        let basis = AoBasis::new(Vec::new());
        let system = detected(&no_electrons, &basis);
        let orbitals = Orbitals::of(&system, &Matrix::zeros(0, 0)).unwrap();
        assert!(orbitals.is_empty());
        assert!(orbitals.occupied(&Occupation::Aufbau, 0).unwrap().is_empty());
    }

    #[test]
    #[should_panic(expected = "3 orbitals requested, but there are only 2")]
    fn test_too_many_requested_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = detected(&h2, &basis);
        let _ = Orbitals::of(&system, system.core_hamiltonian())
            .unwrap()
            .occupied(&Occupation::Aufbau, 3);
    }

    #[test]
    #[should_panic(expected = "square over the 2 basis functions")]
    fn test_wrong_shape_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = detected(&h2, &basis);
        let _ = Orbitals::of(&system, &Matrix::zeros(3, 3));
    }

    /// The SAP orbitals of N2 in cc-pVDZ along z, with D∞h.
    fn n2_sap_orbitals() -> Orbitals {
        let n2 = molecule(&[("N", [0.0; 3]), ("N", [0.0, 0.0, 2.07])], 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let system = detected(&n2, &basis);
        Orbitals::of(&system, &system.sap_hamiltonian()).unwrap()
    }

    /// The occupation with the given counts per species, the species named as displayed.
    fn per_symmetry(orbitals: &Orbitals, counts: &[(&str, usize)]) -> Occupation {
        let species = |name: &str| {
            orbitals
                .labels()
                .iter()
                .map(|label| label.symmetry.species())
                .find(|species| species.to_string() == name)
                .unwrap_or_else(|| panic!("no species {name}"))
        };
        Occupation::PerSymmetry(counts.iter().map(|&(name, count)| (species(name), count)).collect())
    }

    fn occupied_names(orbitals: &Orbitals, occupied: &[usize]) -> Vec<String> {
        let mut names: Vec<String> = occupied.iter().map(|&i| orbitals.labels()[i].to_string()).collect();
        names.sort();
        names
    }

    #[test]
    fn test_per_symmetry() {
        let orbitals = n2_sap_orbitals();
        // The ground configuration σg³ σu² πu¹ (in doubly occupied orbitals) is also the aufbau one
        // of the SAP orbitals.
        let ground = per_symmetry(&orbitals, &[("σg", 3), ("σu", 2), ("πu", 1)]);
        let occupied = orbitals.occupied(&ground, 7).unwrap();
        assert!(occupied.is_sorted(), "ascending energy");
        assert_eq!(
            occupied_names(&orbitals, &occupied),
            ["1πux", "1πuy", "1σg", "1σu", "2σg", "2σu", "3σg"]
        );
        assert_eq!(occupied, orbitals.occupied(&Occupation::Aufbau, 7).unwrap());
        assert_eq!(orbitals.occupation(&occupied), ground);

        // An excited configuration: 3σg moved to the πg pair, which takes two orbitals.
        let excited = per_symmetry(&orbitals, &[("σg", 1), ("σu", 2), ("πu", 1), ("πg", 1)]);
        let occupied = orbitals.occupied(&excited, 7).unwrap();
        assert_eq!(
            occupied_names(&orbitals, &occupied),
            ["1πgx", "1πgy", "1πux", "1πuy", "1σg", "1σu", "2σu"]
        );
        assert_eq!(orbitals.occupation(&occupied), excited);
        let coefficients = orbitals.coefficients_of(&occupied);
        assert_eq!(coefficients[(5, 6)], orbitals.coefficients()[(5, occupied[6])]);

        // A zero count is allowed and leaves the species empty.
        let with_zero = per_symmetry(&orbitals, &[("σg", 3), ("σu", 2), ("πu", 1), ("πg", 0)]);
        assert_eq!(
            orbitals.occupied(&with_zero, 7).unwrap(),
            orbitals.occupied(&ground, 7).unwrap()
        );
    }

    #[test]
    fn test_occupation_of_half_pair() {
        // Only 1πux occupied: the pair counts as full.
        let orbitals = n2_sap_orbitals();
        let pi_ux = orbitals
            .labels()
            .iter()
            .position(|label| label.to_string() == "1πux")
            .unwrap();
        assert_eq!(orbitals.occupation(&[pi_ux]), per_symmetry(&orbitals, &[("πu", 1)]));
    }

    #[test]
    fn test_without_symmetry() {
        let water = molecule(&H2O, 0, 1);
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        let system = ScfSystem::new(&water, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
        let orbitals = Orbitals::of(&system, system.core_hamiltonian()).unwrap();
        let all = Occupation::PerSymmetry([(SymmetryLabel::A, 5)].into());
        assert_eq!(orbitals.occupied(&all, 5).unwrap(), [0, 1, 2, 3, 4]);
        assert_eq!(orbitals.occupation(&[0, 1, 2, 3, 4]), all);
    }

    #[test]
    fn test_axial_orbitals() {
        let oh = molecule(&[("O", [0.0; 3]), ("H", [0.0, 0.0, 1.8])], 0, 2);
        let basis = ao_basis(&oh, CC_PVDZ_HCNO, ShellKind::Spherical);
        let Symmetry::Linear(linear) = Symmetry::detect(&oh, &basis) else {
            panic!("OH is linear");
        };
        let system = |symmetry| ScfSystem::new(&oh, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let real = system(Symmetry::Linear(linear.clone()));
        let axial = system(Symmetry::Linear(linear.with_axial_orbitals()));
        // An operator with the full symmetry has the same matrix in both forms.
        let [real, axial] = [&real, &axial].map(|system| Orbitals::of(system, &system.sap_hamiltonian()).unwrap());
        assert_approx_eq!(abs iter => axial.energies(), real.energies(), 1e-12);
        let names = |orbitals: &Orbitals, n: usize| occupied_names(orbitals, &(0..n).collect::<Vec<_>>());
        assert_eq!(names(&real, 5), ["1πx", "1πy", "1σ", "2σ", "3σ"]);
        assert_eq!(names(&axial, 5), ["1π+", "1π−", "1σ", "2σ", "3σ"]);

        // Each orbital of a pair is counted on its own.
        let counts = |counts: &[(&str, usize)]| {
            Occupation::PerSymmetry(counts.iter().map(|&(name, n)| (name.parse().unwrap(), n)).collect())
        };
        let hole = counts(&[("σ", 3), ("π−", 1)]);
        let occupied = axial.occupied(&hole, 4).unwrap();
        assert_eq!(occupied_names(&axial, &occupied), ["1π−", "1σ", "2σ", "3σ"]);
        assert_eq!(axial.occupation(&occupied), hole);
        assert_eq!(axial.half_filled_pair(&occupied), None);

        // The error names a species that the orbitals have.
        for (orbitals, given, species) in [
            (&axial, "π", "π+"),
            (&axial, "πx", "π+"),
            (&real, "π+", "π"),
            (&real, "πy", "π"),
        ] {
            let error = orbitals.occupied(&counts(&[(given, 1)]), 1).unwrap_err();
            let [symmetry, species] = [given, species].map(|label| label.parse().unwrap());
            assert_eq!(error, OccupationError::NotSpecies { symmetry, species });
        }
    }

    #[test]
    fn test_occupation_errors() {
        let orbitals = n2_sap_orbitals();
        let pi_ux = orbitals
            .labels()
            .iter()
            .find(|label| label.to_string() == "1πux")
            .unwrap()
            .symmetry;
        assert_eq!(
            orbitals.occupied(&Occupation::PerSymmetry([(pi_ux, 1)].into()), 1),
            Err(OccupationError::NotSpecies {
                symmetry: pi_ux,
                species: pi_ux.species(),
            })
        );

        let sigma = |parity| {
            SymmetryLabel::Linear(LinearLabel {
                lambda: 0,
                parity,
                component: None,
            })
        };
        // cc-pVDZ N2 has 6 σg orbitals: per atom 3 s, 2 p_z and 1 d_z² function (3s2p1d), in g and
        // u combinations.
        let sigma_g = sigma(Some(Parity::Gerade));
        assert_eq!(
            orbitals.occupied(&Occupation::PerSymmetry([(sigma_g, 7)].into()), 7),
            Err(OccupationError::TooFewOrbitals {
                symmetry: sigma_g,
                requested: 7,
                available: 6,
            })
        );
        // D∞h has no σ without parity.
        assert_eq!(
            orbitals.occupied(&Occupation::PerSymmetry([(sigma(None), 1)].into()), 1),
            Err(OccupationError::TooFewOrbitals {
                symmetry: sigma(None),
                requested: 1,
                available: 0,
            })
        );
        // A πu count of 1 holds two electrons of one spin.
        let short = per_symmetry(&orbitals, &[("σg", 3), ("σu", 2), ("πu", 1)]);
        assert_eq!(
            orbitals.occupied(&short, 6),
            Err(OccupationError::WrongTotal { given: 7, required: 6 })
        );
    }
}
