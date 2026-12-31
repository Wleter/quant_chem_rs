//! The frozen core: occupied orbitals that a correlated method leaves out.

use std::collections::BTreeMap;

use qc_core_potential::replaced_shells;
use qc_hartree_fock::{
    AtomicLevel,
    FreeAtomError,
    RohfReference,
    RohfResult,
    free_atom,
};
use qc_matrix::{
    EigenError,
    Matrix,
    SymmetricEigen,
};
use qc_molecule::{
    Atom,
    Element,
};
use qc_scf::{
    OrbitalLabel,
    Orbitals,
    ScfSystem,
};
use qc_symmetry::{
    Component,
    Irrep,
    SymmetryAdaptedBasis,
    SymmetryLabel,
};
use qc_utils::memory::MemoryBudget;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

/// The largest part of a whole canonical orbital that may be on the wrong side of the separation:
/// outside the core for a frozen one, inside for a correlated one.
///
/// The usual cores stay below 0.0002 (H2O, N2, CO, Li2, K2, HI with 4s4p4d frozen). In RbHe+ with
/// Rb 4s4p frozen, where He 1s mixes with Rb 4p, it is 0.0004 at 8 bohr and 0.01 at 6 bohr, and the
/// MP2 energy differs from that with rotated orbitals by 4 and 93 cm⁻¹.
const MIXING_LIMIT: f64 = 0.005;

/// The smallest part of a core orbital that the occupied orbitals must contain. It is above 0.99
/// for the filled shells of atoms in molecules, and small for a shell that lost its electrons.
const OCCUPIED_LIMIT: f64 = 0.9;

/// The largest accepted difference in Eₕ between the energies of the two orbitals of a `Λ > 0`
/// pair.
///
/// They come from separate diagonalisations of equal matrices, so in a solution with axial symmetry
/// they differ only by rounding errors.
const PAIR_TOLERANCE: f64 = 1e-6;

/// The largest difference between two orbitals of definite angular momenta `m` and `−m` that are
/// taken for the same: of the energies in Eₕ, and of the coefficients relative to the largest one.
///
/// They come from separate diagonalisations. Where both are equally occupied, as in N2, CO and O2,
/// they differ by up to 1e-13 in cc-pVDZ and aug-cc-pVTZ, and energies change by less than 1e-14 Eₕ
/// if they are made equal.
const EQUAL_PAIR_TOLERANCE: f64 = 1e-10;

/// Which orbitals of the atoms belong to the frozen core. Ghost atoms have none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CoreSelection {
    /// No orbitals: all electrons are correlated.
    #[default]
    None,
    /// The shells of the previous noble gas, except that alkali and alkaline-earth atoms keep the
    /// outermost s and p shells of these correlated: none for Li and Be, 1s for B to Mg, 1s2s2p for
    /// Al to Ca, 1s2s2p3s3p for Sc to Kr, and also 3d for Rb and Sr.
    ///
    /// Shells that an effective core potential replaces are left out, so that Rb with a potential
    /// for 28 electrons has no frozen orbitals.
    Standard,
    /// The given number of orbitals for each atom of an element, and none for other elements.
    ///
    /// They are the orbitals of lowest energy in the free atom, not counting those that an
    /// effective core potential replaces. The number must fill whole shells.
    PerElement(BTreeMap<Element, usize>),
}

impl CoreSelection {
    /// Returns the number of frozen orbitals of the molecule with these `atoms`, each with one
    /// electron of each spin. Nothing is computed.
    ///
    /// # Errors
    ///
    /// Returns a [`FrozenCoreError`] if orbitals are given for an element that is not among the
    /// atoms, or if it is not known which shells an effective core potential replaces.
    pub fn n_orbitals(&self, atoms: &[Atom]) -> Result<usize, FrozenCoreError> {
        self.check_elements(atoms)?;
        let numbers = atoms.iter().filter(|atom| !atom.ghost).map(|atom| {
            Ok(match self {
                Self::None => 0,
                Self::Standard => standard_shells(atom)?
                    .iter()
                    .enumerate()
                    .map(|(l, count)| (2 * l + 1) * count)
                    .sum(),
                Self::PerElement(numbers) => numbers.get(&atom.element).copied().unwrap_or(0),
            })
        });
        numbers.sum()
    }

    /// Returns an error if a number of orbitals is given for an element that is not among `atoms`,
    /// ghosts included.
    fn check_elements(&self, atoms: &[Atom]) -> Result<(), FrozenCoreError> {
        let Self::PerElement(numbers) = self else {
            return Ok(());
        };
        let is_missing = |element: &&Element| atoms.iter().all(|atom| atom.element != **element);
        match numbers.keys().find(is_missing) {
            Some(&element) => Err(FrozenCoreError::ElementNotInMolecule { element }),
            None => Ok(()),
        }
    }
}

/// How the frozen core is separated from the other occupied orbitals.
///
/// Both ways start from the core orbitals of the free atoms. If the occupied orbitals of the
/// molecule are clearly either core or valence orbitals, the MP2 energies of the two ways differ by
/// less than 3 cm⁻¹ (H2O, N2, CO, Li2, HI with 4s4p of I frozen).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CoreSeparation {
    /// Freeze the whole canonical orbitals that consist of core orbitals of the atoms. This is what
    /// other programs do. It is an error if core and valence orbitals mix.
    #[default]
    Canonical,
    /// Rotate the occupied orbitals among each other so that the core separates from the others.
    /// The energy stays smooth along a scan where core and valence orbitals mix.
    Rotated,
}

/// Error returned if a frozen core cannot be chosen or separated.
#[derive(Debug, PartialEq, Error)]
pub enum FrozenCoreError {
    /// An element with a given number of frozen orbitals is not in the molecule.
    #[error("frozen orbitals are given for {element}, which is not in the molecule")]
    ElementNotInMolecule { element: Element },
    /// The number of frozen orbitals ends inside a shell, whose orbitals have equal energies.
    #[error("{requested} frozen orbitals of {element} end inside a shell; {below} or {above} fill whole shells")]
    PartlyFrozenShell {
        element: Element,
        requested: usize,
        /// The largest smaller number that fills whole shells.
        below: usize,
        /// The smallest larger number that fills whole shells.
        above: usize,
    },
    /// The basis set has fewer functions at an atom than its core has orbitals.
    #[error("the basis set of {element} has too few functions for the frozen core")]
    TooFewFunctions { element: Element },
    /// The core has more orbitals than are occupied by the electrons of one spin.
    #[error("the frozen core has {frozen} orbitals, but only {occupied} are occupied")]
    TooFewOccupied { frozen: usize, occupied: usize },
    /// A canonical orbital is neither a core orbital nor free of the core.
    #[error(
        "core and valence orbitals mix: the core makes up {:.1} % of the occupied orbital {orbital}; separate the frozen \
         core with \"rotated\" instead of \"canonical\", or freeze other orbitals",
        100.0 * weight
    )]
    UnclearCore {
        orbital: OrbitalLabel,
        /// The part of the orbital in the core, from 0 to 1.
        weight: f64,
    },
    /// A core orbital of the free atoms is not occupied in the molecule.
    #[error(
        "only {:.1} % of a frozen core orbital is occupied in the molecule; freeze fewer orbitals",
        100.0 * weight
    )]
    CoreNotOccupied {
        /// The part of the core orbital in the occupied orbitals, from 0 to 1.
        weight: f64,
    },
    /// The orbitals of a free atom could not be computed.
    #[error("cannot compute the frozen core")]
    FreeAtom(#[from] FreeAtomError),
    /// A matrix could not be diagonalised.
    #[error(transparent)]
    Eigen(#[from] EigenError),
}

/// The frozen core of a molecule: the space spanned by the core orbitals of its free atoms.
///
/// It depends on the geometry and the basis, but not on the solution of the Hartree–Fock method,
/// whose orbitals are separated by [`CorrelatedOrbitals::new`] or
/// [`CorrelatedOrbitals::semicanonical`]. The core orbitals of an atom are the levels of
/// [`free_atom`].
#[derive(Clone, Debug, Default)]
pub struct FrozenCore {
    /// `S Q`, with orthonormal core orbitals `Q` in the columns, or `None` without a core.
    projection: Option<Matrix>,
    separation: CoreSeparation,
}

impl FrozenCore {
    /// Returns an empty core, with which all electrons are correlated.
    pub fn none() -> Self {
        Self::default()
    }

    /// Computes the core orbitals `selection` of the atoms of `system`.
    ///
    /// Each atom with a core needs a Hartree–Fock calculation of its own, whose integrals are
    /// reserved from `budget` until it is done.
    ///
    /// # Errors
    ///
    /// Returns a [`FrozenCoreError`] if `selection` doesn't fit the atoms or their basis
    /// functions, or if the calculation of an atom fails.
    pub fn new(
        system: &ScfSystem<'_>,
        selection: &CoreSelection,
        separation: CoreSeparation,
        budget: &MemoryBudget,
    ) -> Result<Self, FrozenCoreError> {
        selection.check_elements(system.atoms())?;
        let mut core = Vec::new();
        for (index, atom) in system.atoms().iter().enumerate().filter(|(_, atom)| !atom.ghost) {
            let choice = match selection {
                CoreSelection::None => continue,
                CoreSelection::Standard => LevelChoice::PerMomentum(standard_shells(atom)?),
                CoreSelection::PerElement(numbers) => LevelChoice::Lowest(numbers.get(&atom.element).copied().unwrap_or(0)),
            };
            if !choice.is_empty() {
                core.extend(choice.select(atom.element, free_atom(system, index, budget)?.levels)?);
            }
        }
        let n: usize = core.iter().map(Matrix::ncols).sum();
        if n == 0 {
            return Ok(Self {
                projection: None,
                separation,
            });
        }

        let mut orbitals = Matrix::zeros(system.n_functions(), n);
        let mut start = 0;
        for level in &core {
            orbitals
                .submatrix_mut(0, start, level.nrows(), level.ncols())
                .copy_from(level.as_ref());
            start += level.ncols();
        }
        // Core orbitals of different atoms overlap slightly.
        let projection = system.overlap() * &orbitals;
        let overlaps = (orbitals.transpose() * &projection).as_ref().symmetric_eigen()?;
        let orthonormal = Matrix::from_fn(n, n, |i, k| overlaps.vectors[(i, k)] / overlaps.values[k].sqrt());
        Ok(Self {
            projection: Some(projection * orthonormal),
            separation,
        })
    }

    /// Returns the number of frozen orbitals, each with one electron of each spin.
    pub fn n_orbitals(&self) -> usize {
        self.projection.as_ref().map_or(0, Matrix::ncols)
    }
}

/// Orbitals of one kind, such as the empty ones, with their energies and symmetries.
///
/// # Real orbitals
///
/// The orbitals of a Hartree–Fock solution, such as those in [`CorrelatedOrbitals`], are real. Each
/// has the [`axial_irrep`](qc_symmetry::SymmetryLabel::axial_irrep) of its label, so in a linear
/// molecule the two orbitals of a `Λ > 0` pair have the irreps with `m = Λ` and `m = −Λ`. All
/// labels have different irreps then, which those of [real functions](Irrep#real-functions) have not.
///
/// # Orbitals of definite angular momentum
///
/// A solution in a linear symmetry
/// [`with_axial_orbitals`](qc_symmetry::LinearSymmetry::with_axial_orbitals) has complex orbitals,
/// with different radial parts for `m` and `−m` if they are not equally occupied. They have the
/// same irreps as above, and the form [`OrbitalForm::Axial`].
///
/// # Orbitals in tensors
///
/// [`BlockSource::arranged`](crate::BlockSource::arranged) gives the orbitals over which integrals
/// are computed, with irreps that decide which integrals vanish. If the integrals over functions
/// are real, the orbitals are the same real ones. If the functions have a definite angular momentum
/// `m` about the axis, the orbitals have it too, and go as `exp(imφ)` with the azimuth `φ`. An
/// orbital `ψ` with `m ≠ 0` is then given by the coefficients of the real function `√2 Re ψ`, which
/// goes as `cos(mφ)`. So an orbital and its complex conjugate have the same coefficients. The form
/// is [`OrbitalForm::Real`] for all orbitals in tensors.
#[derive(Clone, Debug)]
pub struct OrbitalSet {
    /// The coefficients of the orbitals in the basis functions, one column each. For complex
    /// orbitals see [above](Self#orbitals-in-tensors).
    pub coefficients: Matrix,
    /// The energies of the orbitals in Eₕ.
    pub energies: Vec<f64>,
    /// The irreps of the orbitals.
    pub irreps: Vec<Irrep>,
    /// What the coefficients stand for.
    pub form: OrbitalForm,
}

/// What the coefficients of an [`OrbitalSet`] stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrbitalForm {
    /// Real functions: the orbitals themselves, or those that stand for complex [orbitals in
    /// tensors](OrbitalSet#orbitals-in-tensors).
    Real,
    /// Complex orbitals with a definite angular momentum `m` about the axis of a linear molecule,
    /// as Hartree–Fock gives them. The coefficients of an orbital with `m > 0` in the complex
    /// functions are stored in the place of the functions that go as `cos(mφ)`, and for `−m` in the
    /// place of those that go as `sin(mφ)`. Matrices of one-electron operators are stored likewise
    /// in such a solution, so they can be transformed with these coefficients as with those of real
    /// orbitals.
    ///
    /// [`BlockSource::arranged`](crate::BlockSource::arranged) makes orbitals in tensors of them.
    Axial,
}

impl OrbitalSet {
    /// Returns the orbitals with the given `indices`, in this order.
    fn of(orbitals: &Orbitals, indices: &[usize]) -> Self {
        let is_axial = |label: &OrbitalLabel| match label.symmetry {
            SymmetryLabel::Linear(label) => matches!(label.component, Some(Component::Plus | Component::Minus)),
            _ => false,
        };
        Self {
            coefficients: orbitals.coefficients_of(indices),
            energies: indices.iter().map(|&i| orbitals.energies()[i]).collect(),
            irreps: indices.iter().map(|&i| orbitals.labels()[i].symmetry.axial_irrep()).collect(),
            // Decided by all orbitals, so that sets of the same solution have the same form.
            form: if orbitals.labels().iter().any(is_axial) {
                OrbitalForm::Axial
            } else {
                OrbitalForm::Real
            },
        }
    }

    /// Returns the number of orbitals.
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// Returns whether there are no orbitals.
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }

    /// Returns the orbitals sorted by their irreps, keeping the order of those with the same irrep.
    ///
    /// This is the order of the values of an [`IndexSpace`](qc_tensor::IndexSpace), which
    /// [`BlockHalfTransformed`](crate::BlockHalfTransformed) requires. The irreps have to be those of
    /// the functions of the integrals, see [`BlockSource::arranged`](crate::BlockSource::arranged).
    #[must_use]
    pub fn sorted_by_irrep(&self) -> Self {
        let indices: Vec<usize> = self.by_irrep().into_values().flatten().collect();
        self.select(&indices)
    }

    /// Returns these [real orbitals](Self#real-orbitals) with the irreps of real functions, sorted
    /// by them.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals are complex.
    pub(crate) fn over_real_functions(&self) -> Self {
        self.assert_real();
        let irreps = self.irreps.iter().map(|irrep| irrep.real_irrep()).collect();
        Self { irreps, ..self.clone() }.sorted_by_irrep()
    }

    /// Panics if the orbitals are complex, because integrals over real functions don't give theirs.
    pub(crate) fn assert_real(&self) {
        assert_eq!(
            self.form,
            OrbitalForm::Real,
            "orbitals of definite angular momentum need integrals over functions that have one too"
        );
    }

    /// Returns the [orbitals in tensors](Self#orbitals-in-tensors) over functions with a definite
    /// angular momentum that these orbitals of a solution give, sorted by irrep. `adapted` are the
    /// functions of the integrals.
    ///
    /// # Panics
    ///
    /// Panics for real orbitals if those of a pair are not both in the set or have different
    /// energies.
    pub(crate) fn over_axial_functions(&self, adapted: &SymmetryAdaptedBasis<'_>) -> Self {
        match self.form {
            OrbitalForm::Real => self.with_equal_pairs(),
            OrbitalForm::Axial => self.over_cosines(adapted),
        }
    }

    /// Returns these [orbitals of definite angular momentum](OrbitalForm::Axial), sorted by irrep,
    /// with the coefficients of those with `m < 0` moved to the functions that go as `cos(mφ)`.
    ///
    /// If the orbitals of `m` and `−m` are the same up to rounding errors, as in a closed shell,
    /// both get exactly the same coefficients, so that the set is
    /// [self-conjugate](Self::is_self_conjugate) and integrals are computed only once for both.
    fn over_cosines(&self, adapted: &SymmetryAdaptedBasis<'_>) -> Self {
        let orbitals = Self {
            coefficients: self.with_negative_exchanged(adapted),
            energies: self.energies.clone(),
            irreps: self.irreps.clone(),
            form: OrbitalForm::Real,
        }
        .sorted_by_irrep();
        if orbitals.has_equal_pairs() {
            orbitals.with_equal_pairs()
        } else {
            orbitals
        }
    }

    /// Returns the coefficients, where those with `m < 0` are moved from the functions that go as
    /// `sin(mφ)` to those that go as `cos(mφ)`, or back.
    pub(crate) fn with_negative_exchanged(&self, adapted: &SymmetryAdaptedBasis<'_>) -> Matrix {
        // Of an irrep and its inverse, the first one has the positive angular momentum.
        let is_negative = |&p: &usize| self.irreps[p] > self.irreps[p].inverse();
        let negative: Vec<usize> = (0..self.len()).filter(is_negative).collect();
        // Both functions of each pair are exchanged, so that elements of another irrep are still
        // found later.
        let moved = adapted.exchange_pairs(&self.coefficients_of(&negative));
        let n = moved.nrows();
        let mut coefficients = self.coefficients.clone();
        for (column, &p) in negative.iter().enumerate() {
            coefficients.as_mut_slice()[p * n..][..n].copy_from_slice(&moved.as_slice()[column * n..][..n]);
        }
        coefficients
    }

    /// Returns whether these [orbitals in tensors](Self#orbitals-in-tensors) have the complex
    /// conjugate of each orbital up to its sign and rounding errors, at the same place among the
    /// orbitals of its irrep.
    fn has_equal_pairs(&self) -> bool {
        let by_irrep = self.by_irrep();
        let n = self.coefficients.nrows();
        let column = |i: usize| &self.coefficients.as_slice()[i * n..][..n];
        let is_same = |(&i, &j): (&usize, &usize)| {
            let pairs = || column(i).iter().zip(column(j));
            let sign = pairs().map(|(x, y)| x * y).sum::<f64>().signum();
            let largest = column(i).iter().fold(0.0, |largest: f64, x| largest.max(x.abs()));
            (self.energies[i] - self.energies[j]).abs() <= EQUAL_PAIR_TOLERANCE
                && pairs().all(|(x, y)| (x - sign * y).abs() <= EQUAL_PAIR_TOLERANCE * largest)
        };
        by_irrep.iter().all(|(irrep, own)| {
            let conjugates = by_irrep.get(&irrep.inverse());
            conjugates.is_some_and(|conjugates| {
                own.len() == conjugates.len()
                    // Every pair is compared once.
                    && (*irrep >= irrep.inverse() || own.iter().zip(conjugates).all(is_same))
            })
        })
    }

    /// Returns orbitals that span the same space as these and are their own complex conjugates as a
    /// set (see [`is_self_conjugate`](Self::is_self_conjugate)), sorted by irrep.
    ///
    /// The orbitals must belong to a state in which those of `m` and `−m` are equally occupied, as
    /// in a closed shell, and be [real](Self#real-orbitals) or [in
    /// tensors](Self#orbitals-in-tensors). Then the orbitals of a pair have the same energy, and the
    /// same coefficients up to a sign, rounding errors, and the choice among orbitals of equal
    /// energy in an irrep. Both get the coefficients and the energy of the one with `m > 0`. Real
    /// orbitals become orbitals in tensors that have a definite angular momentum. If no orbital has
    /// one, only their order changes.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals of a pair are not both in the set or have different energies.
    #[must_use]
    pub fn with_equal_pairs(&self) -> Self {
        let by_irrep = self.by_irrep();
        let mut indices = Vec::with_capacity(self.len());
        let mut irreps = Vec::with_capacity(self.len());
        for (&irrep, own) in &by_irrep {
            let conjugates = by_irrep.get(&irrep.inverse()).map_or(&[][..], Vec::as_slice);
            let is_same = |(&i, &j): (&usize, &usize)| (self.energies[i] - self.energies[j]).abs() <= PAIR_TOLERANCE;
            assert!(
                own.len() == conjugates.len() && own.iter().zip(conjugates).all(is_same),
                "the orbitals must have pairs of equal energies for the angular momenta m and −m"
            );
            // Of an irrep and its inverse, the first one has the positive angular momentum.
            indices.extend_from_slice(if irrep <= irrep.inverse() { own } else { conjugates });
            irreps.extend(own.iter().map(|_| irrep));
        }
        Self {
            irreps,
            ..self.select(&indices)
        }
    }

    /// Returns the complex conjugates of these [orbitals over the functions of
    /// integrals](Self#orbitals-in-tensors), sorted by irrep.
    ///
    /// They have the same coefficients and the [inverse](Irrep::inverse) irreps. For a
    /// [self-conjugate](Self::is_self_conjugate) set the result is the set itself.
    #[must_use]
    pub fn conjugated(&self) -> Self {
        let irreps = self.irreps.iter().map(|irrep| irrep.inverse()).collect();
        Self { irreps, ..self.clone() }.sorted_by_irrep()
    }

    /// Returns whether the set has the complex conjugate of each orbital, at the same place among
    /// the orbitals of its irrep. For real functions this is always so.
    pub fn is_self_conjugate(&self) -> bool {
        let by_irrep = self.by_irrep();
        let n = self.coefficients.nrows();
        let column = |i: usize| &self.coefficients.as_slice()[i * n..][..n];
        by_irrep.iter().all(|(irrep, indices)| {
            let conjugates = by_irrep.get(&irrep.inverse());
            conjugates.is_some_and(|conjugates| {
                conjugates.len() == indices.len()
                    && indices
                        .iter()
                        .zip(conjugates)
                        .all(|(&i, &j)| i == j || column(i) == column(j))
            })
        })
    }

    /// Returns the energies of the orbitals of each irrep, in the order of the blocks of an
    /// [`IndexSpace`](qc_tensor::IndexSpace).
    ///
    /// # Panics
    ///
    /// Panics if the orbitals are not [sorted by irrep](Self::sorted_by_irrep).
    pub fn energies_by_irrep(&self) -> Vec<&[f64]> {
        assert!(self.irreps.is_sorted(), "the orbitals must be sorted by irrep");
        let mut rest = self.energies.as_slice();
        let blocks = self.irreps.chunk_by(|irrep, next| irrep == next).map(|irreps| {
            let (energies, others) = rest.split_at(irreps.len());
            rest = others;
            energies
        });
        blocks.collect()
    }

    /// Returns the orbitals with the given `indices`, in this order.
    ///
    /// # Panics
    ///
    /// Panics if an index is not below the number of orbitals.
    #[must_use]
    pub fn select(&self, indices: &[usize]) -> Self {
        Self {
            coefficients: self.coefficients_of(indices),
            energies: indices.iter().map(|&i| self.energies[i]).collect(),
            irreps: indices.iter().map(|&i| self.irreps[i]).collect(),
            form: self.form,
        }
    }

    /// Returns the coefficients of the orbitals with the given `indices`, in this order.
    fn coefficients_of(&self, indices: &[usize]) -> Matrix {
        let n = self.coefficients.nrows();
        let columns: Vec<&[f64]> = indices.iter().map(|&i| &self.coefficients.as_slice()[i * n..][..n]).collect();
        Matrix::from_column_major(n, indices.len(), columns.concat())
    }

    /// Returns these orbitals, followed by those of `other`, which must have the same form.
    fn followed_by(&self, other: &Self) -> Self {
        debug_assert_eq!(self.form, other.form, "orbitals of the same solution");
        let (left, right) = (&self.coefficients, &other.coefficients);
        let columns = [left.as_slice(), right.as_slice()].concat();
        Self {
            coefficients: Matrix::from_column_major(left.nrows(), left.ncols() + right.ncols(), columns),
            energies: [self.energies.as_slice(), &other.energies].concat(),
            irreps: [self.irreps.as_slice(), &other.irreps].concat(),
            form: self.form,
        }
    }

    /// Returns the indices of the orbitals of each irrep.
    fn by_irrep(&self) -> BTreeMap<Irrep, Vec<usize>> {
        let mut indices: BTreeMap<Irrep, Vec<usize>> = BTreeMap::new();
        for (i, &irrep) in self.irreps.iter().enumerate() {
            indices.entry(irrep).or_default().push(i);
        }
        indices
    }

    /// Returns combinations of the orbitals of each irrep, in ascending order of their energies.
    ///
    /// `rotation` gets an irrep and the indices of its orbitals, and returns the coefficients of
    /// the combinations, with a row for each index, and their energies.
    fn combined_per_irrep(
        &self,
        mut rotation: impl FnMut(Irrep, &[usize]) -> Result<SymmetricEigen, EigenError>,
    ) -> Result<Self, EigenError> {
        let n_functions = self.coefficients.nrows();
        let mut combinations = Vec::new();
        for (irrep, indices) in self.by_irrep() {
            let SymmetricEigen { values, vectors } = rotation(irrep, &indices)?;
            let orbitals = self.coefficients_of(&indices);
            let combined = orbitals * vectors;
            for (column, energy) in values.into_iter().enumerate() {
                let coefficients = combined.columns(column..column + 1).to_owned();
                combinations.push((energy, irrep, coefficients));
            }
        }
        combinations.sort_by(|(a, ..), (b, ..)| a.total_cmp(b));
        let columns: Vec<&[f64]> = combinations.iter().map(|(.., column)| column.as_slice()).collect();
        Ok(Self {
            coefficients: Matrix::from_column_major(n_functions, columns.len(), columns.concat()),
            energies: combinations.iter().map(|&(energy, ..)| energy).collect(),
            irreps: combinations.iter().map(|&(_, irrep, _)| irrep).collect(),
            form: self.form,
        })
    }

    /// Returns the combinations of the orbitals that diagonalise `fock`, with its diagonal elements
    /// as energies.
    ///
    /// The elements of `fock` between orbitals of different irreps are not used, so it must have
    /// the symmetry.
    fn diagonalizing(&self, fock: &Matrix) -> Result<Self, EigenError> {
        let within = self.coefficients.transpose() * fock * &self.coefficients;
        self.combined_per_irrep(|_, indices| block(&within, indices).as_ref().symmetric_eigen())
    }
}

/// Returns the rows and columns of `matrix` with the given `indices`.
fn block(matrix: &Matrix, indices: &[usize]) -> Matrix {
    Matrix::from_fn(indices.len(), indices.len(), |i, j| matrix[(indices[i], indices[j])])
}

/// The orbitals of one spin that a correlated method uses: the occupied ones without the frozen
/// core, and the empty ones.
///
/// Within each of the two sets the Fock matrix is diagonal, with the orbital energies in ascending
/// order, unless they come from [`RestrictedOpenOrbitals::of_spins`].
#[derive(Clone, Debug)]
pub struct CorrelatedOrbitals {
    /// The correlated occupied orbitals.
    pub occupied: OrbitalSet,
    /// The empty orbitals.
    pub empty: OrbitalSet,
}

impl CorrelatedOrbitals {
    /// Splits `orbitals` into the occupied ones, with the indices `occupied`, and the empty ones,
    /// and takes `core` out of the occupied ones.
    ///
    /// With `n` core orbitals and the projector `Π` on the space that they span:
    ///
    /// - [`CoreSeparation::Canonical`] takes out the `n` orbitals `i` with the largest weights
    ///   `⟨i|Π|i⟩`.
    /// - [`CoreSeparation::Rotated`] diagonalises `⟨i|Π|j⟩` over the occupied orbitals. The `n`
    ///   eigenvectors with nonzero eigenvalues are taken out, and the rest, which is orthogonal to
    ///   the core, is rotated to orbitals that diagonalise the Fock matrix.
    ///
    /// Only orbitals of the same irrep are combined. The core has the symmetry of the molecule,
    /// because it consists of whole shells of all atoms of an element.
    ///
    /// Rotated orbitals are not eigenfunctions of the Fock matrix, which still couples them to the
    /// frozen orbitals. As the frozen orbitals are left out, so is this coupling.
    ///
    /// # Errors
    ///
    /// Returns a [`FrozenCoreError`] if the core has more orbitals than are occupied, if whole
    /// orbitals can't be assigned to the core clearly, or if the core is not occupied.
    ///
    /// # Panics
    ///
    /// Panics if `core` belongs to a basis with another number of functions, or if an index is out
    /// of range.
    pub fn new(orbitals: &Orbitals, occupied: &[usize], core: &FrozenCore) -> Result<Self, FrozenCoreError> {
        let empty: Vec<usize> = (0..orbitals.len()).filter(|i| !occupied.contains(i)).collect();
        let empty = OrbitalSet::of(orbitals, &empty);
        let all = OrbitalSet::of(orbitals, occupied);
        let Some(projection) = &core.projection else {
            return Ok(Self { occupied: all, empty });
        };
        assert_eq!(
            projection.nrows(),
            all.coefficients.nrows(),
            "the frozen core and the orbitals must have the same basis"
        );
        let n_core = projection.ncols();
        if n_core > occupied.len() {
            return Err(FrozenCoreError::TooFewOccupied {
                frozen: n_core,
                occupied: occupied.len(),
            });
        }
        let n_correlated = occupied.len() - n_core;
        // Overlaps of the occupied orbitals with the core orbitals.
        let overlaps = all.coefficients.transpose() * projection;
        let projector = &overlaps * overlaps.transpose();
        let occupied = match core.separation {
            CoreSeparation::Canonical => {
                let mut by_weight: Vec<usize> = (0..occupied.len()).collect();
                by_weight.sort_by(|&i, &j| projector[(i, i)].total_cmp(&projector[(j, j)]));
                let (correlated, frozen) = by_weight.split_at_mut(n_correlated);
                let misplaced = correlated
                    .iter()
                    .map(|&i| (i, projector[(i, i)]))
                    .chain(frozen.iter().map(|&i| (i, 1.0 - projector[(i, i)])));
                if let Some((i, _)) = misplaced
                    .filter(|&(_, part)| part > MIXING_LIMIT)
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                {
                    return Err(FrozenCoreError::UnclearCore {
                        orbital: orbitals.labels()[occupied[i]],
                        weight: projector[(i, i)],
                    });
                }
                correlated.sort_unstable();
                let correlated: Vec<usize> = correlated.iter().map(|&i| occupied[i]).collect();
                OrbitalSet::of(orbitals, &correlated)
            }
            CoreSeparation::Rotated => {
                let weights = all
                    .by_irrep()
                    .into_iter()
                    .map(|(irrep, indices)| Ok((irrep, block(&projector, &indices).as_ref().symmetric_eigen()?)))
                    .collect::<Result<BTreeMap<_, _>, EigenError>>()?;
                // The projector has the rank of the core, so the other eigenvalues are zero.
                let mut ascending: Vec<(f64, Irrep)> = weights
                    .iter()
                    .flat_map(|(&irrep, eigen)| eigen.values.iter().map(move |&weight| (weight, irrep)))
                    .collect();
                ascending.sort_by(|(a, _), (b, _)| a.total_cmp(b));
                let (rest, in_core) = ascending.split_at(n_correlated);
                let (smallest, _) = in_core[0];
                if smallest < OCCUPIED_LIMIT {
                    return Err(FrozenCoreError::CoreNotOccupied { weight: smallest });
                }
                all.combined_per_irrep(|irrep, indices| {
                    let n_rest = rest.iter().filter(|&&(_, other)| other == irrep).count();
                    let rest = weights[&irrep].vectors.columns(0..n_rest);
                    let scaled = Matrix::from_fn(indices.len(), n_rest, |i, k| all.energies[indices[i]] * rest[(i, k)]);
                    let SymmetricEigen { values, vectors } = (rest.transpose() * scaled).as_ref().symmetric_eigen()?;
                    Ok(SymmetricEigen {
                        values,
                        vectors: rest * vectors,
                    })
                })?
            }
        };
        Ok(Self { occupied, empty })
    }

    /// Returns the semi-canonical orbitals of a restricted open-shell solution, for spin up and for
    /// spin down, without `core`.
    ///
    /// The core is taken out of the closed orbitals of the solution, in the same ways as in
    /// [`new`](Self::new), so it is the same for both spins. The other orbitals are then rotated
    /// separately for each spin, so that the Fock matrix of that spin is diagonal within the
    /// occupied and within the empty orbitals. The open orbitals are occupied for spin up and empty
    /// for spin down. Only orbitals of the same irrep are combined.
    ///
    /// The Fock matrices also have elements between occupied and empty orbitals, which don't
    /// vanish (see [`RohfReference`]). Those with the frozen orbitals are left out.
    ///
    /// # Errors
    ///
    /// As for [`new`](Self::new), where the closed orbitals are the occupied ones.
    ///
    /// # Panics
    ///
    /// Panics if `core` belongs to a basis with another number of functions.
    pub fn semicanonical(reference: &RohfReference<'_>, core: &FrozenCore) -> Result<[Self; 2], FrozenCoreError> {
        let RohfReference {
            result,
            fock_alpha,
            fock_beta,
        } = reference;
        let RestrictedOpenOrbitals { closed, open, empty } = RestrictedOpenOrbitals::new(result, core)?;
        let of_spin = |fock: &Matrix, occupied: &OrbitalSet, empty: &OrbitalSet| -> Result<Self, FrozenCoreError> {
            Ok(Self {
                occupied: occupied.diagonalizing(fock)?,
                empty: empty.diagonalizing(fock)?,
            })
        };
        Ok([
            of_spin(fock_alpha, &closed.followed_by(&open), &empty)?,
            of_spin(fock_beta, &closed, &open.followed_by(&empty))?,
        ])
    }
}

/// The orbitals of a restricted open-shell solution that a correlated method uses, the same for
/// both spins: the closed ones without the frozen core, the open ones and the empty ones.
///
/// The mean `(F^α + F^β)/2` of the Fock matrices of both spins is diagonal within each of the three
/// sets, with the orbital energies in ascending order. The Fock matrix of one spin is not.
#[derive(Clone, Debug)]
pub struct RestrictedOpenOrbitals {
    /// The correlated closed orbitals.
    pub closed: OrbitalSet,
    /// The open orbitals, which hold one electron with spin up each.
    pub open: OrbitalSet,
    /// The empty orbitals.
    pub empty: OrbitalSet,
}

impl RestrictedOpenOrbitals {
    /// Splits the orbitals of `result` into the three sets and takes `core` out of the closed ones,
    /// in the same ways as in [`CorrelatedOrbitals::new`].
    ///
    /// # Errors
    ///
    /// As for [`CorrelatedOrbitals::new`], where the closed orbitals are the occupied ones.
    ///
    /// # Panics
    ///
    /// Panics if `core` belongs to a basis with another number of functions.
    pub fn new(result: &RohfResult, core: &FrozenCore) -> Result<Self, FrozenCoreError> {
        let orbitals = &result.orbitals;
        let is_empty = |i: &usize| !result.closed.contains(i) && !result.open.contains(i);
        let empty: Vec<usize> = (0..orbitals.len()).filter(is_empty).collect();
        Ok(Self {
            closed: CorrelatedOrbitals::new(orbitals, &result.closed, core)?.occupied,
            open: OrbitalSet::of(orbitals, &result.open),
            empty: OrbitalSet::of(orbitals, &empty),
        })
    }

    /// Returns the occupied and empty orbitals of spin up and of spin down.
    ///
    /// The closed orbitals come before the open ones, which are occupied for spin up, and the open
    /// ones before the empty ones for spin down. Unlike those of
    /// [`CorrelatedOrbitals::semicanonical`], the Fock matrix of a spin is not diagonal within its
    /// occupied and empty orbitals.
    pub fn of_spins(&self) -> [CorrelatedOrbitals; 2] {
        [
            CorrelatedOrbitals {
                occupied: self.closed.followed_by(&self.open),
                empty: self.empty.clone(),
            },
            CorrelatedOrbitals {
                occupied: self.closed.clone(),
                empty: self.open.followed_by(&self.empty),
            },
        ]
    }
}

/// The highest angular momentum in a frozen core, plus one.
const N_MOMENTA: usize = 4;

/// The number of filled s, p, d and f shells.
type ShellCounts = [usize; N_MOMENTA];

/// Which levels of a free atom are frozen.
enum LevelChoice {
    /// The lowest levels of each angular momentum.
    PerMomentum(ShellCounts),
    /// The levels of lowest energy with this number of orbitals in total.
    Lowest(usize),
}

impl LevelChoice {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Lowest(0) | Self::PerMomentum([0, 0, 0, 0]))
    }

    /// Returns the orbitals of the chosen ones of `levels`, which are in ascending energy.
    fn select(self, element: Element, levels: Vec<AtomicLevel>) -> Result<Vec<Matrix>, FrozenCoreError> {
        let mut selected = Vec::new();
        match self {
            Self::PerMomentum(mut left) => {
                for AtomicLevel { orbitals, .. } in levels {
                    // A level of the angular momentum l has 2l + 1 orbitals.
                    let count = left.iter_mut().enumerate().find(|(l, _)| 2 * l + 1 == orbitals.ncols());
                    if let Some((_, count)) = count.filter(|(_, count)| **count > 0) {
                        *count -= 1;
                        selected.push(orbitals);
                    }
                }
                if left != [0; N_MOMENTA] {
                    return Err(FrozenCoreError::TooFewFunctions { element });
                }
            }
            Self::Lowest(requested) => {
                let mut levels = levels.into_iter();
                let mut n = 0;
                while n < requested {
                    let AtomicLevel { orbitals, .. } = levels.next().ok_or(FrozenCoreError::TooFewFunctions { element })?;
                    let above = n + orbitals.ncols();
                    if above > requested {
                        return Err(FrozenCoreError::PartlyFrozenShell {
                            element,
                            requested,
                            below: n,
                            above,
                        });
                    }
                    n = above;
                    selected.push(orbitals);
                }
            }
        }
        Ok(selected)
    }
}

/// Returns the shells of [`CoreSelection::Standard`] that are not replaced by an effective core
/// potential.
fn standard_shells(atom: &Atom) -> Result<ShellCounts, FrozenCoreError> {
    let frozen: ShellCounts = match atom.element.atomic_number() {
        0..=4 => [0, 0, 0, 0],
        // [He]
        5..=12 => [1, 0, 0, 0],
        // [Ne]
        13..=20 => [2, 1, 0, 0],
        // [Ar]
        21..=36 => [3, 2, 0, 0],
        // [Ar] 3d
        37..=38 => [3, 2, 1, 0],
        // [Kr]
        39..=54 => [4, 3, 1, 0],
        // [Kr] 4d
        55..=56 => [4, 3, 2, 0],
        // [Xe]
        57..=86 => [5, 4, 2, 0],
        // [Xe] 4f 5d
        87..=88 => [5, 4, 3, 1],
        // [Rn]
        89.. => [6, 5, 3, 1],
    };
    if frozen == [0; N_MOMENTA] {
        return Ok(frozen);
    }
    let replaced = replaced_shells(atom.core_electrons).ok_or(FreeAtomError::UnknownShells {
        element: atom.element,
        core_electrons: atom.core_electrons,
    })?;
    Ok(std::array::from_fn(|l| frozen[l].saturating_sub(replaced[l])))
}

#[cfg(test)]
mod tests;
