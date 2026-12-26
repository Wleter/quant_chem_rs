//! Atoms and validated molecules in atomic units.

use thiserror::Error;

use crate::Element;

/// An atom at a position given in bohr.
///
/// A ghost atom carries the basis functions of its element but no nuclear charge and no
/// electrons. Ghost atoms are used for counterpoise corrections of interaction energies.
#[derive(Clone, Debug, PartialEq)]
pub struct Atom {
    /// The element, which also selects the basis functions on this atom.
    pub element: Element,
    /// Cartesian position in bohr.
    pub position: [f64; 3],
    /// Whether this is a ghost atom.
    pub ghost: bool,
    /// The number of electrons replaced by an effective core potential, 0 if all are computed. It
    /// must be less than the atomic number, and has no meaning for a ghost atom.
    pub core_electrons: u32,
}

impl Atom {
    /// Creates a real (non-ghost) atom with all its electrons at `position` in bohr.
    pub fn new(element: Element, position: [f64; 3]) -> Self {
        Self {
            element,
            position,
            ghost: false,
            core_electrons: 0,
        }
    }

    /// Creates a ghost atom at `position` in bohr.
    pub fn ghost(element: Element, position: [f64; 3]) -> Self {
        Self {
            element,
            position,
            ghost: true,
            core_electrons: 0,
        }
    }

    /// Returns the charge of the nucleus together with the replaced
    /// [`core_electrons`](Self::core_electrons), or 0 for a ghost atom.
    ///
    /// This is the charge that attracts the computed electrons and repels the other nuclei. It is
    /// the atomic number unless an effective core potential replaces electrons.
    pub fn effective_charge(&self) -> u32 {
        if self.ghost {
            0
        } else {
            u32::from(self.element.atomic_number()).saturating_sub(self.core_electrons)
        }
    }
}

/// A molecule: atoms with a total charge and spin multiplicity, in atomic units.
///
/// The atoms are kept in the given order and orientation (no recentring or reorientation).
///
/// Invariants checked by [`Molecule::new`]: at least one atom, finite positions, no two non-ghost
/// atoms at the same position, a nuclear charge left on every non-ghost atom, a non-negative
/// electron count, and a multiplicity that is possible for that electron count.
///
/// Electrons replaced by an effective core potential are not counted as electrons of the molecule,
/// but as part of the nuclei, see [`Atom::effective_charge`] and [`Molecule::with_core_electrons`].
///
/// # Examples
///
/// ```
/// use qc_molecule::{
///     Atom,
///     Element,
///     Molecule,
/// };
///
/// let h = Element::from_atomic_number(1).unwrap();
/// let h2 = Molecule::new(
///     vec![Atom::new(h, [0.0, 0.0, 0.0]), Atom::new(h, [0.0, 0.0, 1.4])],
///     0,
///     1,
/// )
/// .unwrap();
///
/// assert_eq!(h2.n_electrons(), 2);
/// assert_eq!(h2.nuclear_repulsion(), 1.0 / 1.4);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Molecule {
    atoms: Vec<Atom>,
    charge: i32,
    multiplicity: u32,
    n_electrons: u32,
}

/// Error returned by [`Molecule::new`] for an inconsistent molecule definition.
///
/// Atom indices are 0-based positions in the atom list.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum MoleculeError {
    /// The atom list is empty.
    #[error("a molecule needs at least one atom")]
    NoAtoms,
    /// An atom position contains NaN or an infinity.
    #[error("atom at index {index} has a non-finite position {position:?}")]
    NonFinitePosition { index: usize, position: [f64; 3] },
    /// Two non-ghost atoms are at exactly the same position, so the nuclear repulsion is infinite.
    #[error("non-ghost atoms at indices {first} and {second} are at the same position")]
    CoincidentNuclei { first: usize, second: usize },
    /// An effective core potential replaces all electrons of a neutral atom, or more.
    #[error(
        "atom at index {index} ({element}) has {core_electrons} replaced core electrons, as many as the neutral atom or more"
    )]
    TooManyCoreElectrons {
        index: usize,
        element: Element,
        core_electrons: u32,
    },
    /// The charge is larger than the total charge of the nuclei, without that of replaced core
    /// electrons, which would leave a negative number of electrons.
    #[error("charge {charge} exceeds the total nuclear charge {nuclear_charge}, not counting replaced core electrons")]
    ChargeTooLarge { charge: i32, nuclear_charge: u32 },
    /// The multiplicity is 0; it must be `2S + 1 ≥ 1`.
    #[error("multiplicity must be at least 1 (it is 2S + 1)")]
    ZeroMultiplicity,
    /// `multiplicity − 1` unpaired electrons are impossible with this number of electrons,
    /// either because there are fewer electrons or because the parities differ.
    #[error(
        "multiplicity {multiplicity} needs {} unpaired electrons, impossible with {n_electrons} electrons",
        multiplicity - 1
    )]
    InconsistentMultiplicity { multiplicity: u32, n_electrons: u32 },
}

impl Molecule {
    /// Creates a molecule from atoms (positions in bohr), the total charge in units of the
    /// elementary charge, and the spin multiplicity `2S + 1`.
    ///
    /// # Errors
    ///
    /// Returns a [`MoleculeError`] if any of the invariants listed on [`Molecule`] is violated.
    pub fn new(atoms: Vec<Atom>, charge: i32, multiplicity: u32) -> Result<Self, MoleculeError> {
        if atoms.is_empty() {
            return Err(MoleculeError::NoAtoms);
        }
        for (index, atom) in atoms.iter().enumerate() {
            if !atom.position.iter().all(|x| x.is_finite()) {
                return Err(MoleculeError::NonFinitePosition {
                    index,
                    position: atom.position,
                });
            }
        }
        for (index, atom) in atoms.iter().enumerate() {
            if !atom.ghost && atom.effective_charge() == 0 {
                return Err(MoleculeError::TooManyCoreElectrons {
                    index,
                    element: atom.element,
                    core_electrons: atom.core_electrons,
                });
            }
        }
        for (first, a) in atoms.iter().enumerate() {
            for (second, b) in atoms.iter().enumerate().skip(first + 1) {
                if !a.ghost && !b.ghost && a.position == b.position {
                    return Err(MoleculeError::CoincidentNuclei { first, second });
                }
            }
        }

        let nuclear_charge: u32 = atoms.iter().map(Atom::effective_charge).sum();
        let n_electrons = i64::from(nuclear_charge) - i64::from(charge);
        let n_electrons =
            u32::try_from(n_electrons).map_err(|_| MoleculeError::ChargeTooLarge { charge, nuclear_charge })?;

        let n_unpaired = multiplicity.checked_sub(1).ok_or(MoleculeError::ZeroMultiplicity)?;
        if n_unpaired > n_electrons || (n_electrons - n_unpaired) % 2 != 0 {
            return Err(MoleculeError::InconsistentMultiplicity {
                multiplicity,
                n_electrons,
            });
        }

        Ok(Self {
            atoms,
            charge,
            multiplicity,
            n_electrons,
        })
    }

    /// Returns this molecule with `core_electrons(element)` electrons of every non-ghost atom
    /// replaced by an effective core potential. Charge and multiplicity stay the same.
    ///
    /// # Errors
    ///
    /// Returns a [`MoleculeError`] if an atom keeps no nuclear charge, or if the electrons that are
    /// left don't allow the charge or the multiplicity.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_molecule::{
    ///     Atom,
    ///     Element,
    ///     Molecule,
    /// };
    ///
    /// // Rubidium with a potential for the 28 electrons of its shells up to 3d.
    /// let rb = Element::from_symbol("Rb").unwrap();
    /// let atom = Molecule::new(vec![Atom::new(rb, [0.0; 3])], 0, 2)?.with_core_electrons(|_| 28)?;
    /// assert_eq!(atom.n_electrons(), 9);
    /// # Ok::<(), qc_molecule::MoleculeError>(())
    /// ```
    pub fn with_core_electrons(self, core_electrons: impl Fn(Element) -> u32) -> Result<Self, MoleculeError> {
        let mut atoms = self.atoms;
        for atom in atoms.iter_mut().filter(|atom| !atom.ghost) {
            atom.core_electrons = core_electrons(atom.element);
        }
        Self::new(atoms, self.charge, self.multiplicity)
    }

    /// Returns the atoms in input order.
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// Returns the total charge in units of the elementary charge.
    pub fn charge(&self) -> i32 {
        self.charge
    }

    /// Returns the spin multiplicity `2S + 1`.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// Returns the number of electrons, without replaced core electrons: the sum of the
    /// [effective charges](Atom::effective_charge) minus the charge.
    pub fn n_electrons(&self) -> u32 {
        self.n_electrons
    }

    /// Returns the number of α (spin-up) electrons, `(N + 2S) / 2`, assuming `M_S = S`.
    pub fn n_alpha(&self) -> u32 {
        (self.n_electrons + self.multiplicity - 1) / 2
    }

    /// Returns the number of β (spin-down) electrons, `(N − 2S) / 2`, assuming `M_S = S`.
    pub fn n_beta(&self) -> u32 {
        self.n_electrons - self.n_alpha()
    }

    /// Returns the nuclear repulsion energy `Σ_{A<B} Z_A Z_B / |R_A − R_B|` in Eₕ, with `Z` the
    /// [effective charges](Atom::effective_charge).
    ///
    /// Ghost atoms have no nuclear charge and don't contribute.
    pub fn nuclear_repulsion(&self) -> f64 {
        let mut energy = 0.0;
        for (i, a) in self.atoms.iter().enumerate() {
            let z_a = a.effective_charge();
            if z_a == 0 {
                continue;
            }
            for b in &self.atoms[i + 1..] {
                let z_b = b.effective_charge();
                if z_b == 0 {
                    continue;
                }
                energy += f64::from(z_a * z_b) / distance(a.position, b.position);
            }
        }

        energy
    }
}

/// Returns the Euclidean distance between two points.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let [dx, dy, dz] = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    fn element(symbol: &str) -> Element {
        symbol.parse().unwrap()
    }

    /// Atoms from `(symbol, [x, y, z])` pairs in bohr; a `"ghost-"` prefix makes a ghost atom.
    fn atoms(spec: &[(&str, [f64; 3])]) -> Vec<Atom> {
        spec.iter()
            .map(|&(symbol, position)| match symbol.strip_prefix("ghost-") {
                Some(symbol) => Atom::ghost(element(symbol), position),
                None => Atom::new(element(symbol), position),
            })
            .collect()
    }

    const H2O: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];

    /// Reference values from `reference_scripts/nuclear_repulsion.py` (PySCF 2.15.1), same
    /// geometries in bohr.
    #[test]
    fn nuclear_repulsion_matches_pyscf() {
        let h2o = Molecule::new(atoms(&H2O), 0, 1).unwrap();
        assert_approx_eq!(h2o.nuclear_repulsion(), 9.189310121326015, 1e-14);

        let mut with_ghosts = atoms(&H2O);
        with_ghosts.extend(atoms(&[("ghost-He", [3.0, 0.5, -0.2]), ("ghost-O", [-2.5, 1.0, 4.0])]));
        let h2o_with_ghosts = Molecule::new(with_ghosts, 0, 1).unwrap();
        assert_approx_eq!(h2o_with_ghosts.nuclear_repulsion(), 9.189310121326015, 1e-14);
        assert_eq!(h2o_with_ghosts.n_electrons(), 10);

        let mixed = atoms(&[
            ("C", [0.1, -0.2, 0.3]),
            ("N", [2.4, 0.7, -1.1]),
            ("Cl", [-3.2, 1.9, 0.8]),
            ("Na", [0.5, 4.1, -2.6]),
            ("I", [-1.7, -3.3, 2.2]),
        ]);
        let mixed = Molecule::new(mixed, 0, 1).unwrap();
        assert_approx_eq!(mixed.nuclear_repulsion(), 485.4190229335855, 1e-14);
    }

    #[test]
    fn nuclear_repulsion_closed_forms() {
        let he = Molecule::new(atoms(&[("He", [0.3, -0.1, 2.0])]), 0, 1).unwrap();
        assert_eq!(he.nuclear_repulsion(), 0.0);

        let heh = Molecule::new(atoms(&[("He", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4632])]), 1, 1).unwrap();
        assert_approx_eq!(heh.nuclear_repulsion(), 2.0 / 1.4632, 1e-15);
    }

    #[test]
    fn nuclear_repulsion_is_invariant_under_translation_and_rotation() {
        let reference = Molecule::new(atoms(&H2O), 0, 1).unwrap().nuclear_repulsion();

        // Rotation by 0.7 rad about z, then a translation.
        let (sin, cos) = 0.7_f64.sin_cos();
        let moved = atoms(&H2O)
            .into_iter()
            .map(|mut atom| {
                let [x, y, z] = atom.position;
                atom.position = [cos * x - sin * y + 1.3, sin * x + cos * y - 0.4, z + 2.1];
                atom
            })
            .collect();
        let moved = Molecule::new(moved, 0, 1).unwrap();
        assert_approx_eq!(moved.nuclear_repulsion(), reference, 1e-14);
    }

    #[test]
    fn electron_counts() {
        let oh_radical = Molecule::new(atoms(&H2O[..2]), 0, 2).unwrap();
        assert_eq!(
            (oh_radical.n_electrons(), oh_radical.n_alpha(), oh_radical.n_beta()),
            (9, 5, 4)
        );

        let o2_triplet = Molecule::new(atoms(&[("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 2.28])]), 0, 3).unwrap();
        assert_eq!(
            (o2_triplet.n_electrons(), o2_triplet.n_alpha(), o2_triplet.n_beta()),
            (16, 9, 7)
        );

        let proton = Molecule::new(atoms(&[("H", [0.0; 3])]), 1, 1).unwrap();
        assert_eq!((proton.n_electrons(), proton.charge()), (0, 1));

        let hydroxide = Molecule::new(atoms(&H2O[..2]), -1, 1).unwrap();
        assert_eq!(hydroxide.n_electrons(), 10);
    }

    #[test]
    fn inconsistent_definitions_are_rejected() {
        assert_eq!(Molecule::new(vec![], 0, 1), Err(MoleculeError::NoAtoms));

        let nan = atoms(&[("H", [0.0, f64::NAN, 0.0])]);
        assert!(matches!(
            Molecule::new(nan, 0, 2),
            Err(MoleculeError::NonFinitePosition { index: 0, .. })
        ));

        let coincident = atoms(&[("O", [0.0; 3]), ("H", [1.0, 0.0, 0.0]), ("H", [1.0, 0.0, 0.0])]);
        assert_eq!(
            Molecule::new(coincident, 0, 1),
            Err(MoleculeError::CoincidentNuclei { first: 1, second: 2 })
        );

        assert_eq!(
            Molecule::new(atoms(&[("H", [0.0; 3])]), 2, 1),
            Err(MoleculeError::ChargeTooLarge {
                charge: 2,
                nuclear_charge: 1
            })
        );
        assert_eq!(Molecule::new(atoms(&H2O), 0, 0), Err(MoleculeError::ZeroMultiplicity));

        // Wrong parity, and more unpaired electrons than electrons.
        let inconsistent = MoleculeError::InconsistentMultiplicity {
            multiplicity: 2,
            n_electrons: 10,
        };
        assert_eq!(Molecule::new(atoms(&H2O), 0, 2), Err(inconsistent.clone()));
        assert_eq!(
            inconsistent.to_string(),
            "multiplicity 2 needs 1 unpaired electrons, impossible with 10 electrons"
        );
        assert_eq!(
            Molecule::new(atoms(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])]), 0, 5),
            Err(MoleculeError::InconsistentMultiplicity {
                multiplicity: 5,
                n_electrons: 2
            })
        );
    }

    #[test]
    fn replaced_core_electrons_belong_to_the_nuclei() {
        let core = |element: Element| if element.symbol() == "I" { 28 } else { 0 };
        let atoms = atoms(&[("H", [0.0; 3]), ("I", [0.0, 0.0, 3.0]), ("ghost-I", [0.0, 4.0, 0.0])]);
        let hi = Molecule::new(atoms, 0, 1).unwrap();
        assert_eq!(hi.n_electrons(), 54);

        let hi = hi.with_core_electrons(core).unwrap();
        assert_eq!(hi.atoms().iter().map(Atom::effective_charge).collect::<Vec<_>>(), [1, 25, 0]);
        assert_eq!((hi.n_electrons(), hi.n_alpha(), hi.n_beta()), (26, 13, 13));
        assert_approx_eq!(hi.nuclear_repulsion(), 25.0 / 3.0, 1e-15);

        assert_eq!(
            hi.clone().with_core_electrons(|_| 1),
            Err(MoleculeError::TooManyCoreElectrons {
                index: 0,
                element: element("H"),
                core_electrons: 1
            })
        );
        // The replaced electrons can't be removed or unpaired.
        let rb = |charge, multiplicity| {
            let atom = Molecule::new(vec![Atom::new(element("Rb"), [0.0; 3])], charge, multiplicity).unwrap();
            atom.with_core_electrons(|_| 28)
        };
        assert_eq!(rb(9, 1).unwrap().n_electrons(), 0);
        assert_eq!(
            rb(10, 2),
            Err(MoleculeError::ChargeTooLarge {
                charge: 10,
                nuclear_charge: 9
            })
        );
        assert_eq!(
            rb(0, 12),
            Err(MoleculeError::InconsistentMultiplicity {
                multiplicity: 12,
                n_electrons: 9
            })
        );
    }

    #[test]
    fn ghost_atoms_may_coincide_with_nuclei() {
        let with_ghost = atoms(&[("H", [0.0; 3]), ("ghost-H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])]);
        let molecule = Molecule::new(with_ghost, 0, 1).unwrap();
        assert_eq!(molecule.atoms().len(), 3);
        assert_eq!(molecule.nuclear_repulsion(), 1.0 / 1.4);
    }
}
