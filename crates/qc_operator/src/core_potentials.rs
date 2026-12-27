//! The effective core potentials of a molecule.

use qc_core_potential::{
    CorePotential,
    UnsupportedLocalPower,
};
use qc_matrix::Matrix;
use qc_molecule::{
    Element,
    Molecule,
};
use qc_shell::AoBasis;

use crate::Operator;

/// The sum of the effective core potentials of the atoms of a molecule, in Eₕ.
///
/// It doesn't include the attraction to the nuclei and their cores, which is
/// [`Potential::nuclei`](crate::Potential::nuclei). The default has no potentials.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CorePotentials {
    /// The potentials and the positions of their atoms in bohr, in the order of the atoms.
    atoms: Vec<([f64; 3], CorePotential)>,
}

impl CorePotentials {
    /// Creates the operator with `potential(element)` at every atom of `molecule` that is not a
    /// ghost, usually the potentials of the basis set.
    ///
    /// # Errors
    ///
    /// Returns [`UnsupportedLocalPower`] if there are no integrals for the local part of a
    /// potential.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_core_potential::{
    ///     CorePotential,
    ///     RadialTerm,
    /// };
    /// use qc_molecule::{
    ///     Atom,
    ///     Element,
    ///     Molecule,
    /// };
    /// use qc_operator::CorePotentials;
    ///
    /// let [li, h] = ["Li", "H"].map(|symbol| Element::from_symbol(symbol).unwrap());
    /// let term = RadialTerm {
    ///     coefficient: 5.0,
    ///     power: 0,
    ///     exponent: 1.2,
    /// };
    /// let core = CorePotential::new(2, vec![], vec![vec![term]]);
    ///
    /// let atoms = vec![Atom::new(li, [0.0; 3]), Atom::new(h, [0.0, 0.0, 3.0])];
    /// let molecule = Molecule::new(atoms, 0, 1)?
    ///     .with_core_electrons(|element| if element == li { 2 } else { 0 })?;
    /// let potentials = CorePotentials::new(&molecule, |element| (element == li).then_some(&core))?;
    /// assert!(potentials.fit(&molecule));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new<'a>(
        molecule: &Molecule,
        potential: impl Fn(Element) -> Option<&'a CorePotential>,
    ) -> Result<Self, UnsupportedLocalPower> {
        let atoms = molecule.atoms().iter().filter(|atom| !atom.ghost);
        let atoms = atoms
            .filter_map(|atom| Some((atom.position, potential(atom.element)?)))
            .map(|(position, potential)| {
                potential.check_local_powers()?;
                Ok((position, potential.clone()))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { atoms })
    }

    /// Returns the potentials at `position` alone, given in bohr exactly as in the molecule.
    pub fn at(&self, position: [f64; 3]) -> Self {
        let atoms = self.atoms.iter().filter(|(center, _)| *center == position);
        Self {
            atoms: atoms.cloned().collect(),
        }
    }

    /// Returns whether there are no potentials.
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Returns whether the potentials replace exactly the electrons that `molecule` counts as
    /// replaced ([`Atom::core_electrons`](qc_molecule::Atom::core_electrons)), at the same
    /// positions.
    pub fn fit(&self, molecule: &Molecule) -> bool {
        let potentials = self
            .atoms
            .iter()
            .map(|(position, potential)| (*position, potential.core_electrons()));
        let atoms = molecule.atoms().iter().filter(|atom| !atom.ghost);
        let atoms = atoms.map(|atom| (atom.position, atom.core_electrons));
        let replaced = |&(_, core_electrons): &([f64; 3], u32)| core_electrons > 0;
        potentials.filter(replaced).eq(atoms.filter(replaced))
    }
}

impl Operator for CorePotentials {
    fn matrix_over(&self, basis: &AoBasis) -> Matrix {
        let mut matrix = Matrix::zeros(basis.n_functions(), basis.n_functions());
        for (position, potential) in &self.atoms {
            let local = potential
                .local_matrix(*position, basis)
                .expect("the powers were checked when the operator was created");
            matrix.add_scaled(1.0, &local);
            matrix.add_scaled(1.0, &potential.semilocal_matrix(*position, basis));
        }
        matrix
    }
}

#[cfg(test)]
mod tests {
    use qc_core_potential::RadialTerm;
    use qc_molecule::Atom;
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::OperatorMatrix;

    const POSITIONS: [[f64; 3]; 3] = [[0.0; 3], [0.0, 0.5, 2.0], [1.0, 0.0, -1.5]];

    fn element(symbol: &str) -> Element {
        Element::from_symbol(symbol).unwrap()
    }

    fn potential(local_power: i32) -> CorePotential {
        let term = |coefficient, power, exponent| RadialTerm {
            coefficient,
            power,
            exponent,
        };
        CorePotential::new(2, vec![term(-1.5, local_power, 0.9)], vec![vec![term(4.0, 0, 1.3)]])
    }

    /// Li, H and a ghost of Li, with two replaced electrons.
    fn molecule() -> Molecule {
        let li = element("Li");
        let atoms = vec![
            Atom::new(li, POSITIONS[0]),
            Atom::new(element("H"), POSITIONS[1]),
            Atom::ghost(li, POSITIONS[2]),
        ];
        let molecule = Molecule::new(atoms, 0, 1).unwrap();
        molecule.with_core_electrons(|e| if e == li { 2 } else { 0 }).unwrap()
    }

    fn basis() -> AoBasis {
        POSITIONS
            .iter()
            .enumerate()
            .map(|(l, &center)| Shell::new(center, l, ShellKind::Spherical, vec![0.7], vec![1.0]).unwrap())
            .collect()
    }

    #[test]
    fn test_sum_over_atoms_without_ghosts() {
        let core = potential(0);
        let basis = basis();
        let part = |center| core.local_matrix(center, &basis).unwrap() + core.semilocal_matrix(center, &basis);

        let only_li = CorePotentials::new(&molecule(), |e| (e == element("Li")).then_some(&core)).unwrap();
        assert_approx_eq!(abs mat => basis.matrix(&only_li), part(POSITIONS[0]), 1e-15);
        let both = CorePotentials::new(&molecule(), |_| Some(&core)).unwrap();
        let expected = part(POSITIONS[0]) + part(POSITIONS[1]);
        assert_approx_eq!(abs mat => basis.matrix(&both), expected, 1e-15);

        let none = CorePotentials::default();
        assert!(none.is_empty() && !both.is_empty());
        assert_eq!(basis.matrix(&none).max_abs(), 0.0);
    }

    #[test]
    fn test_fit() {
        let core = potential(0);
        let molecule = molecule();
        let only_li = CorePotentials::new(&molecule, |e| (e == element("Li")).then_some(&core)).unwrap();
        assert!(only_li.fit(&molecule));
        assert!(!CorePotentials::default().fit(&molecule), "no potential for Li");
        assert!(
            !CorePotentials::new(&molecule, |_| Some(&core)).unwrap().fit(&molecule),
            "one for H"
        );

        let all_electrons = molecule.clone().with_core_electrons(|_| 0).unwrap();
        assert!(!only_li.fit(&all_electrons));
        assert!(CorePotentials::default().fit(&all_electrons));

        let moved = molecule.atoms().iter().cloned().map(|mut atom| {
            atom.position[0] += 0.1;
            atom
        });
        assert!(
            !only_li.fit(&Molecule::new(moved.collect(), 0, 1).unwrap()),
            "other positions"
        );
    }

    #[test]
    fn test_unsupported_local_part() {
        let core = potential(1);
        let error = CorePotentials::new(&molecule(), |_| Some(&core)).unwrap_err();
        assert_eq!(error, UnsupportedLocalPower { power: 1 });
    }
}
