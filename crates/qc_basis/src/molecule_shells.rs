//! The shells of a basis set placed on the atoms of a molecule.

use qc_integral::{
    Shell,
    ShellError,
    ShellKind,
};
use qc_molecule::{
    Element,
    Molecule,
};
use thiserror::Error;

use crate::{
    BasisSet,
    ContractedShell,
    ElementLookupError,
};

/// Error returned by [`BasisSet::molecule_shells`]. Atom indices are 0-based positions in
/// [`Molecule::atoms`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum MoleculeShellsError {
    /// The basis set can't provide shells for the element of an atom.
    #[error("atom {atom}: {error}")]
    Element { atom: usize, error: ElementLookupError },
    /// A shell with `l ≥ 2` is plain `gto`, so it is unknown whether its functions are Cartesian
    /// or spherical, and no kind was set for the whole basis.
    #[error(
        "basis set `{basis}` doesn't say whether the l = {l} functions of {element} are Cartesian or spherical (plain `gto`); set `function_type` in the basis input"
    )]
    UndeclaredKind { basis: String, element: Element, l: usize },
    /// A shell can't be built, e.g. because its primitives cancel to a zero norm.
    #[error("atom {atom} ({element}), l = {l} shell: {error}")]
    Shell {
        atom: usize,
        element: Element,
        l: usize,
        error: ShellError,
    },
}

impl BasisSet {
    /// Returns the shells of the basis set on the atoms of `molecule`, ghost atoms included, in
    /// AO order.
    ///
    /// The AO order is the one of PySCF: atoms in the order of the molecule, and the shells of
    /// each atom sorted by angular momentum, in file order within equal `l`.
    ///
    /// Each shell has the kind its basis data declares (or set by [`BasisSet::set_kind`]). A plain
    /// `gto` s or p shell becomes [`ShellKind::Cartesian`], which for `l ≤ 1` gives the same
    /// functions as [`ShellKind::Spherical`].
    ///
    /// # Errors
    ///
    /// Returns a [`MoleculeShellsError`] if the basis set has no usable data for an element of
    /// the molecule (missing, effective core potential or Slater-type functions), a `gto` shell
    /// with `l ≥ 2` has no declared kind, or a shell can't be built (see [`ShellError`]).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use std::path::Path;
    ///
    /// use qc_basis::BasisSet;
    /// use qc_molecule::{
    ///     Atom,
    ///     Element,
    ///     Molecule,
    /// };
    ///
    /// let basis = BasisSet::read_bse_json(Path::new("cc-pvdz.json"))?;
    /// let h = Element::from_symbol("H").unwrap();
    /// let h2 = Molecule::new(
    ///     vec![Atom::new(h, [0.0; 3]), Atom::new(h, [0.0, 0.0, 1.4])],
    ///     0,
    ///     1,
    /// )?;
    /// let shells = basis.molecule_shells(&h2)?;
    /// assert_eq!(
    ///     shells
    ///         .iter()
    ///         .map(|shell| shell.n_functions())
    ///         .sum::<usize>(),
    ///     10
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn molecule_shells(&self, molecule: &Molecule) -> Result<Vec<Shell>, MoleculeShellsError> {
        let mut shells = Vec::new();
        for (index, atom) in molecule.atoms().iter().enumerate() {
            let element = atom.element;
            let element_shells = self
                .shells(element)
                .map_err(|error| MoleculeShellsError::Element { atom: index, error })?;
            let mut sorted: Vec<&ContractedShell> = element_shells.iter().collect();
            // Stable, so file order is kept within equal `l`.
            sorted.sort_by_key(|shell| shell.l());

            for contracted in sorted {
                let l = contracted.l();
                let kind = match (contracted.kind(), l) {
                    (Some(kind), _) => kind,
                    (None, 0 | 1) => ShellKind::Cartesian,
                    (None, _) => {
                        return Err(MoleculeShellsError::UndeclaredKind {
                            basis: self.name().to_owned(),
                            element,
                            l,
                        });
                    }
                };
                let shell = Shell::new(
                    atom.position,
                    l,
                    kind,
                    contracted.exponents().to_vec(),
                    contracted.coefficients().to_vec(),
                )
                .map_err(|error| MoleculeShellsError::Shell {
                    atom: index,
                    element,
                    l,
                    error,
                })?;
                shells.push(shell);
            }
        }
        Ok(shells)
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use std::path::Path;

    use qc_integral::overlap;
    use qc_molecule::Atom;
    use qc_utils::assert_approx_eq;
    use serde_json::json;

    use super::reference_values::{
        CARTESIAN_OVERLAP,
        CARTESIAN_SHELLS,
        H2O_ATOMS,
        SPHERICAL_OVERLAP,
        SPHERICAL_SHELLS,
    };
    use super::*;
    use crate::input::BasisInput;

    const STO_3G: &str = include_str!("../test_data/sto-3g_h_o.json");
    const CC_PVDZ: &str = include_str!("../test_data/cc-pvdz_h_o.json");
    const DEF2_SVP: &str = include_str!("../test_data/def2-svp_h_i.json");

    /// Absolute tolerance for overlap matrices against PySCF. Elements are at most 1 in size, but
    /// small off-diagonal ones come from sums with cancellation, as in the `qc_integral` tests.
    const MATRIX_TOLERANCE: f64 = 1e-13;

    fn element(symbol: &str) -> Element {
        Element::from_symbol(symbol).unwrap()
    }

    fn h2o() -> Molecule {
        let atoms = H2O_ATOMS
            .iter()
            .map(|&(symbol, position)| Atom::new(element(symbol), position))
            .collect();
        Molecule::new(atoms, 0, 1).unwrap()
    }

    /// Returns `(atom, l)` of each shell, identifying the atom by its position.
    fn shell_atoms(shells: &[Shell], molecule: &Molecule) -> Vec<(usize, usize)> {
        let atom_index = |shell: &Shell| {
            molecule
                .atoms()
                .iter()
                .position(|atom| atom.position == shell.center())
                .unwrap()
        };
        shells.iter().map(|shell| (atom_index(shell), shell.l())).collect()
    }

    /// Asserts that the overlap matrix of `shells` matches a row-major reference elementwise.
    fn assert_overlap(shells: &[Shell], reference: &[f64]) {
        let s = overlap(shells);
        let n = s.nrows();
        assert_eq!(n * n, reference.len());
        for i in 0..n {
            for j in 0..n {
                // A zero reference makes the macro compare absolutely.
                assert_approx_eq!(s[(i, j)] - reference[i * n + j], 0.0, MATRIX_TOLERANCE, "({i}, {j})");
            }
        }
    }

    #[test]
    fn test_h2o_cc_pvdz_matches_pyscf() {
        let molecule = h2o();
        let mut basis = BasisSet::from_bse_json(CC_PVDZ).unwrap();

        // The file declares d spherical and leaves s and p plain `gto`.
        let shells = basis.molecule_shells(&molecule).unwrap();
        assert_eq!(shell_atoms(&shells, &molecule), SPHERICAL_SHELLS);
        assert_eq!(shells.iter().map(Shell::n_functions).sum::<usize>(), 24);
        assert_overlap(&shells, SPHERICAL_OVERLAP);
        let s = overlap(&shells);
        for i in 0..s.nrows() {
            assert_approx_eq!(s[(i, i)], 1.0, MATRIX_TOLERANCE);
        }

        basis.set_kind(ShellKind::Cartesian);
        let shells = basis.molecule_shells(&molecule).unwrap();
        assert_eq!(shell_atoms(&shells, &molecule), CARTESIAN_SHELLS);
        assert!(shells.iter().all(|shell| shell.kind() == ShellKind::Cartesian));
        assert_eq!(shells.iter().map(Shell::n_functions).sum::<usize>(), 25);
        assert_overlap(&shells, CARTESIAN_OVERLAP);
    }

    #[test]
    fn test_atom_order_and_ghost_atoms() {
        // STO-3G O has the shells 1s, 2s, 2p (fused sp split); a ghost atom gets its shells too.
        let basis = BasisSet::from_bse_json(STO_3G).unwrap();
        let atoms = vec![
            Atom::new(element("H"), [0.0, 0.0, 0.0]),
            Atom::ghost(element("O"), [0.0, 0.0, 2.0]),
            Atom::new(element("H"), [0.0, 0.0, 4.0]),
        ];
        let molecule = Molecule::new(atoms, 0, 1).unwrap();
        let shells = basis.molecule_shells(&molecule).unwrap();
        assert_eq!(shell_atoms(&shells, &molecule), [(0, 0), (1, 0), (1, 0), (1, 1), (2, 0)]);
        assert!(shells.iter().all(|shell| shell.kind() == ShellKind::Cartesian));
    }

    #[test]
    fn test_shells_sorted_by_l_in_file_order() {
        let input: BasisInput = serde_json::from_value(json!({ "elements": { "He": { "electron_shells": [
            { "function_type": "gto_spherical", "angular_momentum": [2], "exponents": [0.8], "coefficients": [[1]] },
            { "function_type": "gto", "angular_momentum": [0], "exponents": [3.0, 1.0], "coefficients": [[0.5, 0.5], [0, 1]] },
            { "function_type": "gto", "angular_momentum": [1], "exponents": [0.9], "coefficients": [[1]] },
            { "function_type": "gto", "angular_momentum": [0], "exponents": [0.2], "coefficients": [[1]] },
        ] } } }))
        .unwrap();
        let basis = input.to_basis_set(Path::new("")).unwrap();
        let molecule = Molecule::new(vec![Atom::new(element("He"), [0.0; 3])], 0, 1).unwrap();
        let shells = basis.molecule_shells(&molecule).unwrap();

        let layout: Vec<_> = shells.iter().map(|s| (s.l(), s.exponents().to_vec())).collect();
        assert_eq!(
            layout,
            [
                (0, vec![3.0, 1.0]),
                (0, vec![1.0]),
                (0, vec![0.2]),
                (1, vec![0.9]),
                (2, vec![0.8])
            ]
        );
        assert_eq!(shells[4].kind(), ShellKind::Spherical);
    }

    #[test]
    fn test_errors() {
        let one_atom = |symbol: &str| Molecule::new(vec![Atom::new(element(symbol), [0.0; 3])], 0, 2).unwrap();
        let inline = |shell: serde_json::Value| -> BasisSet {
            let input: BasisInput =
                serde_json::from_value(json!({ "elements": { "H": { "electron_shells": [shell] } } })).unwrap();
            input.to_basis_set(Path::new("")).unwrap()
        };

        let def2_svp = BasisSet::from_bse_json(DEF2_SVP).unwrap();
        let molecule = Molecule::new(
            vec![Atom::new(element("H"), [0.0; 3]), Atom::new(element("I"), [0.0, 0.0, 3.0])],
            0,
            1,
        )
        .unwrap();
        assert_eq!(
            def2_svp.molecule_shells(&molecule),
            Err(MoleculeShellsError::Element {
                atom: 1,
                error: ElementLookupError::EffectiveCorePotential {
                    basis: "def2-SVP".into(),
                    element: element("I")
                },
            })
        );
        assert!(matches!(
            def2_svp.molecule_shells(&one_atom("Li")),
            Err(MoleculeShellsError::Element {
                atom: 0,
                error: ElementLookupError::Missing { .. }
            })
        ));

        let mut gto_d =
            inline(json!({ "function_type": "gto", "angular_momentum": [2], "exponents": [0.8], "coefficients": [[1]] }));
        let error = gto_d.molecule_shells(&one_atom("H")).unwrap_err();
        assert_eq!(
            error,
            MoleculeShellsError::UndeclaredKind {
                basis: "inline".into(),
                element: element("H"),
                l: 2
            }
        );
        assert!(error.to_string().contains("set `function_type`"), "{error}");
        gto_d.set_kind(ShellKind::Spherical);
        assert_eq!(gto_d.molecule_shells(&one_atom("H")).unwrap()[0].n_functions(), 5);

        // Equal exponents with opposite coefficients cancel.
        let cancelling = inline(
            json!({ "function_type": "gto", "angular_momentum": [0], "exponents": [1.0, 1.0], "coefficients": [[1, -1]] }),
        );
        assert_eq!(
            cancelling.molecule_shells(&one_atom("H")),
            Err(MoleculeShellsError::Shell {
                atom: 0,
                element: element("H"),
                l: 0,
                error: ShellError::ZeroNorm
            })
        );
    }
}
