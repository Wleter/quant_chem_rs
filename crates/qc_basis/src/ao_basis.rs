//! The shells of a basis set placed on the atoms of a molecule.

use qc_molecule::{
    Element,
    Molecule,
};
use qc_shell::{
    AoBasis,
    Shell,
    ShellError,
    ShellKind,
};
use thiserror::Error;

use crate::{
    BasisSet,
    ContractedShell,
    ElementLookupError,
};

/// Error returned by [`BasisSet::ao_basis`]. Atom indices are 0-based positions in
/// [`Molecule::atoms`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum AoBasisError {
    /// The basis set can't provide shells for the element of an atom.
    #[error("atom {atom}: {error}")]
    Element { atom: usize, error: ElementLookupError },
    /// The shells of an atom are made for an effective core potential that replaces another number
    /// of electrons than the molecule has replaced, see
    /// [`Molecule::with_core_electrons`].
    #[error(
        "atom {atom}: the functions of basis set `{basis}` for {element} need an effective core potential for {expected} electrons, but {found} electrons of the atom are replaced"
    )]
    CoreElectrons {
        atom: usize,
        basis: String,
        element: Element,
        expected: u32,
        found: u32,
    },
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
    /// Returns the basis formed by the shells of the basis set on the atoms of `molecule`, ghost
    /// atoms included.
    ///
    /// The shells are in the order of PySCF: atoms in the order of the molecule, and the shells of
    /// each atom sorted by angular momentum, in file order within equal `l`.
    ///
    /// Each shell has the kind its basis data declares (or set by [`BasisSet::set_kind`]). A plain
    /// `gto` s or p shell becomes [`ShellKind::Cartesian`], which for `l ≤ 1` gives the same
    /// functions as [`ShellKind::Spherical`].
    ///
    /// If the basis set has an effective core potential for an atom, the molecule must have
    /// replaced as many electrons. The opposite is not checked: auxiliary basis sets have no
    /// potentials.
    ///
    /// # Errors
    ///
    /// Returns a [`AoBasisError`] if the basis set has no usable data for an element of
    /// the molecule (missing or Slater-type functions), the replaced electrons of an atom don't
    /// fit its shells, a `gto` shell with `l ≥ 2` has no declared kind, or a shell can't be built
    /// (see [`ShellError`]).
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
    /// assert_eq!(basis.ao_basis(&h2)?.n_functions(), 10);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ao_basis(&self, molecule: &Molecule) -> Result<AoBasis, AoBasisError> {
        let mut shells = Vec::new();
        for (index, atom) in molecule.atoms().iter().enumerate() {
            let element = atom.element;
            let element_shells = self
                .shells(element)
                .map_err(|error| AoBasisError::Element { atom: index, error })?;
            let expected = self.core_electrons(element);
            if !atom.ghost && self.core_potential(element).is_some() && atom.core_electrons != expected {
                return Err(AoBasisError::CoreElectrons {
                    atom: index,
                    basis: self.name().to_owned(),
                    element,
                    expected,
                    found: atom.core_electrons,
                });
            }
            let mut sorted: Vec<&ContractedShell> = element_shells.iter().collect();
            // Stable, so file order is kept within equal `l`.
            sorted.sort_by_key(|shell| shell.l());

            for contracted in sorted {
                let l = contracted.l();
                let kind = match (contracted.kind(), l) {
                    (Some(kind), _) => kind,
                    (None, 0 | 1) => ShellKind::Cartesian,
                    (None, _) => {
                        return Err(AoBasisError::UndeclaredKind {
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
                .map_err(|error| AoBasisError::Shell {
                    atom: index,
                    element,
                    l,
                    error,
                })?;
                shells.push(shell);
            }
        }
        Ok(AoBasis::new(shells))
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use std::path::Path;

    use qc_molecule::Atom;
    use qc_operator::{
        OperatorMatrix,
        overlap,
    };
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
    use crate::test_utils::{
        CC_PVDZ,
        STO_3G,
        molecule,
    };

    const DEF2_SVP: &str = include_str!("../test_data/def2-svp_h_i.json");

    /// Absolute tolerance for overlap matrices against PySCF. Elements are at most 1 in size, but
    /// small off-diagonal ones come from sums with cancellation.
    const MATRIX_TOLERANCE: f64 = 1e-13;

    fn element(symbol: &str) -> Element {
        Element::from_symbol(symbol).unwrap()
    }

    fn h2o() -> Molecule {
        molecule(H2O_ATOMS, 0, 1)
    }

    /// Returns `(atom, l)` of each shell. Every atom has shells, so the centres are the atoms.
    fn shell_atoms(ao_basis: &AoBasis, molecule: &Molecule) -> Vec<(usize, usize)> {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        assert_eq!(ao_basis.centers(), positions);
        let shells = ao_basis.shells().iter().enumerate();
        shells
            .map(|(index, shell)| (ao_basis.center_index(index), shell.l()))
            .collect()
    }

    fn is_cartesian(ao_basis: &AoBasis) -> bool {
        let mut shells = ao_basis.shells().iter();
        shells.all(|shell| shell.kind() == ShellKind::Cartesian)
    }

    /// Asserts that the overlap matrix of `ao_basis` matches a row-major reference elementwise.
    fn assert_overlap(ao_basis: &AoBasis, reference: &[f64]) {
        let s = ao_basis.matrix(&overlap());
        let n = s.nrows();
        assert_eq!(n * n, reference.len());
        for i in 0..n {
            for j in 0..n {
                assert_approx_eq!(abs => s[(i, j)], reference[i * n + j], MATRIX_TOLERANCE, "({i}, {j})");
            }
        }
    }

    #[test]
    fn test_h2o_cc_pvdz_matches_pyscf() {
        let molecule = h2o();
        let mut basis = BasisSet::from_bse_json(CC_PVDZ).unwrap();

        // The file declares d spherical and leaves s and p plain `gto`.
        let ao_basis = basis.ao_basis(&molecule).unwrap();
        assert_eq!(shell_atoms(&ao_basis, &molecule), SPHERICAL_SHELLS);
        assert_eq!(ao_basis.n_functions(), 24);
        assert_overlap(&ao_basis, SPHERICAL_OVERLAP);
        let s = ao_basis.matrix(&overlap());
        for i in 0..s.nrows() {
            assert_approx_eq!(s[(i, i)], 1.0, MATRIX_TOLERANCE);
        }

        basis.set_kind(ShellKind::Cartesian);
        let ao_basis = basis.ao_basis(&molecule).unwrap();
        assert_eq!(shell_atoms(&ao_basis, &molecule), CARTESIAN_SHELLS);
        assert!(is_cartesian(&ao_basis));
        assert_eq!(ao_basis.n_functions(), 25);
        assert_overlap(&ao_basis, CARTESIAN_OVERLAP);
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
        let ao_basis = basis.ao_basis(&molecule).unwrap();
        assert_eq!(shell_atoms(&ao_basis, &molecule), [(0, 0), (1, 0), (1, 0), (1, 1), (2, 0)]);
        assert!(is_cartesian(&ao_basis));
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
        let ao_basis = basis.ao_basis(&molecule).unwrap();
        let shells = ao_basis.shells();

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
            def2_svp.ao_basis(&molecule),
            Err(AoBasisError::CoreElectrons {
                atom: 1,
                basis: "def2-SVP".into(),
                element: element("I"),
                expected: 28,
                found: 0
            })
        );
        let n_functions = |molecule: &Molecule| def2_svp.ao_basis(molecule).unwrap().n_functions();
        let with_core = molecule.with_core_electrons(|e| def2_svp.core_electrons(e)).unwrap();
        assert_eq!(n_functions(&with_core), 31);
        // The auxiliary basis has no potentials of its own; a ghost atom has no electrons.
        assert!(def2_svp.autoaux().ao_basis(&with_core).is_ok());
        let ghost = Atom::ghost(element("I"), [0.0, 0.0, 3.0]);
        assert_eq!(
            n_functions(&Molecule::new(vec![Atom::new(element("H"), [0.0; 3]), ghost], 0, 2).unwrap()),
            31
        );
        assert!(matches!(
            def2_svp.ao_basis(&one_atom("Li")),
            Err(AoBasisError::Element {
                atom: 0,
                error: ElementLookupError::Missing { .. }
            })
        ));

        let mut gto_d =
            inline(json!({ "function_type": "gto", "angular_momentum": [2], "exponents": [0.8], "coefficients": [[1]] }));
        let error = gto_d.ao_basis(&one_atom("H")).unwrap_err();
        assert_eq!(
            error,
            AoBasisError::UndeclaredKind {
                basis: "inline".into(),
                element: element("H"),
                l: 2
            }
        );
        assert!(error.to_string().contains("set `function_type`"), "{error}");
        gto_d.set_kind(ShellKind::Spherical);
        assert_eq!(gto_d.ao_basis(&one_atom("H")).unwrap().n_functions(), 5);

        // Equal exponents with opposite coefficients cancel.
        let cancelling = inline(
            json!({ "function_type": "gto", "angular_momentum": [0], "exponents": [1.0, 1.0], "coefficients": [[1, -1]] }),
        );
        assert_eq!(
            cancelling.ao_basis(&one_atom("H")),
            Err(AoBasisError::Shell {
                atom: 0,
                element: element("H"),
                l: 0,
                error: ShellError::ZeroNorm
            })
        );
    }
}
