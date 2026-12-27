//! A description of the molecule in its basis, shown before a calculation and recorded with it.

use std::collections::BTreeMap;
use std::fmt::Write;

use qc_basis::ContractedShell;
use qc_matrix::EigenError;
use qc_molecule::Element;
use qc_operator::{
    OperatorMatrix,
    overlap,
};
use qc_scf::Orthogonalization;
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::SymmetryAdaptedBasis;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};

use crate::ResolvedInput;

/// The size and symmetry of a calculation: basis set, basis functions, electrons and orbitals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SystemSummary {
    /// The name of the basis set (`inline` without a file).
    pub basis: String,
    /// The version of the basis set in the Basis Set Exchange, empty without a file.
    pub basis_version: String,
    /// Whether the shells with `l ≥ 2` are spherical or Cartesian; absent without such shells,
    /// since s and p shells are the same in both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "FunctionTypeSummary")]
    pub function_type: Option<FunctionTypeSummary>,
    /// The shells of each element of the molecule, by atomic number.
    pub elements: Vec<ElementSummary>,
    /// The basis functions on each atom, in the order of the molecule.
    pub atoms: Vec<AtomSummary>,
    /// The number of basis functions.
    pub n_functions: usize,
    /// The number of spin-up electrons, without those replaced by effective core potentials.
    pub n_alpha: usize,
    /// The number of spin-down electrons, without those replaced by effective core potentials.
    pub n_beta: usize,
    /// The point group used: `D∞h`, `C∞v`, `Cs` or `C1`.
    pub point_group: String,
    /// The basis functions and orbitals of each symmetry block.
    pub blocks: Vec<BlockSummary>,
    /// The number of orbitals: basis functions less those dropped as linearly dependent.
    pub n_orbitals: usize,
}

/// The kind of the shells with `l ≥ 2` in a [`SystemSummary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FunctionTypeSummary {
    /// All are spherical.
    Spherical,
    /// All are Cartesian.
    Cartesian,
    /// Some are spherical, some Cartesian.
    Mixed,
}

/// The shells of one element in a [`SystemSummary`], in the usual notation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ElementSummary {
    /// The element.
    pub element: Element,
    /// The distinct primitive exponents per angular momentum, such as `9s4p1d`.
    pub primitives: String,
    /// The contracted shells per angular momentum, such as `3s2p1d`.
    pub contracted: String,
    /// The number of core electrons that the effective core potential of the basis set replaces on
    /// every atom of the element that isn't a ghost; absent without a potential.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub core_electrons: u32,
}

fn is_zero(number: &u32) -> bool {
    *number == 0
}

/// The basis functions on one atom in a [`SystemSummary`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AtomSummary {
    /// The element.
    pub element: Element,
    /// Whether the atom is a ghost (basis functions without nucleus or electrons).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ghost: bool,
    /// The number of basis functions on the atom.
    pub n_functions: usize,
}

/// One symmetry block in a [`SystemSummary`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BlockSummary {
    /// The symmetry label, such as `σg`, `πux` or `a′`.
    pub symmetry: String,
    /// The number of symmetry-adapted basis functions.
    pub n_functions: usize,
    /// The number of orbitals left after dropping linear dependencies.
    pub n_orbitals: usize,
}

impl ResolvedInput {
    /// Describes the molecule in its basis: the basis set per element and per atom, the electrons
    /// and the functions and orbitals of each symmetry block.
    ///
    /// Finding the orbitals left after dropping linear dependencies needs the overlap matrix,
    /// which is computed and diagonalised per block here, with the method's overlap threshold.
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if the overlap matrix cannot be diagonalised.
    pub fn summary(&self) -> Result<SystemSummary, EigenError> {
        let basis = self.ao_basis();
        let adapted = SymmetryAdaptedBasis::new(self.symmetry(), basis);
        let orthogonalization =
            Orthogonalization::new(&basis.matrix(&overlap()), &adapted, self.method().overlap_threshold())?;
        let orbitals_per_block: BTreeMap<_, _> = orthogonalization
            .blocks()
            .iter()
            .map(|block| (block.label(), block.functions().len()))
            .collect();
        let blocks = adapted
            .blocks()
            .iter()
            .map(|block| BlockSummary {
                symmetry: block.label().to_string(),
                n_functions: block.functions().len(),
                n_orbitals: orbitals_per_block.get(&block.label()).copied().unwrap_or(0),
            })
            .collect();

        let molecule = self.molecule();
        let basis_set = self.basis_set();
        let mut elements: Vec<Element> = molecule.atoms().iter().map(|atom| atom.element).collect();
        elements.sort_unstable();
        elements.dedup();
        let elements = elements
            .into_iter()
            .map(|element| {
                let shells = basis_set
                    .shells(element)
                    .expect("the AO basis was built, so the basis set has every element");
                element_summary(element, shells, basis_set.core_electrons(element))
            })
            .collect();

        Ok(SystemSummary {
            basis: basis_set.name().to_owned(),
            basis_version: basis_set.version().to_owned(),
            function_type: function_type(basis),
            elements,
            atoms: atom_summaries(self),
            n_functions: basis.n_functions(),
            n_alpha: molecule.n_alpha() as usize,
            n_beta: molecule.n_beta() as usize,
            point_group: self.symmetry().point_group().to_owned(),
            blocks,
            n_orbitals: orthogonalization.n_orbitals(),
        })
    }
}

/// Returns the kind of the shells with `l ≥ 2`, or `None` if there are none.
fn function_type(basis: &AoBasis) -> Option<FunctionTypeSummary> {
    let mut kinds = basis.shells().iter().filter(|shell| shell.l() >= 2).map(|shell| shell.kind());
    let first = kinds.next()?;
    Some(match (first, kinds.all(|kind| kind == first)) {
        (_, false) => FunctionTypeSummary::Mixed,
        (ShellKind::Spherical, true) => FunctionTypeSummary::Spherical,
        (ShellKind::Cartesian, true) => FunctionTypeSummary::Cartesian,
    })
}

/// Returns the number of basis functions on each atom.
///
/// `BasisSet::ao_basis` places all shells of an atom's element on it, atom by atom, so the shells
/// of the AO basis are taken in groups of that size.
fn atom_summaries(resolved: &ResolvedInput) -> Vec<AtomSummary> {
    let mut shells = resolved.ao_basis().shells().iter();
    resolved
        .molecule()
        .atoms()
        .iter()
        .map(|atom| {
            let n_shells = resolved
                .basis_set()
                .shells(atom.element)
                .expect("the AO basis was built, so the basis set has every element")
                .len();
            AtomSummary {
                element: atom.element,
                ghost: atom.ghost,
                n_functions: shells.by_ref().take(n_shells).map(|shell| shell.n_functions()).sum(),
            }
        })
        .collect()
}

/// Returns the primitives and contracted shells of an element per angular momentum.
///
/// Primitives are counted once per distinct exponent of an angular momentum, so that a general
/// contraction, whose contracted functions share their primitives, counts each primitive once.
fn element_summary(element: Element, shells: &[ContractedShell], core_electrons: u32) -> ElementSummary {
    // Exponents compared by their bits: equal values from one file are bit-identical.
    let mut exponents: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
    let mut contracted: BTreeMap<usize, usize> = BTreeMap::new();
    for shell in shells {
        exponents
            .entry(shell.l())
            .or_default()
            .extend(shell.exponents().iter().map(|x| x.to_bits()));
        *contracted.entry(shell.l()).or_default() += 1;
    }
    let primitives = exponents.into_iter().map(|(l, mut bits)| {
        bits.sort_unstable();
        bits.dedup();
        (l, bits.len())
    });
    ElementSummary {
        element,
        primitives: shell_counts(primitives),
        contracted: shell_counts(contracted),
        core_electrons,
    }
}

/// Writes counts per angular momentum as `3s2p1d`.
fn shell_counts(counts: impl IntoIterator<Item = (usize, usize)>) -> String {
    let mut text = String::new();
    for (l, count) in counts {
        write!(text, "{count}{}", l_letter(l)).expect("writing to a String doesn't fail");
    }
    text
}

/// Returns the spectroscopic letter of angular momentum `l` (`s, p, d, f, g, h, i, k, …`, without
/// `j`), or `[l]` beyond the letters.
fn l_letter(l: usize) -> String {
    const LETTERS: &[u8] = b"spdfghiklmnoqrtuvwxyz";
    match LETTERS.get(l) {
        Some(&letter) => char::from(letter).to_string(),
        None => format!("[{l}]"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::tests::{
        crates_dir,
        parse,
        resolve_single_point,
        water_input,
    };

    fn summarise(json5_text: &str) -> SystemSummary {
        resolve_single_point(parse(json5_text).unwrap(), &crates_dir())
            .unwrap()
            .summary()
            .unwrap()
    }

    fn element(symbol: &str) -> Element {
        Element::from_symbol(symbol).unwrap()
    }

    fn block(symmetry: &str, n_functions: usize, n_orbitals: usize) -> BlockSummary {
        BlockSummary {
            symmetry: symmetry.to_owned(),
            n_functions,
            n_orbitals,
        }
    }

    #[test]
    fn test_water_cc_pvdz() {
        let summary = summarise(&water_input(""));
        let atom = |symbol, n_functions| AtomSummary {
            element: element(symbol),
            ghost: false,
            n_functions,
        };
        let shells = |symbol, primitives: &str, contracted: &str| ElementSummary {
            element: element(symbol),
            primitives: primitives.to_owned(),
            contracted: contracted.to_owned(),
            core_electrons: 0,
        };
        // The molecule lies in the yz plane. Odd under x → −x (a″) are p_x and d_xy, d_xz on O
        // and p_x on each H: 6 of 24 functions.
        assert_eq!(
            summary,
            SystemSummary {
                basis: "cc-pVDZ".to_owned(),
                basis_version: "1".to_owned(),
                function_type: Some(FunctionTypeSummary::Spherical),
                elements: vec![shells("H", "4s1p", "2s1p"), shells("O", "9s4p1d", "3s2p1d")],
                atoms: vec![atom("O", 14), atom("H", 5), atom("H", 5)],
                n_functions: 24,
                n_alpha: 5,
                n_beta: 5,
                point_group: "Cs".to_owned(),
                blocks: vec![block("a′", 18, 18), block("a″", 6, 6)],
                n_orbitals: 24,
            }
        );

        let cartesian = summarise(
            &water_input("symmetry: 'none'").replace("cc-pvdz_h_o.json'", "cc-pvdz_h_o.json', function_type: 'cartesian'"),
        );
        assert_eq!(cartesian.function_type, Some(FunctionTypeSummary::Cartesian));
        assert_eq!(cartesian.n_functions, 25);
        assert_eq!(cartesian.point_group, "C1");
        assert_eq!(cartesian.blocks, [block("a", 25, 25)]);
    }

    #[test]
    fn test_linear_dependence_and_ghosts() {
        // H2 with a ghost H at its centre; every H has the same s shell twice, so each pair of
        // equal functions loses one: σg has the symmetric combinations of the two H atoms and the
        // ghost's functions (4 → 2), σu the antisymmetric ones (2 → 1).
        let s_shell = "{ function_type: 'gto', angular_momentum: [0], exponents: [0.8, 0.2], coefficients: [[0.5, 0.6]] }";
        let summary = summarise(&format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1, unit: 'bohr', atoms: [
                  {{ element: 'H', position: [0, 0, -0.7] }},
                  {{ element: 'H', position: [0, 0, 0], ghost: true }},
                  {{ element: 'H', position: [0, 0, 0.7] }} ] }},
                basis: {{ elements: {{ H: {{ electron_shells: [{s_shell}, {s_shell}] }} }} }},
                method: 'rhf' }}"
        ));

        assert_eq!((summary.basis.as_str(), summary.basis_version.as_str()), ("inline", ""));
        assert_eq!(summary.function_type, None);
        assert_eq!(summary.elements[0].primitives, "2s");
        assert_eq!(summary.elements[0].contracted, "2s");
        let ghosts: Vec<bool> = summary.atoms.iter().map(|atom| atom.ghost).collect();
        assert_eq!(ghosts, [false, true, false]);
        assert!(summary.atoms.iter().all(|atom| atom.n_functions == 2));
        assert_eq!((summary.n_alpha, summary.n_beta), (1, 1));
        assert_eq!(summary.point_group, "D∞h");
        assert_eq!(summary.blocks, [block("σg", 4, 2), block("σu", 2, 1)]);
        assert_eq!((summary.n_functions, summary.n_orbitals), (6, 3));
    }

    #[test]
    fn test_core_potentials() {
        let summary = summarise(
            "{ molecule: { charge: 1, multiplicity: 1, unit: 'bohr', atoms: [
                    { element: 'Rb', position: [0, 0, 0] }, { element: 'He', position: [0, 0, 6] } ] },
                basis: { file: 'qc_basis/test_data/def2-svp_he_rb.json' }, method: 'rhf' }",
        );
        let core_electrons: Vec<_> = summary.elements.iter().map(|element| element.core_electrons).collect();
        assert_eq!(core_electrons, [0, 28]);
        assert_eq!((summary.n_alpha, summary.n_beta), (5, 5));

        // The number is left out for elements without a potential, and optional when read.
        let elements = serde_json::to_value(&summary.elements).unwrap();
        assert_eq!(elements[0].get("core_electrons"), None);
        assert_eq!(elements[1]["core_electrons"], 28);
        assert_eq!(
            serde_json::from_value::<Vec<ElementSummary>>(elements).unwrap(),
            summary.elements
        );
    }

    #[test]
    fn test_shell_counts() {
        assert_eq!(shell_counts([(0, 3), (1, 2), (2, 1)]), "3s2p1d");
        let letters: String = (0..13).map(l_letter).collect();
        assert_eq!(letters, "spdfghiklmnoq");
        assert_eq!(l_letter(25), "[25]");
    }
}
