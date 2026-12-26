//! Basis sets per element, read from Basis Set Exchange JSON files or built from inline input.

use std::collections::BTreeMap;
use std::io;
use std::path::{
    Path,
    PathBuf,
};

use qc_core_potential::CorePotential;
use qc_molecule::Element;
use qc_shell::ShellKind;
use thiserror::Error;

use crate::CorePotentialDataError;
use crate::bse::{
    BseFile,
    BsePotential,
    BseShell,
    FunctionType,
};
use crate::core_potential::{
    PotentialEntry,
    convert_core_potential,
};

/// A basis set: contracted shells for each element it defines, and the effective core potentials
/// they are made for.
///
/// Read from a Basis Set Exchange (BSE) "complete" JSON file with [`BasisSet::from_bse_json`]
/// or [`BasisSet::read_bse_json`], or built from the `basis` input section with
/// [`BasisInput::to_basis_set`](crate::input::BasisInput::to_basis_set). Fused shells (e.g. sp) and
/// general contractions of the file are split into one [`ContractedShell`] per angular momentum and
/// contracted function, kept in file order.
///
/// Shells made for an effective core potential must be used with it, see
/// [`BasisSet::core_potential`]. Elements with Slater-type functions are accepted when reading, but
/// [`BasisSet::shells`] returns an error for them, since these functions are not supported.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use qc_basis::BasisSet;
/// use qc_molecule::Element;
///
/// let basis = BasisSet::read_bse_json(Path::new("cc-pvdz.json"))?;
/// let oxygen = Element::from_symbol("O").unwrap();
/// for shell in basis.shells(oxygen)? {
///     println!("l = {}, {} primitives", shell.l(), shell.exponents().len());
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct BasisSet {
    name: String,
    version: String,
    elements: BTreeMap<Element, ElementEntry>,
    pub(crate) core_potentials: BTreeMap<Element, CorePotential>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ElementEntry {
    Shells(Vec<ContractedShell>),
    SlaterFunctions,
}

/// One contracted Gaussian shell of a basis set, not yet placed on an atom.
///
/// The coefficients refer to normalised primitives, as in the basis-set file; they become the
/// coefficients of a [`qc_shell::Shell`] once the shell is placed on an atom. Primitives
/// whose coefficient in this contraction is exactly zero are left out (general contractions
/// list every primitive in every contracted function).
#[derive(Clone, Debug, PartialEq)]
pub struct ContractedShell {
    l: usize,
    kind: Option<ShellKind>,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
}

impl ContractedShell {
    /// Creates a shell from its fields. There must be a coefficient for every exponent.
    pub(crate) fn new(l: usize, kind: Option<ShellKind>, exponents: Vec<f64>, coefficients: Vec<f64>) -> Self {
        debug_assert_eq!(exponents.len(), coefficients.len(), "one coefficient per exponent");
        Self {
            l,
            kind,
            exponents,
            coefficients,
        }
    }

    /// Returns the angular momentum `l`.
    pub fn l(&self) -> usize {
        self.l
    }

    /// Returns whether the functions are declared Cartesian (`gto_cartesian`) or spherical
    /// (`gto_spherical`), or `None` for plain `gto`. The `function_type` of the basis input
    /// ([`BasisInput`](crate::input::BasisInput)) overrides the declaration of every shell.
    pub fn kind(&self) -> Option<ShellKind> {
        self.kind
    }

    /// Returns the primitive exponents in bohr⁻².
    pub fn exponents(&self) -> &[f64] {
        &self.exponents
    }

    /// Returns the contraction coefficients, for normalised primitives.
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
}

/// Error returned by [`BasisSet::from_bse_json`] for text that is not a valid BSE basis set.
#[derive(Debug, Error)]
pub enum BseParseError {
    /// The text is not JSON of the BSE "complete" format: a syntax error, a missing or unknown
    /// field, or a value of the wrong type. The message names the line and column.
    #[error("not a valid BSE \"complete\" JSON file: {0}")]
    Json(serde_json::Error),
    /// A key of `elements` is not an atomic number from 1 to 118.
    #[error("element key `{key}` is not an atomic number from 1 to 118")]
    ElementKey { key: String },
    /// The data of a shell entry is inconsistent. `shell` is the 0-based position in the
    /// element's `electron_shells`.
    #[error("{element}, electron shell {shell}: {error}")]
    Shell {
        element: Element,
        shell: usize,
        error: ShellDataError,
    },
    /// The data of an effective core potential is inconsistent.
    #[error("{element}: {error}")]
    CorePotential {
        element: Element,
        error: CorePotentialDataError,
    },
}

/// Inconsistent data in one shell entry of a BSE file or of inline input, see
/// [`BseParseError::Shell`] and [`BasisInputError::Shell`](crate::input::BasisInputError::Shell).
///
/// Coefficient rows are 0-based positions in the entry's `coefficients`.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ShellDataError {
    /// The angular momenta, exponents or coefficient rows are empty.
    #[error("empty angular momentum, exponent or coefficient list")]
    Empty,
    /// A number is not a finite `f64`: a string that doesn't parse as one, or an inline value
    /// that is neither a number nor a string. `value` is the string, or the value as JSON.
    #[error("`{value}` is not a finite number")]
    InvalidNumber { value: String },
    /// An exponent is zero or negative.
    #[error("exponent {exponent} is not positive")]
    NonPositiveExponent { exponent: f64 },
    /// A coefficient row does not have one entry per exponent.
    #[error("coefficient row {row} has {found} entries for {expected} exponents")]
    RowLength { row: usize, expected: usize, found: usize },
    /// A fused shell (several angular momenta) does not have exactly one coefficient row per
    /// angular momentum.
    #[error("{n_angular_momenta} angular momenta need one coefficient row each, found {n_rows} rows")]
    RowCount { n_angular_momenta: usize, n_rows: usize },
    /// All coefficients of a row are zero.
    #[error("coefficient row {row} is all zero")]
    ZeroRow { row: usize },
}

/// Error returned by [`BasisSet::read_bse_json`].
#[derive(Debug, Error)]
pub enum BasisFileError {
    /// The file couldn't be read.
    #[error("could not read basis set file `{}`", path.display())]
    Io { path: PathBuf, source: io::Error },
    /// The file content isn't a valid BSE basis set. The parse error is part of the message
    /// rather than a `source`, so error chains don't print it twice.
    #[error("invalid basis set file `{}`: {error}", path.display())]
    Parse { path: PathBuf, error: BseParseError },
}

/// Error returned by [`BasisSet::shells`] for an element the basis set can't provide.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ElementLookupError {
    /// The basis set has no data for the element.
    #[error("basis set `{basis}` has no functions for {element}")]
    Missing { basis: String, element: Element },
    /// The basis set uses Slater-type functions for the element.
    #[error("basis set `{basis}` uses Slater-type functions for {element}, which are not supported")]
    SlaterFunctions { basis: String, element: Element },
}

impl BasisSet {
    /// Parses a basis set from the text of a BSE "complete" JSON file.
    ///
    /// # Errors
    ///
    /// Returns a [`BseParseError`] if the text does not follow the BSE schema, an element key is
    /// not an atomic number, or a shell entry or effective core potential is inconsistent (see
    /// [`ShellDataError`] and [`CorePotentialDataError`]). Slater-type functions are not checked
    /// beyond the schema; they are only rejected by [`BasisSet::shells`].
    pub fn from_bse_json(text: &str) -> Result<Self, BseParseError> {
        let file: BseFile = serde_json::from_str(text).map_err(BseParseError::Json)?;
        let mut elements = BTreeMap::new();
        let mut core_potentials = BTreeMap::new();
        for (key, data) in &file.elements {
            let element = key
                .parse()
                .ok()
                .and_then(Element::from_atomic_number)
                .ok_or_else(|| BseParseError::ElementKey { key: key.clone() })?;
            if let Some(shells) = &data.electron_shells {
                let entries: Vec<_> = shells.iter().map(BseShell::entry).collect();
                let entry =
                    convert_shells(&entries).map_err(|(shell, error)| BseParseError::Shell { element, shell, error })?;
                elements.insert(element, entry);
            }
            let potentials: Vec<_> = data.ecp_potentials.iter().flatten().map(BsePotential::entry).collect();
            let potential = convert_core_potential(element, data.ecp_electrons, &potentials)
                .map_err(|error| BseParseError::CorePotential { element, error })?;
            if let Some(potential) = potential {
                core_potentials.insert(element, potential);
            }
        }
        Ok(Self {
            name: file.name,
            version: file.version,
            elements,
            core_potentials,
        })
    }

    /// Reads a basis set from a BSE "complete" JSON file.
    ///
    /// # Errors
    ///
    /// Returns [`BasisFileError::Io`] if the file can't be read and [`BasisFileError::Parse`]
    /// for the errors of [`BasisSet::from_bse_json`].
    pub fn read_bse_json(path: &Path) -> Result<Self, BasisFileError> {
        let text = std::fs::read_to_string(path).map_err(|source| BasisFileError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bse_json(&text).map_err(|error| BasisFileError::Parse {
            path: path.to_path_buf(),
            error,
        })
    }

    /// Returns the name of the basis set, e.g. `cc-pVDZ`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the BSE version of the basis set data.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Returns the elements the basis set has functions for, including Slater-type ones, which are
    /// not supported, in order of atomic number.
    pub fn elements(&self) -> impl Iterator<Item = Element> + '_ {
        self.elements.keys().copied()
    }

    /// Returns the shells of `element` in file order.
    ///
    /// # Errors
    ///
    /// Returns an [`ElementLookupError`] if the basis set has no functions for `element` or uses
    /// Slater-type functions for it.
    pub fn shells(&self, element: Element) -> Result<&[ContractedShell], ElementLookupError> {
        let basis = self.name.clone();
        match self.elements.get(&element) {
            Some(ElementEntry::Shells(shells)) => Ok(shells),
            Some(ElementEntry::SlaterFunctions) => Err(ElementLookupError::SlaterFunctions { basis, element }),
            None => Err(ElementLookupError::Missing { basis, element }),
        }
    }

    /// Returns a basis set without elements.
    pub(crate) fn empty(name: String, version: String) -> Self {
        Self {
            name,
            version,
            elements: BTreeMap::new(),
            core_potentials: BTreeMap::new(),
        }
    }

    /// Sets the shells and the effective core potential of `element`, replacing any previous ones.
    pub(crate) fn set_element(&mut self, element: Element, entry: ElementEntry, potential: Option<CorePotential>) {
        self.elements.insert(element, entry);
        match potential {
            Some(potential) => self.core_potentials.insert(element, potential),
            None => self.core_potentials.remove(&element),
        };
    }

    /// Returns a basis set called `name` with the shells that `f` returns for those of each
    /// element, and without effective core potentials. Elements without usable shells stay so.
    pub(crate) fn map_shells(&self, name: String, f: impl Fn(Element, &[ContractedShell]) -> Vec<ContractedShell>) -> Self {
        let elements = self.elements.iter().map(|(&element, entry)| {
            let entry = match entry {
                ElementEntry::Shells(shells) => ElementEntry::Shells(f(element, shells)),
                unusable => unusable.clone(),
            };
            (element, entry)
        });
        Self {
            name,
            version: self.version.clone(),
            elements: elements.collect(),
            core_potentials: BTreeMap::new(),
        }
    }

    /// Declares the functions of every shell Cartesian or spherical, replacing what the basis
    /// data says. This is the `function_type` override of the basis input.
    pub fn set_kind(&mut self, kind: ShellKind) {
        for entry in self.elements.values_mut() {
            if let ElementEntry::Shells(shells) = entry {
                shells.iter_mut().for_each(|shell| shell.kind = Some(kind));
            }
        }
    }
}

/// A number of a shell entry or an effective core potential before conversion to `f64`.
pub(crate) trait ShellNumber {
    /// Returns the value, or [`ShellDataError::InvalidNumber`] if it is not a finite number.
    fn to_f64(&self) -> Result<f64, ShellDataError>;
}

impl ShellNumber for String {
    fn to_f64(&self) -> Result<f64, ShellDataError> {
        parse_number(self)
    }
}

/// The fields of one shell entry of a basis-set file or of inline input, in the BSE layout.
pub(crate) struct ShellEntry<'a, N> {
    pub(crate) function_type: FunctionType,
    pub(crate) angular_momentum: &'a [usize],
    pub(crate) exponents: &'a [N],
    pub(crate) coefficients: &'a [Vec<N>],
}

impl BseShell {
    fn entry(&self) -> ShellEntry<'_, String> {
        ShellEntry {
            function_type: self.function_type,
            angular_momentum: &self.angular_momentum,
            exponents: &self.exponents,
            coefficients: &self.coefficients,
        }
    }
}

impl BsePotential {
    fn entry(&self) -> PotentialEntry<'_, String> {
        PotentialEntry {
            angular_momentum: &self.angular_momentum,
            r_exponents: &self.r_exponents,
            gaussian_exponents: &self.gaussian_exponents,
            coefficients: &self.coefficients,
        }
    }
}

/// Converts the shell entries of one element.
///
/// If any entry has Slater-type functions the element is marked unsupported without checking
/// its data further. Errors carry the 0-based index of the failing entry.
pub(crate) fn convert_shells<N: ShellNumber>(
    entries: &[ShellEntry<'_, N>],
) -> Result<ElementEntry, (usize, ShellDataError)> {
    if entries.iter().any(|e| e.function_type == FunctionType::Sto) {
        return Ok(ElementEntry::SlaterFunctions);
    }
    let mut shells = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        shells.extend(split_shell(entry).map_err(|error| (index, error))?);
    }
    Ok(ElementEntry::Shells(shells))
}

/// Splits a Gaussian shell entry into one contracted shell per coefficient row.
///
/// With one angular momentum every row is a contracted function of that `l` (general
/// contraction). With several, row `i` belongs to the `i`-th angular momentum (fused shell).
fn split_shell<N: ShellNumber>(shell: &ShellEntry<'_, N>) -> Result<Vec<ContractedShell>, ShellDataError> {
    if shell.angular_momentum.is_empty() || shell.exponents.is_empty() || shell.coefficients.is_empty() {
        return Err(ShellDataError::Empty);
    }
    let exponents = shell.exponents.iter().map(N::to_f64).collect::<Result<Vec<_>, _>>()?;
    if let Some(&exponent) = exponents.iter().find(|&&a| a <= 0.0) {
        return Err(ShellDataError::NonPositiveExponent { exponent });
    }
    let angular_momenta: Vec<usize> = match shell.angular_momentum {
        &[l] => vec![l; shell.coefficients.len()],
        many if many.len() == shell.coefficients.len() => many.to_vec(),
        many => {
            return Err(ShellDataError::RowCount {
                n_angular_momenta: many.len(),
                n_rows: shell.coefficients.len(),
            });
        }
    };
    let kind = match shell.function_type {
        FunctionType::Gto => None,
        FunctionType::GtoSpherical => Some(ShellKind::Spherical),
        FunctionType::GtoCartesian => Some(ShellKind::Cartesian),
        FunctionType::Sto => unreachable!("elements with Slater-type shells are not split"),
    };

    let mut shells = Vec::with_capacity(angular_momenta.len());
    for (row, (l, row_coefficients)) in angular_momenta.into_iter().zip(shell.coefficients).enumerate() {
        if row_coefficients.len() != exponents.len() {
            return Err(ShellDataError::RowLength {
                row,
                expected: exponents.len(),
                found: row_coefficients.len(),
            });
        }
        let mut contracted = ContractedShell {
            l,
            kind,
            exponents: Vec::new(),
            coefficients: Vec::new(),
        };
        for (&exponent, number) in exponents.iter().zip(row_coefficients) {
            let coefficient = number.to_f64()?;
            if coefficient != 0.0 {
                contracted.exponents.push(exponent);
                contracted.coefficients.push(coefficient);
            }
        }
        if contracted.exponents.is_empty() {
            return Err(ShellDataError::ZeroRow { row });
        }
        shells.push(contracted);
    }
    Ok(shells)
}

pub(crate) fn parse_number(value: &str) -> Result<f64, ShellDataError> {
    value
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| ShellDataError::InvalidNumber { value: value.to_owned() })
}

#[cfg(test)]
mod tests {
    use serde_json::{
        Value,
        json,
    };

    use super::*;
    use crate::test_utils::{
        CC_PVDZ,
        STO_3G,
    };

    fn element(symbol: &str) -> Element {
        Element::from_symbol(symbol).unwrap()
    }

    /// Returns `(l, kind, number of primitives)` of each shell.
    fn layout(shells: &[ContractedShell]) -> Vec<(usize, Option<ShellKind>, usize)> {
        shells.iter().map(|s| (s.l(), s.kind(), s.exponents().len())).collect()
    }

    /// Returns a minimal valid BSE file whose only element, H, has the given shell entries.
    fn file_with_shells(shells: Value) -> String {
        json!({
            "molssi_bse_schema": { "schema_type": "complete", "schema_version": "0.1" },
            "name": "test", "names": ["test"], "version": "1", "description": "test",
            "revision_date": "2026-12-15", "revision_description": "", "family": "test",
            "tags": [], "role": "orbital", "auxiliaries": { "rifit": "x", "jkfit": ["y", "z"] },
            "function_types": ["gto"],
            "elements": { "1": { "references": [], "electron_shells": shells } },
        })
        .to_string()
    }

    fn shell(angular_momentum: Value, exponents: Value, coefficients: Value) -> Value {
        json!([{
            "function_type": "gto", "region": "", "angular_momentum": angular_momentum,
            "exponents": exponents, "coefficients": coefficients,
        }])
    }

    fn shell_error(text: &str) -> ShellDataError {
        match BasisSet::from_bse_json(text) {
            Err(BseParseError::Shell { error, .. }) => error,
            other => panic!("expected a shell error, got {other:?}"),
        }
    }

    #[test]
    fn test_sto_3g_splits_sp_shell() {
        let basis = BasisSet::from_bse_json(STO_3G).unwrap();
        assert_eq!((basis.name(), basis.version()), ("STO-3G", "1"));
        assert_eq!(basis.elements().collect::<Vec<_>>(), [element("H"), element("O")]);

        let h = basis.shells(element("H")).unwrap();
        assert_eq!(layout(h), [(0, None, 3)]);
        assert_eq!(h[0].exponents(), [3.425250914, 0.6239137298, 0.1688554040]);
        assert_eq!(h[0].coefficients(), [0.1543289673, 0.5353281423, 0.4446345422]);

        // 1s, then the fused 2sp entry as 2s and 2p with shared exponents.
        let o = basis.shells(element("O")).unwrap();
        assert_eq!(layout(o), [(0, None, 3), (0, None, 3), (1, None, 3)]);
        assert_eq!(o[1].exponents(), o[2].exponents());
        assert_eq!(o[1].coefficients(), [-0.09996722919, 0.3995128261, 0.7001154689]);
        assert_eq!(o[2].coefficients(), [0.1559162750, 0.6076837186, 0.3919573931]);
    }

    #[test]
    fn test_cc_pvdz_splits_general_contractions() {
        let basis = BasisSet::from_bse_json(CC_PVDZ).unwrap();
        let spherical = Some(ShellKind::Spherical);
        // [2s1p] for H and [3s2p1d] for O. The last row of each general contraction is a single
        // primitive (all other coefficients zero), which is kept without the zeros.
        let h = basis.shells(element("H")).unwrap();
        assert_eq!(layout(h), [(0, None, 4), (0, None, 1), (1, None, 1)]);
        assert_eq!(h[1].exponents(), [0.1220]);
        assert_eq!(h[1].coefficients(), [1.0]);

        let o = basis.shells(element("O")).unwrap();
        let expected = [
            (0, None, 9),
            (0, None, 9),
            (0, None, 1),
            (1, None, 4),
            (1, None, 1),
            (2, spherical, 1),
        ];
        assert_eq!(layout(o), expected);
        assert_eq!(o[1].coefficients()[7..], [0.557368, 0.572759]);
        assert_eq!(o[2].exponents(), [0.3023]);
        assert_eq!(o[5].exponents(), [1.185]);
    }

    #[test]
    fn test_unsupported_elements() {
        // A Slater-type shell makes only its element unusable; its data is not checked further.
        let sto = CC_PVDZ.replacen("\"function_type\": \"gto\"", "\"function_type\": \"sto\"", 1);
        let basis = BasisSet::from_bse_json(&sto).unwrap();
        assert!(matches!(
            basis.shells(element("H")),
            Err(ElementLookupError::SlaterFunctions { .. })
        ));
        assert_eq!(basis.shells(element("O")).unwrap().len(), 6);

        assert_eq!(
            basis.shells(element("He")),
            Err(ElementLookupError::Missing {
                basis: "cc-pVDZ".into(),
                element: element("He")
            })
        );
    }

    #[test]
    fn test_minimal_file_and_kinds() {
        let shells = json!([
            { "function_type": "gto_cartesian", "region": "", "angular_momentum": [2],
              "exponents": ["0.8"], "coefficients": [["1.0"]] },
            { "function_type": "gto_spherical", "region": "", "angular_momentum": [3],
              "exponents": ["0.5", "0.1"], "coefficients": [["0.3", "0.7"]] },
        ]);
        let basis = BasisSet::from_bse_json(&file_with_shells(shells)).unwrap();
        let h = basis.shells(element("H")).unwrap();
        assert_eq!(
            layout(h),
            [(2, Some(ShellKind::Cartesian), 1), (3, Some(ShellKind::Spherical), 2)]
        );
    }

    #[test]
    fn test_shell_data_errors() {
        let one = |l: Value, e: Value, c: Value| file_with_shells(shell(l, e, c));
        let invalid = |value: &str| ShellDataError::InvalidNumber { value: value.into() };

        assert_eq!(shell_error(&one(json!([0]), json!(["x"]), json!([["1.0"]]))), invalid("x"));
        assert_eq!(
            shell_error(&one(json!([0]), json!(["1.0"]), json!([["nan"]]))),
            invalid("nan")
        );
        assert_eq!(
            shell_error(&one(json!([0]), json!(["inf"]), json!([["1.0"]]))),
            invalid("inf")
        );
        assert_eq!(
            shell_error(&one(json!([0]), json!(["0.0"]), json!([["1.0"]]))),
            ShellDataError::NonPositiveExponent { exponent: 0.0 }
        );
        assert_eq!(
            shell_error(&one(json!([0]), json!(["1.0", "0.5"]), json!([["1.0", "0.2"], ["1.0"]]))),
            ShellDataError::RowLength {
                row: 1,
                expected: 2,
                found: 1
            }
        );
        assert_eq!(
            shell_error(&one(json!([0, 1]), json!(["1.0"]), json!([["1.0"]]))),
            ShellDataError::RowCount {
                n_angular_momenta: 2,
                n_rows: 1
            }
        );
        assert_eq!(
            shell_error(&one(json!([]), json!(["1.0"]), json!([["1.0"]]))),
            ShellDataError::Empty
        );
        assert_eq!(
            shell_error(&one(
                json!([0]),
                json!(["1.0", "0.5"]),
                json!([["1.0", "0.2"], ["0.0", "0E0"]])
            )),
            ShellDataError::ZeroRow { row: 1 }
        );

        // The error names the element and the 0-based shell entry.
        let text = file_with_shells(json!([
            { "function_type": "gto", "region": "", "angular_momentum": [0],
              "exponents": ["1.0"], "coefficients": [["1.0"]] },
            { "function_type": "gto", "region": "", "angular_momentum": [1],
              "exponents": ["-1.0"], "coefficients": [["1.0"]] },
        ]));
        let error = BasisSet::from_bse_json(&text).unwrap_err();
        assert_eq!(error.to_string(), "H, electron shell 1: exponent -1 is not positive");
    }

    #[test]
    fn test_schema_errors() {
        let valid: Value =
            serde_json::from_str(&file_with_shells(shell(json!([0]), json!(["1.0"]), json!([["1.0"]])))).unwrap();
        let modified = |edit: &dyn Fn(&mut Value)| {
            let mut value = valid.clone();
            edit(&mut value);
            BasisSet::from_bse_json(&value.to_string())
        };
        assert!(modified(&|_| {}).is_ok());

        let json_error = |edit: &dyn Fn(&mut Value)| matches!(modified(edit), Err(BseParseError::Json(_)));
        assert!(json_error(&|v| v["molssi_bse_schema"]["schema_type"] = json!("component")));
        assert!(json_error(&|v| v["unknown"] = json!(1)));
        assert!(json_error(&|v| v["elements"]["1"]["electron_shells"][0]["unknown"] = json!(1)));
        assert!(json_error(&|v| {
            v.as_object_mut().unwrap().remove("role");
        }));
        assert!(json_error(
            &|v| v["elements"]["1"]["electron_shells"][0]["exponents"] = json!([1.0])
        ));
        assert!(json_error(
            &|v| v["elements"]["1"]["electron_shells"][0]["function_type"] = json!("gaussian")
        ));

        for key in ["0", "119", "H", "-1"] {
            let result = modified(&|v| {
                let data = v["elements"].as_object_mut().unwrap().remove("1").unwrap();
                v["elements"][key] = data;
            });
            assert!(
                matches!(&result, Err(BseParseError::ElementKey { key: k }) if k == key),
                "key {key}: {result:?}"
            );
        }
    }

    #[test]
    fn test_read_bse_json() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let basis = BasisSet::read_bse_json(&dir.join("test_data/cc-pvdz_h_o.json")).unwrap();
        assert_eq!(basis, BasisSet::from_bse_json(CC_PVDZ).unwrap());

        let missing = dir.join("test_data/does_not_exist.json");
        assert!(matches!(BasisSet::read_bse_json(&missing), Err(BasisFileError::Io { path, .. }) if path == missing));

        // Any existing non-BSE file gives a parse error with its path.
        let not_bse = dir.join("Cargo.toml");
        let error = BasisSet::read_bse_json(&not_bse).unwrap_err();
        assert!(matches!(&error, BasisFileError::Parse { path, error: BseParseError::Json(_) } if *path == not_bse));
        assert!(error.to_string().starts_with("invalid basis set file"));
    }
}
