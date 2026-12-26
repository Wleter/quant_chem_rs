//! The `basis` section of input files and its conversion to a [`BasisSet`].
//!
//! A basis set comes from a BSE JSON `file`, from shells written inline under `elements`, or
//! from both, in which case the inline shells of an element replace those of the file:
//!
//! ```json5
//! basis: {
//!   file: "cc-pvdz.json",       // relative to the input file
//!   function_type: "spherical", // optional: "cartesian" or "spherical" for all shells
//!   elements: {
//!     H: {
//!       electron_shells: [
//!         { function_type: "gto", angular_momentum: [0],
//!           exponents: [3.42525091, 0.62391373, 0.16885540],
//!           coefficients: [[0.15432897, 0.53532814, 0.44463454]] },
//!       ],
//!     },
//!   },
//! }
//! ```
//!
//! With `file`, an optional `file_sha256` (the SHA-256 of the file in hexadecimal) makes sure the
//! file hasn't changed; resolved inputs record it.
//!
//! Inline elements follow the BSE `elements` layout, so an element block copied from a BSE file
//! (atomic-number key, numbers as strings, `references` and `region` included) works unchanged.
//! Keys can also be element symbols and numbers can also be JSON numbers.
//!
//! Deserialise the section with `qc_utils::input::deserialize_validated` to get every schema
//! violation with its location (e.g. `elements.H.electron_shells.0.exponents.1`), then call
//! [`BasisInput::to_basis_set`].

use std::collections::BTreeMap;
use std::path::{
    Path,
    PathBuf,
};

use qc_molecule::Element;
use qc_shell::ShellKind;
use qc_utils::file_hash::{
    FileHashError,
    SHA256_PATTERN,
    check_file_sha256,
};
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::Value;
use thiserror::Error;

use crate::basis_set::{
    ShellEntry,
    ShellNumber,
    convert_shells,
    parse_number,
};
use crate::{
    BasisFileError,
    BasisSet,
    FunctionType,
    ShellDataError,
};

/// The `basis` section of an input file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BasisInput {
    /// Path of a Basis Set Exchange "complete" JSON file, relative to the input file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<PathBuf>,
    /// SHA-256 of `file` (64 hexadecimal digits). When given, the file must have this hash, so
    /// that a recorded input can't silently run with a changed file. Only with `file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String", extend("pattern" = SHA256_PATTERN))]
    pub file_sha256: Option<String>,
    /// Makes all shells Cartesian or spherical, whatever the file or the inline shells declare.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "ShellKindInput")]
    pub function_type: Option<ShellKindInput>,
    /// Shells per element, keyed by element symbol (`"O"`) or atomic number (`"8"`). They
    /// replace the file's shells for these elements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<BTreeMap<String, InlineElement>>,
}

/// The values of [`BasisInput::function_type`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShellKindInput {
    /// Cartesian functions, see [`ShellKind::Cartesian`].
    Cartesian,
    /// Real spherical functions, see [`ShellKind::Spherical`].
    Spherical,
}

impl From<ShellKindInput> for ShellKind {
    fn from(kind: ShellKindInput) -> Self {
        match kind {
            ShellKindInput::Cartesian => ShellKind::Cartesian,
            ShellKindInput::Spherical => ShellKind::Spherical,
        }
    }
}

/// The inline shells of one element in [`BasisInput::elements`], laid out like an element of a
/// BSE file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InlineElement {
    /// References of a copied BSE element block. Ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<Value>,
    /// The shell entries, in the BSE layout.
    pub electron_shells: Vec<InlineShell>,
}

/// One inline shell entry, laid out like a shell entry of a BSE file.
///
/// With one angular momentum every coefficient row is a contracted function of that `l`
/// (general contraction). With several, row `i` belongs to the `i`-th angular momentum (fused
/// shell, e.g. sp). Coefficients refer to normalised primitives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InlineShell {
    /// The type of the functions.
    pub function_type: FunctionType,
    /// Region label of a copied BSE shell entry. Ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// The angular momenta.
    pub angular_momentum: Vec<usize>,
    /// The primitive exponents in bohr⁻².
    pub exponents: Vec<InlineNumber>,
    /// The contraction coefficients, one row per contracted function, one entry per exponent.
    pub coefficients: Vec<Vec<InlineNumber>>,
}

/// A number of an inline shell, written as a JSON number (`0.5`) or as a string (`"0.5"`, the
/// BSE style).
///
/// Any other JSON value is accepted by deserialisation but rejected by the schema and by
/// [`BasisInput::to_basis_set`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("type" = ["number", "string"]))]
pub struct InlineNumber(pub Value);

impl ShellNumber for InlineNumber {
    fn to_f64(&self) -> Result<f64, ShellDataError> {
        match &self.0 {
            Value::Number(number) => number.as_f64().filter(|x| x.is_finite()),
            Value::String(text) => return parse_number(text),
            _ => None,
        }
        .ok_or_else(|| ShellDataError::InvalidNumber {
            value: self.0.to_string(),
        })
    }
}

impl InlineShell {
    fn entry(&self) -> ShellEntry<'_, InlineNumber> {
        ShellEntry {
            function_type: self.function_type,
            angular_momentum: &self.angular_momentum,
            exponents: &self.exponents,
            coefficients: &self.coefficients,
        }
    }
}

/// Error returned by [`BasisInput::to_basis_set`].
#[derive(Debug, Error)]
pub enum BasisInputError {
    /// Neither `file` nor `elements` is given.
    #[error("the basis has no functions: give a `file`, inline `elements`, or both")]
    NoBasis,
    /// `file_sha256` is given without `file`.
    #[error("`file_sha256` needs a `file`")]
    Sha256WithoutFile,
    /// The `file` can't be read, or doesn't have the hash `file_sha256`.
    #[error(transparent)]
    FileHash(#[from] FileHashError),
    /// The `file` couldn't be read or parsed.
    #[error(transparent)]
    File(#[from] BasisFileError),
    /// A key of `elements` is neither an element symbol nor an atomic number from 1 to 118.
    #[error("`elements.{key}`: not an element symbol or an atomic number from 1 to 118")]
    ElementKey { key: String },
    /// Two keys of `elements` name the same element, e.g. `"O"` and `"8"`.
    #[error("`elements.{first}` and `elements.{second}` are the same element")]
    DuplicateElement { first: String, second: String },
    /// An inline element has no shell entries.
    #[error("`elements.{key}.electron_shells` is empty")]
    NoShells { key: String },
    /// The data of an inline shell entry is inconsistent. `shell` is the 0-based position in
    /// the element's `electron_shells`.
    #[error("`elements.{key}.electron_shells.{shell}`: {error}")]
    Shell {
        key: String,
        shell: usize,
        error: ShellDataError,
    },
}

impl BasisInput {
    /// Builds the basis set.
    ///
    /// A relative `file` is resolved against `base_dir`, normally the directory of the input
    /// file. The basis set takes the name and version of the file, or the name `inline` and an
    /// empty version without a file.
    /// If `file_sha256` is given, the file must have this hash.
    ///
    /// # Errors
    ///
    /// Returns a [`BasisInputError`] if neither `file` nor `elements` is given, the file can't
    /// be read or parsed or has another hash, `file_sha256` is given without `file`, an element key
    /// is invalid or repeated, or an inline shell entry is inconsistent (see
    /// [`ShellDataError`]).
    pub fn to_basis_set(&self, base_dir: &Path) -> Result<BasisSet, BasisInputError> {
        let mut basis = match (&self.file, &self.elements) {
            (None, None) => return Err(BasisInputError::NoBasis),
            (None, Some(_)) if self.file_sha256.is_some() => return Err(BasisInputError::Sha256WithoutFile),
            (Some(path), _) => {
                let path = base_dir.join(path);
                if let Some(hash) = &self.file_sha256 {
                    check_file_sha256(&path, hash)?;
                }
                BasisSet::read_bse_json(&path)?
            }
            (None, Some(_)) => BasisSet::empty("inline".to_owned(), String::new()),
        };

        let mut keys: BTreeMap<Element, &String> = BTreeMap::new();
        for (key, data) in self.elements.iter().flatten() {
            let element = element_from_key(key).ok_or_else(|| BasisInputError::ElementKey { key: key.clone() })?;
            if let Some(first) = keys.insert(element, key) {
                return Err(BasisInputError::DuplicateElement {
                    first: first.clone(),
                    second: key.clone(),
                });
            }
            if data.electron_shells.is_empty() {
                return Err(BasisInputError::NoShells { key: key.clone() });
            }
            let entries: Vec<_> = data.electron_shells.iter().map(InlineShell::entry).collect();
            let entry = convert_shells(&entries).map_err(|(shell, error)| BasisInputError::Shell {
                key: key.clone(),
                shell,
                error,
            })?;
            basis.set_element(element, entry);
        }

        if let Some(kind) = self.function_type {
            basis.set_kind(kind.into());
        }
        Ok(basis)
    }
}

/// Returns the element named by an `elements` key: a symbol (ignoring ASCII case) or an atomic
/// number.
fn element_from_key(key: &str) -> Option<Element> {
    Element::from_symbol(key).or_else(|| key.parse().ok().and_then(Element::from_atomic_number))
}

#[cfg(test)]
mod tests {
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };
    use serde_json::json;

    use super::*;
    use crate::ContractedShell;
    use crate::test_utils::CC_PVDZ;

    fn test_data() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("test_data")
    }

    fn element(symbol: &str) -> Element {
        Element::from_symbol(symbol).unwrap()
    }

    fn parse(json5_text: &str) -> Result<BasisInput, InputError> {
        deserialize_validated(json5::from_str(json5_text).unwrap())
    }

    fn to_basis_set(json5_text: &str) -> Result<BasisSet, BasisInputError> {
        parse(json5_text).unwrap().to_basis_set(&test_data())
    }

    /// Returns `(l, kind, number of primitives)` of each shell.
    fn layout(shells: &[ContractedShell]) -> Vec<(usize, Option<ShellKind>, usize)> {
        shells.iter().map(|s| (s.l(), s.kind(), s.exponents().len())).collect()
    }

    /// An inline basis whose only element, H, has one s shell with the given numbers.
    fn inline_s_shell(exponents: &str, coefficients: &str) -> String {
        format!(
            "{{ elements: {{ H: {{ electron_shells: [{{ function_type: 'gto', angular_momentum: [0], \
             exponents: {exponents}, coefficients: {coefficients} }}] }} }} }}"
        )
    }

    #[test]
    fn test_inline_shells_replace_file_shells() {
        let text = "{
            file: 'cc-pvdz_h_o.json',
            function_type: 'cartesian',
            elements: {
                H: { electron_shells: [
                    { function_type: 'gto', angular_momentum: [0, 1],
                      exponents: [2.0, '0.5'], coefficients: [[0.4, 0.7], ['0.3', 0.8]] },
                ] },
            },
        }";
        let basis = to_basis_set(text).unwrap();
        assert_eq!((basis.name(), basis.version()), ("cc-pVDZ", "1"));

        let cartesian = Some(ShellKind::Cartesian);
        let h = basis.shells(element("H")).unwrap();
        assert_eq!(layout(h), [(0, cartesian, 2), (1, cartesian, 2)]);
        assert_eq!(h[1].exponents(), [2.0, 0.5]);
        assert_eq!(h[1].coefficients(), [0.3, 0.8]);

        // Oxygen comes from the file, with the override applied also to its gto_spherical d shell.
        let file = BasisSet::from_bse_json(CC_PVDZ).unwrap();
        let o = basis.shells(element("O")).unwrap();
        assert_eq!(o.len(), file.shells(element("O")).unwrap().len());
        assert!(o.iter().all(|shell| shell.kind() == cartesian));
        assert_eq!(o[5].exponents(), file.shells(element("O")).unwrap()[5].exponents());
    }

    #[test]
    fn test_bse_element_block_pastes_unchanged() {
        let file: Value = serde_json::from_str(CC_PVDZ).unwrap();
        let oxygen = &file["elements"]["8"];
        assert!(oxygen.get("references").is_some());

        let input = json!({ "elements": { "8": oxygen } });
        let basis = deserialize_validated::<BasisInput>(input)
            .unwrap()
            .to_basis_set(Path::new(""))
            .unwrap();
        assert_eq!((basis.name(), basis.version()), ("inline", ""));
        assert_eq!(basis.elements().collect::<Vec<_>>(), [element("O")]);
        assert_eq!(
            basis.shells(element("O")).unwrap(),
            BasisSet::from_bse_json(CC_PVDZ).unwrap().shells(element("O")).unwrap()
        );
    }

    #[test]
    fn test_input_errors() {
        assert!(matches!(to_basis_set("{}"), Err(BasisInputError::NoBasis)));
        assert!(matches!(
            to_basis_set("{ file: 'missing.json' }"),
            Err(BasisInputError::File(BasisFileError::Io { .. }))
        ));

        let hash = "68172d5bf4d4839b93c18792868be67b2c38ede0ce702150868ae9134957bb3b";
        let with_hash = to_basis_set(&format!("{{ file: 'cc-pvdz_h_o.json', file_sha256: '{hash}' }}")).unwrap();
        assert_eq!(with_hash, to_basis_set("{ file: 'cc-pvdz_h_o.json' }").unwrap());
        let wrong_hash = "0".repeat(64);
        assert!(matches!(
            to_basis_set(&format!("{{ file: 'cc-pvdz_h_o.json', file_sha256: '{wrong_hash}' }}")),
            Err(BasisInputError::FileHash(FileHashError::Mismatch { .. }))
        ));
        let inline_h =
            "{ electron_shells: [{ function_type: 'gto', angular_momentum: [0], exponents: [1], coefficients: [[1]] }] }";
        assert!(matches!(
            to_basis_set(&format!("{{ elements: {{ H: {inline_h} }}, file_sha256: '{wrong_hash}' }}")),
            Err(BasisInputError::Sha256WithoutFile)
        ));

        let shells =
            "{ electron_shells: [{ function_type: 'gto', angular_momentum: [0], exponents: [1], coefficients: [[1]] }] }";
        for key in ["Xx", "0", "119"] {
            let result = to_basis_set(&format!("{{ elements: {{ '{key}': {shells} }} }}"));
            assert!(
                matches!(&result, Err(BasisInputError::ElementKey { key: k }) if k == key),
                "{key}: {result:?}"
            );
        }
        // Keys are visited in string order, so "8" comes before "O".
        let error = to_basis_set(&format!("{{ elements: {{ O: {shells}, '8': {shells} }} }}")).unwrap_err();
        assert_eq!(error.to_string(), "`elements.8` and `elements.O` are the same element");

        assert!(matches!(
            to_basis_set("{ elements: { he: { electron_shells: [] } } }"),
            Err(BasisInputError::NoShells { key }) if key == "he"
        ));

        let error = to_basis_set(&inline_s_shell("[1.0, -0.5]", "[[0.5, 0.5]]")).unwrap_err();
        assert_eq!(
            error.to_string(),
            "`elements.H.electron_shells.0`: exponent -0.5 is not positive"
        );
        let error = to_basis_set(&inline_s_shell("['1.0x']", "[[1]]")).unwrap_err();
        assert!(matches!(
            error,
            BasisInputError::Shell { shell: 0, error: ShellDataError::InvalidNumber { value }, .. } if value == "1.0x"
        ));
    }

    #[test]
    fn test_non_number_is_invalid_without_schema_validation() {
        let input: BasisInput = serde_json::from_value(json!({ "elements": { "H": { "electron_shells": [
            { "function_type": "gto", "angular_momentum": [0], "exponents": [true], "coefficients": [[1]] },
        ] } } }))
        .unwrap();
        assert!(matches!(
            input.to_basis_set(Path::new("")),
            Err(BasisInputError::Shell { error: ShellDataError::InvalidNumber { value }, .. }) if value == "true"
        ));
    }

    #[test]
    fn test_schema_violations_point_at_the_value() {
        let violations = |text: &str| match parse(text) {
            Err(InputError::Schema(violations)) => violations,
            other => panic!("expected schema violations, got {other:?}"),
        };

        let found = violations(&inline_s_shell("[1.0, true]", "[[0.5, null]]"));
        let paths: Vec<_> = found.iter().map(|v| v.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "elements.H.electron_shells.0.coefficients.0.1",
                "elements.H.electron_shells.0.exponents.1"
            ]
        );
        assert_eq!(found[1].message, r#"true is not of types "number", "string""#);

        let text = "{ function_type: 'pure', colour: 'red', file_sha256: '12ab', elements: { H: { electron_shells: [
            { function_type: 'gaussian', angular_momentum: [0], exponents: [1], coefficients: [[1]] }] } } }";
        let mut found = violations(text);
        found.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        let paths: Vec<_> = found.iter().map(|v| v.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "(root)",
                "elements.H.electron_shells.0.function_type",
                "file_sha256",
                "function_type"
            ]
        );
        assert_eq!(
            found[1].message,
            r#""gaussian" is not one of the allowed values: "gto", "gto_spherical", "gto_cartesian", "sto""#
        );
        assert_eq!(
            found[3].message,
            r#""pure" is not one of the allowed values: "cartesian", "spherical""#
        );
    }

    #[test]
    fn test_serialisation_round_trips() {
        let text = "{ file: 'cc-pvdz_h_o.json', function_type: 'spherical', elements: { '1': { electron_shells: [
            { function_type: 'gto_cartesian', region: 'valence', angular_momentum: [2], exponents: ['0.8', 0.2],
              coefficients: [[0.5, '0.6']] }] } } }";
        let input = parse(text).unwrap();

        let value = serde_json::to_value(&input).unwrap();
        assert_eq!(value["elements"]["1"]["electron_shells"][0]["exponents"], json!(["0.8", 0.2]));
        assert!(value["elements"]["1"].get("references").is_none());
        assert_eq!(deserialize_validated::<BasisInput>(value).unwrap(), input);
    }
}
