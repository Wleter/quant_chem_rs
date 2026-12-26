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
//! An effective core potential in the file is used with the shells of its element. An inline
//! element has its own `ecp_electrons` and `ecp_potentials`, again as in BSE files. If it replaces
//! an element of the file that has a potential, it must give one too, or `ecp_electrons: 0` for
//! shells that describe all electrons.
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
use crate::core_potential::{
    PotentialEntry,
    convert_core_potential,
};
use crate::{
    BasisFileError,
    BasisSet,
    CorePotentialDataError,
    FunctionType,
    PotentialType,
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
    /// Shells and effective core potentials per element, keyed by element symbol (`"O"`) or atomic
    /// number (`"8"`). They replace those of the file for these elements.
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

/// The inline shells and effective core potential of one element in [`BasisInput::elements`], laid
/// out like an element of a BSE file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InlineElement {
    /// References of a copied BSE element block. Ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<Value>,
    /// The shell entries, in the BSE layout.
    pub electron_shells: Vec<InlineShell>,
    /// The number of electrons replaced by the effective core potential. 0 or left out if the
    /// shells describe all electrons; it can't be left out if `file` has a potential for the
    /// element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "u32")]
    pub ecp_electrons: Option<u32>,
    /// The effective core potential, one entry per angular momentum, in the BSE layout. The entry
    /// with the highest angular momentum acts on all functions, the others are added to it for
    /// functions of their angular momentum around the atom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<InlinePotential>")]
    pub ecp_potentials: Option<Vec<InlinePotential>>,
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

/// One part of an inline effective core potential, laid out like an entry of `ecp_potentials` in a
/// BSE file: the sum of the terms `c r^(n−2) exp(−ζ r²)` in Eₕ, with `r` in bohr.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InlinePotential {
    /// The type of the potential.
    pub ecp_type: PotentialType,
    /// The angular momentum, a list with one entry.
    pub angular_momentum: Vec<usize>,
    /// The number `n` of each term.
    pub r_exponents: Vec<u32>,
    /// The exponent `ζ` of each term in bohr⁻².
    pub gaussian_exponents: Vec<InlineNumber>,
    /// One row with the coefficient `c` of each term.
    pub coefficients: Vec<Vec<InlineNumber>>,
}

/// A number of an inline shell or effective core potential, written as a JSON number (`0.5`) or as
/// a string (`"0.5"`, the BSE style).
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

impl InlinePotential {
    fn entry(&self) -> PotentialEntry<'_, InlineNumber> {
        PotentialEntry {
            angular_momentum: &self.angular_momentum,
            r_exponents: &self.r_exponents,
            gaussian_exponents: &self.gaussian_exponents,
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
    /// The effective core potential of an inline element is inconsistent.
    #[error("`elements.{key}`: {error}")]
    CorePotential { key: String, error: CorePotentialDataError },
    /// An inline element replaces one that has an effective core potential in the `file`, but
    /// doesn't say whether its shells are for a potential, too.
    #[error(
        "`elements.{key}` replaces shells made for an effective core potential: give `ecp_electrons` and `ecp_potentials`, or `ecp_electrons: 0` if the new shells describe all electrons"
    )]
    UnstatedCorePotential { key: String },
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
    /// is invalid or repeated, an inline shell entry or effective core potential is inconsistent
    /// (see [`ShellDataError`] and [`CorePotentialDataError`]), or an inline element leaves open
    /// whether it has a potential like the one it replaces.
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
            if data.ecp_electrons.is_none() && data.ecp_potentials.is_none() && basis.core_potential(element).is_some() {
                return Err(BasisInputError::UnstatedCorePotential { key: key.clone() });
            }
            let potentials: Vec<_> = data.ecp_potentials.iter().flatten().map(InlinePotential::entry).collect();
            let potential = convert_core_potential(element, data.ecp_electrons, &potentials)
                .map_err(|error| BasisInputError::CorePotential { key: key.clone(), error })?;
            basis.set_element(element, entry, potential);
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
    fn test_effective_core_potentials() {
        let file = to_basis_set("{ file: 'def2-svp_h_i.json' }").unwrap();
        let potential = file.core_potential(element("I"));
        assert!(potential.is_some());

        // An element block of a BSE file, which has a potential, gives the same as the file.
        let text = include_str!("../test_data/def2-svp_h_i.json");
        let mut block = serde_json::from_str::<Value>(text).unwrap()["elements"]["53"].take();
        let input = |block: &Value| -> BasisInput {
            let input = json!({ "file": "def2-svp_h_i.json", "elements": { "I": block } });
            let input: BasisInput = deserialize_validated(input).unwrap();
            let round_trip = serde_json::to_value(&input).unwrap();
            assert_eq!(deserialize_validated::<BasisInput>(round_trip).unwrap(), input);
            input
        };
        assert_eq!(input(&block).to_basis_set(&test_data()).unwrap(), file);

        // Shells alone don't say whether the potential of the file still belongs to them.
        block.as_object_mut().unwrap().remove("ecp_electrons");
        block.as_object_mut().unwrap().remove("ecp_potentials");
        assert!(matches!(
            input(&block).to_basis_set(&test_data()),
            Err(BasisInputError::UnstatedCorePotential { key }) if key == "I"
        ));
        block["ecp_electrons"] = json!(0);
        let all_electrons = input(&block).to_basis_set(&test_data()).unwrap();
        assert_eq!(all_electrons.core_potential(element("I")), None);
        assert_eq!(all_electrons.shells(element("I")), file.shells(element("I")));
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
