//! Serde types of the Basis Set Exchange "complete" JSON format.
//!
//! The types follow the BSE JSON Schema (`complete-schema.json` and `common-definitions.json`
//! in the `basis_set_exchange` repository, schema version 0.1): every required field must be
//! present and unknown fields are rejected. Metadata that no calculation uses (descriptions,
//! references, tags, …) is checked for presence and type only.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BseFile {
    #[allow(dead_code, reason = "only its value `complete` is checked, by deserialisation")]
    pub(crate) molssi_bse_schema: SchemaInfo,
    pub(crate) name: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) names: Vec<String>,
    pub(crate) version: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) description: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) revision_date: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) revision_description: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) family: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) tags: Vec<String>,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) role: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) auxiliaries: BTreeMap<String, Auxiliary>,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) function_types: Vec<String>,
    /// Keyed by the atomic number as a string, e.g. `"8"`.
    pub(crate) elements: BTreeMap<String, BseElement>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SchemaInfo {
    #[allow(dead_code, reason = "checked by deserialisation")]
    schema_type: SchemaType,
    #[allow(dead_code, reason = "required by the schema, unused")]
    schema_version: String,
}

/// Only the "complete" format holds the full basis data; the other BSE formats are components
/// of the library's internal database.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SchemaType {
    Complete,
}

/// An auxiliary basis name, or several.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Auxiliary {
    One(#[allow(dead_code, reason = "unused")] String),
    Many(#[allow(dead_code, reason = "unused")] Vec<String>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BseElement {
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) references: Vec<Reference>,
    pub(crate) electron_shells: Option<Vec<BseShell>>,
    pub(crate) ecp_electrons: Option<u32>,
    pub(crate) ecp_potentials: Option<Vec<BsePotential>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Reference {
    #[allow(dead_code, reason = "required by the schema, unused")]
    reference_description: String,
    #[allow(dead_code, reason = "required by the schema, unused")]
    reference_keys: Vec<String>,
}

/// One shell entry: a fused shell (several angular momenta, one coefficient row each, e.g. sp)
/// or a general contraction (one angular momentum, one coefficient row per contracted
/// function). Numbers are strings to keep the digits of the source.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BseShell {
    pub(crate) function_type: FunctionType,
    #[allow(dead_code, reason = "required by the schema, unused")]
    pub(crate) region: String,
    pub(crate) angular_momentum: Vec<usize>,
    pub(crate) exponents: Vec<String>,
    pub(crate) coefficients: Vec<Vec<String>>,
}

/// One part of an effective core potential: the terms `c r^{n−2} exp(−ζ r²)` for one angular
/// momentum, with `n` from `r_exponents`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BsePotential {
    #[allow(dead_code, reason = "only its value is checked, by deserialisation")]
    pub(crate) ecp_type: PotentialType,
    pub(crate) angular_momentum: Vec<usize>,
    pub(crate) r_exponents: Vec<u32>,
    pub(crate) gaussian_exponents: Vec<String>,
    pub(crate) coefficients: Vec<Vec<String>>,
}

/// The type of an effective core potential, as named in BSE files.
///
/// Used in basis-set files and in inline potentials of the input (see
/// [`InlinePotential`](crate::input::InlinePotential)). Spin-orbit potentials (`spinorbit_ecp`) are
/// not supported.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PotentialType {
    /// A potential without spin-orbit coupling (`scalar_ecp`).
    ScalarEcp,
}

/// The type of the functions of a shell entry, as named in BSE files.
///
/// Used in basis-set files and in inline shells of the input (see
/// [`InlineShell`](crate::input::InlineShell)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FunctionType {
    /// Gaussian functions without a stated Cartesian or spherical form (`gto`). Such shells
    /// with `l ≥ 2` need the `function_type` of the basis input.
    Gto,
    /// Spherical Gaussian functions (`gto_spherical`).
    GtoSpherical,
    /// Cartesian Gaussian functions (`gto_cartesian`).
    GtoCartesian,
    /// Slater-type functions (`sto`), not supported: elements using them can't be used.
    Sto,
}
