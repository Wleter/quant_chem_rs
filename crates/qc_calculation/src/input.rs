//! The input file of a calculation and its resolution into the data a method needs.

use std::path::Path;

use qc_basis::input::{
    BasisInput,
    BasisInputError,
};
use qc_basis::{
    AoBasisError,
    BasisSet,
};
use qc_molecule::Molecule;
use qc_molecule::input::{
    MoleculeInput,
    MoleculeInputError,
};
use qc_scf::ScfSettings;
use qc_scf::input::{
    ScfInput,
    ScfInputError,
};
use qc_shell::AoBasis;
use qc_symmetry::Symmetry;
use qc_symmetry::input::{
    SymmetryInput,
    SymmetryInputError,
};
use qc_utils::file_hash::file_sha256;
use qc_utils::input::sections_by_tag;
use qc_utils::memory::{
    MemoryBudget,
    MemoryInput,
    MemoryInputError,
};
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use sysinfo::{
    MemoryRefreshKind,
    System,
};
use thiserror::Error;

/// The input file of a calculation.
///
/// Written out with every default (JSON5, entries as in the sections' own documentation):
///
/// ```json5
/// {
///   $schema: "input.schema.json",  // optional, for editors
///   molecule: { charge: 0, multiplicity: 1, xyz_file: "water.xyz" },
///   basis: { file: "cc-pvdz.json" },
///   symmetry: "detect",          // or "none", or { plane: "xz" }
///   memory: [8, "GiB"],          // default: half of the physical memory
///   integrals: { schwarz_threshold: 1e-12 },
///   output: {
///     system: true, orbitals: true, occupation_per_symmetry: true, timings: true,
///     energy_components: false, history: false,
///   },
///   method: "rhf",
///   scf: { /* see qc_scf::input */ },
/// }
/// ```
///
/// Deserialise it with `qc_utils::input::deserialize_validated` to get every schema violation
/// with its location (e.g. `scf.convergence.energy`), then call [`resolve`](Self::resolve).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("unevaluatedProperties" = false))]
pub struct CalculationInput {
    /// The path or URL of the JSON Schema of this file, from which editors offer completion and
    /// checks. It doesn't affect the calculation.
    #[serde(rename = "$schema", default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub schema: Option<String>,
    /// The molecule: atoms, charge and spin multiplicity.
    pub molecule: MoleculeInput,
    /// The basis set.
    pub basis: BasisInput,
    /// Which symmetry of the molecule the calculation uses.
    #[serde(default)]
    pub symmetry: SymmetryInput,
    /// The most memory the large arrays of the calculation may take together, such as
    /// `[8, "GiB"]`. Without it, half of the physical memory of the computer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "MemoryInput")]
    pub memory: Option<MemoryInput>,
    /// How the integrals are computed.
    #[serde(default)]
    pub integrals: IntegralsInput,
    /// Which results are written to the output file.
    #[serde(default)]
    pub output: OutputInput,
    /// The method and its settings.
    #[serde(flatten)]
    pub method: MethodInput,
}

/// The `integrals` section of an input file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct IntegralsInput {
    /// Electron-repulsion integrals whose Schwarz bound `√(ij|ij) √(kl|kl)` is below this are
    /// neither computed nor stored; `0` keeps all of them.
    #[schemars(range(min = 0))]
    pub schwarz_threshold: f64,
}

impl Default for IntegralsInput {
    /// Returns a Schwarz threshold of `1e-12`, small enough for energies to about `1e-10` Eₕ.
    fn default() -> Self {
        Self {
            schwarz_threshold: 1e-12,
        }
    }
}

/// The `output` section of an input file: the optional parts of a
/// [`CalculationOutput`](crate::CalculationOutput).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct OutputInput {
    /// The basis set, basis functions, electrons and symmetry.
    pub system: bool,
    /// The label, energy and occupation of every orbital.
    pub orbitals: bool,
    /// The number of occupied orbitals per symmetry species.
    pub occupation_per_symmetry: bool,
    /// The time each part of the calculation took.
    pub timings: bool,
    /// The kinetic, nuclear-attraction, Coulomb, exchange and nuclear-repulsion energies.
    pub energy_components: bool,
    /// The energy and convergence of every SCF iteration.
    pub history: bool,
}

impl Default for OutputInput {
    /// Returns everything but the energy components and the history.
    fn default() -> Self {
        Self {
            system: true,
            orbitals: true,
            occupation_per_symmetry: true,
            timings: true,
            energy_components: false,
            history: false,
        }
    }
}

/// The `method` entry of an input file, with the section of its settings beside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case")]
#[schemars(transform = sections_by_tag)]
pub enum MethodInput {
    /// Restricted Hartree–Fock of a closed-shell molecule.
    Rhf {
        /// The SCF settings.
        #[serde(default)]
        scf: ScfInput,
    },
}

/// The method of a [`ResolvedInput`], with its settings converted from the input.
#[derive(Clone, Debug, PartialEq)]
pub enum Method {
    /// Restricted Hartree–Fock.
    Rhf {
        /// The SCF settings.
        settings: ScfSettings,
        /// The overlap eigenvalues below which combinations of basis functions are dropped, see
        /// `qc_scf::ScfSystem::new`.
        overlap_threshold: f64,
    },
}

impl Method {
    /// Returns the overlap eigenvalue below which combinations of basis functions are dropped.
    pub fn overlap_threshold(&self) -> f64 {
        match self {
            Self::Rhf { overlap_threshold, .. } => *overlap_threshold,
        }
    }
}

/// Error returned by [`CalculationInput::resolve`]. The message names the section at fault.
#[derive(Debug, Error)]
pub enum CalculationInputError {
    /// The `molecule` section is invalid or its file can't be read.
    #[error("`molecule`: {0}")]
    Molecule(#[from] MoleculeInputError),
    /// The `basis` section is invalid or its file can't be read.
    #[error("`basis`: {0}")]
    Basis(#[from] BasisInputError),
    /// The basis set doesn't fit the molecule, e.g. it has no functions for one of its elements.
    #[error("`basis`: {0}")]
    AoBasis(#[from] AoBasisError),
    /// The molecule doesn't have the given symmetry.
    #[error("`symmetry`: {0}")]
    Symmetry(#[from] SymmetryInputError),
    /// The `scf` section is invalid.
    #[error("`scf`: {0}")]
    Scf(#[from] ScfInputError),
    /// The `memory` entry is invalid.
    #[error("`memory`: {0}")]
    Memory(#[from] MemoryInputError),
    /// No `memory` is given, and the size of the physical memory can't be found out.
    #[error("the size of the physical memory is unknown, so `memory` must be given, e.g. [8, \"GiB\"]")]
    UnknownPhysicalMemory,
}

/// A [`CalculationInput`] with every default filled in, and the data built from it.
#[derive(Debug)]
pub struct ResolvedInput {
    input: CalculationInput,
    molecule: Molecule,
    basis_set: BasisSet,
    ao_basis: AoBasis,
    symmetry: Symmetry,
    memory: MemoryBudget,
    method: Method,
}

impl CalculationInput {
    /// Reads the files the input names, fills in every default and builds the molecule, its
    /// basis, the symmetry, the memory budget and the method's settings.
    ///
    /// Relative paths are resolved against `base_dir`, normally the directory of the input file.
    /// The SHA-256 of each file is recorded beside its path in the resolved input; a hash that is
    /// already given must match. Without `memory`, half of the physical memory is used. Nothing is
    /// computed beyond what the input needs to be checked: no integrals, no symmetry blocks.
    ///
    /// # Errors
    ///
    /// Returns a [`CalculationInputError`] for the first section that is invalid: inconsistent
    /// entries, a file that can't be read, has another hash or doesn't parse, a basis set without
    /// the molecule's elements, a symmetry plane the atoms don't lie in, invalid SCF settings or
    /// memory size, or, without `memory`, an unknown physical memory size.
    pub fn resolve(mut self, base_dir: &Path) -> Result<ResolvedInput, CalculationInputError> {
        // Hashes first, so that the files are checked against them when they are read.
        if let (Some(path), None) = (&self.molecule.xyz_file, &self.molecule.xyz_file_sha256) {
            let hash = file_sha256(&base_dir.join(path)).map_err(MoleculeInputError::from)?;
            self.molecule.xyz_file_sha256 = Some(hash);
        }
        if let (Some(path), None) = (&self.basis.file, &self.basis.file_sha256) {
            let hash = file_sha256(&base_dir.join(path)).map_err(BasisInputError::from)?;
            self.basis.file_sha256 = Some(hash);
        }
        let molecule = self.molecule.to_molecule(base_dir)?;
        let basis_set = self.basis.to_basis_set(base_dir)?;
        let ao_basis = basis_set.ao_basis(&molecule)?;
        let symmetry = self.symmetry.to_symmetry(&molecule, &ao_basis)?;

        let memory = match self.memory {
            Some(memory) => memory,
            None => *self.memory.insert(default_memory()?),
        };
        let memory = MemoryBudget::new(memory.bytes()?);

        let method = match &self.method {
            MethodInput::Rhf { scf } => Method::Rhf {
                settings: scf.to_settings()?,
                overlap_threshold: scf.overlap_threshold,
            },
        };

        Ok(ResolvedInput {
            input: self,
            molecule,
            basis_set,
            ao_basis,
            symmetry,
            memory,
            method,
        })
    }
}

/// Returns half of the physical memory, the default memory limit.
fn default_memory() -> Result<MemoryInput, CalculationInputError> {
    let mut system = System::new();
    system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
    match system.total_memory() / 2 {
        0 => Err(CalculationInputError::UnknownPhysicalMemory),
        bytes => Ok(MemoryInput::from_bytes(bytes)),
    }
}

impl ResolvedInput {
    /// Returns the input with every default filled in: the memory limit, the settings of the
    /// method and the hash of every file. Run again from the same directory, it gives the same
    /// calculation.
    pub fn input(&self) -> &CalculationInput {
        &self.input
    }

    /// Returns the molecule, in bohr.
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }

    /// Returns the basis set the basis functions come from.
    pub fn basis_set(&self) -> &BasisSet {
        &self.basis_set
    }

    /// Returns the basis functions on the atoms of the molecule.
    pub fn ao_basis(&self) -> &AoBasis {
        &self.ao_basis
    }

    /// Returns the symmetry the calculation uses.
    pub fn symmetry(&self) -> &Symmetry {
        &self.symmetry
    }

    /// Returns the memory budget the large arrays of the calculation are reserved from.
    pub fn memory(&self) -> &MemoryBudget {
        &self.memory
    }

    /// Returns the method and its settings.
    pub fn method(&self) -> &Method {
        &self.method
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    use qc_basis::input::BasisInputError;
    use qc_utils::file_hash::FileHashError;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };
    use qc_utils::memory::MemoryUnit;

    use super::*;

    /// SHA-256 of `qc_molecule/test_data/h2o.xyz` and `qc_basis/test_data/cc-pvdz_h_o.json`,
    /// from `sha256sum`.
    const H2O_XYZ_SHA256: &str = "593a2158206f3ec1df0c254a3c5f0fdf68cb46d52df52b478f33df2b2f1323ad";
    const CC_PVDZ_SHA256: &str = "68172d5bf4d4839b93c18792868be67b2c38ede0ce702150868ae9134957bb3b";

    /// The `crates` directory, so that inputs can name the test data of other crates.
    pub(crate) fn crates_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned()
    }

    /// Water in cc-pVDZ from files, with `extra` entries added at the top level.
    pub(crate) fn water_input(extra: &str) -> String {
        format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1, xyz_file: 'qc_molecule/test_data/h2o.xyz' }},
                basis: {{ file: 'qc_basis/test_data/cc-pvdz_h_o.json' }}, method: 'rhf', {extra} }}"
        )
    }

    pub(crate) fn parse(json5_text: &str) -> Result<CalculationInput, InputError> {
        deserialize_validated(json5::from_str(json5_text).unwrap())
    }

    fn resolve(json5_text: &str) -> Result<ResolvedInput, CalculationInputError> {
        parse(json5_text).unwrap().resolve(&crates_dir())
    }

    /// Sorted paths of all schema violations of `json5_text`.
    fn violation_paths(json5_text: &str) -> Vec<String> {
        match parse(json5_text) {
            Err(InputError::Schema(violations)) => {
                let mut paths: Vec<String> = violations.into_iter().map(|v| v.path).collect();
                paths.sort_unstable();
                paths
            }
            other => panic!("expected schema violations, got {other:?}"),
        }
    }

    #[test]
    fn test_defaults_are_filled_in() {
        let resolved = resolve(&water_input("")).unwrap();
        let input = resolved.input();

        assert_eq!(input.molecule.xyz_file_sha256.as_deref(), Some(H2O_XYZ_SHA256));
        assert_eq!(input.basis.file_sha256.as_deref(), Some(CC_PVDZ_SHA256));
        assert_eq!(input.symmetry, SymmetryInput::Detect);
        assert_eq!(input.integrals.schwarz_threshold, 1e-12);
        assert_eq!(input.output, OutputInput::default());
        assert_eq!(
            input.method,
            MethodInput::Rhf {
                scf: ScfInput::default()
            }
        );

        let mut system = System::new();
        system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        let half = system.total_memory() / 2;
        assert_eq!(input.memory, Some(MemoryInput::from_bytes(half)));
        assert_eq!(resolved.memory().limit() as u64, half);

        assert_eq!(resolved.molecule().atoms().len(), 3);
        assert_eq!(resolved.ao_basis().n_functions(), 24);
        assert!(matches!(resolved.symmetry(), Symmetry::Planar(_)));
        assert_eq!(
            resolved.method(),
            &Method::Rhf {
                settings: ScfInput::default().to_settings().unwrap(),
                overlap_threshold: 1e-8,
            }
        );
    }

    #[test]
    fn test_resolved_input_resolves_to_itself() {
        let text = water_input("symmetry: 'none', memory: [1.5, 'GiB'], scf: { guess: 'core' }");
        let first = resolve(&text).unwrap();
        assert_eq!(first.memory().limit(), 3 << 29);

        let value = serde_json::to_value(first.input()).unwrap();
        let second: CalculationInput = deserialize_validated(value).unwrap();
        let second = second.resolve(&crates_dir()).unwrap();

        assert_eq!(second.input(), first.input());
        assert_eq!(second.molecule(), first.molecule());
        assert_eq!(second.ao_basis(), first.ao_basis());
        assert_eq!(second.symmetry(), &Symmetry::None);
        assert_eq!(second.method(), first.method());
        assert_eq!(second.memory().limit(), first.memory().limit());
    }

    #[test]
    fn test_schema_violations_keep_their_paths() {
        let paths = violation_paths(&water_input(
            "colour: 'red', memory: [8, 'GB'], integrals: { schwarz_threshold: -1 },
             output: { history: 1 },
             scf: { convergence: { energy: [-1e-10, 'Hartree'] } }",
        ));
        assert_eq!(
            paths,
            [
                "(root)",
                "integrals.schwarz_threshold",
                "memory.1",
                "output.history",
                "scf.convergence.energy.0"
            ]
        );

        assert_eq!(
            violation_paths(&water_input("").replace("multiplicity: 1", "multiplicity: 0")),
            ["molecule.multiplicity"]
        );
        assert_eq!(violation_paths(&water_input("").replace("'rhf'", "'ccsd'")), ["method"]);
        assert_eq!(violation_paths(&water_input("").replace("method: 'rhf',", "")), ["(root)"]);
    }

    #[test]
    fn test_resolve_errors() {
        // The atoms of `h2o.xyz` are in the yz plane.
        assert!(resolve(&water_input("symmetry: { plane: 'yz' }")).is_ok());
        let error = resolve(&water_input("symmetry: { plane: 'xy' }")).unwrap_err();
        assert!(matches!(error, CalculationInputError::Symmetry(_)), "{error:?}");
        assert_eq!(violation_paths(&water_input("symmetry: { plane: 'z' }")), ["symmetry.plane"]);

        let wrong_hash = "0".repeat(64);
        let error = resolve(&water_input("").replace("h2o.xyz'", &format!("h2o.xyz', xyz_file_sha256: '{wrong_hash}'")))
            .unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::Molecule(MoleculeInputError::FileHash(FileHashError::Mismatch { .. }))
            ),
            "{error:?}"
        );
        assert!(error.to_string().starts_with("`molecule`: `"), "{error}");

        let error = resolve(&water_input("").replace("cc-pvdz_h_o", "missing")).unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::Basis(BasisInputError::FileHash(FileHashError::Read { .. }))
            ),
            "{error:?}"
        );

        let nitrogen = water_input("").replace(
            "xyz_file: 'qc_molecule/test_data/h2o.xyz'",
            "unit: 'bohr', atoms: [{ element: 'N', position: [0, 0, 0] }, { element: 'N', position: [0, 0, 2.07] }]",
        );
        assert!(matches!(
            resolve(&nitrogen).unwrap_err(),
            CalculationInputError::AoBasis(AoBasisError::Element { atom: 0, .. })
        ));

        let error = resolve(&water_input(
            "scf: { damping: { factor: 0.5, until_iteration: 3, while_commutator_above: [0.1, 'Hartree'] } }",
        ))
        .unwrap_err();
        assert!(matches!(error, CalculationInputError::Scf(ScfInputError::TwoConditions(_))));

        let mut input = parse(&water_input("")).unwrap();
        input.memory = Some(MemoryInput(0.0, MemoryUnit::GiB));
        assert!(matches!(
            input.resolve(&crates_dir()).unwrap_err(),
            CalculationInputError::Memory(MemoryInputError::NotPositive(_))
        ));
    }

    #[test]
    fn test_method_selects_its_section() {
        let schema = serde_json::to_value(schemars::schema_for!(CalculationInput)).unwrap();
        assert_eq!(schema["properties"]["method"]["oneOf"][0]["const"], "rhf");
        assert_eq!(schema["unevaluatedProperties"], false);
    }
}
