//! The electron-repulsion integrals of a calculation: the `integrals` section of the input, and the
//! builder of Coulomb and exchange matrices it selects.

use std::error::Error;
use std::fmt;
use std::path::Path;

use qc_basis::input::{
    BasisInput,
    BasisInputError,
};
use qc_basis::{
    AoBasisError,
    BasisSet,
};
use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
    EriFactors,
    EriTensor,
};
use qc_jk::{
    BlockJk,
    FactorizedBlockJk,
    FactorizedJk,
    InCoreJk,
    JkBuilder,
};
use qc_molecule::Molecule;
use qc_orbital_integrals::{
    BlockSource,
    EriSource,
};
use qc_shell::AoBasis;
use qc_symmetry::{
    Block,
    SymmetryAdaptedBasis,
};
use qc_utils::file_hash::file_sha256;
use qc_utils::memory::MemoryBudget;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

/// The `integrals` section of an input file: how the electron-repulsion integrals are held in
/// memory.
///
/// ```json5
/// integrals: { storage: "exact", schwarz_threshold: 1e-12 }     // the default
/// integrals: { storage: "cholesky", cholesky_threshold: 1e-6 }
/// integrals: { storage: "density_fitting", auxiliary_basis: { generate: "autoaux" } }
/// integrals: { storage: "density_fitting", auxiliary_basis: { file: "def2-universal-jkfit.json" } }
/// ```
///
/// Each of the other entries belongs to one `storage` and is an error with another, where it would
/// have no effect.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct IntegralsInput {
    /// The form in which the integrals are held in memory.
    pub storage: IntegralStorage,
    /// Only with `storage: "exact"`: integrals whose Schwarz bound `√(ij|ij) √(kl|kl)` is below
    /// this are neither computed nor stored; `0` keeps all of them. The default `1e-12` is small
    /// enough for energies to about `1e-10` Eₕ.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64", range(min = 0))]
    pub schwarz_threshold: Option<f64>,
    /// Only with `storage: "cholesky"`: the largest error of an integral, in Eₕ, by default `1e-6`.
    /// The error of the energy is of about this size.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64", extend("exclusiveMinimum" = 0))]
    pub cholesky_threshold: Option<f64>,
    /// Only with `storage: "density_fitting"`: the auxiliary basis set. Without it, one is
    /// generated from the `basis`, `{ generate: "autoaux" }`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "AuxiliaryBasisInput")]
    pub auxiliary_basis: Option<AuxiliaryBasisInput>,
}

/// The `storage` entry of the `integrals`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IntegralStorage {
    /// The integrals themselves, about `N⁴/8` numbers for `N` basis functions. Except for coupled
    /// cluster of open shells, only those that don't vanish by symmetry are stored, down to an
    /// eighth of them.
    #[default]
    Exact,
    /// A Cholesky decomposition, which approximates the integrals to a given accuracy with fewer
    /// numbers. The energy has steps of about the size of its error along a scan. Numbers that
    /// vanish by symmetry are left out as for `exact`, and the `symmetry` changes the energy by
    /// about its error.
    Cholesky,
    /// Products of basis functions expanded in an auxiliary basis set. The error depends on that
    /// basis set and is smooth along a scan. Numbers that vanish by symmetry are left out as for
    /// `exact`.
    DensityFitting,
}

impl fmt::Display for IntegralStorage {
    /// Writes the value as in the input.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Exact => "exact",
            Self::Cholesky => "cholesky",
            Self::DensityFitting => "density_fitting",
        })
    }
}

/// The `auxiliary_basis` of the `integrals`: either `generate`, or the entries of a `basis`
/// section.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("unevaluatedProperties" = false))]
pub struct AuxiliaryBasisInput {
    /// The rules by which the auxiliary basis set is generated from the `basis`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "GeneratedAuxiliaryBasis")]
    pub generate: Option<GeneratedAuxiliaryBasis>,
    /// A given auxiliary basis set. It must be made for exchange as well ("JK-fit").
    #[serde(flatten)]
    pub basis: BasisInput,
}

/// The `generate` entry of an `auxiliary_basis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GeneratedAuxiliaryBasis {
    /// The AutoAux rules, see [`BasisSet::autoaux`].
    Autoaux,
}

/// Why the `integrals` section of an input is invalid.
#[derive(Debug, Error)]
pub enum IntegralsInputError {
    /// An entry is given that the `storage` doesn't use.
    #[error("`{entry}` has no effect with `storage: \"{storage}\"`, only with \"{needed}\"")]
    UnusedEntry {
        /// The name of the entry.
        entry: &'static str,
        /// The storage in the input.
        storage: IntegralStorage,
        /// The storage the entry belongs to.
        needed: IntegralStorage,
    },
    /// The auxiliary basis set is to be generated, but one is given too.
    #[error("`auxiliary_basis`: with `generate`, no other entry can be given")]
    GeneratedAndGiven,
    /// The `auxiliary_basis` names no basis set.
    #[error("`auxiliary_basis`: give `generate: \"autoaux\"`, a `file` or inline `elements`")]
    NoAuxiliaryBasis,
    /// The given auxiliary basis set is invalid or its file can't be read.
    #[error("`auxiliary_basis`: {0}")]
    AuxiliaryBasis(#[from] BasisInputError),
    /// The auxiliary basis set doesn't fit the molecule, e.g. it has no functions for one of its
    /// elements.
    #[error("`auxiliary_basis`: {0}")]
    AuxiliaryFunctions(#[from] AoBasisError),
}

impl IntegralsInput {
    /// Fills in the default of every entry the storage uses, and the hash of the file of the
    /// auxiliary basis set.
    ///
    /// # Errors
    ///
    /// Returns an [`IntegralsInputError`] if there is an entry the storage doesn't use, or if the
    /// file can't be read.
    pub(crate) fn fill_defaults(&mut self, base_dir: &Path) -> Result<(), IntegralsInputError> {
        let entries = [
            ("schwarz_threshold", self.schwarz_threshold.is_some(), IntegralStorage::Exact),
            (
                "cholesky_threshold",
                self.cholesky_threshold.is_some(),
                IntegralStorage::Cholesky,
            ),
            (
                "auxiliary_basis",
                self.auxiliary_basis.is_some(),
                IntegralStorage::DensityFitting,
            ),
        ];
        for (entry, is_given, needed) in entries {
            if is_given && self.storage != needed {
                return Err(IntegralsInputError::UnusedEntry {
                    entry,
                    storage: self.storage,
                    needed,
                });
            }
        }
        match self.storage {
            IntegralStorage::Exact => {
                self.schwarz_threshold.get_or_insert(EriTensor::DEFAULT_SCREENING_THRESHOLD);
            }
            IntegralStorage::Cholesky => {
                self.cholesky_threshold.get_or_insert(EriFactors::DEFAULT_CHOLESKY_THRESHOLD);
            }
            IntegralStorage::DensityFitting => {
                let auxiliary = self.auxiliary_basis.get_or_insert(AuxiliaryBasisInput {
                    generate: Some(GeneratedAuxiliaryBasis::Autoaux),
                    ..AuxiliaryBasisInput::default()
                });
                if let (Some(path), None) = (&auxiliary.basis.file, &auxiliary.basis.file_sha256) {
                    let hash = file_sha256(&base_dir.join(path)).map_err(BasisInputError::from)?;
                    auxiliary.basis.file_sha256 = Some(hash);
                }
            }
        }
        Ok(())
    }

    /// Returns the integrals this section describes, for the basis set `basis_set`. The
    /// [defaults](Self::fill_defaults) must be filled in.
    ///
    /// # Errors
    ///
    /// Returns an [`IntegralsInputError`] if the auxiliary basis set is invalid.
    pub(crate) fn to_integrals(
        &self,
        base_dir: &Path,
        basis_set: &BasisSet,
    ) -> Result<Integrals<BasisSet>, IntegralsInputError> {
        Ok(match self.storage {
            IntegralStorage::Exact => Integrals::Exact {
                schwarz_threshold: self.schwarz_threshold.expect("the defaults are filled in"),
            },
            IntegralStorage::Cholesky => Integrals::Cholesky {
                threshold: self.cholesky_threshold.expect("the defaults are filled in"),
            },
            IntegralStorage::DensityFitting => {
                let auxiliary = self.auxiliary_basis.as_ref().expect("the defaults are filled in");
                Integrals::DensityFitting {
                    auxiliary: auxiliary.to_basis_set(base_dir, basis_set)?,
                }
            }
        })
    }
}

impl AuxiliaryBasisInput {
    /// Reads the auxiliary basis set, or generates it from `basis_set`.
    fn to_basis_set(&self, base_dir: &Path, basis_set: &BasisSet) -> Result<BasisSet, IntegralsInputError> {
        match self.generate {
            Some(_) if self.basis != BasisInput::default() => Err(IntegralsInputError::GeneratedAndGiven),
            Some(GeneratedAuxiliaryBasis::Autoaux) => Ok(basis_set.autoaux()),
            None if self.basis == BasisInput::default() => Err(IntegralsInputError::NoAuxiliaryBasis),
            None => Ok(self.basis.to_basis_set(base_dir)?),
        }
    }
}

/// The electron-repulsion integrals to compute, with an auxiliary basis `A`: the [`BasisSet`], or
/// the [`AoBasis`] of its functions on the atoms of a molecule.
#[derive(Clone, Debug)]
pub(crate) enum Integrals<A> {
    /// The integrals themselves, see [`EriBlocks::compute`] and [`EriTensor::compute`].
    Exact { schwarz_threshold: f64 },
    /// See [`EriFactorBlocks::cholesky`] and [`EriFactors::cholesky`].
    Cholesky { threshold: f64 },
    /// See [`EriFactorBlocks::density_fitting`] and [`EriFactors::density_fitting`].
    DensityFitting { auxiliary: A },
}

impl Integrals<BasisSet> {
    /// Places the auxiliary functions on the atoms of `molecule`.
    pub(crate) fn on_molecule(&self, molecule: &Molecule) -> Result<Integrals<AoBasis>, IntegralsInputError> {
        Ok(match self {
            &Self::Exact { schwarz_threshold } => Integrals::Exact { schwarz_threshold },
            &Self::Cholesky { threshold } => Integrals::Cholesky { threshold },
            Self::DensityFitting { auxiliary } => Integrals::DensityFitting {
                auxiliary: auxiliary.ao_basis(molecule)?,
            },
        })
    }
}

impl Integrals<AoBasis> {
    /// Computes the integrals over the functions of `adapted` within the memory `budget`.
    ///
    /// They are held in the symmetry blocks of `adapted`, unless a coupled-cluster calculation for
    /// an open shell is to follow (`for_open_shell_coupled_cluster`), which takes them over the
    /// basis functions.
    ///
    /// The last result is a warning if auxiliary functions were left out as linearly dependent.
    pub(crate) fn compute<'a>(
        &self,
        adapted: &'a SymmetryAdaptedBasis<'a>,
        for_open_shell_coupled_cluster: bool,
        budget: &MemoryBudget,
    ) -> Result<(ComputedIntegrals<'a>, IntegralsSummary, Option<String>), Box<dyn Error>> {
        let basis = adapted.basis();
        let exact = |elements: &[f64]| IntegralsSummary {
            storage: IntegralStorage::Exact,
            memory_bytes: size_of_val(elements),
            n_vectors: None,
            n_auxiliary_functions: None,
        };
        let factorized = |storage, n_elements: usize, n_vectors, n_auxiliary| IntegralsSummary {
            storage,
            memory_bytes: n_elements * size_of::<f64>(),
            n_vectors: Some(n_vectors),
            n_auxiliary_functions: n_auxiliary,
        };
        let plain = |storage, factors: EriFactors<'a>, n_auxiliary| {
            let summary = factorized(storage, factors.as_slice().len(), factors.n_vectors(), n_auxiliary);
            (ComputedIntegrals::Factorized(FactorizedJk::new(factors)), summary)
        };
        let in_blocks = |storage, factors: EriFactorBlocks<'a>, n_auxiliary| {
            let n_elements = factors.blocks().map(|block| block.as_slice().len()).sum();
            let summary = factorized(storage, n_elements, factors.n_vectors(), n_auxiliary);
            let jk = Box::new(FactorizedBlockJk::new(factors));
            (ComputedIntegrals::FactorBlocks(jk), summary)
        };
        let mut warning = None;
        let (integrals, summary) = match self {
            &Self::Exact { schwarz_threshold } if for_open_shell_coupled_cluster => {
                let eri = EriTensor::compute(basis, schwarz_threshold, budget)?;
                let summary = exact(eri.as_slice());
                (ComputedIntegrals::Exact(InCoreJk::new(eri)), summary)
            }
            &Self::Exact { schwarz_threshold } => {
                let eri = EriBlocks::compute(adapted, schwarz_threshold, budget)?;
                let summary = exact(eri.as_slice());
                (ComputedIntegrals::Blocks(Box::new(BlockJk::new(eri))), summary)
            }
            &Self::Cholesky { threshold } => {
                let storage = IntegralStorage::Cholesky;
                if for_open_shell_coupled_cluster {
                    plain(storage, EriFactors::cholesky(basis, threshold, budget)?, None)
                } else {
                    in_blocks(storage, EriFactorBlocks::cholesky(adapted, threshold, budget)?, None)
                }
            }
            Self::DensityFitting { auxiliary } => {
                let (storage, n_auxiliary) = (IntegralStorage::DensityFitting, Some(auxiliary.n_functions()));
                if for_open_shell_coupled_cluster {
                    let factors = EriFactors::density_fitting(basis, auxiliary, budget)?;
                    warning = dependence_warning(auxiliary.n_functions() - factors.n_vectors());
                    plain(storage, factors, n_auxiliary)
                } else {
                    let auxiliary = SymmetryAdaptedBasis::new(adapted.symmetry(), auxiliary);
                    let factors = EriFactorBlocks::density_fitting(adapted, &auxiliary, budget)?;
                    // Those with the irrep of no product of two functions are left out too, which
                    // changes nothing.
                    let has_products =
                        |block: &&Block| factors.blocks().any(|vectors| vectors.irrep == block.label().irrep());
                    let blocks = auxiliary.blocks().iter().filter(has_products);
                    let n_needed: usize = blocks.map(|block| block.functions().len()).sum();
                    warning = dependence_warning(n_needed - factors.n_vectors());
                    in_blocks(storage, factors, n_auxiliary)
                }
            }
        };
        Ok((integrals, summary, warning))
    }
}

/// The electron-repulsion integrals in memory.
#[derive(Debug)]
pub(crate) enum ComputedIntegrals<'a> {
    /// Over the basis functions.
    Exact(InCoreJk<'a>),
    /// Over symmetry-adapted functions, in symmetry blocks.
    Blocks(Box<BlockJk<'a>>),
    /// Vectors over the basis functions.
    Factorized(FactorizedJk<'a>),
    /// Vectors over symmetry-adapted functions, in symmetry blocks.
    FactorBlocks(Box<FactorizedBlockJk<'a>>),
}

impl<'a> ComputedIntegrals<'a> {
    /// Returns the builder of Coulomb and exchange matrices from the integrals.
    pub(crate) fn jk(&mut self) -> &mut (dyn JkBuilder + 'a) {
        match self {
            Self::Exact(jk) => jk,
            Self::Blocks(jk) => jk.as_mut(),
            Self::Factorized(jk) => jk,
            Self::FactorBlocks(jk) => jk.as_mut(),
        }
    }

    /// Returns the integrals for MP2 and for coupled cluster of a closed shell.
    pub(crate) fn blocks(&self) -> BlockSource<'_> {
        match self {
            Self::Exact(jk) => jk.eri().into(),
            Self::Blocks(jk) => jk.eri().into(),
            Self::Factorized(jk) => jk.factors().into(),
            Self::FactorBlocks(jk) => jk.factors().into(),
        }
    }

    /// Returns the integrals for coupled cluster of an open shell.
    ///
    /// # Panics
    ///
    /// Panics if they were not computed for it, see [`Integrals::compute`].
    pub(crate) fn eri(&self) -> EriSource<'_> {
        match self {
            Self::Exact(jk) => jk.eri().into(),
            Self::Factorized(jk) => jk.factors().into(),
            Self::Blocks(_) | Self::FactorBlocks(_) => {
                panic!("the integrals were not computed for coupled cluster of an open shell")
            }
        }
    }
}

/// The electron-repulsion integrals a calculation used.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct IntegralsSummary {
    /// The form in which they were held in memory.
    pub storage: IntegralStorage,
    /// The memory they took, in bytes.
    pub memory_bytes: usize,
    /// The number of vectors of the Cholesky decomposition or the density fitting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub n_vectors: Option<usize>,
    /// The number of functions in the auxiliary basis, with density fitting. It is larger than
    /// `n_vectors` if combinations of them were left out as linearly dependent, or functions
    /// because their integrals with all products of two basis functions vanish by symmetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub n_auxiliary_functions: Option<usize>,
}

/// Returns a warning if `n_dropped` combinations of auxiliary functions were left out as linearly
/// dependent and this number is not zero.
fn dependence_warning(n_dropped: usize) -> Option<String> {
    (n_dropped > 0).then(|| {
        format!(
            "{n_dropped} combinations of auxiliary functions were left out as linearly dependent; where this number \
             changes between geometries, the energy can have small steps"
        )
    })
}

#[cfg(test)]
mod tests {
    use qc_molecule::{
        Atom,
        Element,
    };
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_symmetry::Symmetry;
    use qc_utils::file_hash::FileHashError;

    use super::*;
    use crate::input::tests::{
        crates_dir,
        parse,
        resolve_single_point,
        violation_paths,
        water_input,
    };
    use crate::{
        CalculationInputError,
        ResolvedInput,
    };

    const JKFIT: &str = "file: 'qc_basis/test_data/def2-universal-jkfit_h_o.json'";
    /// SHA-256 of this file, from `sha256sum`.
    const JKFIT_SHA256: &str = "c9c1860b236dd90a875e881ccd8cc11242a976d96dde7dafa806d1a9b81fd558";

    /// Resolves the input of water with the given entries of `integrals`.
    fn resolve(integrals: &str) -> Result<ResolvedInput, CalculationInputError> {
        let input = parse(&water_input(&format!("integrals: {{ {integrals} }}"))).unwrap();
        resolve_single_point(input, &crates_dir())
    }

    fn resolve_error(integrals: &str) -> IntegralsInputError {
        match resolve(integrals).unwrap_err() {
            CalculationInputError::Integrals(error) => error,
            other => panic!("expected an error in `integrals`, got {other:?}"),
        }
    }

    #[test]
    fn test_defaults_of_each_storage() {
        let generated = AuxiliaryBasisInput {
            generate: Some(GeneratedAuxiliaryBasis::Autoaux),
            ..AuxiliaryBasisInput::default()
        };
        for (entries, expected) in [
            (
                "",
                IntegralsInput {
                    schwarz_threshold: Some(1e-12),
                    ..IntegralsInput::default()
                },
            ),
            (
                "storage: 'cholesky'",
                IntegralsInput {
                    storage: IntegralStorage::Cholesky,
                    cholesky_threshold: Some(1e-6),
                    ..IntegralsInput::default()
                },
            ),
            (
                "storage: 'density_fitting'",
                IntegralsInput {
                    storage: IntegralStorage::DensityFitting,
                    auxiliary_basis: Some(generated),
                    ..IntegralsInput::default()
                },
            ),
        ] {
            assert_eq!(resolve(entries).unwrap().input().integrals, expected, "{entries}");
        }
    }

    #[test]
    fn test_resolved_input_resolves_to_itself() {
        for entries in [
            "storage: 'cholesky', cholesky_threshold: 1e-4",
            "storage: 'density_fitting'",
            &format!("storage: 'density_fitting', auxiliary_basis: {{ {JKFIT} }}"),
        ] {
            let first = resolve(entries).unwrap();
            let written = serde_json::to_string(first.input()).unwrap();
            let second = resolve_single_point(parse(&written).unwrap(), &crates_dir()).unwrap();
            assert_eq!(second.input(), first.input(), "{entries}");
        }
    }

    #[test]
    fn test_auxiliary_basis_file() {
        let entries = format!("storage: 'density_fitting', auxiliary_basis: {{ {JKFIT} }}");
        let resolved = resolve(&entries).unwrap();
        let auxiliary = resolved.input().integrals.auxiliary_basis.as_ref().unwrap();
        assert_eq!(auxiliary.basis.file_sha256.as_deref(), Some(JKFIT_SHA256));

        let wrong_hash = entries.replace(JKFIT, &format!("{JKFIT}, file_sha256: '{}'", "0".repeat(64)));
        let error = resolve_error(&wrong_hash);
        assert!(
            matches!(
                error,
                IntegralsInputError::AuxiliaryBasis(BasisInputError::FileHash(FileHashError::Mismatch { .. }))
            ),
            "{error:?}"
        );
    }

    #[test]
    fn test_unused_entries_are_errors() {
        for (entries, message) in [
            (
                "cholesky_threshold: 1e-6",
                "`integrals`: `cholesky_threshold` has no effect with `storage: \"exact\"`, only with \"cholesky\"",
            ),
            (
                "storage: 'density_fitting', schwarz_threshold: 1e-12",
                "`integrals`: `schwarz_threshold` has no effect with `storage: \"density_fitting\"`, only with \"exact\"",
            ),
            (
                "storage: 'cholesky', auxiliary_basis: { generate: 'autoaux' }",
                "`integrals`: `auxiliary_basis` has no effect with `storage: \"cholesky\"`, only with \"density_fitting\"",
            ),
        ] {
            assert_eq!(resolve(entries).unwrap_err().to_string(), message);
        }
    }

    #[test]
    fn test_invalid_auxiliary_basis() {
        let error =
            |auxiliary: &str| resolve_error(&format!("storage: 'density_fitting', auxiliary_basis: {{ {auxiliary} }}"));
        assert!(matches!(
            error(&format!("generate: 'autoaux', {JKFIT}")),
            IntegralsInputError::GeneratedAndGiven
        ));
        assert!(matches!(error(""), IntegralsInputError::NoAuxiliaryBasis));
        // Functions for oxygen only.
        let oxygen = "elements: { O: { electron_shells: [{ function_type: 'gto', angular_momentum: [0], exponents: [1], coefficients: [[1]] }] } }";
        assert!(matches!(
            error(oxygen),
            IntegralsInputError::AuxiliaryFunctions(AoBasisError::Element { atom: 1, .. })
        ));
    }

    #[test]
    fn test_schema_violations_keep_their_paths() {
        for (entries, path) in [
            ("storage: 'fitted'", "integrals.storage"),
            ("storage: 'cholesky', cholesky_threshold: 0", "integrals.cholesky_threshold"),
            ("threshold: 1", "integrals"),
            (
                "auxiliary_basis: { generate: 'autoabs' }",
                "integrals.auxiliary_basis.generate",
            ),
            ("auxiliary_basis: { files: 'a.json' }", "integrals.auxiliary_basis"),
            ("auxiliary_basis: { file: 1 }", "integrals.auxiliary_basis.file"),
        ] {
            assert_eq!(
                violation_paths(&water_input(&format!("integrals: {{ {entries} }}"))),
                [path],
                "{entries}"
            );
        }
    }

    #[test]
    fn test_warning_about_dropped_functions() {
        // Two s functions and a p shell for H2, whose basis functions are of s type, so that the
        // products have no irreps of functions perpendicular to the axis.
        let center = |z| [0.0, 0.0, z];
        let shell = |z, l, exponent| Shell::new(center(z), l, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap();
        let basis = AoBasis::new(vec![shell(0.0, 0, 0.8), shell(1.4, 0, 0.8)]);
        let single: Vec<Shell> = [0.0, 1.4]
            .iter()
            .flat_map(|&z| [shell(z, 0, 1.6), shell(z, 1, 1.1)])
            .collect();
        let double = [single.as_slice(), &single].concat();
        let hydrogen = Element::from_symbol("H").unwrap();
        let atoms = [0.0, 1.4].map(|z| Atom::new(hydrogen, center(z)));
        let hydrogen = Molecule::new(atoms.to_vec(), 0, 1).unwrap();
        let detected = Symmetry::detect(&hydrogen, &basis);
        for (symmetry, n_vectors, n_dropped) in [(&detected, 4, 4), (&Symmetry::None, 8, 8)] {
            let adapted = SymmetryAdaptedBasis::new(symmetry, &basis);
            for (shells, expected) in [(&single, None), (&double, Some(n_dropped))] {
                let auxiliary = AoBasis::new(shells.clone());
                let (_, summary, warning) = Integrals::DensityFitting { auxiliary }
                    .compute(&adapted, false, &MemoryBudget::unlimited())
                    .unwrap();
                assert_eq!(
                    (summary.n_vectors, summary.n_auxiliary_functions),
                    (Some(n_vectors), Some(shells.len() / 2 * 4))
                );
                match expected {
                    None => assert_eq!(warning, None),
                    Some(n) => assert!(warning.unwrap().starts_with(&format!("{n} combinations"))),
                }
            }
        }
    }
}
