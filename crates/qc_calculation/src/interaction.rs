//! Interaction energies between parts of a molecule: the `interaction` section of the input, the
//! calculations of the parts, and the energies in the output.

use std::path::Path;

use log::info;
use qc_basis::BasisSet;
use qc_molecule::Molecule;
use qc_molecule::input::{
    AtomInput,
    MoleculeInput,
};
use qc_symmetry::Symmetry;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

use crate::input::Resources;
use crate::integrals::Integrals;
use crate::run::Solution;
use crate::{
    CalculationInput,
    CalculationInputError,
    ConvergenceSummary,
    CorrelationSummary,
    Energies,
    MethodInput,
    OccupationPerSymmetry,
    OutputInput,
    ProgramInfo,
    ResolvedInput,
    RunInfo,
    Status,
};

/// The `interaction` section of an input file: the parts of the molecule between which the
/// interaction energy is computed.
///
/// ```json5
/// // He and H2, with the atoms in the order He, H, H
/// interaction: {
///   fragments: [
///     { atoms: [1], charge: 0, multiplicity: 1 },
///     { atoms: [2, 3], charge: 0, multiplicity: 1 },
///   ],
/// }
/// ```
///
/// The interaction energy is that of the whole molecule minus those of the fragments, each at its
/// geometry in the molecule. It doesn't include the energy that changes the fragments from their
/// own equilibrium geometries to these.
///
/// In the calculation of a fragment, the atoms of the others are ghost atoms, so that all
/// calculations have the same basis functions. This is the counterpoise correction of Boys and
/// Bernardi (<https://doi.org/10.1080/00268977000101561>): with only its own functions, a fragment
/// would have a higher energy in comparison with the molecule, where it also uses those of the
/// others, and the interaction would seem too strong.
///
/// The fragments have the settings of the molecule except those given for each. An
/// `scf.occupation` is only that of the molecule. In a scan, `start` and `occupation` apply to each
/// fragment as to the molecule: it starts from its own density at the earlier point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InteractionInput {
    /// The fragments. Every atom belongs to exactly one, except ghost atoms, which belong to none
    /// and are part of every calculation.
    #[schemars(length(min = 2))]
    pub fragments: Vec<FragmentInput>,
}

/// One of the [`fragments`](InteractionInput::fragments).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FragmentInput {
    /// The numbers of its atoms, from 1 in the order of the geometry. In a scan with `jacobi`
    /// coordinates, the atom is 1 and those of the diatom are 2 and 3.
    #[schemars(length(min = 1), inner(range(min = 1)))]
    pub atoms: Vec<usize>,
    /// Its charge in units of the elementary charge. The charges of the fragments add up to that of
    /// the molecule.
    pub charge: i32,
    /// Its spin multiplicity 2S + 1.
    #[schemars(range(min = 1))]
    pub multiplicity: u32,
    /// The number of its occupied orbitals per symmetry species, in the form of `scf.occupation`
    /// for the method. Without it, the orbitals of lowest energy are occupied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "OccupationPerSymmetry")]
    pub occupation: Option<OccupationPerSymmetry>,
}

/// Why the `interaction` section of an input is invalid. Fragments and atoms are numbered from 1.
#[derive(Debug, Error)]
pub enum InteractionInputError {
    /// There are fewer than two fragments.
    #[error("an interaction energy needs at least two `fragments`")]
    TooFewFragments,
    /// A fragment has an atom that the molecule doesn't have.
    #[error("fragment {fragment} has atom {atom}, but the atoms are numbered from 1 to {n_atoms}")]
    UnknownAtom {
        /// The number of the fragment.
        fragment: usize,
        /// The number of the atom.
        atom: usize,
        /// The number of atoms in the molecule.
        n_atoms: usize,
    },
    /// A fragment has an atom that is a ghost atom of the molecule.
    #[error("fragment {fragment} has atom {atom}, a ghost atom; ghost atoms are part of every calculation")]
    GhostAtom {
        /// The number of the fragment.
        fragment: usize,
        /// The number of the atom.
        atom: usize,
    },
    /// An atom is given more than once.
    #[error("atom {atom} is given more than once in the `fragments`")]
    RepeatedAtom {
        /// The number of the atom.
        atom: usize,
    },
    /// An atom belongs to no fragment.
    #[error("atom {atom} belongs to no fragment")]
    MissingAtom {
        /// The number of the atom.
        atom: usize,
    },
    /// The charges of the fragments don't add up to that of the molecule.
    #[error("the charges of the fragments add up to {sum}, but that of the molecule is {charge}")]
    Charge {
        /// The sum of the charges of the fragments.
        sum: i64,
        /// The charge of the molecule.
        charge: i32,
    },
    /// The spins of the fragments can't couple to that of the molecule.
    #[error("the multiplicities of the fragments can't combine to that of the molecule, {multiplicity}")]
    Multiplicity {
        /// The multiplicity of the molecule.
        multiplicity: u32,
    },
    /// Restricted Hartree–Fock is asked for a fragment with unpaired electrons.
    #[error(
        "fragment {fragment} has the multiplicity {multiplicity}, but the `method` \"rhf\" needs singlets; use \"rohf\", \
         which has the same energy as \"rhf\" for a closed-shell molecule, or \"uhf\""
    )]
    OpenShellWithRhf {
        /// The number of the fragment.
        fragment: usize,
        /// Its multiplicity.
        multiplicity: u32,
    },
    /// The occupation of a fragment doesn't have the form for the method.
    #[error(
        "the `occupation` of fragment {fragment} doesn't suit the `method`: \"rhf\" needs numbers per symmetry species, \
         \"uhf\" and \"rohf\" need them for `alpha` and `beta`"
    )]
    OccupationForm {
        /// The number of the fragment.
        fragment: usize,
    },
    /// The calculation of a fragment has an invalid input.
    #[error("fragment {fragment}: {error}")]
    Fragment {
        /// The number of the fragment.
        fragment: usize,
        /// What is wrong.
        error: Box<CalculationInputError>,
    },
}

/// A part of a molecule and its calculation, in which the other atoms are ghost atoms.
#[derive(Debug)]
pub(crate) struct Fragment {
    /// The numbers of its atoms, as in the input.
    atoms: Vec<usize>,
    pub(crate) calculation: ResolvedInput,
}

/// The interaction energy and the calculations of the fragments, see [`InteractionInput`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InteractionSummary {
    /// The interaction energy, if the calculations of the molecule and all fragments converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "InteractionEnergy")]
    pub energy: Option<InteractionEnergy>,
    /// The fragments in the order of the input. They are computed before the molecule, and those
    /// after one that failed are left out, as is the calculation of the molecule.
    pub fragments: Vec<FragmentSummary>,
}

/// An interaction energy, negative if the molecule is bound relative to the fragments.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InteractionEnergy {
    /// The total energy of the molecule minus those of the fragments.
    pub total: f64,
    /// The part of the Hartree–Fock energies; absent if `total` is this energy, because no
    /// correlation energy was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub hartree_fock: Option<f64>,
    /// The part of the correlation energies; absent if they were not computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub correlation: Option<f64>,
    /// The part of the correction (T) in `correlation`; absent if the method is not CCSD(T).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub triples: Option<f64>,
}

/// The calculation of one fragment in the basis functions of the whole molecule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FragmentSummary {
    /// The numbers of its atoms, from 1 in the order of the geometry.
    pub atoms: Vec<usize>,
    /// How the calculation ended.
    pub status: Status,
    /// Why there is no result; present exactly when `status` is not `converged`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub error: Option<String>,
    /// What to keep in mind about the results.
    pub warnings: Vec<String>,
    /// The energy, if the calculation converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Energies")]
    pub energy: Option<Energies>,
    /// The correlation energy in detail, if there is one and the calculation converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CorrelationSummary")]
    pub correlation: Option<CorrelationSummary>,
    /// The state of the last SCF iteration, if there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "ConvergenceSummary")]
    pub convergence: Option<ConvergenceSummary>,
}

impl InteractionInput {
    /// Returns the calculations of the fragments of `molecule`, whose input is `input`. The other
    /// arguments are those of [`ResolvedInput::new`] for the molecule.
    ///
    /// # Errors
    ///
    /// Returns an [`InteractionInputError`] if the fragments don't make up the molecule, or if one
    /// of them can't be computed.
    pub(crate) fn to_fragments(
        &self,
        input: &CalculationInput,
        molecule: &Molecule,
        basis_set: &BasisSet,
        integrals: &Integrals<BasisSet>,
        resources: &Resources,
    ) -> Result<Vec<Fragment>, InteractionInputError> {
        self.check_atoms(molecule)?;
        let sum = self.fragments.iter().map(|fragment| i64::from(fragment.charge)).sum();
        if sum != i64::from(input.molecule.charge) {
            return Err(InteractionInputError::Charge {
                sum,
                charge: input.molecule.charge,
            });
        }

        let to_fragment = |(index, fragment): (usize, &FragmentInput)| {
            let number = index + 1;
            if let (MethodInput::Rhf { .. }, multiplicity @ 2..) = (&input.method, fragment.multiplicity) {
                return Err(InteractionInputError::OpenShellWithRhf {
                    fragment: number,
                    multiplicity,
                });
            }
            let input = fragment
                .calculation_input(input, molecule)
                .ok_or(InteractionInputError::OccupationForm { fragment: number })?;
            // The base directory is only needed for a file with the geometry.
            let calculation = ResolvedInput::new(input, Path::new(""), basis_set.clone(), integrals, resources.clone())
                .map_err(|error| InteractionInputError::Fragment {
                    fragment: number,
                    error: Box::new(error),
                })?;
            Ok(Fragment {
                atoms: fragment.atoms.clone(),
                calculation,
            })
        };
        let fragments = self.fragments.iter().enumerate().map(to_fragment).collect::<Result<_, _>>()?;

        // After the calculations, which make sure that each multiplicity is possible.
        let multiplicities = self.fragments.iter().map(|fragment| fragment.multiplicity);
        if !can_couple(multiplicities, molecule.multiplicity()) {
            return Err(InteractionInputError::Multiplicity {
                multiplicity: molecule.multiplicity(),
            });
        }
        Ok(fragments)
    }

    /// Checks that every atom of `molecule` belongs to exactly one fragment, and no ghost atom to
    /// any.
    fn check_atoms(&self, molecule: &Molecule) -> Result<(), InteractionInputError> {
        if self.fragments.len() < 2 {
            return Err(InteractionInputError::TooFewFragments);
        }
        let atoms = molecule.atoms();
        let mut is_assigned = vec![false; atoms.len()];
        for (index, fragment) in self.fragments.iter().enumerate() {
            for &atom in &fragment.atoms {
                let fragment = index + 1;
                if !(1..=atoms.len()).contains(&atom) {
                    return Err(InteractionInputError::UnknownAtom {
                        fragment,
                        atom,
                        n_atoms: atoms.len(),
                    });
                }
                if atoms[atom - 1].ghost {
                    return Err(InteractionInputError::GhostAtom { fragment, atom });
                }
                if std::mem::replace(&mut is_assigned[atom - 1], true) {
                    return Err(InteractionInputError::RepeatedAtom { atom });
                }
            }
        }
        match atoms
            .iter()
            .zip(is_assigned)
            .position(|(atom, assigned)| !atom.ghost && !assigned)
        {
            Some(index) => Err(InteractionInputError::MissingAtom { atom: index + 1 }),
            None => Ok(()),
        }
    }
}

impl FragmentInput {
    /// Returns the input of the calculation of this fragment of `molecule`, whose input is `whole`,
    /// or `None` if the occupation doesn't have the form for the method.
    fn calculation_input(&self, whole: &CalculationInput, molecule: &Molecule) -> Option<CalculationInput> {
        let atoms = molecule.atoms().iter().enumerate().map(|(index, atom)| AtomInput {
            element: atom.element,
            position: atom.position,
            ghost: !self.atoms.contains(&(index + 1)),
        });
        let mut method = whole.method.clone();
        method.set_occupation(self.occupation.clone()).then(|| CalculationInput {
            molecule: MoleculeInput {
                charge: self.charge,
                multiplicity: self.multiplicity,
                unit: Some("bohr".to_owned()),
                atoms: Some(atoms.collect()),
                xyz_file: None,
                xyz_file_sha256: None,
            },
            interaction: None,
            // Only what the summary of a fragment has.
            output: OutputInput {
                system: false,
                orbitals: false,
                occupation_per_symmetry: false,
                dipole: false,
                charges: false,
                timings: false,
                energy_components: false,
                history: false,
            },
            method,
            ..whole.clone()
        })
    }
}

/// Returns whether spins with these `multiplicities` can couple to one with `multiplicity`, all of
/// them at least 1.
fn can_couple(multiplicities: impl Iterator<Item = u32>, multiplicity: u32) -> bool {
    // Numbers of unpaired electrons, 2S. The spins add up at most to their sum, and at least to
    // what the others leave of the largest.
    let unpaired: Vec<u64> = multiplicities.map(|multiplicity| u64::from(multiplicity) - 1).collect();
    let sum: u64 = unpaired.iter().sum();
    let largest = unpaired.iter().copied().max().unwrap_or(0);
    let target = u64::from(multiplicity) - 1;
    let lowest = (2 * largest).saturating_sub(sum);
    (lowest..=sum).contains(&target) && (sum - target).is_multiple_of(2)
}

/// Removes the inversion from all `symmetries`, those of a molecule and its fragments, unless each
/// of them has it.
///
/// A Cholesky decomposition depends on the symmetry, and its errors cancel in an interaction energy
/// only if all calculations have the same. The inversion is all that can differ: which other
/// symmetry there is depends on the positions of the atoms and not on which are ghost atoms.
pub(crate) fn equalize(symmetries: &mut [&mut Symmetry]) {
    let has_inversion =
        |symmetry: &Symmetry| matches!(symmetry, Symmetry::Linear(linear) if linear.inversion_center().is_some());
    if symmetries.iter().all(|symmetry| has_inversion(symmetry)) {
        return;
    }
    for symmetry in symmetries {
        if let Symmetry::Linear(linear) = &**symmetry {
            **symmetry = Symmetry::Linear(linear.clone().without_inversion());
        }
    }
}

/// Runs the calculations of the `fragments` up to the first that fails, and returns the solutions
/// of those that converged too. The interaction energy is left out, as it needs the molecule.
pub(crate) fn run_fragments(
    fragments: &[Fragment],
    program: &ProgramInfo,
    run: &RunInfo,
) -> (InteractionSummary, Vec<Solution>) {
    let mut summaries = Vec::with_capacity(fragments.len());
    let mut solutions = Vec::with_capacity(fragments.len());
    for (index, fragment) in fragments.iter().enumerate() {
        info!("fragment {} of {}", index + 1, fragments.len());
        let mut keep = |solution| solutions.push(solution);
        let output = fragment.calculation.run_to_solution(program.clone(), run.clone(), &mut keep);
        let status = output.status;
        summaries.push(FragmentSummary {
            atoms: fragment.atoms.clone(),
            status,
            error: output.error,
            warnings: output.warnings,
            energy: output.energy,
            correlation: output.correlation,
            convergence: output.convergence,
        });
        if status != Status::Converged {
            break;
        }
    }
    let summary = InteractionSummary {
        energy: None,
        fragments: summaries,
    };
    (summary, solutions)
}

impl InteractionSummary {
    /// Returns the status and the message of the fragment that failed, if one did.
    pub(crate) fn failure(&self) -> Option<(Status, String)> {
        self.fragments.iter().zip(1..).find_map(|(fragment, number)| {
            let error = fragment.error.as_ref()?;
            Some((fragment.status, format!("fragment {number}: {error}")))
        })
    }

    /// Adds the interaction energy, with the energy `whole` of the molecule and the details of its
    /// `correlation` energy. All fragments must have converged.
    pub(crate) fn add_energy(&mut self, whole: &Energies, correlation: Option<&CorrelationSummary>) {
        // Each part is missing in all calculations or in none, as they have the same method.
        let difference = |part: fn(&Energies) -> Option<f64>| {
            self.fragments
                .iter()
                .try_fold(part(whole)?, |rest, fragment| Some(rest - part(fragment.energy.as_ref()?)?))
        };
        let triples = correlation.and_then(|whole| {
            self.fragments.iter().try_fold(whole.triples?, |rest, fragment| {
                Some(rest - fragment.correlation.as_ref()?.triples?)
            })
        });
        self.energy = difference(|energy| Some(energy.total)).map(|total| InteractionEnergy {
            total,
            hartree_fock: difference(|energy| energy.hartree_fock),
            correlation: difference(|energy| energy.correlation),
            triples,
        });
    }
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        H_H2_RCCSD_T,
        H_H2_ROHF_CCSD,
        H_H2_ROHF_CCSD_T,
        H_H2_UHF_CCSD,
        H_H2_UHF_CCSD_T,
        HE_H2_CCSD,
        HE_H2_CCSD_T,
        HE2_CCSD,
        HE2_CCSD_T,
        HE2_MP2,
        HE3_CCSD_T,
        LI2_SINGLET,
        LI2_TRIPLET_MP2,
        RBHE_CATION_MP2,
    };
    use super::*;
    use crate::input::tests::{
        crates_dir,
        parse,
        resolve_single_point,
        violation_paths,
    };
    use crate::run::tests::{
        check_schema,
        program,
        run_info,
    };
    use crate::{
        CalculationOutput,
        ResolvedCalculation,
    };

    /// An interaction energy and the total energies of the fragments, in Eₕ.
    pub(super) struct InteractionReference {
        pub(super) hartree_fock: f64,
        pub(super) correlation: f64,
        /// The part of the correction (T) in `correlation`, for CCSD(T).
        pub(super) triples: Option<f64>,
        pub(super) fragments: [f64; 2],
    }

    const CC_PVDZ: &str = "qc_basis/test_data/cc-pvdz_h_he.json";
    const CC_PVTZ_LI: &str = "../basis_files/cc-pvtz_li.json";
    const HE2: &str = "{ element: 'He', position: [0, 0, 0] }, { element: 'He', position: [0, 0, 5.6] }";
    const HE_H2: &str = "{ element: 'He', position: [0, 0, 6] }, { element: 'H', position: [-0.7, 0, 0] },
        { element: 'H', position: [0.7, 0, 0] }";
    const H_H2: &str = "{ element: 'H', position: [0, 0, 0] }, { element: 'H', position: [0, 0, 4] },
        { element: 'H', position: [0, 0, 5.4] }";
    /// The fragments of a pair of closed-shell atoms.
    const ATOMS: &str = "{ atoms: [1], charge: 0, multiplicity: 1 }, { atoms: [2], charge: 0, multiplicity: 1 }";
    /// The fragments of a pair of alkali atoms.
    const DOUBLETS: &str = "{ atoms: [1], charge: 0, multiplicity: 2 }, { atoms: [2], charge: 0, multiplicity: 2 }";
    const MP2: &str = "correlation: { method: 'mp2' }";
    const CCSD: &str = "correlation: { method: 'ccsd', convergence: { amplitudes: 1e-9, energy: [1e-11, 'Hartree'] } }";
    const TIGHT: &str = "scf: { convergence: { commutator: [1e-10, 'Hartree'] } }";

    /// An RHF input for a neutral singlet of `atoms` in bohr, with `extra` entries.
    fn input(atoms: &str, basis: &str, extra: &str) -> String {
        format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1, unit: 'bohr', atoms: [{atoms}] }},
                basis: {{ file: '{basis}' }}, method: 'rhf', {extra} }}"
        )
    }

    /// The `input` for He2 in cc-pVDZ with these `fragments`.
    fn he2(fragments: &str, extra: &str) -> String {
        input(HE2, CC_PVDZ, &format!("{}, {extra}", interaction(fragments)))
    }

    fn interaction(fragments: &str) -> String {
        format!("interaction: {{ fragments: [{fragments}] }}")
    }

    fn resolve(json5_text: &str) -> Result<ResolvedInput, CalculationInputError> {
        resolve_single_point(parse(json5_text).unwrap(), &crates_dir())
    }

    fn run(json5_text: &str) -> CalculationOutput {
        let output = resolve(json5_text).unwrap().run(program(), run_info());
        check_schema(&output);
        output
    }

    fn interaction_energy(output: &CalculationOutput) -> &InteractionEnergy {
        let summary = output.interaction.as_ref().unwrap();
        summary.energy.as_ref().unwrap_or_else(|| panic!("{:?}", output.error))
    }

    fn total_energy(output: &CalculationOutput) -> f64 {
        output.energy.as_ref().unwrap_or_else(|| panic!("{:?}", output.error)).total
    }

    fn compare(name: &str, json5_text: &str, reference: &InteractionReference) {
        let output = run(json5_text);
        let energy = interaction_energy(&output);
        let has_correlation = json5_text.contains("correlation");
        assert_eq!(energy.hartree_fock.is_some(), has_correlation, "{name}");
        assert_eq!(energy.correlation.is_some(), has_correlation, "{name}");
        let hartree_fock = energy.hartree_fock.unwrap_or(energy.total);
        assert_approx_eq!(abs => hartree_fock, reference.hartree_fock, 1e-9, "{name}, Hartree–Fock");
        assert_approx_eq!(abs => energy.correlation.unwrap_or(0.0), reference.correlation, 1e-9, "{name}, correlation");
        assert_approx_eq!(abs => energy.total, reference.hartree_fock + reference.correlation, 1e-9, "{name}");
        assert_eq!(energy.triples.is_some(), reference.triples.is_some(), "{name}");
        if let (Some(triples), Some(expected)) = (energy.triples, reference.triples) {
            assert_approx_eq!(abs => triples, expected, 1e-10, "{name}, (T)");
        }

        let fragments = &output.interaction.as_ref().unwrap().fragments;
        assert_eq!(fragments.len(), 2, "{name}");
        for (fragment, expected) in fragments.iter().zip(reference.fragments) {
            assert_eq!(fragment.status, Status::Converged, "{name}");
            assert!(fragment.convergence.is_some(), "{name}");
            assert_eq!(fragment.correlation.is_some(), has_correlation, "{name}");
            assert_approx_eq!(abs => fragment.energy.as_ref().unwrap().total, expected, 1e-9, "{name}, fragment");
        }
    }

    #[test]
    fn test_closed_shells_vs_pyscf() {
        let he_h2 = "{ atoms: [1], charge: 0, multiplicity: 1 }, { atoms: [3, 2], charge: 0, multiplicity: 1 }";
        let he_h2 = input(HE_H2, CC_PVDZ, &format!("{}, {CCSD}, {TIGHT}", interaction(he_h2)));
        compare("He2, MP2", &he2(ATOMS, &format!("{MP2}, {TIGHT}")), &HE2_MP2);
        compare("He2, CCSD", &he2(ATOMS, &format!("{CCSD}, {TIGHT}")), &HE2_CCSD);
        compare("He–H2, CCSD", &he_h2, &HE_H2_CCSD);
        let with_triples = |text: String| text.replace("'ccsd'", "'ccsd(t)'");
        compare(
            "He2, CCSD(T)",
            &with_triples(he2(ATOMS, &format!("{CCSD}, {TIGHT}"))),
            &HE2_CCSD_T,
        );
        compare("He–H2, CCSD(T)", &with_triples(he_h2), &HE_H2_CCSD_T);
        // A fragment with more than two electrons has a correction (T) itself.
        let he3 = [0, 4, 8]
            .map(|z| format!("{{ element: 'He', position: [0, 0, {z}] }}"))
            .join(", ");
        let fragments = "{ atoms: [1], charge: 0, multiplicity: 1 }, { atoms: [2, 3], charge: 0, multiplicity: 1 }";
        let he3 = with_triples(input(&he3, CC_PVDZ, &format!("{}, {CCSD}, {TIGHT}", interaction(fragments))));
        compare("He–He2, CCSD(T)", &he3, &HE3_CCSD_T);
    }

    #[test]
    fn test_open_shells_vs_pyscf() {
        let fragments = "{ atoms: [1], charge: 0, multiplicity: 2 }, { atoms: [2, 3], charge: 0, multiplicity: 1 }";
        let text = input(H_H2, CC_PVDZ, &format!("{}, {CCSD}, {TIGHT}", interaction(fragments))).replacen(
            "multiplicity: 1",
            "multiplicity: 2",
            1,
        );
        for (method, reference, with_triples) in [
            ("uhf", H_H2_UHF_CCSD, H_H2_UHF_CCSD_T),
            ("rohf", H_H2_ROHF_CCSD, H_H2_ROHF_CCSD_T),
        ] {
            let text = text.replace("rhf", method);
            compare(method, &text, &reference);
            // The fragments have one and two electrons and thus no correction (T).
            compare(&format!("{method}, (T)"), &text.replace("'ccsd'", "'ccsd(t)'"), &with_triples);
        }
        let restricted = text
            .replace("rhf", "rohf")
            .replace("method: 'ccsd'", "method: 'ccsd(t)', variant: 'rohf_rccsd'");
        compare("RCCSD(T)", &restricted, &H_H2_RCCSD_T);
    }

    #[test]
    fn test_size_consistency_of_variants() {
        // Two NH molecules (quintet) with bonds of 1.0362 Å, so far apart that their dipole moments
        // interact by less than 1e-10 Eₕ. The size-consistency errors of RCCSD and RCCSD(T) in
        // cc-pVDZ with a frozen core are published in table I of <https://arxiv.org/abs/0909.3417>.
        let bond = 1.0362 / 0.529177210544;
        let atoms = [("N", 0.0), ("H", bond), ("N", 2000.0), ("H", 2000.0 + bond)]
            .map(|(element, z)| format!("{{ element: '{element}', position: [0, 0, {z}] }}"))
            .join(", ");
        let fragments = "{ atoms: [1, 2], charge: 0, multiplicity: 3 }, { atoms: [3, 4], charge: 0, multiplicity: 3 }";
        let ccsd = CCSD.replace("method", "frozen_core: 'standard', method");
        let text = input(
            &atoms,
            "qc_basis/test_data/cc-pvdz_h_c_n_o.json",
            &format!("{}, {ccsd}, {TIGHT}", interaction(fragments)),
        )
        .replacen("multiplicity: 1", "multiplicity: 5", 1)
        .replace("rhf", "rohf");
        for (method, expected) in [
            ("'ccsd'", 0.0),
            ("'ccsd(t)'", 0.0),
            ("'ccsd', variant: 'rohf_rccsd'", -3.15067e-6),
            ("'ccsd(t)', variant: 'rohf_rccsd'", -0.50946e-6),
        ] {
            let energy = interaction_energy(&run(&text.replace("'ccsd'", method))).total;
            assert_approx_eq!(abs => energy, expected, 1e-9, "{method}");
        }
    }

    #[test]
    fn test_alkali_atoms_vs_pyscf() {
        let li2 = |distance: f64, extra: &str| {
            let atoms =
                format!("{{ element: 'Li', position: [0, 0, 0] }}, {{ element: 'Li', position: [0, 0, {distance}] }}");
            input(&atoms, CC_PVTZ_LI, &format!("{extra}, {TIGHT}"))
        };
        let triplet = li2(7.9, &format!("{}, {MP2}", interaction(DOUBLETS)))
            .replacen("multiplicity: 1", "multiplicity: 3", 1)
            .replace("rhf", "uhf");
        compare("triplet", &triplet, &LI2_TRIPLET_MP2);

        // Restricted open-shell Hartree–Fock of the closed-shell molecule is restricted
        // Hartree–Fock, and gives the open-shell atoms too.
        let singlet = li2(5.05, &interaction(DOUBLETS)).replace("rhf", "rohf");
        compare("singlet", &singlet, &LI2_SINGLET);
        let restricted = total_energy(&run(&li2(5.05, "symmetry: 'detect'")));
        assert_approx_eq!(abs => total_energy(&run(&singlet)), restricted, 1e-10);
    }

    #[test]
    fn test_core_potential_vs_pyscf() {
        // The ghost atom of Rb has no effective core potential.
        let atoms = "{ element: 'Rb', position: [0, 0, 0] }, { element: 'He', position: [0, 0, 6] }";
        let fragments = ATOMS.replacen("charge: 0", "charge: 1", 1);
        let extra = format!("{}, {MP2}, {TIGHT}", interaction(&fragments));
        let text = input(atoms, "qc_basis/test_data/def2-svp_he_rb.json", &extra).replacen("charge: 0", "charge: 1", 1);
        compare("RbHe⁺", &text, &RBHE_CATION_MP2);
    }

    #[test]
    fn test_no_interaction_far_apart() {
        for method in ["'ccsd'", "'ccsd(t)'"] {
            let text = he2(ATOMS, &format!("{CCSD}, {TIGHT}"))
                .replace("5.6", "200")
                .replace("'ccsd'", method);
            assert_approx_eq!(abs => interaction_energy(&run(&text)).total, 0.0, 1e-10, "{method}");
        }
    }

    #[test]
    fn test_cholesky_errors_cancel() {
        let point_group = |output: &CalculationOutput| output.system.as_ref().unwrap().point_group.clone();
        // A basis set whose decomposition at the default threshold depends on the symmetry.
        let basis = "../basis_files/aug-cc-pvtz_h_he.json";
        let cholesky = "integrals: { storage: 'cholesky' }";
        let [exact, output] = ["", cholesky].map(|integrals| {
            let extra = format!("{}, {CCSD}, {TIGHT}, {integrals}", interaction(ATOMS));
            run(&input(HE2, basis, extra.trim_end_matches(", ")))
        });
        assert_eq!((point_group(&exact), point_group(&output)), ("D∞h".into(), "C∞v".into()));
        let expected = interaction_energy(&exact).total;
        assert_approx_eq!(abs => interaction_energy(&output).total, expected, 1e-8);

        // The molecule alone has its own symmetry. The difference would be an error of the
        // interaction energy.
        let alone = run(&input(HE2, basis, &format!("{CCSD}, {TIGHT}, {cholesky}")));
        assert_eq!(point_group(&alone), "D∞h");
        assert!((total_energy(&alone) - total_energy(&output)).abs() > 5e-7);
    }

    #[test]
    fn test_inversion_kept_if_shared() {
        // The helium atom in the middle and the two others are both symmetric about it.
        let atoms = format!("{HE2}, {{ element: 'He', position: [0, 0, -5.6] }}");
        let fragments = "{ atoms: [1], charge: 0, multiplicity: 1 }, { atoms: [2, 3], charge: 0, multiplicity: 1 }";
        let extra = format!("{}, integrals: {{ storage: 'cholesky' }}", interaction(fragments));
        let resolved = resolve(&input(&atoms, CC_PVDZ, &extra)).unwrap();
        assert_eq!(resolved.symmetry().point_group(), "D∞h");
        for fragment in resolved.fragments() {
            assert_eq!(fragment.calculation.symmetry().point_group(), "D∞h");
        }
    }

    #[test]
    fn test_ghost_atoms_of_molecule_stay() {
        // Functions in the middle of the bond, which belong to no fragment.
        let ghost = "{ element: 'H', position: [0, 0, 2.8], ghost: true }";
        let output = run(&input(&format!("{HE2}, {ghost}"), CC_PVDZ, &interaction(ATOMS)));
        let atom = "{ element: 'He', position: [0, 0, 0] }, { element: 'He', position: [0, 0, 5.6], ghost: true }";
        let atom = total_energy(&run(&input(&format!("{atom}, {ghost}"), CC_PVDZ, "")));
        assert_approx_eq!(abs => interaction_energy(&output).total, total_energy(&output) - 2.0 * atom, 1e-11);
    }

    #[test]
    fn test_occupation_of_fragment() {
        let with_occupation = |occupation: &str| {
            let fragments = ATOMS.replacen("multiplicity: 1", &format!("multiplicity: 1, occupation: {occupation}"), 1);
            // The occupation of the molecule has species that the fragments don't have.
            run(&he2(&fragments, "scf: { occupation: { sigma_g: 1, sigma_u: 1 } }"))
        };
        let expected = interaction_energy(&run(&he2(ATOMS, ""))).total;
        let output = with_occupation("{ sigma: 1 }");
        assert_approx_eq!(abs => interaction_energy(&output).total, expected, 1e-10);
        // Too many electrons for the fragment.
        let output = with_occupation("{ sigma: 2 }");
        assert_eq!(output.status, Status::Failed);
        assert!(
            output.error.as_ref().unwrap().starts_with("fragment 1: "),
            "{:?}",
            output.error
        );

        let mismatch = ATOMS.replacen(
            "multiplicity: 1",
            "multiplicity: 1, occupation: { alpha: { sigma: 1 }, beta: { sigma: 1 } }",
            1,
        );
        let error = resolve(&he2(&mismatch, "")).unwrap_err();
        assert!(matches!(
            error,
            CalculationInputError::Interaction(InteractionInputError::OccupationForm { fragment: 1 })
        ));
        assert!(resolve(&he2(&mismatch, "").replace("rhf", "uhf")).is_ok());
    }

    #[test]
    fn test_failed_fragment() {
        let output = run(&he2(ATOMS, "scf: { convergence: { max_iterations: 2 } }"));
        assert_eq!(output.status, Status::NotConverged);
        let error = output.error.as_ref().unwrap();
        assert!(error.starts_with("fragment 1: "), "{error}");
        assert_eq!((&output.energy, &output.convergence), (&None, &None));
        let interaction = output.interaction.as_ref().unwrap();
        assert_eq!(interaction.energy, None);
        assert_eq!(interaction.fragments.len(), 1);
        assert_eq!(interaction.fragments[0].status, Status::NotConverged);
        assert_eq!(interaction.fragments[0].energy, None);
        assert!(interaction.fragments[0].convergence.is_some());
        assert!(output.timings.unwrap().fragments.is_some());
    }

    #[test]
    fn test_recorded_input_and_scan() {
        let first = run(&he2(ATOMS, ""));
        let recorded = first.input.clone().unwrap();
        let again = resolve_single_point(recorded.clone(), &crates_dir()).unwrap();
        assert_eq!(again.run(program(), run_info()).interaction, first.interaction);

        let mut other = recorded.clone();
        assert_eq!(recorded.difference(&other), None);
        other.interaction = None;
        assert_eq!(recorded.difference(&other), Some("interaction"));

        // The atoms of a diatomic lie symmetrically about the origin.
        let scan = "scan: { coordinates: 'diatomic', atoms: ['He', 'He'],
            grid: { type: 'points', name: 'R', values: [5, 5.6], unit: 'bohr' } }";
        let text = format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1 }}, {scan}, basis: {{ file: '{CC_PVDZ}' }}, method: 'rhf', {} }}",
            interaction(ATOMS)
        );
        let ResolvedCalculation::Scan(scan) = parse(&text).unwrap().resolve(&crates_dir()).unwrap() else {
            panic!("the input has a scan");
        };
        let mut runner = scan.runner(program(), run_info());
        let outputs = [0, 1].map(|index| runner.run_point(index).0);
        outputs.iter().for_each(check_schema);
        assert!(interaction_energy(&outputs[0]).total > interaction_energy(&outputs[1]).total);
        let expected = interaction_energy(&first).total;
        assert_approx_eq!(abs => interaction_energy(&outputs[1]).total, expected, 1e-10);
    }

    #[test]
    fn test_invalid_fragments() {
        use InteractionInputError as E;
        let error = |json5_text: &str| match resolve(json5_text).unwrap_err() {
            CalculationInputError::Interaction(error) => error,
            other => panic!("{other}"),
        };
        let fragment = |atoms: &str| format!("{{ atoms: [{atoms}], charge: 0, multiplicity: 1 }}");
        let pair = |a: &str, b: &str| he2(&format!("{}, {}", fragment(a), fragment(b)), "");

        assert!(matches!(
            error(&pair("1", "3")),
            E::UnknownAtom {
                fragment: 2,
                atom: 3,
                n_atoms: 2
            }
        ));
        assert!(matches!(error(&pair("1", "1, 2")), E::RepeatedAtom { atom: 1 }));
        let three = format!("{HE2}, {{ element: 'He', position: [0, 0, 12] }}");
        let missing = input(&three, CC_PVDZ, &interaction(ATOMS));
        assert!(matches!(error(&missing), E::MissingAtom { atom: 3 }));
        let ghost = pair("1", "2").replace("5.6] }", "5.6], ghost: true }");
        assert!(matches!(error(&ghost), E::GhostAtom { fragment: 2, atom: 2 }));
        let charged = he2(&ATOMS.replacen("charge: 0", "charge: 2", 1), "");
        assert!(matches!(error(&charged), E::Charge { sum: 2, charge: 0 }));
        let doublets = he2(DOUBLETS, "");
        let with_rhf = error(&doublets);
        assert!(matches!(
            with_rhf,
            E::OpenShellWithRhf {
                fragment: 1,
                multiplicity: 2
            }
        ));
        assert!(with_rhf.to_string().contains("\"rohf\""));
        // Two electrons can't have one unpaired.
        assert!(matches!(
            error(&doublets.replace("rhf", "uhf")),
            E::Fragment { fragment: 1, error } if matches!(*error, CalculationInputError::Molecule(_))
        ));
        // Two singlets don't make a triplet.
        let triplet = he2(ATOMS, "")
            .replacen("multiplicity: 1", "multiplicity: 3", 1)
            .replace("rhf", "uhf");
        assert!(matches!(error(&triplet), E::Multiplicity { multiplicity: 3 }));

        let mut one = parse(&he2(ATOMS, "")).unwrap();
        one.interaction.as_mut().unwrap().fragments.truncate(1);
        let error = resolve_single_point(one, &crates_dir()).unwrap_err();
        assert!(matches!(error, CalculationInputError::Interaction(E::TooFewFragments)));

        assert_eq!(violation_paths(&he2(&fragment("1, 2"), "")), ["interaction.fragments"]);
        assert_eq!(violation_paths(&pair("0", "2")), ["interaction.fragments.0.atoms.0"]);
        assert_eq!(violation_paths(&pair("1", "")), ["interaction.fragments.1.atoms"]);
    }

    #[test]
    fn test_can_couple() {
        for (multiplicities, possible) in [
            (vec![1, 1], vec![1]),
            (vec![2, 2], vec![1, 3]),
            (vec![2, 3], vec![2, 4]),
            (vec![1, 4], vec![4]),
            (vec![2, 2, 2], vec![2, 4]),
            (vec![5, 2, 2], vec![3, 5, 7]),
        ] {
            let found: Vec<u32> = (1..10)
                .filter(|&multiplicity| can_couple(multiplicities.iter().copied(), multiplicity))
                .collect();
            assert_eq!(found, possible, "{multiplicities:?}");
        }
    }
}
