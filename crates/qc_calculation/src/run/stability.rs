//! What the output says about the stability of a solution.

use qc_hartree_fock::{
    Followed,
    LowestRotation,
    RotationSpin,
    RotationSymmetry,
    Stability,
};
use qc_iteration::DavidsonError;
use qc_symmetry::Reflection;

use crate::output::error_text;
use crate::{
    FollowedSummary,
    RotationSummary,
    StabilitySummary,
};

/// The input entry that makes calculations go on to a lower solution, except for restricted
/// closed-shell ones.
const FOLLOW: &str = "`scf.stability: \"follow\"`";

/// The result of a stability analysis as written to the output.
#[derive(Debug, PartialEq)]
pub(super) struct StabilityReport {
    /// The analysis, or `None` if it failed.
    pub(super) summary: Option<StabilitySummary>,
    pub(super) warnings: Vec<String>,
}

impl StabilityReport {
    /// Reports the analysis of a restricted closed-shell solution.
    pub(super) fn of_rhf(stability: &Result<Stability, DavidsonError>) -> Self {
        // Unrestricted rotations contain the singlet and the triplet ones.
        Self::new(stability, &["`method: \"uhf\"`", FOLLOW])
    }

    /// Reports the analysis of a solution whose instabilities could be followed, but are not.
    pub(super) fn of_checked(stability: &Result<Stability, DavidsonError>) -> Self {
        Self::new(stability, &[FOLLOW])
    }

    /// Reports how the instabilities of a solution were followed.
    pub(super) fn of_followed<S>(followed: &Followed<S>) -> Self {
        let mut report = Self::new(&followed.stability, &[]);
        if let Some(summary) = &mut report.summary {
            let steps = followed.steps.iter().map(|step| FollowedSummary {
                energy: step.energy,
                rotation: rotation_summary(&step.rotation),
            });
            summary.followed = Some(steps.collect());
        }
        if let Some(error) = &followed.failure {
            report.warnings.push(format!(
                "the calculation after a rotation that lowers the energy failed, so the solution before it is kept: {}",
                error_text(error)
            ));
        }
        report
    }

    /// Reports `stability`, with a warning if it is unstable or unknown. `entries` are the input
    /// entries that lead to a lower solution of the same symmetry.
    fn new(stability: &Result<Stability, DavidsonError>, entries: &[&str]) -> Self {
        let stability = match stability {
            Ok(stability) => stability,
            Err(error) => {
                return Self {
                    summary: None,
                    warnings: vec![format!(
                        "whether the solution is a minimum of the energy is not known: {}",
                        error_text(error)
                    )],
                };
            }
        };
        let unstable = stability.lowest().filter(|rotation| !rotation.is_stable());
        Self {
            summary: Some(StabilitySummary {
                stable: stability.is_stable(),
                lowest: stability.lowest().map(rotation_summary),
                followed: None,
            }),
            warnings: unstable
                .map(|rotation| instability_warning(rotation, entries))
                .into_iter()
                .collect(),
        }
    }
}

fn rotation_summary(rotation: &LowestRotation) -> RotationSummary {
    RotationSummary {
        eigenvalue: rotation.eigenvalue,
        symmetry: rotation.symmetry.to_string(),
        spin: rotation.spin,
    }
}

/// Returns the warning about a rotation that lowers the energy, with the input entries that lead to
/// a lower solution: `entries`, and a lower symmetry if the rotation needs it.
fn instability_warning(rotation: &LowestRotation, entries: &[&str]) -> String {
    let spin = match rotation.spin {
        RotationSpin::Singlet => "singlet ",
        RotationSpin::Triplet => "triplet ",
        RotationSpin::Unrestricted | RotationSpin::Restricted => "",
    };
    let mut warning = format!(
        "the solution is not a minimum of the energy: a {spin}rotation of the orbitals with the symmetry {} lowers it \
         (eigenvalue {:.3e} Hartree)",
        rotation.symmetry, rotation.eigenvalue
    );
    let entries: Vec<&str> = entries.iter().copied().chain(lower_symmetry(rotation.symmetry)).collect();
    if !entries.is_empty() {
        warning.push_str("; to reach a lower solution, use ");
        warning.push_str(&entries.join(" and "));
    }
    warning
}

/// Returns the input entry for the highest symmetry in which a rotation with `symmetry` can be
/// followed, or `None` if it keeps the present one.
fn lower_symmetry(symmetry: RotationSymmetry) -> Option<&'static str> {
    if symmetry.is_totally_symmetric() {
        return None;
    }
    Some(match symmetry {
        // The orbitals have an angular momentum and the rotation mixes g and u. No entry gives up
        // only the inversion centre.
        RotationSymmetry::Linear {
            lambda: 0,
            reflection: None,
            ..
        } => {
            "real orbitals with a plane through the axis as the only symmetry (`symmetry: { plane: \"xz\" }`), which \
             have no definite angular momentum"
        }
        // Σ⁻ changes its sign under reflection in any plane through the axis. Of the others there
        // is one that doesn't for every such plane.
        RotationSymmetry::Linear {
            reflection: None | Some(Reflection::Even),
            ..
        } => "a plane through the axis as the only symmetry (`symmetry: { plane: \"xz\" }`)",
        RotationSymmetry::Linear { .. } | RotationSymmetry::Planar(_) | RotationSymmetry::A => "`symmetry: \"none\"`",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symmetry_in_warnings() {
        let linear = |lambda, reflection| RotationSymmetry::Linear {
            lambda,
            parity: None,
            reflection,
        };
        for (symmetry, entry) in [
            (RotationSymmetry::A, None),
            (linear(0, Some(Reflection::Even)), None),
            (linear(0, None), None),
            (linear(1, None), Some("{ plane: \"xz\" }")),
            (linear(0, Some(Reflection::Odd)), Some("\"none\"")),
            (RotationSymmetry::Planar(Reflection::Even), None),
            (RotationSymmetry::Planar(Reflection::Odd), Some("\"none\"")),
        ] {
            let rotation = LowestRotation {
                symmetry,
                spin: RotationSpin::Unrestricted,
                eigenvalue: -0.1,
            };
            let stability = Ok(Stability {
                rotations: vec![rotation],
                n_iterations: 1,
            });
            let warnings = StabilityReport::of_checked(&stability).warnings;
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains(FOLLOW), "{}", warnings[0]);
            match entry {
                Some(entry) => assert!(warnings[0].contains(&format!("symmetry: {entry}")), "{}", warnings[0]),
                None => assert!(!warnings[0].contains("symmetry: "), "{}", warnings[0]),
            }
        }
    }

    #[test]
    fn test_failed_analysis() {
        let error = DavidsonError::NotConverged {
            n_iterations: 100,
            residual: 1e-3,
        };
        let report = StabilityReport::of_rhf(&Err(error));
        assert_eq!(report.summary, None);
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("did not converge in 100 iterations"));
    }
}
