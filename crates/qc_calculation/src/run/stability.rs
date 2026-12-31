//! What the output says about the stability of a solution.

use qc_hartree_fock::{
    Followed,
    LowestRotation,
    RotationKind,
    RotationSpin,
    RotationSymmetry,
    Stability,
};
use qc_iteration::DavidsonError;
use qc_scf::{
    Occupation,
    SpinOccupation,
};
use qc_symmetry::{
    Component,
    LinearLabel,
    Parity,
    Reflection,
    SymmetryLabel,
};

use crate::output::error_text;
use crate::{
    FollowedSummary,
    RotationSummary,
    StabilitySummary,
};

/// The input entry that makes calculations go on to a lower solution, except for restricted
/// closed-shell ones.
const FOLLOW: &str = "`scf.stability: \"follow\"`";

/// What the warnings about a solution depend on besides its instabilities.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum OrbitalKind {
    /// Real orbitals.
    Real,
    /// Orbitals with a definite angular momentum about the axis of a linear molecule.
    Axial {
        /// The `m > 0` for which the electrons of a spin occupy different numbers of orbitals with
        /// `m` and with `−m`.
        unequal_pairs: Vec<u32>,
    },
}

impl OrbitalKind {
    /// Returns the kind of the orbitals of a solution with the given `occupation`. `is_axial` is
    /// whether they have a definite angular momentum.
    pub(super) fn new(is_axial: bool, occupation: &SpinOccupation) -> Self {
        if !is_axial {
            return Self::Real;
        }
        let mut unequal_pairs = Vec::new();
        for occupation in [&occupation.alpha, &occupation.beta] {
            let Occupation::PerSymmetry(counts) = occupation else {
                unreachable!("the occupation of a solution is given per species");
            };
            for (&label, &count) in counts {
                if let SymmetryLabel::Linear(LinearLabel { lambda, component, .. }) = label
                    && matches!(component, Some(Component::Plus | Component::Minus))
                    && counts.get(&label.conjugate()).copied().unwrap_or(0) != count
                    && !unequal_pairs.contains(&lambda)
                {
                    unequal_pairs.push(lambda);
                }
            }
        }
        Self::Axial { unequal_pairs }
    }

    /// Returns whether a rotation with `symmetry` turns orbitals with `m` into those with `−m` for
    /// a pair of which only one is occupied. It leads towards real orbitals.
    fn is_towards_real_orbitals(&self, symmetry: RotationSymmetry) -> bool {
        match (self, symmetry) {
            (Self::Axial { unequal_pairs }, RotationSymmetry::Linear { lambda, parity, .. }) => {
                parity != Some(Parity::Ungerade) && unequal_pairs.iter().any(|m| 2 * m == lambda)
            }
            _ => false,
        }
    }
}

/// The result of a stability analysis as written to the output.
#[derive(Debug, PartialEq)]
pub(super) struct StabilityReport {
    /// The analysis, or `None` if it failed.
    pub(super) summary: Option<StabilitySummary>,
    pub(super) warnings: Vec<String>,
}

impl StabilityReport {
    /// Reports the analysis of a restricted closed-shell solution with orbitals of the given
    /// `kind`.
    pub(super) fn of_rhf(stability: &Result<Stability, DavidsonError>, kind: &OrbitalKind) -> Self {
        // Unrestricted rotations contain the singlet and the triplet ones.
        Self::new(stability, kind, &["`method: \"uhf\"`", FOLLOW])
    }

    /// Reports the analysis of a solution whose instabilities could be followed, but are not.
    pub(super) fn of_checked(stability: &Result<Stability, DavidsonError>, kind: &OrbitalKind) -> Self {
        Self::new(stability, kind, &[FOLLOW])
    }

    /// Reports how the instabilities of a solution were followed to one with orbitals of the given
    /// `kind`.
    pub(super) fn of_followed<S>(followed: &Followed<S>, kind: &OrbitalKind) -> Self {
        let mut report = Self::new(&followed.stability, kind, &[]);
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

    /// Reports `stability`, with a warning if it is unknown, and one for the lowest unstable
    /// rotation of each kind, because the ways to a lower solution differ. `entries` are the input
    /// entries that lead to a lower solution of the same symmetry with real coefficients.
    fn new(stability: &Result<Stability, DavidsonError>, kind: &OrbitalKind, entries: &[&str]) -> Self {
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
        let unstable = [RotationKind::Real, RotationKind::Imaginary].into_iter().filter_map(|kind| {
            let mut unstable = stability.rotations.iter().filter(|rotation| !rotation.is_stable());
            unstable.find(|rotation| rotation.kind == kind)
        });
        Self {
            summary: Some(StabilitySummary {
                stable: stability.is_stable(),
                lowest: stability.lowest().map(rotation_summary),
                followed: None,
            }),
            warnings: unstable
                .map(|rotation| instability_warning(rotation, kind, entries))
                .collect(),
        }
    }
}

fn rotation_summary(rotation: &LowestRotation) -> RotationSummary {
    RotationSummary {
        eigenvalue: rotation.eigenvalue,
        symmetry: rotation.symmetry.to_string(),
        kind: rotation.kind,
        spin: rotation.spin,
    }
}

/// Returns the warning about a rotation that lowers the energy, with the input entries that lead to
/// a lower solution: `entries`, and a lower symmetry if the rotation needs it. It says so if the
/// instability is common for such a solution.
///
/// For an imaginary rotation, whose lower solution has complex coefficients, only orbitals with a
/// definite angular momentum can help, and only if these are not used already.
fn instability_warning(rotation: &LowestRotation, kind: &OrbitalKind, entries: &[&str]) -> String {
    let spin = match rotation.spin {
        RotationSpin::Singlet => "singlet ",
        RotationSpin::Triplet => "triplet ",
        RotationSpin::Unrestricted | RotationSpin::Restricted => "",
    };
    if rotation.kind == RotationKind::Imaginary {
        let mut warning = format!(
            "the solution is not a minimum of the energy among those with complex orbitals: an imaginary rotation of the \
             orbitals with the symmetry {} lowers it (eigenvalue {:.3e} Hartree)",
            rotation.symmetry, rotation.eigenvalue
        );
        warning.push_str(match kind {
            OrbitalKind::Real => {
                "; complex orbitals are available only for linear molecules, with `symmetry: \"angular_momentum\"`, which \
                 may give a lower solution"
            }
            OrbitalKind::Axial { .. } => "; such a solution can't be computed",
        });
        return warning;
    }
    let mut warning = format!(
        "the solution is not a minimum of the energy: a {spin}rotation of the orbitals with the symmetry {} lowers it \
         (eigenvalue {:.3e} Hartree)",
        rotation.symmetry, rotation.eigenvalue
    );
    let entries: Vec<&str> = entries
        .iter()
        .copied()
        .chain(lower_symmetry(rotation.symmetry, kind))
        .collect();
    if !entries.is_empty() {
        // A closed shell can also be unstable towards other complex orbitals, which real ones may
        // not follow.
        let is_certain = *kind == OrbitalKind::Real || rotation.symmetry.is_totally_symmetric();
        let verb = if is_certain { "reach" } else { "look for" };
        warning.push_str(&format!("; to {verb} a lower solution, use "));
        warning.push_str(&entries.join(" and "));
    }
    if kind.is_towards_real_orbitals(rotation.symmetry) {
        warning.push_str(
            ". This is expected for a state with an angular momentum about the axis: with the unpaired electron in a real \
             orbital the energy is often lower",
        );
    }
    warning
}

/// Returns the input entry for the highest symmetry in which a rotation with `symmetry` of orbitals
/// of the given `kind` can be followed, or `None` if it keeps the present one.
fn lower_symmetry(symmetry: RotationSymmetry, kind: &OrbitalKind) -> Option<&'static str> {
    if symmetry.is_totally_symmetric() {
        return None;
    }
    if let OrbitalKind::Axial { .. } = kind {
        // The rotation changes the angular momentum or mixes g and u. No entry gives up only the
        // inversion centre.
        return Some(
            "real orbitals with a plane through the axis as the only symmetry (`symmetry: { plane: \"xz\" }`), which \
             have no definite angular momentum",
        );
    }
    Some(match symmetry {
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
            (linear(1, None), Some("{ plane: \"xz\" }")),
            (linear(0, Some(Reflection::Odd)), Some("\"none\"")),
            (RotationSymmetry::Planar(Reflection::Even), None),
            (RotationSymmetry::Planar(Reflection::Odd), Some("\"none\"")),
        ] {
            let rotation = LowestRotation {
                symmetry,
                kind: RotationKind::Real,
                spin: RotationSpin::Unrestricted,
                eigenvalue: -0.1,
            };
            let stability = Ok(Stability {
                rotations: vec![rotation],
                n_iterations: 1,
            });
            let warnings = StabilityReport::of_checked(&stability, &OrbitalKind::Real).warnings;
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains(FOLLOW), "{}", warnings[0]);
            match entry {
                Some(entry) => assert!(warnings[0].contains(&format!("symmetry: {entry}")), "{}", warnings[0]),
                None => assert!(!warnings[0].contains("symmetry: "), "{}", warnings[0]),
            }
        }
    }

    #[test]
    fn test_warnings_for_axial_orbitals() {
        let occupation = |counts: &[(&str, usize)]| {
            Occupation::PerSymmetry(counts.iter().map(|&(name, n)| (name.parse().unwrap(), n)).collect())
        };
        let kind = |alpha: &[(&str, usize)], beta: &[(&str, usize)]| {
            let [alpha, beta] = [alpha, beta].map(occupation);
            OrbitalKind::new(true, &SpinOccupation { alpha, beta })
        };
        let full = [("σ", 3), ("π+", 1), ("π−", 1)];
        let closed = kind(&full, &full);
        assert_eq!(closed, OrbitalKind::Axial { unequal_pairs: vec![] });
        let pi = kind(&full, &[("σ", 3), ("π−", 1)]);
        assert_eq!(pi, OrbitalKind::Axial { unequal_pairs: vec![1] });
        assert_eq!(
            kind(&[("σ", 3), ("δ+", 1)], &full),
            OrbitalKind::Axial { unequal_pairs: vec![2] }
        );

        // The kind, Λ, parity, whether another symmetry is needed and whether the instability is
        // expected.
        for (kind, lambda, parity, needs_plane, is_expected) in [
            (&pi, 0, None, false, false),
            (&pi, 0, Some(Parity::Ungerade), true, false),
            (&pi, 1, None, true, false),
            (&pi, 2, None, true, true),
            (&pi, 2, Some(Parity::Gerade), true, true),
            (&pi, 2, Some(Parity::Ungerade), true, false),
            (&closed, 2, None, true, false),
        ] {
            let symmetry = RotationSymmetry::Linear {
                lambda,
                parity,
                reflection: None,
            };
            let stability = Ok(Stability {
                rotations: vec![LowestRotation {
                    symmetry,
                    kind: RotationKind::Real,
                    spin: RotationSpin::Unrestricted,
                    eigenvalue: -0.1,
                }],
                n_iterations: 1,
            });
            let warnings = StabilityReport::of_checked(&stability, kind).warnings;
            assert_eq!(warnings.len(), 1);
            assert_eq!(
                warnings[0].contains("real orbitals with a plane"),
                needs_plane,
                "{}",
                warnings[0]
            );
            assert_eq!(warnings[0].contains("expected"), is_expected, "{}", warnings[0]);
        }
    }

    #[test]
    fn test_warnings_for_both_kinds() {
        let rotation = |kind, eigenvalue| LowestRotation {
            symmetry: RotationSymmetry::A,
            kind,
            spin: RotationSpin::Unrestricted,
            eigenvalue,
        };
        let (real, imaginary) = (RotationKind::Real, RotationKind::Imaginary);
        let warnings = |rotations: &[LowestRotation], kind: &OrbitalKind| {
            let stability = Ok(Stability {
                rotations: rotations.to_vec(),
                n_iterations: 1,
            });
            StabilityReport::of_checked(&stability, kind).warnings
        };
        // The real instability can be followed although the imaginary one is lower.
        let both = [rotation(imaginary, -0.3), rotation(imaginary, -0.2), rotation(real, -0.1)];
        let found = warnings(&both, &OrbitalKind::Real);
        assert_eq!(found.len(), 2);
        assert!(found[0].contains(FOLLOW) && !found[0].contains("imaginary"), "{}", found[0]);
        assert!(
            found[1].contains("-3.000e-1") && found[1].contains("imaginary"),
            "{}",
            found[1]
        );
        assert!(
            found[1].contains("angular_momentum") && !found[1].contains(FOLLOW),
            "{}",
            found[1]
        );

        let axial = OrbitalKind::Axial { unequal_pairs: vec![1] };
        let found = warnings(&[rotation(imaginary, -0.3), rotation(real, 0.1)], &axial);
        assert_eq!(found.len(), 1);
        assert!(!found[0].contains("angular_momentum"), "{}", found[0]);
    }

    #[test]
    fn test_failed_analysis() {
        let error = DavidsonError::NotConverged {
            n_iterations: 100,
            residual: 1e-3,
        };
        let report = StabilityReport::of_rhf(&Err(error), &OrbitalKind::Real);
        assert_eq!(report.summary, None);
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("did not converge in 100 iterations"));
    }
}
