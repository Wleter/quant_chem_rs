//! Shells built from the same primitives, to be integrated together.

use qc_matrix::Matrix;
use qc_shell::{
    Shell,
    ShellKind,
    cartesian_to_spherical,
};

/// Consecutive shells with the same centre, angular momentum and kind that share primitives.
///
/// In generally contracted basis sets (e.g. cc-pVXZ), several shells of an atom are different
/// contractions of one set of primitives. Integrals over primitives are then the same for all
/// these shells, so computing the shells together evaluates them once.
///
/// The functions of a group are those of its shells in order, so they are consecutive in the
/// basis too.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShellGroup {
    center: [f64; 3],
    l: usize,
    kind: ShellKind,
    n_shell_functions: usize,
    /// The functions of a shell in its Cartesian components, one row each. `None` if they are the
    /// components.
    transformation: Option<Matrix>,
    /// The distinct exponents of all shells.
    exponents: Vec<f64>,
    /// For each shell, its coefficients of the primitives in `exponents` (as in
    /// [`Shell::coefficients`]), 0 for those it doesn't contain.
    contractions: Vec<Vec<f64>>,
}

impl ShellGroup {
    /// Creates a group of one shell.
    pub(crate) fn new(shell: &Shell) -> Self {
        let mut group = Self {
            center: shell.center(),
            l: shell.l(),
            kind: shell.kind(),
            n_shell_functions: shell.n_functions(),
            transformation: (shell.kind() == ShellKind::Spherical && shell.l() >= 2)
                .then(|| cartesian_to_spherical(shell.l())),
            exponents: Vec::new(),
            contractions: Vec::new(),
        };
        group.push(shell);
        group
    }

    /// Creates a group whose only function is the constant 1, an s function with exponent 0.
    ///
    /// Its product with a function is that function, so a [`ShellPair`](crate::shell_pair::ShellPair)
    /// with this group describes single functions. The function doesn't depend on `center`.
    pub(crate) fn one(center: [f64; 3]) -> Self {
        Self {
            center,
            l: 0,
            kind: ShellKind::Spherical,
            n_shell_functions: 1,
            transformation: None,
            exponents: vec![0.0],
            contractions: vec![vec![1.0]],
        }
    }

    /// Splits `shells` into groups, keeping their order.
    ///
    /// A shell joins the group of the shell before it if they have the same centre, angular
    /// momentum and kind, and an exponent of the shell occurs in the group.
    pub(crate) fn split(shells: &[Shell]) -> Vec<Self> {
        let mut groups: Vec<Self> = Vec::new();
        for shell in shells {
            match groups.last_mut() {
                Some(group) if group.shares_primitives(shell) => group.push(shell),
                _ => groups.push(Self::new(shell)),
            }
        }
        groups
    }

    /// Returns the group with combinations of the functions of each shell in their place. Each
    /// column of the square matrix `coefficients` has the coefficients of one combination.
    pub(crate) fn with_functions(self, coefficients: &Matrix) -> Self {
        let transformation = match &self.transformation {
            Some(transformation) => coefficients.transpose() * transformation,
            None => coefficients.transpose().to_owned(),
        };
        Self {
            transformation: Some(transformation),
            ..self
        }
    }

    fn shares_primitives(&self, shell: &Shell) -> bool {
        (self.center, self.l, self.kind) == (shell.center(), shell.l(), shell.kind())
            && shell.exponents().iter().any(|exponent| self.exponents.contains(exponent))
    }

    fn push(&mut self, shell: &Shell) {
        let mut contraction = vec![0.0; self.exponents.len()];
        for (&exponent, &coefficient) in shell.exponents().iter().zip(shell.coefficients()) {
            match self.exponents.iter().position(|&x| x == exponent) {
                // Adding also covers a shell that lists an exponent twice.
                Some(index) => contraction[index] += coefficient,
                None => {
                    self.exponents.push(exponent);
                    contraction.push(coefficient);
                }
            }
        }
        self.contractions.push(contraction);
        for contraction in &mut self.contractions {
            contraction.resize(self.exponents.len(), 0.0);
        }
    }

    /// Returns the common centre in bohr.
    pub(crate) fn center(&self) -> [f64; 3] {
        self.center
    }

    /// Returns the common angular momentum.
    pub(crate) fn l(&self) -> usize {
        self.l
    }

    /// Returns the functions of a shell in its Cartesian components, one row each, or `None` if
    /// they are the components.
    pub(crate) fn transformation(&self) -> Option<&Matrix> {
        self.transformation.as_ref()
    }

    /// Returns the distinct exponents of all shells.
    pub(crate) fn exponents(&self) -> &[f64] {
        &self.exponents
    }

    /// Returns the contraction coefficients of each shell, one for every exponent.
    pub(crate) fn contractions(&self) -> &[Vec<f64>] {
        &self.contractions
    }

    /// Returns the number of functions of each shell.
    pub(crate) fn n_shell_functions(&self) -> usize {
        self.n_shell_functions
    }

    /// Returns the number of functions of all shells together.
    pub(crate) fn n_functions(&self) -> usize {
        self.n_shell_functions * self.contractions.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell(center: [f64; 3], l: usize, kind: ShellKind, exponents: &[f64]) -> Shell {
        let coefficients = (1..=exponents.len()).map(|c| c as f64).collect();
        Shell::new(center, l, kind, exponents.to_vec(), coefficients).unwrap()
    }

    #[test]
    fn test_split() {
        use ShellKind::{
            Cartesian,
            Spherical,
        };
        let (a, b) = ([0.0; 3], [0.0, 0.0, 1.0]);
        let shells = [
            shell(a, 0, Spherical, &[5.0, 1.0]),
            shell(a, 0, Spherical, &[1.0, 0.3]), // shares 1.0
            shell(a, 0, Spherical, &[0.3]),      // shares 0.3 with the second shell only
            shell(a, 0, Spherical, &[0.7]),      // shares nothing
            shell(a, 1, Spherical, &[0.7]),      // other l
            shell(a, 1, Cartesian, &[0.7]),      // other kind
            shell(b, 1, Cartesian, &[0.7]),      // other centre
            shell(a, 1, Cartesian, &[0.7]),      // equal to an earlier shell, but not consecutive
        ];
        let groups = ShellGroup::split(&shells);
        let sizes: Vec<usize> = groups.iter().map(|group| group.contractions().len()).collect();
        assert_eq!(sizes, [3, 1, 1, 1, 1, 1]);
        let n_functions: Vec<usize> = groups.iter().map(ShellGroup::n_functions).collect();
        assert_eq!(n_functions, [3, 1, 3, 3, 3, 3]);

        assert_eq!(groups[0].exponents(), [5.0, 1.0, 0.3]);
        let [c0, c1, c2] = [0, 1, 2].map(|i| shells[i].coefficients());
        let expected = [[c0[0], c0[1], 0.0], [0.0, c1[0], c1[1]], [0.0, 0.0, c2[0]]];
        assert_eq!(groups[0].contractions(), expected);
        assert!(ShellGroup::split(&[]).is_empty());
    }

    #[test]
    fn test_repeated_exponent() {
        let shell = shell([0.0; 3], 0, ShellKind::Spherical, &[2.0, 0.5, 2.0]);
        let group = ShellGroup::new(&shell);
        let c = shell.coefficients();
        assert_eq!(group.exponents(), [2.0, 0.5]);
        assert_eq!(group.contractions(), [[c[0] + c[2], c[1]]]);
    }
}
