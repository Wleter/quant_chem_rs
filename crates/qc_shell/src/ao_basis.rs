//! The basis functions of a calculation: shells in order, with the numbering of their functions.

use std::ops::Range;

use crate::Shell;

/// The basis functions (atomic orbitals, AOs) of a calculation.
///
/// The functions are those of the shells in order, the functions of a shell in its own order (see
/// [`Shell`]). Every matrix over the basis uses this numbering.
///
/// Shells with exactly the same centre share an entry of [`centers`](AoBasis::centers). For a
/// basis placed on a molecule these are the atoms with basis functions.
///
/// # Examples
///
/// ```
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
///
/// // An s and a d shell on one centre and an s shell on another.
/// let shell = |z, l| Shell::new([0.0, 0.0, z], l, ShellKind::Spherical, vec![0.8], vec![1.0]);
/// let basis = AoBasis::new(vec![shell(0.0, 0)?, shell(0.0, 2)?, shell(1.4, 0)?]);
///
/// assert_eq!(basis.n_functions(), 7);
/// assert_eq!(basis.functions(1), 1..6);
/// assert_eq!(basis.centers(), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]);
/// assert_eq!(basis.center_index(2), 1);
/// # Ok::<(), qc_shell::ShellError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AoBasis {
    shells: Vec<Shell>,
    /// Index of the first function of each shell.
    offsets: Vec<usize>,
    n_functions: usize,
    centers: Vec<[f64; 3]>,
    /// Index into `centers` for each shell.
    center_indices: Vec<usize>,
}

impl AoBasis {
    /// Creates the basis of the functions of `shells`, in this order.
    pub fn new(shells: Vec<Shell>) -> Self {
        let mut centers = Vec::new();
        let center_indices = shells
            .iter()
            .map(|shell| {
                let center = shell.center();
                centers.iter().position(|c| *c == center).unwrap_or_else(|| {
                    centers.push(center);
                    centers.len() - 1
                })
            })
            .collect();
        Self {
            offsets: function_offsets(shells.iter().map(Shell::n_functions)),
            n_functions: shells.iter().map(Shell::n_functions).sum(),
            shells,
            centers,
            center_indices,
        }
    }

    /// Returns the shells.
    pub fn shells(&self) -> &[Shell] {
        &self.shells
    }

    /// Returns the number of functions of all shells together.
    pub fn n_functions(&self) -> usize {
        self.n_functions
    }

    /// Returns the indices of the functions of the shell with index `shell`.
    ///
    /// # Panics
    ///
    /// Panics if there is no such shell.
    pub fn functions(&self, shell: usize) -> Range<usize> {
        let start = self.offsets[shell];
        start..start + self.shells[shell].n_functions()
    }

    /// Returns the distinct centres of the shells in bohr, in the order of their first shell.
    pub fn centers(&self) -> &[[f64; 3]] {
        &self.centers
    }

    /// Returns the index in [`centers`](Self::centers) of the centre of the shell with index
    /// `shell`.
    ///
    /// # Panics
    ///
    /// Panics if there is no such shell.
    pub fn center_index(&self, shell: usize) -> usize {
        self.center_indices[shell]
    }
}

impl FromIterator<Shell> for AoBasis {
    fn from_iter<I: IntoIterator<Item = Shell>>(shells: I) -> Self {
        Self::new(shells.into_iter().collect())
    }
}

/// Returns the index of the first function of each shell, or of each group of consecutive shells,
/// given their numbers of functions in order.
///
/// For the shells of an [`AoBasis`], see [`AoBasis::functions`].
pub fn function_offsets(n_functions: impl IntoIterator<Item = usize>) -> Vec<usize> {
    n_functions
        .into_iter()
        .scan(0, |offset, n| {
            let start = *offset;
            *offset += n;
            Some(start)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ShellKind;

    fn shell(center: [f64; 3], l: usize, kind: ShellKind) -> Shell {
        Shell::new(center, l, kind, vec![0.7], vec![1.0]).unwrap()
    }

    #[test]
    fn test_numbering_and_centers() {
        // Two centres that differ in one coordinate only; the first one comes back at the end.
        let (a, b) = ([0.1, -0.2, 0.3], [0.1, -0.2, 0.4]);
        let shells = vec![
            shell(a, 0, ShellKind::Spherical),
            shell(a, 2, ShellKind::Cartesian),
            shell(b, 2, ShellKind::Spherical),
            shell(b, 1, ShellKind::Spherical),
            shell(a, 3, ShellKind::Spherical),
        ];
        let basis = AoBasis::new(shells.clone());

        assert_eq!(basis.shells(), shells);
        assert_eq!(basis.n_functions(), 1 + 6 + 5 + 3 + 7);
        let functions: Vec<_> = (0..5).map(|index| basis.functions(index)).collect();
        assert_eq!(functions, [0..1, 1..7, 7..12, 12..15, 15..22]);

        assert_eq!(basis.centers(), [a, b]);
        let center_indices: Vec<_> = (0..5).map(|index| basis.center_index(index)).collect();
        assert_eq!(center_indices, [0, 0, 1, 1, 0]);

        assert_eq!(shells.into_iter().collect::<AoBasis>(), basis);
    }

    #[test]
    fn test_empty_basis() {
        let basis = AoBasis::new(Vec::new());
        assert_eq!((basis.n_functions(), basis.shells().len(), basis.centers().len()), (0, 0, 0));
    }
}
