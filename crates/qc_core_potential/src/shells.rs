//! The atomic shells whose electrons a potential replaces.

/// Returns the numbers of s, p, d and f shells whose electrons a potential for `core_electrons`
/// electrons replaces, or `None` if no common potential replaces that number.
///
/// The number alone doesn't determine the shells: 60 electrons are those of krypton with 4d and 4f,
/// but without 5s and 5p. The result is what the potentials of the Stuttgart, def2, LANL and SBKJC
/// families replace. Potentials that include a partly filled 4f or 5f shell in the core are not
/// covered.
///
/// # Examples
///
/// ```
/// use qc_core_potential::replaced_shells;
///
/// // 1s2s3s, 2p3p, 3d
/// assert_eq!(replaced_shells(28), Some([3, 2, 1, 0]));
/// assert_eq!(replaced_shells(3), None);
/// ```
pub fn replaced_shells(core_electrons: u32) -> Option<[usize; 4]> {
    Some(match core_electrons {
        0 => [0, 0, 0, 0],
        2 => [1, 0, 0, 0],
        10 => [2, 1, 0, 0],
        18 => [3, 2, 0, 0],
        28 => [3, 2, 1, 0],
        36 => [4, 3, 1, 0],
        46 => [4, 3, 2, 0],
        54 => [5, 4, 2, 0],
        60 => [4, 3, 2, 1],
        68 => [5, 4, 2, 1],
        78 => [5, 4, 3, 1],
        92 => [5, 4, 3, 2],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shells_hold_the_replaced_electrons() {
        for core_electrons in 0..=118 {
            if let Some(shells) = replaced_shells(core_electrons) {
                let electrons: usize = shells.iter().enumerate().map(|(l, n)| 2 * (2 * l + 1) * n).sum();
                assert_eq!(electrons, core_electrons as usize);
            }
        }
    }
}
