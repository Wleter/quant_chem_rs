//! Reading geometries from `.xyz` files.
//!
//! The format: the first line holds the number of atoms `N`, the second line is a free comment,
//! and each of the next `N` lines is `symbol x y z` with coordinates in ångström. Fields are
//! separated by whitespace. Symbols are matched ignoring ASCII case. Only blank lines may follow
//! the atoms, so a multi-frame file (trajectory) is rejected rather than silently truncated.

use std::io;
use std::path::{
    Path,
    PathBuf,
};

use thiserror::Error;

use crate::input::length_unit_to_bohr;
use crate::{
    Atom,
    Element,
};

/// Error from parsing `.xyz` text, with the 1-based line number it refers to.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("line {line}: {reason}")]
pub struct XyzParseError {
    /// 1-based line number.
    pub line: usize,
    /// What is wrong on that line.
    pub reason: String,
}

/// Error returned by [`read_xyz`].
#[derive(Debug, Error)]
pub enum XyzError {
    /// The file couldn't be read.
    #[error("could not read xyz file `{}`", path.display())]
    Io { path: PathBuf, source: io::Error },
    /// The file content isn't valid `.xyz`. The parse error is part of the message rather than
    /// a `source`, so error chains don't print it twice.
    #[error("invalid xyz file `{}`: {error}", path.display())]
    Parse { path: PathBuf, error: XyzParseError },
}

/// Reads the atoms of an `.xyz` file, see [`parse_xyz`].
///
/// # Errors
///
/// Returns [`XyzError::Io`] if the file can't be read and [`XyzError::Parse`] if it isn't valid
/// `.xyz`.
pub fn read_xyz(path: &Path) -> Result<Vec<Atom>, XyzError> {
    let text = std::fs::read_to_string(path).map_err(|source| XyzError::Io {
        path: path.to_owned(),
        source,
    })?;

    parse_xyz(&text).map_err(|error| XyzError::Parse {
        path: path.to_owned(),
        error,
    })
}

/// Parses `.xyz` text into non-ghost atoms with positions converted from ångström to bohr.
///
/// The format is described in the [module documentation](self).
///
/// # Errors
///
/// Returns an [`XyzParseError`] naming the line for a missing or invalid atom count, a malformed
/// atom line, an unknown element symbol, too few atom lines, or non-blank content after the
/// atoms.
///
/// # Examples
///
/// ```
/// use qc_molecule::xyz::parse_xyz;
///
/// let atoms = parse_xyz("2\nH2 molecule\nH 0 0 0\nH 0 0 0.74\n").unwrap();
/// assert_eq!(atoms.len(), 2);
/// assert!((atoms[1].position[2] - 0.74 / 0.529_177_210_544).abs() < 1e-12);
/// ```
pub fn parse_xyz(text: &str) -> Result<Vec<Atom>, XyzParseError> {
    let error = |line: usize, reason: String| XyzParseError { line, reason };
    let mut lines = text.lines().enumerate().map(|(index, line)| (index + 1, line));

    let count_line = lines.next().map_or("", |(_, line)| line);
    let n_atoms: usize = count_line
        .trim()
        .parse()
        .map_err(|_| error(1, format!("expected the number of atoms, found `{}`", count_line.trim())))?;
    // The comment line is ignored.
    lines.next();

    let to_bohr = length_unit_to_bohr("Angstrom").expect("unit_systems defines Angstrom");
    let mut atoms = Vec::with_capacity(n_atoms);
    for (number, line) in lines.by_ref().take(n_atoms) {
        atoms.push(parse_atom_line(line, to_bohr).map_err(|reason| error(number, reason))?);
    }
    if atoms.len() < n_atoms {
        return Err(error(
            text.lines().count(),
            format!("expected {n_atoms} atom lines, but the file ends after {}", atoms.len()),
        ));
    }

    if let Some((number, _)) = lines.find(|(_, line)| !line.trim().is_empty()) {
        return Err(error(
            number,
            format!("unexpected content after the {n_atoms} atoms (multi-frame files are not supported)"),
        ));
    }

    Ok(atoms)
}

/// Parses `symbol x y z` (coordinates multiplied by `to_bohr`) into an atom.
fn parse_atom_line(line: &str, to_bohr: f64) -> Result<Atom, String> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let [symbol, coordinates @ ..] = fields.as_slice() else {
        return Err("expected `symbol x y z`, found an empty line".to_owned());
    };
    let [x, y, z] = coordinates else {
        return Err(format!("expected `symbol x y z`, found `{}`", line.trim()));
    };

    let element: Element = symbol.parse().map_err(|e| format!("{e}"))?;
    let mut position = [0.0; 3];
    for (value, field) in position.iter_mut().zip([x, y, z]) {
        *value = field.parse::<f64>().map_err(|_| format!("invalid coordinate `{field}`"))? * to_bohr;
    }

    Ok(Atom::new(element, position))
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::input::{
        BOHR_IN_ANGSTROM,
        CONVERSION_TOLERANCE,
    };

    #[test]
    fn parses_atoms_and_converts_to_bohr() {
        let text = "3\nwater, comment may contain anything: 1 2 3\n  o   0.0  0.0  0.1173\nH 0.0 0.7572 -0.4692\n\tH\t0.0\t-0.7572\t-0.4692\n\n";
        let atoms = parse_xyz(text).unwrap();

        let symbols: Vec<_> = atoms.iter().map(|a| a.element.symbol()).collect();
        assert_eq!(symbols, ["O", "H", "H"]);
        assert!(atoms.iter().all(|a| !a.ghost));
        assert_approx_eq!(iter => atoms[2].position, [0.0, -0.7572 / BOHR_IN_ANGSTROM, -0.4692 / BOHR_IN_ANGSTROM], CONVERSION_TOLERANCE);
    }

    #[test]
    fn errors_name_the_line() {
        let cases = [
            ("", 1, "expected the number of atoms, found ``"),
            ("two\n\nH 0 0 0\n", 1, "expected the number of atoms, found `two`"),
            ("2\n\nH 0 0 0\n", 3, "expected 2 atom lines, but the file ends after 1"),
            ("1\n\nH 0 0\n", 3, "expected `symbol x y z`, found `H 0 0`"),
            ("1\n\nH 0 0 0 1.0\n", 3, "expected `symbol x y z`, found `H 0 0 0 1.0`"),
            ("1\n\n\n", 3, "expected `symbol x y z`, found an empty line"),
            ("1\n\nXx 0 0 0\n", 3, "unknown element symbol `Xx`"),
            ("1\n\nH 0 zero 0\n", 3, "invalid coordinate `zero`"),
            (
                "1\n\nH 0 0 0\n\n1\n\nH 0 0 1\n",
                5,
                "unexpected content after the 1 atoms (multi-frame files are not supported)",
            ),
        ];
        for (text, line, reason) in cases {
            assert_eq!(
                parse_xyz(text),
                Err(XyzParseError {
                    line,
                    reason: reason.to_owned()
                }),
                "{text:?}"
            );
        }
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let error = read_xyz(Path::new("does/not/exist.xyz")).unwrap_err();
        assert!(matches!(error, XyzError::Io { .. }));
        assert_eq!(error.to_string(), "could not read xyz file `does/not/exist.xyz`");
    }
}
