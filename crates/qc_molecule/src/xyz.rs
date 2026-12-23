//! Reading geometries from `.xyz` files.
//!
//! The format: the first line holds the number of atoms `N`, the second line is a free comment,
//! and each of the next `N` lines is `symbol x y z` with coordinates in ångström. Fields are
//! separated by whitespace. Symbols are matched ignoring ASCII case. A file may hold several
//! geometries (frames) one after the other, with any number of blank lines between them. Where one
//! geometry is expected, such a file is rejected rather than silently truncated.

use std::io;
use std::iter::{
    Enumerate,
    Peekable,
};
use std::path::{
    Path,
    PathBuf,
};
use std::str::Lines;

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

/// Error returned by [`read_xyz`] and [`read_xyz_frames`].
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
    read(path, parse_xyz)
}

/// Reads all geometries of an `.xyz` file, see [`parse_xyz_frames`].
///
/// # Errors
///
/// Returns [`XyzError::Io`] if the file can't be read and [`XyzError::Parse`] if it isn't valid
/// `.xyz`.
pub fn read_xyz_frames(path: &Path) -> Result<Vec<Vec<Atom>>, XyzError> {
    read(path, parse_xyz_frames)
}

/// Reads the file at `path` with `parse`.
fn read<T>(path: &Path, parse: impl Fn(&str) -> Result<T, XyzParseError>) -> Result<T, XyzError> {
    let text = std::fs::read_to_string(path).map_err(|source| XyzError::Io {
        path: path.to_owned(),
        source,
    })?;

    parse(&text).map_err(|error| XyzError::Parse {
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
    let mut lines = NumberedLines::new(text);
    let atoms = parse_frame(&mut lines)?;
    match lines.next_filled() {
        None => Ok(atoms),
        Some((line, _)) => Err(XyzParseError {
            line,
            reason: format!(
                "unexpected content after the {} atoms (expected a single geometry)",
                atoms.len()
            ),
        }),
    }
}

/// Parses all geometries of `.xyz` text, at least one, each as [`parse_xyz`] does.
///
/// # Errors
///
/// Returns an [`XyzParseError`] as [`parse_xyz`] does, for the first geometry that is invalid.
///
/// # Examples
///
/// ```
/// use qc_molecule::xyz::parse_xyz_frames;
///
/// let frames = parse_xyz_frames("1\n\nH 0 0 0\n1\n\nH 0 0 1\n").unwrap();
/// assert_eq!(frames.len(), 2);
/// ```
pub fn parse_xyz_frames(text: &str) -> Result<Vec<Vec<Atom>>, XyzParseError> {
    let mut lines = NumberedLines::new(text);
    let mut frames = vec![parse_frame(&mut lines)?];
    while lines.next_filled().is_some() {
        frames.push(parse_frame(&mut lines)?);
    }
    Ok(frames)
}

/// The lines of a text with their numbers, counted from 1.
struct NumberedLines<'a> {
    lines: Peekable<Enumerate<Lines<'a>>>,
    /// The number of the last line taken.
    last: usize,
}

impl<'a> NumberedLines<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            lines: text.lines().enumerate().peekable(),
            last: 0,
        }
    }

    /// Skips blank lines and returns the first other one, which stays the next line.
    fn next_filled(&mut self) -> Option<(usize, &'a str)> {
        while self.lines.next_if(|(_, line)| line.trim().is_empty()).is_some() {}
        self.lines.peek().map(|&(index, line)| (index + 1, line))
    }
}

impl<'a> Iterator for NumberedLines<'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        let (index, line) = self.lines.next()?;
        self.last = index + 1;
        Some((self.last, line))
    }
}

/// Parses one geometry from its atom count to its last atom.
fn parse_frame(lines: &mut NumberedLines<'_>) -> Result<Vec<Atom>, XyzParseError> {
    let error = |line: usize, reason: String| XyzParseError { line, reason };

    let (count_number, count_line) = lines.next().unwrap_or((1, ""));
    let n_atoms: usize = count_line.trim().parse().map_err(|_| {
        error(
            count_number,
            format!("expected the number of atoms, found `{}`", count_line.trim()),
        )
    })?;
    // The comment line is ignored.
    lines.next();

    let to_bohr = length_unit_to_bohr("Angstrom").expect("unit_systems defines Angstrom");
    let mut atoms = Vec::new();
    for (number, line) in lines.by_ref().take(n_atoms) {
        atoms.push(parse_atom_line(line, to_bohr).map_err(|reason| error(number, reason))?);
    }
    if atoms.len() < n_atoms {
        return Err(error(
            lines.last,
            format!("expected {n_atoms} atom lines, but the file ends after {}", atoms.len()),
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
                "unexpected content after the 1 atoms (expected a single geometry)",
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
    fn parses_several_frames() {
        let text = "1\nfirst\nH 0 0 0\n2\n\nO 0 0 0\nH 0 0 1\n\n \n1\nlast\nHe 0 0 0\n\n";
        let frames = parse_xyz_frames(text).unwrap();
        let symbols: Vec<Vec<_>> = frames
            .iter()
            .map(|atoms| atoms.iter().map(|atom| atom.element.symbol()).collect())
            .collect();
        assert_eq!(symbols, [vec!["H"], vec!["O", "H"], vec!["He"]]);
        assert_eq!(
            parse_xyz_frames("1\n\nH 0 0 1\n").unwrap(),
            [parse_xyz("1\n\nH 0 0 1\n").unwrap()]
        );

        // Line numbers count from the start of the file.
        for (text, line) in [
            ("", 1),
            ("1\n\nH 0 0 0\n\nH 0 0 1\n", 5),
            ("1\n\nH 0 0 0\n1\n\nH 0 0\n", 6),
            ("1\n\nH 0 0 0\n2\n\nH 0 0 0\n", 6),
        ] {
            assert_eq!(parse_xyz_frames(text).unwrap_err().line, line, "{text:?}");
        }
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let error = read_xyz(Path::new("does/not/exist.xyz")).unwrap_err();
        assert!(matches!(error, XyzError::Io { .. }));
        assert_eq!(error.to_string(), "could not read xyz file `does/not/exist.xyz`");
    }
}
