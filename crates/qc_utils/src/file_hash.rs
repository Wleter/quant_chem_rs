//! SHA-256 hashes of files named in input files (feature `file-hash`).
//!
//! A resolved input keeps the paths of the files it reads (geometries, basis sets) and records
//! each file's hash beside its path. When such an input is run again, [`check_file_sha256`]
//! finds out whether a file has changed since, so a re-run can't silently compute something
//! else.
//!
//! # Examples
//!
//! ```no_run
//! use std::path::Path;
//!
//! use qc_utils::file_hash::{
//!     check_file_sha256,
//!     file_sha256,
//! };
//!
//! let path = Path::new("water.xyz");
//! let hash = file_sha256(path)?;
//! assert_eq!(hash.len(), 64);
//! check_file_sha256(path, &hash)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::io;
use std::path::{
    Path,
    PathBuf,
};

use sha2::{
    Digest,
    Sha256,
};
use thiserror::Error;

/// The JSON Schema pattern of a hash as returned by [`file_sha256`]: 64 lowercase hexadecimal
/// digits.
pub const SHA256_PATTERN: &str = "^[0-9a-f]{64}$";

/// Error returned by [`file_sha256`] and [`check_file_sha256`].
#[derive(Debug, Error)]
pub enum FileHashError {
    /// The file can't be read.
    #[error("can't read `{}`: {source}", path.display())]
    Read {
        /// The file.
        path: PathBuf,
        /// The reason.
        source: io::Error,
    },
    /// The file's hash differs from the expected one.
    #[error(
        "`{}` has changed: its SHA-256 is {found}, but the input expects {expected}",
        path.display()
    )]
    Mismatch {
        /// The file.
        path: PathBuf,
        /// The hash given in the input.
        expected: String,
        /// The hash of the file.
        found: String,
    },
}

/// Returns the SHA-256 hash of the file at `path` as 64 lowercase hexadecimal digits.
///
/// # Errors
///
/// Returns [`FileHashError::Read`] if the file can't be read.
pub fn file_sha256(path: &Path) -> Result<String, FileHashError> {
    let bytes = std::fs::read(path).map_err(|source| FileHashError::Read {
        path: path.to_owned(),
        source,
    })?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

/// Checks that the file at `path` has the SHA-256 hash `expected` (hexadecimal digits, of either
/// case).
///
/// # Errors
///
/// Returns [`FileHashError::Read`] if the file can't be read and [`FileHashError::Mismatch`] if
/// its hash differs.
pub fn check_file_sha256(path: &Path, expected: &str) -> Result<(), FileHashError> {
    let found = file_sha256(path)?;
    if found.eq_ignore_ascii_case(expected) {
        Ok(())
    } else {
        Err(FileHashError::Mismatch {
            path: path.to_owned(),
            expected: expected.to_owned(),
            found,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `test_data/abc.txt` holds the three bytes `abc`; its SHA-256 is the example of FIPS 180-2,
    /// appendix B.1.
    fn abc_file() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("test_data/abc.txt")
    }

    const ABC_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    /// The SHA-256 of no bytes, a hash that `abc.txt` doesn't have.
    const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    #[test]
    fn test_known_hash() {
        assert_eq!(file_sha256(&abc_file()).unwrap(), ABC_SHA256);
    }

    #[test]
    fn test_check() {
        let path = abc_file();
        check_file_sha256(&path, ABC_SHA256).unwrap();
        check_file_sha256(&path, &ABC_SHA256.to_uppercase()).unwrap();

        let error = check_file_sha256(&path, EMPTY_SHA256).unwrap_err();
        let FileHashError::Mismatch { expected, found, .. } = &error else {
            panic!("expected a mismatch, got {error:?}");
        };
        assert_eq!((expected.as_str(), found.as_str()), (EMPTY_SHA256, ABC_SHA256));
        assert!(error.to_string().contains("abc.txt` has changed"), "{error}");
    }

    #[test]
    fn test_missing_file() {
        let error = file_sha256(Path::new("no/such/file.xyz")).unwrap_err();
        assert!(matches!(error, FileHashError::Read { .. }));
        assert!(error.to_string().starts_with("can't read `no/such/file.xyz`"), "{error}");
    }
}
