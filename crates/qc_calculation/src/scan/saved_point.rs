//! Files with what other points of a scan can start from.

use std::collections::BTreeMap;
use std::io::{
    self,
    Write,
};

use qc_matrix::Matrix;
use qc_scf::Density;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

use crate::OccupationPerSymmetry;
use crate::run::Solution;

/// The converged density and occupation of one point of a scan, from which other points can start.
///
/// It is written in the `safetensors` format (<https://github.com/huggingface/safetensors>), which
/// has libraries in several languages: the length of the header (8 bytes, little-endian), the
/// header in JSON, and the numbers. The file holds the tensor `density_alpha`, the density matrix
/// `P^α` of the spin-up electrons in the basis functions, as little-endian `f64`, and as metadata
/// the `number` of the point (from 1) and its `occupation`, JSON text in the form of
/// `scf.occupation` in the input.
#[derive(Clone, Debug)]
pub struct SavedPoint {
    pub(super) index: usize,
    pub(super) solution: Solution,
}

/// Error returned when a [`SavedPoint`] can't be read or used.
#[derive(Debug, Error)]
pub enum SavedPointError {
    /// The data is not in the format of a saved point.
    #[error("not a saved point of a scan: {0}")]
    Format(&'static str),
    /// The header is not valid.
    #[error("not a saved point of a scan: {0}")]
    Header(#[from] serde_json::Error),
    /// The saved point is one of another scan.
    #[error("the saved point does not belong to this scan")]
    OtherScan,
}

/// The JSON header of the file.
#[derive(Debug, Serialize, Deserialize)]
struct Header {
    #[serde(rename = "__metadata__")]
    metadata: Metadata,
    density_alpha: Tensor,
}

/// The format allows only text as values.
#[derive(Debug, Serialize, Deserialize)]
struct Metadata {
    number: String,
    occupation: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Tensor {
    dtype: String,
    shape: [usize; 2],
    /// The first byte and the one after the last, counted from the end of the header.
    data_offsets: [usize; 2],
}

const DTYPE: &str = "F64";
const F64_SIZE: usize = size_of::<f64>();
/// The size of the length before the header.
const LENGTH_SIZE: usize = size_of::<u64>();

impl SavedPoint {
    /// Returns the index of the point, from 0.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Writes the point.
    ///
    /// # Errors
    ///
    /// Returns the error of `writer`.
    pub fn write(&self, mut writer: impl Write) -> io::Result<()> {
        // The matrix is symmetric, so its order of storage doesn't matter.
        let density = self.solution.density.alpha();
        let header = Header {
            metadata: Metadata {
                number: (self.index + 1).to_string(),
                occupation: serde_json::to_string(&self.solution.occupation)?,
            },
            density_alpha: Tensor {
                dtype: DTYPE.to_owned(),
                shape: [density.nrows(), density.ncols()],
                data_offsets: [0, density.as_slice().len() * F64_SIZE],
            },
        };
        let mut header = serde_json::to_vec(&header)?;
        // Spaces at the end align the numbers.
        header.resize(header.len().next_multiple_of(F64_SIZE), b' ');
        writer.write_all(&(header.len() as u64).to_le_bytes())?;
        writer.write_all(&header)?;
        for x in density.as_slice() {
            writer.write_all(&x.to_le_bytes())?;
        }
        writer.flush()
    }

    /// Reads a point from the content of its file.
    ///
    /// # Errors
    ///
    /// Returns [`SavedPointError::Header`] or [`SavedPointError::Format`] if `bytes` are not a
    /// complete file written by [`write`](Self::write).
    pub fn read(bytes: &[u8]) -> Result<Self, SavedPointError> {
        const TRUNCATED: SavedPointError = SavedPointError::Format("the file is too short");
        let (length, rest) = bytes.split_first_chunk::<LENGTH_SIZE>().ok_or(TRUNCATED)?;
        let length = usize::try_from(u64::from_le_bytes(*length)).map_err(|_| TRUNCATED)?;
        let (header, data) = rest.split_at_checked(length).ok_or(TRUNCATED)?;
        let Header {
            metadata,
            density_alpha:
                Tensor {
                    dtype,
                    shape: [nrows, ncols],
                    data_offsets,
                },
        } = serde_json::from_slice(header)?;

        let index = metadata
            .number
            .parse::<usize>()
            .ok()
            .and_then(|number| number.checked_sub(1))
            .ok_or(SavedPointError::Format("the number of the point is invalid"))?;
        let occupation: BTreeMap<String, usize> = serde_json::from_str(&metadata.occupation)?;
        if dtype != DTYPE || nrows != ncols {
            return Err(SavedPointError::Format("the density is not a square matrix of `F64`"));
        }
        let size = nrows.checked_mul(ncols).and_then(|n| n.checked_mul(F64_SIZE));
        if size != Some(data.len()) || data_offsets != [0, data.len()] {
            return Err(SavedPointError::Format("the size of the density doesn't fit its shape"));
        }
        let (numbers, _) = data.as_chunks::<F64_SIZE>();
        let alpha = Matrix::from_column_major(nrows, ncols, numbers.iter().map(|x| f64::from_le_bytes(*x)).collect());
        Ok(Self {
            index,
            solution: Solution {
                density: Density::from_closed_shell_alpha(alpha),
                occupation: OccupationPerSymmetry::Restricted(occupation),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point() -> SavedPoint {
        SavedPoint {
            index: 6,
            solution: Solution {
                density: Density::from_closed_shell_alpha(Matrix::from_column_major(
                    2,
                    2,
                    vec![0.1, -2.5e-300, -2.5e-300, 1.0 / 3.0],
                )),
                occupation: OccupationPerSymmetry::Restricted([("σg", 3), ("a′", 1)].map(|(s, n)| (s.to_owned(), n)).into()),
            },
        }
    }

    fn written(point: &SavedPoint) -> Vec<u8> {
        let mut bytes = Vec::new();
        point.write(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn test_read_inverts_write() {
        let point = point();
        let bytes = written(&point);
        let read = SavedPoint::read(&bytes).unwrap();
        assert_eq!(read.index(), 6);
        assert_eq!(read.solution.density, point.solution.density);
        assert_eq!(read.solution.occupation, point.solution.occupation);
        // The numbers are at the end, aligned.
        assert_eq!(bytes.len() % 8, 0);
        assert_eq!(bytes[bytes.len() - 32..][..8], 0.1f64.to_le_bytes());
    }

    #[test]
    fn test_invalid_files() {
        let bytes = written(&point());
        for length in [0, 7, 8, 40, bytes.len() - 32, bytes.len() - 1] {
            assert!(SavedPoint::read(&bytes[..length]).is_err(), "{length} bytes");
        }
        assert!(SavedPoint::read(&[&bytes[..], &[0; 8]].concat()).is_err());
        assert!(SavedPoint::read(&[0xff; 64]).is_err());

        // Changes in the header that keep its length.
        let replaced = |from: &str, to: &str| {
            assert_eq!(from.len(), to.len());
            let position = bytes.windows(from.len()).position(|part| part == from.as_bytes()).unwrap();
            let mut bytes = bytes.clone();
            bytes[position..][..to.len()].copy_from_slice(to.as_bytes());
            SavedPoint::read(&bytes)
        };
        assert!(replaced("\"7\"", "\"8\"").is_ok());
        assert!(matches!(replaced("\"7\"", "\"0\""), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("F64", "I64"), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("[2,2]", "[4,1]"), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("[2,2]", "[3,3]"), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("shape", "shapo"), Err(SavedPointError::Header(_))));
    }
}
