//! Files with what other points of a scan can start from.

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
/// header in JSON, and the numbers. The file holds the density matrices in the basis functions as
/// little-endian `f64`: the tensor `density_alpha` is `P^α` of the spin-up electrons, and
/// `density_beta` is `P^β` of the spin-down electrons, absent for closed-shell methods, where it
/// equals `P^α`. The metadata are the `number` of the point (from 1) and its `occupation`, JSON
/// text in the form of `scf.occupation` in the input.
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
    /// Present if the occupation is given for each spin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    density_beta: Option<Tensor>,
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

impl Tensor {
    /// Describes `matrix`, whose numbers begin `start` bytes after the header.
    fn new(matrix: &Matrix, start: usize) -> Self {
        Self {
            dtype: DTYPE.to_owned(),
            shape: [matrix.nrows(), matrix.ncols()],
            data_offsets: [start, start + matrix.as_slice().len() * F64_SIZE],
        }
    }

    /// Reads the square matrix whose numbers begin `start` bytes after the header, in `data`.
    /// Returns it and the byte after its last.
    fn read(&self, data: &[u8], start: usize) -> Result<(Matrix, usize), SavedPointError> {
        const SIZE: SavedPointError = SavedPointError::Format("the size of a density doesn't fit its shape");
        let [nrows, ncols] = self.shape;
        if self.dtype != DTYPE || nrows != ncols {
            return Err(SavedPointError::Format("a density is not a square matrix of `F64`"));
        }
        let end = nrows
            .checked_mul(ncols)
            .and_then(|n| n.checked_mul(F64_SIZE))
            .and_then(|size| size.checked_add(start))
            .ok_or(SIZE)?;
        if self.data_offsets != [start, end] {
            return Err(SIZE);
        }
        let (numbers, _) = data.get(start..end).ok_or(SIZE)?.as_chunks::<F64_SIZE>();
        let numbers = numbers.iter().map(|x| f64::from_le_bytes(*x)).collect();
        Ok((Matrix::from_column_major(nrows, ncols, numbers), end))
    }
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
        // The matrices are symmetric, so their order of storage doesn't matter.
        let Solution { density, occupation } = &self.solution;
        let alpha = density.alpha();
        let beta = match occupation {
            OccupationPerSymmetry::ClosedShell(_) => None,
            OccupationPerSymmetry::PerSpin(_) => Some(density.beta()),
        };
        let density_alpha = Tensor::new(alpha, 0);
        let [_, alpha_end] = density_alpha.data_offsets;
        let header = Header {
            metadata: Metadata {
                number: (self.index + 1).to_string(),
                occupation: serde_json::to_string(occupation)?,
            },
            density_alpha,
            density_beta: beta.map(|beta| Tensor::new(beta, alpha_end)),
        };
        let mut header = serde_json::to_vec(&header)?;
        // Spaces at the end align the numbers.
        header.resize(header.len().next_multiple_of(F64_SIZE), b' ');
        writer.write_all(&(header.len() as u64).to_le_bytes())?;
        writer.write_all(&header)?;
        for x in [Some(alpha), beta].into_iter().flatten().flat_map(Matrix::as_slice) {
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
            density_alpha,
            density_beta,
        } = serde_json::from_slice(header)?;

        let index = metadata
            .number
            .parse::<usize>()
            .ok()
            .and_then(|number| number.checked_sub(1))
            .ok_or(SavedPointError::Format("the number of the point is invalid"))?;
        let occupation: OccupationPerSymmetry = serde_json::from_str(&metadata.occupation)?;
        let (alpha, alpha_end) = density_alpha.read(data, 0)?;
        let (density, end) = match (&occupation, density_beta) {
            (OccupationPerSymmetry::ClosedShell(_), None) => (Density::from_closed_shell_alpha(alpha), alpha_end),
            (OccupationPerSymmetry::PerSpin(_), Some(density_beta)) => {
                let (beta, end) = density_beta.read(data, alpha_end)?;
                if beta.nrows() != alpha.nrows() {
                    return Err(SavedPointError::Format("the densities of the spins have different sizes"));
                }
                (Density::from_alpha_beta(alpha, beta), end)
            }
            _ => return Err(SavedPointError::Format("the densities don't fit the form of the occupation")),
        };
        if end != data.len() {
            return Err(SavedPointError::Format("the file is longer than its densities"));
        }
        Ok(Self {
            index,
            solution: Solution { density, occupation },
        })
    }
}

#[cfg(test)]
mod tests {
    use qc_scf::input::SpinOccupationInput;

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
                occupation: OccupationPerSymmetry::ClosedShell(
                    [("σg", 3), ("a′", 1)].map(|(s, n)| (s.to_owned(), n)).into(),
                ),
            },
        }
    }

    fn unrestricted_point() -> SavedPoint {
        let counts = |counts: &[(&str, usize)]| counts.iter().map(|&(s, n)| (s.to_owned(), n)).collect();
        SavedPoint {
            index: 6,
            solution: Solution {
                density: Density::from_alpha_beta(
                    Matrix::from_column_major(2, 2, vec![0.1, -2.5e-300, -2.5e-300, 1.0 / 3.0]),
                    Matrix::from_column_major(2, 2, vec![0.7, 0.2, 0.2, -0.0]),
                ),
                // Without spin-down electrons the map is empty.
                occupation: OccupationPerSymmetry::PerSpin(SpinOccupationInput {
                    alpha: counts(&[("σg", 1)]),
                    beta: counts(&[]),
                }),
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
        for (point, last_matrix) in [(point(), 0.1f64), (unrestricted_point(), 0.7)] {
            let bytes = written(&point);
            let read = SavedPoint::read(&bytes).unwrap();
            assert_eq!(read.index(), 6);
            assert_eq!(read.solution.density, point.solution.density);
            assert_eq!(read.solution.occupation, point.solution.occupation);
            // The numbers are at the end, aligned.
            assert_eq!(bytes.len() % 8, 0);
            assert_eq!(bytes[bytes.len() - 32..][..8], last_matrix.to_le_bytes());
        }
    }

    #[test]
    fn test_invalid_files() {
        for point in [point(), unrestricted_point()] {
            let bytes = written(&point);
            for length in [0, 7, 8, 40, bytes.len() - 32, bytes.len() - 1] {
                assert!(SavedPoint::read(&bytes[..length]).is_err(), "{length} bytes");
            }
            assert!(SavedPoint::read(&[&bytes[..], &[0; 8]].concat()).is_err());
        }
        assert!(SavedPoint::read(&[0xff; 64]).is_err());

        // Changes in the header that keep its length.
        let replaced_in = |point: &SavedPoint, from: &str, to: &str| {
            let mut bytes = written(point);
            assert_eq!(from.len(), to.len());
            let position = bytes.windows(from.len()).position(|part| part == from.as_bytes()).unwrap();
            bytes[position..][..to.len()].copy_from_slice(to.as_bytes());
            SavedPoint::read(&bytes)
        };
        let replaced = |from: &str, to: &str| replaced_in(&point(), from, to);
        assert!(replaced("\"7\"", "\"8\"").is_ok());
        assert!(matches!(replaced("\"7\"", "\"0\""), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("F64", "I64"), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("[2,2]", "[4,1]"), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("[2,2]", "[3,3]"), Err(SavedPointError::Format(_))));
        assert!(matches!(replaced("shape", "shapo"), Err(SavedPointError::Header(_))));

        // The β density is missing, or begins at another place than after the α density.
        for (from, to) in [
            ("density_beta", "density_beto"),
            ("[32,64]", "[31,63]"),
            ("[32,64]", "[00,32]"),
        ] {
            assert!(replaced_in(&unrestricted_point(), from, to).is_err(), "{from} to {to}");
        }
    }
}
