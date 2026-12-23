//! The directory with the results of a scan, shared by all processes that compute its points.

use std::fs::{
    self,
    File,
    TryLockError,
};
use std::io::{
    BufWriter,
    ErrorKind,
    Write,
};
use std::path::{
    Path,
    PathBuf,
};
use std::time::SystemTime;

use anyhow::{
    Context,
    bail,
};
use log::warn;
use qc_calculation::{
    CalculationInput,
    CalculationOutput,
    SavedPoint,
    Status,
};
use serde::Deserialize;

use crate::output_file::write_json;

/// The directory with the results of a scan:
///
/// - `input.json`: the resolved input;
/// - `points/0001.json`, …: the output of each point that has been computed;
/// - `densities/0001.safetensors`, …: what other points can start from ([`SavedPoint`]);
/// - `locks/`: empty files, locked by the processes while they compute the points.
///
/// Files are written under another name first and then renamed, so that a file is always complete,
/// whenever a process is killed. The operating system releases the locks of a process that ends in
/// any way. Where locks have no effect between the nodes of a cluster, points can be computed
/// twice, but the files stay complete.
#[derive(Debug)]
pub(crate) struct ScanDirectory {
    path: PathBuf,
    /// The number of digits in the file names.
    n_digits: usize,
    /// Whether the file system has locks.
    has_locks: bool,
}

/// A result in the directory, as far as it is needed to decide what to compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PointRecord {
    pub(crate) status: Status,
    /// When the file was written, which tells a result from a later one of the same point.
    modified: SystemTime,
}

/// The right to compute a point, which no other process has as long as this exists.
#[derive(Debug)]
pub(crate) struct Claim {
    _lock: Option<File>,
}

impl ScanDirectory {
    /// Opens the directory at `path` for the scan of `input`, a resolved input with `n_points`
    /// points. Creates it if it doesn't exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory holds a scan with other results
    /// ([`CalculationInput::difference`]), or can't be read or created.
    pub(crate) fn open(path: &Path, input: &CalculationInput, n_points: usize) -> anyhow::Result<Self> {
        for name in ["points", "densities", "locks"] {
            let path = path.join(name);
            fs::create_dir_all(&path).with_context(|| format!("cannot create the directory `{}`", path.display()))?;
        }
        let mut directory = Self {
            path: path.to_owned(),
            n_digits: n_points.to_string().len().max(4),
            has_locks: true,
        };

        // Processes that start together must not both find the input missing.
        let lock = directory.open_lock("input")?;
        match lock.lock() {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::Unsupported => {
                warn!(
                    "the file system of `{}` has no locks: processes that run at the same time may compute the same points",
                    path.display()
                );
                directory.has_locks = false;
            }
            Err(error) => return Err(error).with_context(|| format!("cannot lock `{}`", path.display())),
        }
        let input_path = path.join("input.json");
        match read_if_exists(&input_path)? {
            None => write_whole(&input_path, |writer| write_json(writer, input))?,
            Some(text) => {
                let existing: CalculationInput = serde_json::from_slice(&text)
                    .with_context(|| format!("`{}` is not the input of a scan", input_path.display()))?;
                if let Some(section) = existing.difference(input) {
                    bail!(
                        "`{}` has the results of another input: `{section}` is different; choose another directory with \
                         `--output`",
                        path.display()
                    );
                }
            }
        }
        Ok(directory)
    }

    /// Claims the point `index`, or returns `None` if another process has it.
    ///
    /// # Errors
    ///
    /// Returns an error if the file of the lock can't be created or locked.
    pub(crate) fn claim(&self, index: usize) -> anyhow::Result<Option<Claim>> {
        if !self.has_locks {
            return Ok(Some(Claim { _lock: None }));
        }
        let lock = self.open_lock(&self.name(index))?;
        match lock.try_lock() {
            Ok(()) => Ok(Some(Claim { _lock: Some(lock) })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => {
                Err(error).with_context(|| format!("cannot lock point {} in `{}`", index + 1, self.path.display()))
            }
        }
    }

    /// Returns the result of the point `index`, or `None` if there is none.
    ///
    /// # Errors
    ///
    /// Returns an error if the file can't be read or is not an output.
    pub(crate) fn record(&self, index: usize) -> anyhow::Result<Option<PointRecord>> {
        #[derive(Deserialize)]
        struct OutputStatus {
            status: Status,
        }
        let path = self.output_path(index);
        // The time first: a file that is replaced in between then counts as a later one.
        let modified = match fs::metadata(&path).and_then(|metadata| metadata.modified()) {
            Ok(modified) => modified,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error).with_context(|| format!("cannot read `{}`", path.display())),
        };
        let Some(text) = read_if_exists(&path)? else {
            return Ok(None);
        };
        let OutputStatus { status } =
            serde_json::from_slice(&text).with_context(|| format!("`{}` is not an output file", path.display()))?;
        Ok(Some(PointRecord { status, modified }))
    }

    /// Writes the results of the point `index`.
    ///
    /// # Errors
    ///
    /// Returns an error if a file can't be written.
    pub(crate) fn write(&self, index: usize, output: &CalculationOutput, saved: Option<&SavedPoint>) -> anyhow::Result<()> {
        // The density first, so that every converged output has one.
        if let Some(saved) = saved {
            write_whole(&self.density_path(index), |writer| Ok(saved.write(writer)?))?;
        }
        write_whole(&self.output_path(index), |writer| write_json(writer, output))
    }

    /// Returns whether there is a density of the point `index`.
    pub(crate) fn has_density(&self, index: usize) -> bool {
        self.density_path(index).exists()
    }

    /// Reads what other points can start from at the point `index`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is missing or invalid.
    pub(crate) fn read_density(&self, index: usize) -> anyhow::Result<SavedPoint> {
        let path = self.density_path(index);
        let context = || format!("cannot read the density `{}`", path.display());
        SavedPoint::read(&fs::read(&path).with_context(context)?).with_context(context)
    }

    fn output_path(&self, index: usize) -> PathBuf {
        self.path.join("points").join(self.name(index) + ".json")
    }

    fn density_path(&self, index: usize) -> PathBuf {
        self.path.join("densities").join(self.name(index) + ".safetensors")
    }

    /// The number of the point `index`, with leading zeros so that names sort as numbers.
    fn name(&self, index: usize) -> String {
        format!("{:0width$}", index + 1, width = self.n_digits)
    }

    /// Opens a file in `locks/`. The files are never removed: a process could then lock a removed
    /// file while another one locks its successor.
    fn open_lock(&self, name: &str) -> anyhow::Result<File> {
        let path = self.path.join("locks").join(name);
        File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| format!("cannot open `{}`", path.display()))
    }
}

/// Returns the content of the file at `path`, or `None` if it doesn't exist.
fn read_if_exists(path: &Path) -> anyhow::Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(content) => Ok(Some(content)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("cannot read `{}`", path.display())),
    }
}

/// Writes the file at `path` with `write`, replacing an existing one only when it is complete.
fn write_whole(path: &Path, write: impl FnOnce(&mut BufWriter<&File>) -> anyhow::Result<()>) -> anyhow::Result<()> {
    // The time tells apart processes with the same id on different computers.
    let time = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |time| time.as_nanos());
    let temporary = path.with_extension(format!("{}-{time}.tmp", std::process::id()));
    let written = || -> anyhow::Result<()> {
        let file = File::create_new(&temporary)?;
        let mut writer = BufWriter::new(&file);
        write(&mut writer)?;
        writer.flush()?;
        drop(writer);
        // On the disk before the new name is, also if the power fails.
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        Ok(())
    };
    written().with_context(|| format!("cannot write `{}`", path.display()))
}
