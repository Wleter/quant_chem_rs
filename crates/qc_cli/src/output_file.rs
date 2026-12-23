//! Creating and writing output files.

use std::fs::File;
use std::io::{
    BufWriter,
    ErrorKind,
    Write,
};
use std::path::{
    Path,
    PathBuf,
};

use anyhow::{
    Context,
    bail,
};
use serde::Serialize;

/// A new, empty output file.
///
/// It is created before the calculation, so that an existing file or a directory without write
/// permission is reported before any time is spent, and two runs can't take the same file. A run
/// that is killed leaves it empty.
#[derive(Debug)]
pub(crate) struct OutputFile {
    path: PathBuf,
    file: File,
}

impl OutputFile {
    /// Creates the output file at `path` for the input file at `input`.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` is the input file, if it exists and `overwrite` is false, or if
    /// it can't be created.
    pub(crate) fn create(path: &Path, input: &Path, overwrite: bool) -> anyhow::Result<Self> {
        let is_input = matches!((path.canonicalize(), input.canonicalize()), (Ok(path), Ok(input)) if path == input);
        if is_input {
            bail!("the output file `{}` is the input file", path.display());
        }
        let file = if overwrite {
            File::create(path)
        } else {
            File::create_new(path)
        };
        match file {
            Ok(file) => Ok(Self {
                path: path.to_owned(),
                file,
            }),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                bail!("the output file `{}` exists; overwrite it with `--force`", path.display())
            }
            Err(error) => Err(error).with_context(|| format!("cannot create the output file `{}`", path.display())),
        }
    }

    /// Writes `content` to the file as JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if the file can't be written.
    pub(crate) fn write(self, content: &impl Serialize) -> anyhow::Result<()> {
        write_json(BufWriter::new(self.file), content)
            .with_context(|| format!("cannot write the output file `{}`", self.path.display()))
    }
}

/// Writes `content` as indented JSON with a final newline.
pub(crate) fn write_json(mut writer: impl Write, content: &impl Serialize) -> anyhow::Result<()> {
    serde_json::to_writer_pretty(&mut writer, content)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}
