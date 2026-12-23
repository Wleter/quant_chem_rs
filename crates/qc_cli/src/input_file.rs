//! Reading input files in the supported formats.

use std::path::{
    Path,
    PathBuf,
};

use anyhow::{
    Context,
    bail,
};
use qc_calculation::CalculationInput;
use qc_utils::input::deserialize_validated;
use serde_json::Value;

/// The format of an input file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    /// JSON5, which JSONC (JSON with comments and trailing commas) is part of.
    Json5,
    Json,
    Toml,
}

impl Format {
    /// Returns the format that the extension of `path` stands for, in any letter case.
    fn of(path: &Path) -> anyhow::Result<Self> {
        let extension = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
        Ok(match extension.as_str() {
            "json5" | "jsonc" => Self::Json5,
            "json" => Self::Json,
            "toml" => Self::Toml,
            _ => bail!(
                "the format of `{}` is unknown: its extension must be `.json5`, `.jsonc`, `.json` or `.toml`",
                path.display()
            ),
        })
    }

    fn parse(self, text: &str) -> anyhow::Result<Value> {
        Ok(match self {
            Self::Json5 => json5::from_str(text)?,
            Self::Json => serde_json::from_str(text)?,
            Self::Toml => toml::from_str(text)?,
        })
    }
}

/// An input file that has been read but not parsed.
#[derive(Debug)]
pub(crate) struct InputFile {
    path: PathBuf,
    format: Format,
    text: String,
}

impl InputFile {
    /// Reads the file at `path`, whose extension determines its format.
    ///
    /// # Errors
    ///
    /// Returns an error if the extension is unknown or the file can't be read as UTF-8 text.
    pub(crate) fn read(path: &Path) -> anyhow::Result<Self> {
        let format = Format::of(path)?;
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read `{}`", path.display()))?;
        Ok(Self {
            path: path.to_owned(),
            format,
            text,
        })
    }

    /// Returns the input in the file.
    ///
    /// # Errors
    ///
    /// Returns an error if the text is not valid in its format or doesn't match the schema of
    /// [`CalculationInput`].
    pub(crate) fn parse(&self) -> anyhow::Result<CalculationInput> {
        let context = || format!("invalid input file `{}`", self.path.display());
        let value = self.format.parse(&self.text).with_context(context)?;
        deserialize_validated(value).with_context(context)
    }

    /// Returns the directory that relative paths in the input refer to, the one of the file.
    pub(crate) fn directory(&self) -> &Path {
        self.path.parent().unwrap_or(Path::new(""))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_formats_give_same_value() {
        let expected = json!({ "basis": { "file": "a.json" }, "memory": [8, "GiB"], "x": 1e-12, "on": true });
        let json = r#"{ "basis": { "file": "a.json" }, "memory": [8, "GiB"], "x": 1e-12, "on": true }"#;
        let jsonc = r#"{ "basis": { "file": "a.json" }, /* limit */ "memory": [8, "GiB"], "x": 1e-12, "on": true, }"#;
        let json5 = "{ basis: { file: 'a.json' }, memory: [8, 'GiB'], x: 1e-12, on: true } // end";
        let toml = "memory = [8, 'GiB']\nx = 1e-12\non = true\n[basis]\nfile = 'a.json'";
        for (path, text) in [("a.json", json), ("a.jsonc", jsonc), ("a.JSON5", json5), ("b.c.toml", toml)] {
            let format = Format::of(Path::new(path)).unwrap();
            assert_eq!(format.parse(text).unwrap(), expected, "{path}");
        }
        // Plain JSON has no comments.
        assert!(Format::Json.parse(jsonc).is_err());
    }

    #[test]
    fn test_unknown_format() {
        for path in ["water", "water.yaml", "json5"] {
            let error = Format::of(Path::new(path)).unwrap_err().to_string();
            assert!(error.contains(&format!("`{path}`")), "{error}");
        }
    }
}
