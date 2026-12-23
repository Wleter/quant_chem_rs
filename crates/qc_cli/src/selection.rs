//! The points of a scan chosen on the command line.

use std::collections::BTreeSet;
use std::ops::RangeInclusive;
use std::str::FromStr;

use anyhow::{
    Context,
    bail,
    ensure,
};

/// Numbers of points, from 1, written as numbers and ranges such as `1-5,8`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PointSelection(Vec<RangeInclusive<usize>>);

impl FromStr for PointSelection {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> anyhow::Result<Self> {
        let number = |text: &str| {
            text.trim()
                .parse::<usize>()
                .with_context(|| format!("`{text}` is not a number of a point"))
        };
        let range = |part: &str| {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            let (first, last) = (number(first)?, number(last)?);
            ensure!(first >= 1, "points are numbered from 1");
            ensure!(first <= last, "the range `{part}` ends before it starts");
            Ok(first..=last)
        };
        text.split(',').map(range).collect::<anyhow::Result<_>>().map(Self)
    }
}

impl PointSelection {
    /// Returns the indices, from 0, of the chosen points of a scan with `n_points`.
    ///
    /// # Errors
    ///
    /// Returns an error if the scan has fewer points than a chosen number.
    pub(crate) fn indices(&self, n_points: usize) -> anyhow::Result<BTreeSet<usize>> {
        if let Some(range) = self.0.iter().find(|range| *range.end() > n_points) {
            bail!("there is no point {}: the scan has {n_points} points", range.end());
        }
        Ok(self.0.iter().cloned().flatten().map(|number| number - 1).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_indices() {
        let indices = |text: &str| -> Vec<usize> {
            let selection: PointSelection = text.parse().unwrap();
            selection.indices(9).unwrap().into_iter().collect()
        };
        assert_eq!(indices("1"), [0]);
        assert_eq!(indices("8, 1-3"), [0, 1, 2, 7]);
        assert_eq!(indices("2-4,3-5,9-9"), [1, 2, 3, 4, 8]);
    }

    #[test]
    fn test_errors() {
        for (text, message) in [
            ("", "not a number"),
            ("1,", "not a number"),
            ("a", "`a` is not"),
            ("1-2-3", "`2-3` is not"),
            ("-3", "not a number"),
            ("0-2", "from 1"),
            ("5-1", "`5-1` ends"),
        ] {
            let error = format!("{:#}", text.parse::<PointSelection>().unwrap_err());
            assert!(error.contains(message), "{text}: {error}");
        }
        let error = "2,1-1000000000000".parse::<PointSelection>().unwrap().indices(9).unwrap_err();
        assert!(error.to_string().contains("the scan has 9 points"), "{error}");
    }
}
