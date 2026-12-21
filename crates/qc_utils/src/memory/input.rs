//! The memory limit as it is written in input files (feature `input`).

use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

/// A memory size in an input file: a positive number and a binary unit, such as `[8, "GiB"]`.
///
/// Fractions are allowed (`[1.5, "GiB"]`); the size is rounded down to whole bytes by
/// [`MemoryInput::bytes`].
///
/// # Examples
///
/// ```
/// use qc_utils::memory::{
///     MemoryInput,
///     MemoryUnit,
/// };
///
/// let input: MemoryInput = serde_json::from_str(r#"[1.5, "KiB"]"#).unwrap();
/// assert_eq!(input, MemoryInput(1.5, MemoryUnit::KiB));
/// assert_eq!(input.bytes(), Ok(1536));
///
/// assert_eq!(
///     MemoryInput::from_bytes(3 << 29),
///     MemoryInput(1.5, MemoryUnit::GiB)
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MemoryInput(#[schemars(extend("exclusiveMinimum" = 0))] pub f64, pub MemoryUnit);

/// A binary unit of memory. Decimal units (`GB` = 10⁹ bytes) are not accepted, because they are
/// often meant as binary ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum MemoryUnit {
    /// Byte.
    B,
    /// Kibibyte, 2¹⁰ bytes.
    KiB,
    /// Mebibyte, 2²⁰ bytes.
    MiB,
    /// Gibibyte, 2³⁰ bytes.
    GiB,
    /// Tebibyte, 2⁴⁰ bytes.
    TiB,
}

impl MemoryUnit {
    /// The units from the smallest to the largest.
    const ALL: [Self; 5] = [Self::B, Self::KiB, Self::MiB, Self::GiB, Self::TiB];

    /// Returns the number of bytes in one unit.
    pub fn bytes(self) -> u64 {
        1 << (10 * self as u32)
    }
}

/// Error returned by [`MemoryInput::bytes`].
#[derive(Debug, Error, PartialEq)]
pub enum MemoryInputError {
    /// The number is not positive and finite.
    #[error("the memory size {0} is not a positive number")]
    NotPositive(f64),
    /// The size doesn't fit in the address space.
    #[error("the memory size {0} {1:?} is too large to address")]
    TooLarge(f64, MemoryUnit),
}

impl MemoryInput {
    /// Returns the size in bytes, rounded down.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryInputError::NotPositive`] if the number is not positive and finite (the
    /// schema rules this out, values built in code may not), and [`MemoryInputError::TooLarge`]
    /// if the size exceeds `usize::MAX`.
    pub fn bytes(self) -> Result<usize, MemoryInputError> {
        let Self(value, unit) = self;
        if !(value.is_finite() && value > 0.0) {
            return Err(MemoryInputError::NotPositive(value));
        }
        // Multiplying by a power of two is exact, so only the rounding down loses anything.
        let bytes = (value * unit.bytes() as f64).floor();
        // `usize::MAX as f64` rounds up to 2^64 on 64-bit targets, which is itself too large.
        if bytes >= usize::MAX as f64 {
            return Err(MemoryInputError::TooLarge(value, unit));
        }
        Ok(bytes as usize)
    }

    /// Returns the size in the largest unit in which it is at least 1, so that a size found at run
    /// time (such as a share of the physical memory) reads well in a resolved input file.
    ///
    /// The number is exact for sizes below 2⁵³ bytes (8 PiB), so [`MemoryInput::bytes`] gives
    /// `bytes` back.
    pub fn from_bytes(bytes: u64) -> Self {
        let unit = MemoryUnit::ALL
            .into_iter()
            .rev()
            .find(|unit| bytes >= unit.bytes())
            .unwrap_or(MemoryUnit::B);
        Self(bytes as f64 / unit.bytes() as f64, unit)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::input::{
        InputError,
        SchemaViolation,
        deserialize_validated,
    };

    fn parse(value: serde_json::Value) -> Result<MemoryInput, InputError> {
        deserialize_validated(value)
    }

    #[test]
    fn test_units() {
        let sizes = MemoryUnit::ALL.map(MemoryUnit::bytes);
        assert_eq!(sizes, [1, 1024, 1024 * 1024, 1024 * 1024 * 1024, 1024 * 1024 * 1024 * 1024]);
    }

    #[test]
    fn test_parse_and_bytes() {
        assert_eq!(parse(json!([8, "GiB"])).unwrap().bytes(), Ok(8 << 30));
        assert_eq!(parse(json!([0.5, "MiB"])).unwrap().bytes(), Ok(512 << 10));
        assert_eq!(parse(json!([100, "B"])).unwrap().bytes(), Ok(100));
        assert_eq!(parse(json!([2.7, "B"])).unwrap().bytes(), Ok(2));
        assert_eq!(parse(json!([1, "TiB"])).unwrap().bytes(), Ok(1 << 40));
    }

    #[test]
    fn test_serialise() {
        let text = serde_json::to_string(&MemoryInput(8.0, MemoryUnit::GiB)).unwrap();
        assert_eq!(text, r#"[8.0,"GiB"]"#);
    }

    #[test]
    fn test_decimal_unit_lists_binary_units() {
        let Err(InputError::Schema(violations)) = parse(json!([8, "GB"])) else {
            panic!("expected a schema violation");
        };
        assert_eq!(
            violations,
            [SchemaViolation {
                path: "1".to_owned(),
                message: r#""GB" is not one of the allowed values: "B", "KiB", "MiB", "GiB", "TiB""#.to_owned(),
            }]
        );
    }

    #[test]
    fn test_schema_violations() {
        for (value, path) in [
            (json!([0, "GiB"]), "0"),
            (json!([-1, "GiB"]), "0"),
            (json!(["8", "GiB"]), "0"),
            (json!([8]), "(root)"),
            (json!([8, "GiB", 1]), "(root)"),
            (json!(8), "(root)"),
        ] {
            let Err(InputError::Schema(violations)) = parse(value.clone()) else {
                panic!("expected a schema violation for {value}");
            };
            assert_eq!(violations.len(), 1, "{value}: {violations:?}");
            assert_eq!(violations[0].path, path, "{value}");
        }
    }

    #[test]
    fn test_bytes_errors() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = MemoryInput(value, MemoryUnit::GiB).bytes().unwrap_err();
            assert!(matches!(error, MemoryInputError::NotPositive(_)), "{value}");
        }
        assert_eq!(
            MemoryInput(1e8, MemoryUnit::TiB).bytes(),
            Err(MemoryInputError::TooLarge(1e8, MemoryUnit::TiB))
        );
        assert_eq!(
            MemoryInputError::TooLarge(1e8, MemoryUnit::TiB).to_string(),
            "the memory size 100000000 TiB is too large to address"
        );
    }

    #[test]
    fn test_from_bytes_round_trip() {
        for (bytes, expected) in [
            (1, MemoryInput(1.0, MemoryUnit::B)),
            (1023, MemoryInput(1023.0, MemoryUnit::B)),
            (1024, MemoryInput(1.0, MemoryUnit::KiB)),
            (3 << 29, MemoryInput(1.5, MemoryUnit::GiB)),
            ((31 << 29) + (1 << 20), MemoryInput(15.5009765625, MemoryUnit::GiB)),
            (5 << 40, MemoryInput(5.0, MemoryUnit::TiB)),
        ] {
            let input = MemoryInput::from_bytes(bytes);
            assert_eq!(input, expected, "{bytes}");
            assert_eq!(input.bytes(), Ok(bytes as usize), "{bytes}");
        }
        assert_eq!(MemoryInput::from_bytes(0), MemoryInput(0.0, MemoryUnit::B));
    }
}
