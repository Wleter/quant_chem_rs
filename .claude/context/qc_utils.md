<!-- synced: 9917bee (+ uncommitted qc_matrix migration) -->
# qc_utils

Small helpers shared by the `qc_*` crates: approximate floating-point comparison macros, copied
from `coupled_chan_rs/crates/cc_math_utils` (roadmap D22), and (feature `input`) schema-checked
deserialisation of input sections.

**Depends on (internal):** none; feature `input` pulls `serde`, `serde_json`, `schemars`,
`jsonschema` (no default features, `resolve-file` only, so no HTTP stack), `thiserror` (no
dev-dependencies) · **Used by:** `qc_integral` (dev), `qc_molecule` (dev, with `input`), `qc_basis` (dev, with `input`)

## Files

### `src/lib.rs`
- `approx_eq!(x, y, err)` (macro) — relative `|x−y| ≤ |x|·err`, absolute if either is zero;
  NaN never equal, infinities only to themselves.
- `assert_approx_eq!` (macro) — scalar, `iter =>` (slices/arrays/vecs) and `mat =>` (anything
  with `nrows`/`ncols`/`[(i, j)]`) forms, optional format message; failing index appended.

### `src/input.rs` (feature `input`)
- `deserialize_validated<T: DeserializeOwned + JsonSchema>(Value) -> Result<T, InputError>` —
  `schemars::schema_for!(T)`, `jsonschema::validator_for`, collects violations, then
  `serde_json::from_value`. Validator built per call (cold path).
- `violation` (private) — drops `AnyOf`/`OneOfNotValid` errors (cryptic for enums with data,
  untagged enums, `Option<struct>`; serde reports those instead, as `InputError::Deserialize`
  without a path), except when every alternative failed on a `const` (`constant_alternatives`:
  schemars' `oneOf` for unit enums with documented variants), which is reported like `Enum`;
  `Enum` errors as "`x` is not one of the allowed values: a, b" (`not_allowed`); others use
  the validator message. Same approach as `coupled_chan_rs/crates/cc_calculations/src/problems.rs`.
- Module docs: `#[schemars(with = "T")]` on an `Option<T>` field with `serde(default)` avoids the
  `anyOf [T, null]` schema that would hide errors.
- `readable_path` (private) — JSON pointer → dotted path (`atoms.1.element`), `(root)` for `""`,
  decodes `~1`/`~0`.
- `SchemaViolation { path (dotted), message }`, `Display` "at `path`: msg".
- `InputError::{Schema(Vec<SchemaViolation>), Deserialize(serde_json::Error)}`.

## Verification

Macro unit tests copied with the macros; the `mat =>` form is tested on a local `Grid` type (no matrix dependency). Input: valid sections
(unit enum, internally tagged enum), all violations with dotted paths (missing/unknown field at
root, range, array item type), enum message, documented-enum message (wrong string and wrong
type, through an `Option` with `schemars(with)`), error inside a data enum left to serde,
message format, pointer conversion with escapes.
