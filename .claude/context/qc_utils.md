<!-- synced: 400296b (+ uncommitted memory) -->
# qc_utils

Small helpers shared by the `qc_*` crates: approximate floating-point comparison macros, copied
from `coupled_chan_rs/crates/cc_math_utils` (roadmap D22), (feature `input`) schema-checked
deserialisation of input sections, and (feature `memory`) the shared memory budget.

**Depends on (internal):** none; feature `input` pulls `serde`, `serde_json`, `schemars`,
`jsonschema` (no default features, `resolve-file` only, so no HTTP stack), `thiserror`; feature
`memory` pulls `thiserror` (no dev-dependencies) · **Used by:** `qc_integral` (with `memory`;
dev), `qc_molecule` (dev, with `input`), `qc_basis` (dev, with `input`)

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

### `src/memory.rs` (feature `memory`)
- `MemoryBudget` (`Clone` handle over `Arc<BudgetState { limit, used: AtomicUsize }>`) —
  `new(limit_bytes)`, `unlimited()` (`usize::MAX`), `limit`, `used`, `reserve(bytes, purpose)
  -> Result<MemoryReservation, MemoryError>` (atomic `try_update`; fails without side effects
  if the total would exceed the limit or overflow), `filled_vec::<T>(len, value, purpose) ->
  Result<(Vec<T>, MemoryReservation), _>` (checked byte size, reserve, then
  `try_reserve_exact`, so a real allocation failure is an error too; the reservation is dropped
  on that error).
- `MemoryReservation { budget, bytes }` — `bytes()`, `Drop` gives the bytes back.
- `MemoryError::{ExceedsBudget { purpose, requested, available, limit }, SizeOverflow {
  purpose, len }, AllocationFailed { purpose, requested }}` (`PartialEq`), messages with
  `format_bytes` (private, binary prefixes, "2.50 GiB").
- Policy (workspace.md): only allocations growing faster than `N²` are tracked.

## Verification

Memory: reserve up to the limit exactly, release on drop, clones share the total, a failed
reservation takes nothing, `filled_vec` contents and bytes, byte-size overflow, total overflow
with an unlimited budget, error message text; doctest.

Macro unit tests copied with the macros; the `mat =>` form is tested on a local `Grid` type (no matrix dependency). Input: valid sections
(unit enum, internally tagged enum), all violations with dotted paths (missing/unknown field at
root, range, array item type), enum message, documented-enum message (wrong string and wrong
type, through an `Option` with `schemars(with)`), error inside a data enum left to serde,
message format, pointer conversion with escapes.
