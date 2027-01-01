<!-- synced: c3f185e -->
# qc_utils

Small helpers shared by the `qc_*` crates: approximate floating-point comparison macros (copied
from `coupled_chan_rs/crates/cc_math_utils`, D22), feature `input`: schema-checked
deserialisation of input sections, feature `memory`: the shared memory budget.

**Depends on (internal):** none · feature `input`: `serde`, `serde_json`, `schemars`,
`jsonschema` (no default features, `resolve-file` only, so no HTTP stack), `thiserror`; feature
`memory`: `thiserror`; feature `file-hash`: `sha2`, `thiserror` · **Used by:** `qc_integral` (`memory`; tests), `qc_molecule`, `qc_basis` (`file-hash`), `qc_scf` (`input`), `qc_symmetry` (`input`), `qc_calculation` (`input`, `memory`, `file-hash`),
`qc_scan` (`input`, `file-hash`), `qc_cli` (`input`); tests of the other crates

## Modules

- `lib` — `approx_eq!`, `assert_approx_eq!` (scalar, `iter =>`, `mat =>` forms, each also
  absolute: `abs =>`, `abs iter =>`, `abs mat =>`). The public arms forward to internal
  `@form [mode]` arms, so relative and absolute share one implementation.
- `input` — `deserialize_validated<T>(Value) -> Result<T, InputError>`, `SchemaViolation`. Schema transforms that keep the paths of violations:
  `sections_by_tag` (tagged enums), `choice_by_type` (names or one object or number, as `symmetry`, `frozen_core` and `parallel.points`).
  `sections_by_tag`: schemars transform for an internally tagged enum flattened into a section
  (`method` + its subsections, M6). `positive_quantity`, `non_negative_quantity`: field transforms
  bounding the number of a `[value, "unit"]` quantity (`prefixItems[0]`, also beside a `$ref`).
- `file_hash` (feature `file-hash`, dependency `sha2`) — `file_sha256(path)` (64 lowercase hex digits), `check_file_sha256(path, expected)` (either case), `FileHashError::{Read, Mismatch}`, `SHA256_PATTERN` for schemas. Test file `test_data/abc.txt` (FIPS 180-2 example).
- `memory` — `MemoryBudget` (`peak` for the output, `grow_vec` for data of unknown final size), `MemoryReservation`, `MemoryError`. With `input`:
  `memory/input.rs`, `MemoryInput(f64, MemoryUnit)` (`[8, "GiB"]`, binary units only), `bytes()`
  (rounded down), `from_bytes` (largest unit ≥ 1, exact below 2⁵³ B, for resolved inputs).

## Conventions and invariants

- `approx_eq!` is relative (`|x−y| ≤ |x|·err`), absolute if either value is zero or with
  `abs =>`; NaN never equal, infinities only to themselves.
- `deserialize_validated`: schema violations are collected with dotted paths (`atoms.1.element`,
  `(root)`), then serde deserialises. `anyOf`/`oneOf` errors are dropped and left to serde
  (they are cryptic), except a `oneOf` of constants (schemars' form of documented unit enums),
  which is reported like an `enum` error. On an `Option<T>` field with `serde(default)`, use
  `#[schemars(with = "T")]` to avoid an `anyOf [T, null]` that hides errors. Same approach as
  `coupled_chan_rs/crates/cc_calculations/src/problem.rs`. Validator built per call (cold path).
- `MemoryBudget` is a cloneable handle on one shared atomic total. `reserve` either succeeds or
  changes nothing; `filled_vec` checks the byte size, reserves, then uses `try_reserve_exact`, so
  a real allocation failure is an error too. Reservations are returned on drop. Policy
  (`workspace.md`): only allocations growing faster than `N²` are tracked.
- `sections_by_tag` turns the `oneOf` into: the tag as a `oneOf` of documented consts, every variant
  field listed at the top level as `true` (so a failed `then` doesn't also raise an
  `unevaluatedProperties` error for it), and per variant `if {tag: const} then {its fields; the
  other variants' fields: false}`. A `false` schema is reported as "not allowed with this choice of
  the tag". The flattening section uses `extend("unevaluatedProperties" = false)`, not
  `deny_unknown_fields` (unsupported by serde with flatten). Variant-level keys other than
  `type`/`properties`/`required`/`description` panic. Unlike `coupled_chan_rs`, no second
  validation pass is needed: jsonschema reports `then` errors with their instance paths.

## Verification

- Macros: unit tests copied with the macros; the `mat =>` form on a local `Grid` type.
- Input: valid sections, every violation kind with its path, enum and documented-enum messages
  (also through `Option` with `schemars(with)`), errors inside data enums left to serde, pointer
  escapes.
- Memory: reserve up to the limit exactly, release on drop, clones share the total, failed
  reservation takes nothing, size and total overflow, message text; doctest.
- `sections_by_tag`: schema shape, valid variants (with defaulted and required sections), error
  paths inside a section without extra root errors, unknown tag, foreign section, unknown key,
  missing tag, panic without `oneOf`.
- Quantity bounds: inline tuple and `$ref` schemas, violations at `….0`, the quantity's own
  schema still applies.
- `MemoryInput`: units, parsing, rounding, serialisation, decimal unit lists the binary ones,
  schema violations with paths, `bytes` errors, `from_bytes` round trips.
