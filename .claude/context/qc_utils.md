<!-- synced: ea645e5 -->
# qc_utils

Small helpers shared by the `qc_*` crates: approximate floating-point comparison macros (copied
from `coupled_chan_rs/crates/cc_math_utils`, D22), feature `input`: schema-checked
deserialisation of input sections, feature `memory`: the shared memory budget.

**Depends on (internal):** none · feature `input`: `serde`, `serde_json`, `schemars`,
`jsonschema` (no default features, `resolve-file` only, so no HTTP stack), `thiserror`; feature
`memory`: `thiserror` · **Used by:** `qc_integral` (`memory`; tests), `qc_molecule`, `qc_basis`
(tests, `input`)

## Modules

- `lib` — `approx_eq!`, `assert_approx_eq!` (scalar, `iter =>`, `mat =>` forms, each also
  absolute: `abs =>`, `abs iter =>`, `abs mat =>`). The public arms forward to internal
  `@form [mode]` arms, so relative and absolute share one implementation.
- `input` — `deserialize_validated<T>(Value) -> Result<T, InputError>`, `SchemaViolation`.
- `memory` — `MemoryBudget`, `MemoryReservation`, `MemoryError`.

## Conventions and invariants

- `approx_eq!` is relative (`|x−y| ≤ |x|·err`), absolute if either value is zero or with
  `abs =>`; NaN never equal, infinities only to themselves.
- `deserialize_validated`: schema violations are collected with dotted paths (`atoms.1.element`,
  `(root)`), then serde deserialises. `anyOf`/`oneOf` errors are dropped and left to serde
  (they are cryptic), except a `oneOf` of constants (schemars' form of documented unit enums),
  which is reported like an `enum` error. On an `Option<T>` field with `serde(default)`, use
  `#[schemars(with = "T")]` to avoid an `anyOf [T, null]` that hides errors. Same approach as
  `coupled_chan_rs/crates/cc_calculations/src/problems.rs`. Validator built per call (cold path).
- `MemoryBudget` is a cloneable handle on one shared atomic total. `reserve` either succeeds or
  changes nothing; `filled_vec` checks the byte size, reserves, then uses `try_reserve_exact`, so
  a real allocation failure is an error too. Reservations are returned on drop. Policy
  (`workspace.md`): only allocations growing faster than `N²` are tracked.

## Verification

- Macros: unit tests copied with the macros; the `mat =>` form on a local `Grid` type.
- Input: valid sections, every violation kind with its path, enum and documented-enum messages
  (also through `Option` with `schemars(with)`), errors inside data enums left to serde, pointer
  escapes.
- Memory: reserve up to the limit exactly, release on drop, clones share the total, failed
  reservation takes nothing, size and total overflow, message text; doctest.
