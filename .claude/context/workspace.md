<!-- synced: none -->
# Workspace overview

Rust workspace for quantum-chemistry electronic-structure calculations: Gaussian-basis molecular
integrals, Hartree–Fock, coupled cluster (CCSD, CCSD(T)), and potential energy curves/surfaces
built from single-point energies. The project has just started. No crates exist yet. The plan,
all open decisions and the feature catalogue are in `roadmap.md`.

Edition 2024, resolver 3. `faer` 0.24 is the only workspace dependency so far (built at
`opt-level = 3` in dev profile). Formatting: `cargo +nightly fmt --all` with `rustfmt.toml`
(`max_width = 125`, `comment_width = 100`, module-granularity vertical imports, wrapped comments,
formatted doc-comment code), same as `coupled_chan_rs`. No `.cargo/config.toml` yet (roadmap D25).

## Principles (decided)

Full text in `roadmap.md` "Principles":
1. Pure Rust; no bindings to quantum-chemistry libraries. Small pure-Rust crates only after
   evaluation and agreement.
2. Modern user interaction: library-first, declarative modern input with schema, structured
   output, clear errors, resolved input and version recorded with every result.
3. Performance in hot spots designed in and benchmarked (`references/performance.md`),
   always tested against a simple reference path.

## Crates

| Crate | Path | Purpose |
|-------|------|---------|
| — | — | none yet |

## Dependency layers

None yet.

## Decided conventions

None yet. Each decision from `roadmap.md` (D3–D10, D14, D16–D17, …) is recorded here as one
line once the author makes it, e.g. `ERI notation: chemists' (ij|kl), 8-fold packed (D7)`.
See `skills/rust-dev-workflow/references/quantum-chemistry.md` for what each convention means.

## Error handling (proposed, to be confirmed by the author — roadmap D21)

Same rules as proposed for `coupled_chan_rs`:
1. **Panic** for programmer errors and broken invariants: violated API preconditions,
   dimension/shape mismatches, impossible internal states. Document each with `# Panics`.
2. **Return `Result`** for failures caused by external data: input files, basis-set files,
   geometry parsing, unknown elements/basis names. The error says what in the input was wrong.
3. **Return `Result`/`Option`** for numerical outcomes a caller may handle: SCF
   non-convergence, linear dependence beyond the threshold, iterative solver failure. This matters
   for PES scans, where one failing point must not abort the scan.
4. Library crates use small typed errors (`enum` + `Display` + `Error`). Application crates
   (CLI, drivers) use `anyhow` with `.context(...)`.

## Per-crate context status

| Crate | File |
|-------|------|
| — | — |
