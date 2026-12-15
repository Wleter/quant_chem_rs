# quant_chem_rs

Rust workspace for quantum-chemistry electronic-structure calculations: molecular integrals,
Hartree–Fock, coupled cluster, and potential energy curves/surfaces built from them. Crate overview,
conventions and the agreed development plan live in `.claude/context/`. Read `workspace.md` and
`roadmap.md` there before touching code.

## Repository layout

- Code lives in `quant_chem_rs`. `CLAUDE.md` and `.claude/` are not part of that repo. They
  are symlinks to the worktree `../quant_chem_rs_claude`, which has the orphan branch
  `claude_config` checked out, and they are gitignored in the code repo.
- Keep the two histories separate. Commit code changes in `quant_chem_rs`, and changes to
  context, skills or this file in `quant_chem_rs_claude`. Never mix them in one commit.
- Commit hashes recorded in `.claude/context/` (sync markers, todo entries) always refer to the
  code repo (`git -C <path to quant_chem_rs> rev-parse --short HEAD`), never to
  `claude_config`.
- The sibling project `../coupled_chan_rs` (same author, same conventions) has reusable numerics
  (`cc_math_utils`, `cc_matrix_utils`, `unit_systems`). Check it before writing a generic helper.

## Ground rules

- This is a new project and Claude writes most of the code; the author reviews every change.
  Good engineering comes before speed or volume. Produce code a careful human would be happy
  to maintain, in increments small enough to review properly.
- Follow standard Rust API guidelines and idioms, and match the style already in the workspace.
  Keep things DRY: search for an existing helper before writing a new one.
- The same care applies to the Python reference scripts (`reference_scripts/`): idiomatic,
  documented, type-annotated code that is clean under a type checker
  (`uvx pyright --pythonpath .venv/bin/python reference_scripts/` reports 0 errors). Narrow the
  results of untyped libraries explicitly (e.g. `isinstance`) instead of ignoring the errors.
- Numbers must be right before they are fast. Every method is checked against independent
  reference values (literature, PySCF/Psi4 output, closed forms) before it counts as done.
- And then they must be fast. This is a numerical project. Hot spots (integrals, Fock build,
  integral transformation, CC contractions) are designed for performance and benchmarked,
  following `references/performance.md` of the skill.
- Pure Rust: no bindings to quantum-chemistry libraries (libcint, libint, …). Small pure-Rust
  crates only after evaluation and the author's agreement.
- Modern user interaction: library-first API, declarative input in a modern format with a
  schema, structured machine-readable output, clear error messages, reproducible runs. Don't
  imitate the card-based or fixed-column interfaces of older codes.
- The author decides every feature and convention. `roadmap.md` lists them with explanations,
  pros and cons, because the author is new to the field. When work reaches an open decision,
  explain it and ask. Recommend if useful, but never choose.
- If a request is underspecified (method, conventions, API shape, crate placement), ask focused
  questions before writing code.
- Design before code: non-trivial features get a short design and a split into increments,
  agreed with the author and recorded in `.claude/context/roadmap.md`. Implement one
  increment per prompt (roughly 400 lines including tests and docs).
- After changing Rust code, run `cargo +nightly fmt --all` (rustfmt.toml uses nightly options),
  then `cargo check`/`cargo test` for the affected crates, then update `.claude/context/`.
- Known problems are tracked in `.claude/context/todo_list.md`. Check it before working on an
  area. Record there any possible logic/numerical error, unsoundness or style issue you
  encounter (not missing docs, for now), and remove entries your changes fix.
- Do not commit, push, or switch branches unless asked.

Detailed procedures for design, implementation, validation, documentation, testing and context
maintenance are in the `rust-dev-workflow` skill (`.claude/skills/rust-dev-workflow/`).
