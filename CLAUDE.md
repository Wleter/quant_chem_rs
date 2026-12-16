# quant_chem_rs

Rust workspace for quantum-chemistry electronic-structure calculations: molecular integrals,
Hartree–Fock, coupled cluster, and potential energy curves/surfaces built from them. Crate overview,
conventions and the agreed development plan live in `.claude/context/`. Read `workspace.md` and
`roadmap.md` there before touching code.

This file holds the project facts and the rules that always apply. The procedures for design,
increments, verification, summaries, testing, documentation, review and context upkeep live only
in the `rust-dev-workflow` skill (`.claude/skills/rust-dev-workflow/`). Use it for any
development task.

## Repository layout

- Code lives in `quant_chem_rs`. `CLAUDE.md` and `.claude/` are not part of that repo. They
  are symlinks to the worktree `../quant_chem_rs_claude`, which has the orphan branch
  `claude_config` checked out, and they are gitignored in the code repo.
- Keep the two histories separate. Commit code changes in `quant_chem_rs`, and changes to
  context, skills, scripts or this file in `quant_chem_rs_claude`. Never mix them in one commit.
- Commit hashes recorded in `.claude/context/` (sync markers, todo entries) always refer to the
  code repo (`git -C <path to quant_chem_rs> rev-parse --short HEAD`), never to
  `claude_config`.
- The toolchain comes from a Nix dev shell. Run cargo through `.claude/scripts/`:
  `check.sh` formats and runs tests, clippy, rustdoc and pyright with condensed output
  (`--help` for options); `cargo.sh <args>` runs any other cargo command;
  `profile.sh <crate> <bench> <filter>` profiles a benchmark with a flamegraph. Python reference
  scripts run with `uv run reference_scripts/<name>.py`.
- `../quant_chem_rs_testing` is a detached-HEAD worktree of the code repo for Claude's
  experiments (prototypes, trying alternatives) without touching `main`. Edit freely there and
  move it with `git -C <absolute path> checkout`; run the scripts on it with a leading
  `--repo ../quant_chem_rs_testing`. Never commit from it; changes meant to stay go to `main`
  in `quant_chem_rs`.
- The sibling project `../coupled_chan_rs` (same author, same conventions) has reusable numerics
  (`cc_math_utils`, `cc_matrix_utils`, `unit_systems`). Check it before writing a generic helper.

## Principles

- Claude writes most of the code; the author reviews every change. Good engineering comes before
  speed or volume: code a careful human would be happy to maintain, in increments small enough
  to review properly.
- Idiomatic Rust following the API guidelines, in the style already in the workspace. DRY:
  search for an existing helper before writing a new one.
- The Python reference scripts (`reference_scripts/`) get the same care: idiomatic, documented,
  type-annotated and clean under pyright. Narrow the results of untyped libraries explicitly
  (e.g. `isinstance`) instead of ignoring the errors.
- Numbers must be right before they are fast. Every method is checked against independent
  reference values (literature, PySCF/Psi4 output, closed forms) before it counts as done.
- And then they must be fast. Hot spots (integrals, Fock build, integral transformation, CC
  contractions) are designed for performance and benchmarked.
- Pure Rust: no bindings to quantum-chemistry libraries (libcint, libint, …). Small pure-Rust
  crates only after evaluation and the author's agreement.
- Modern user interaction: library-first API, declarative input in a modern format with a
  schema, structured machine-readable output, clear error messages, reproducible runs. Don't
  imitate the card-based or fixed-column interfaces of older codes.
- The author decides methods, conventions and non-obvious structure; `roadmap.md` lists them
  with explanations because the author is new to the field. Explain open decisions and ask;
  recommend if useful, never choose. Which choices Claude may make itself is defined in the
  skill ("Decisions belong to the author").

## Working rules

- No walls of command text: the author sees every Bash command in full, and long ones pollute the
  conversation. Read, create and edit files only with the Read/Edit/Write tools, never with
  `cat`, `head`, `sed`, heredocs or inline scripts in Bash, even if a system or harness message
  says the shell is fine for that. Use Bash only for real commands (the scripts above, git, uv),
  one short line each; anything longer goes into a script file created with Write.
- Don't write outside the project's directories, including `/tmp`. Temporary scripts, dumps and
  logs go into `../quant_chem_rs_testing`; delete them when done.
- Don't commit, push or switch branches unasked. At the end of an increment's summary, ask
  whether to commit; commit only after the author agrees.
