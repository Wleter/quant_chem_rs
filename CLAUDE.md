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
  are symlinks to the worktree `../quant_chem_rs_claude`, which holds a separate history without
  code, and they are gitignored in the code repo.
- Claude works on the branch `dev` in `quant_chem_rs` and on `dev_context` in
  `quant_chem_rs_claude`. `main` and `claude_config` are the reviewed state and belong to the
  author, who merges into them.
- Keep the two histories separate. Commit code changes in `quant_chem_rs`, and changes to
  context, skills, scripts or this file in `quant_chem_rs_claude`. Never mix them in one commit.
- Commit hashes recorded in `.claude/context/` (sync markers, todo entries) always refer to the
  code repo (`git -C <path to quant_chem_rs> rev-parse --short HEAD`), never to
  the context history.
- The toolchain comes from a Nix dev shell. Run cargo through `.claude/scripts/`:
  `check.sh` formats and runs tests, clippy, rustdoc and pyright with condensed output
  (`--parallel` for whole runs, `--help` for options); `cargo.sh <args>` runs any other cargo
  command; `profile.sh <crate> <bench> <filter>` profiles a benchmark with a flamegraph;
  `bench_compare.sh` compares a benchmark with an earlier commit; `commit_increment.sh` commits
  code and context together. Python reference scripts run with `uv run reference_scripts/<name>.py`.
- `../quant_chem_rs_testing` is a detached-HEAD worktree of the code repo for Claude's
  experiments (prototypes, trying alternatives) without touching `dev`. Edit freely there and
  move it with `git -C <absolute path> checkout`; run the scripts on it with a leading
  `--repo ../quant_chem_rs_testing`. Never commit from it; changes meant to stay go to `dev`
  in `quant_chem_rs`.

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
  recommend if useful, never choose. Ask to revise a decision when new
  information speaks against it; until the answer it stands. Which choices Claude may make itself is defined in the
  skill ("Decisions belong to the author").

## Working rules

- Be economical with tokens. Where Read/Edit/Write would cost more, use cheaper tools:
  targeted `grep`, partial reads, `git` (`git mv`, `git diff --stat`, `git show <rev>:<path>`),
  and for mechanical edits across files (path renames, import updates) `sed` or a short
  script, then show the result with `git diff`. Use Edit/Write for edits that need judgement.
  Noisier tool output is acceptable if it saves tokens overall.
- Don't write outside the project's directories, including `/tmp`. Temporary scripts, dumps and
  logs go into `../quant_chem_rs_testing`; delete them when done.
- Commit finished, checked work on `dev` and `dev_context` without asking. Never commit to, merge
  into or otherwise move `main` and `claude_config`, and don't push, switch branches or rewrite
  existing commits unasked. If another branch is checked out, ask instead of committing.
  Details: `references/branches.md` in the skill.
