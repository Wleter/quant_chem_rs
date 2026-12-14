# Context directory format

```
.claude/context/
├── workspace.md          # crates, dependency layers, decided conventions and policies
├── roadmap.md            # principles, decisions (D…), features (F…), milestones with status
├── todo_list.md          # known bugs/unsoundness/style issues (format defined in the file)
├── qc_integrals.md       # one file per crate, named exactly like the crate directory
└── ...
```

Every file except `roadmap.md` and `todo_list.md` starts with a sync marker, so staleness can be
detected with `git log --oneline <hash>..HEAD -- <crate path>`:

```
<!-- synced: <short commit hash> -->
```

The hash is a commit of the code repo (`quant_chem_rs`), not of the `claude_config` branch
these files are tracked on. Use `none` while the code repo has no commits. Update it whenever
you bring the file up to date with the code.

## workspace.md

Sections: overview (what the project computes and the main flow), crates table, dependency
layers, decided conventions (units, basis normalisation/ordering, ERI notation, density matrix
…, see `quantum-chemistry.md`), error handling, build/test notes. A convention not yet decided
is listed under "Open decisions" so it gets asked about, not guessed.

## <crate>.md template

```markdown
<!-- synced: abc1234 -->
# <crate name>

<What the crate is for, in 2–3 sentences. Main entry points.>

**Depends on (internal):** <crates> · **Used by:** <crates>

## Files

### `src/lib.rs`
<One line on the role of the file.>
- `BasisSet` (struct) — <one-line purpose>
- `Shell` (struct) — <one-line purpose>

### `src/boys.rs`
...

## Conventions and invariants

<Non-obvious things a contributor must know: units, normalisation, component ordering, index
notation, which representation is used where, known limitations.>

## Verification

<Which reference systems/values the crate's tests check against, and where the generating
scripts are. One line each.>
```

Guidelines:
- List public items and important private ones; skip trivial helpers and std-trait impls.
- One line per item. If it needs more, the explanation belongs in rustdoc, not here.
- Describe what the code does now, verified by reading it — not what names suggest.
- Crate files describe structure; bugs and issues go to `todo_list.md`, plans to `roadmap.md`.
