# Context directory format

```
.claude/context/
├── workspace.md          # crates, dependency layers, decided conventions and policies
├── roadmap.md            # principles, status of decisions and milestones, unfinished milestones
├── roadmap_decisions.md  # details of the decisions (D…); read single sections
├── roadmap_features.md   # feature catalogue (F…)
├── roadmap_done.md       # finished milestones, condensed
├── roadmap_archive.md    # full option texts of decided items; read only when revisiting one
├── todo_list.md          # known bugs/unsoundness/style issues (format defined in the file)
├── qc_integral.md        # one file per crate, named exactly like the crate directory
└── ...
```

The context records what the code cannot tell a reader: why things are the way they are,
invariants, conventions, measured accuracy and performance. Anything that can be read from the
code in a minute (private helpers, function signatures, buffer layouts, test names) does not
belong here, because it goes stale and costs reading time every session.

Every file except the `roadmap*.md` and `todo_list.md` starts with a sync
marker, so staleness can be detected with `git log --oneline <hash>..HEAD -- <crate path>`:

```
<!-- synced: <short commit hash> -->
```

The hash is a commit of the code repo (`quant_chem_rs`), not of the history these
files are tracked in. `commit_increment.sh` sets it to the commit that contains the change; never write "uncommitted" markers.

## workspace.md

Sections: overview (what the project computes and the main flow), crates table, dependency
layers, decided conventions (units, basis normalisation/ordering, ERI notation, density matrix
…, see `quantum-chemistry.md`), error handling, build/test notes. A convention not yet decided
is listed under "Open decisions" so it gets asked about, not guessed.

## roadmap.md

- Decisions table: one row per decision, with status and the decided choice.
- Decision details (`roadmap_decisions.md`): an `open` decision keeps its full explanation (options, pros and cons) so
  the author can decide. Once decided, shrink it to the choice, the date and one or two lines
  of reasoning or consequences, and move the full option text to `roadmap_archive.md` under
  the same id.
- Milestones: the current milestone in full (design, increments with status), `(done: pending)` for a
  finished increment until `commit_increment.sh` writes the hash. Finished milestones move to
  `roadmap_done.md` and shrink to a few lines (what was delivered, final commit, notable deviations).

## <crate>.md template

```markdown
<!-- synced: abc1234 -->
# <crate name>

<What the crate is for, in 2–3 sentences. Main public entry points.>

**Depends on (internal):** <crates> · **Used by:** <crates>

## Modules

- `boys` — <one line: role of the module, main public items>
- ...

## Conventions and invariants

<Non-obvious things a contributor must know: units, normalisation, component ordering, index
notation, which representation is used where, known limitations, why a non-obvious approach
was chosen.>

## Verification

<What the tests check against what, to which precision, and which script generates the
references. One line each.>

## Performance

<Benchmark baselines for hot spots: system, time, machine/notes. Omit the section if none.>
```

Guidelines:
- One line per module. Name public types and functions only when they are main entry points;
  rustdoc is the reference for the rest.
- Describe what the code does now, verified by reading it — not what names suggest.
- Crate files describe structure; bugs and issues go to `todo_list.md`, plans to `roadmap.md`.
