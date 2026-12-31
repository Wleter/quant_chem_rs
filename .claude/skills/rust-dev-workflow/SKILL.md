---
name: rust-dev-workflow
description: Standards and step-by-step procedures for developing the quant_chem_rs Rust workspace (quantum-chemistry electronic structure, molecular integrals, Hartree–Fock, coupled cluster, potential energy curves and surfaces). Covers explaining open roadmap decisions for the author to make, designing features and splitting them into reviewable increments, implementing them with tests against reference values, self-reviewing, validating code, writing std-style rustdoc, and maintaining the context, roadmap and todo files in .claude/context/. Use this whenever the user asks to design, plan, implement, add, extend, refactor, fix, test, check, review or document anything in this workspace, to continue the roadmap ("next step", "continue"), or to generate/refresh the context, even if they don't name the skill.
---

# Rust development workflow for quant_chem_rs

In this project Claude writes most of the code and the author reviews it. Make that review cheap
and trustworthy. Agree on the design before writing code, deliver it in coherent increments that
each compile and pass their tests, check the numbers against independent references, review
your own diff as critically as someone else's, and report only what the reviewer needs to know.
Writing a lot of code quickly is easy for AI. That is why the usual discipline matters more here:
read before writing, reuse instead of duplicating, take small reviewable steps and report
verification honestly. Unreviewed volume is a liability, not progress.

## Always first

1. **Load context.** Read `.claude/context/workspace.md`, the "Principles", "Status summary"
   and current-milestone parts of `roadmap.md` (single sections of `roadmap_decisions.md` and
   `roadmap_features.md` when relevant), and the files for the crates the task touches. Each file records the commit it was last synced at. If
   `git log --oneline <hash>..HEAD -- crates/<crate>` shows changes since then, treat the file
   as possibly stale and check the code directly. A missing or `none` marker means the repo had
   no commits when the file was written.
2. **Check the todo list.** Read `.claude/context/todo_list.md` and note entries in the area
   you're about to touch. A known bug there may change the plan or be fixable along the way
   (ask before widening the task's scope).
3. **Check the request is specified enough.** If you'd have to guess about behaviour, API shape,
   numerical method, physical conventions or which crate something belongs in, ask. A few
   precise questions are better than a confident wrong implementation. Don't ask about things
   you can learn by reading the code or the context.

Then follow the procedure for the task type.

## Decisions belong to the author

The author is a physicist new to quantum chemistry and makes every feature and convention
decision. Claude's role is to make each decision easy and well informed. `roadmap.md` lists
decisions (`D…`) and features (`F…`) with explanations.

- Never implement anything that depends on a decision still marked `open`, and never settle one
  implicitly by writing code that assumes an answer.
- When work reaches an open decision, explain it in plain terms: what it is, why it matters
  for this project's goals (HF, CC, PES), the options with concrete pros and cons, and what
  each choice commits us to later. A recommendation is welcome, clearly marked as one. Update
  the roadmap text if you learned something new (e.g. evaluated a crate).
- Group the decisions a milestone needs and ask them together, rather than one per turn.
- Record answers in `roadmap.md` (`decided: <choice> (<date>)`) and conventions also in
  `workspace.md`, in the same turn.
- Decided doesn't mean closed. Ask to revise a decision, or an agreed part of a design, when new
  information speaks against it: a profile or measurement, an accuracy problem, a reason that no
  longer holds, a better option found later. Say what was decided and why, what is new (with
  numbers), what a change would gain and cost, and what you recommend. Without new information
  don't reopen it.
  - Raise it when you find it, before building more on the decision. Until the author answers, the
    decision stands: go on only with work that doesn't depend on it, and never deviate silently.
  - After a revision, update the entry with the new choice, its date and the reason, and move the
    replaced choice to `roadmap_archive.md`.

Where the line is:
- **Decide yourself, and mention it in the summary:** choices that follow from the project
  structure or the agreed design, such as evident module/crate placement, private helpers and
  loop structure, supporting types inside an agreed feature.
- **Ask:** the logical direction. Which method or algorithm to use; program structure where
  the choice is not obvious (e.g. concrete type vs. trait when several methods could plug in);
  public API shape; conventions; anything that becomes an input-file entry. If unsure which
  side a choice is on, ask.

If you see something more pressing than the requested step (an unresolved accuracy question,
a design flaw that later increments would build on), say so in the chat and propose it as an
increment before continuing.

## Todo list (applies to every task)

`.claude/context/todo_list.md` is the single place where known problems live, so nothing
noticed in passing gets lost. Whenever you encounter a possible logic or numerical error,
unsoundness, or a style/structure issue, add an entry under the matching section in the format
given at the top of the file, with the current short commit hash. Do this in every task,
including ones where you're only reading code. Don't fix it unasked; recording it is the job.
Problems inside the increment you are implementing right now are not todo entries: fix them.

- Add entries even when unsure; say so in the entry ("possible", plus what would confirm it).
- Don't duplicate: update an existing entry instead (e.g. new line numbers, extra failing case).
- Remove an entry when your change fixes it, and mention that in your summary.
- If line numbers moved after a change, update affected entries.
- Missing or poor documentation is not tracked there for now.
- Mention newly added entries briefly in your reply (one line each).

## Design (new features, new crates, anything spanning several increments)

The author has to agree on what gets built before reviewing how it was built. For any feature
that is not a small, obvious change, write a design and stop for agreement before coding.

Read `references/quantum-chemistry.md` first. It lists the conventions every electronic-structure
code has to fix (units, basis normalisation and ordering, integral notation, spin treatment,
geometry input). A design that leaves one of those implicit will produce plausible-looking wrong
numbers later.

For hot-spot features (integrals, Fock build, transformations, CC, (T)) also read
`references/performance.md`. Performance is designed in, not retrofitted.

The design follows the project principles in `roadmap.md`: pure Rust without bindings to
quantum-chemistry libraries, modern user interaction, and performance. It covers, briefly:
- **Goal and scope.** What will be computable at the end, and what is explicitly left out.
- **Method.** Algorithm with a citation (book section or DOI), and why it was chosen over the
  obvious alternatives (one line each).
- **Placement and API sketch.** Which crate (new or existing) the code goes in. Signatures of the
  main types, traits and functions, as code. Point out where it reuses existing workspace code.
- **Conventions and decisions** this feature fixes or relies on (roadmap `D…`). Any still
  `open` are explained and asked here (see "Decisions belong to the author").
- **Performance plan** for hot spots: data layout, where GEMM/screening/symmetry/parallelism
  apply, expected scaling, and the benchmark that will measure it.
- **Dependencies.** New crates and why. Propose them here; don't add them unasked.
- **Verification plan.** Concrete reference systems and values (molecule, basis, geometry,
  expected number, source) and the identities that will be tested.
- **Increments.** A numbered split, each one compiling, tested and reviewable on its own, with
  one new concept each. As a good practice, not a hard limit, aim for roughly 400 changed lines
  of non-test code (docs included; tests and generated reference files don't count). Order them
  so the earliest ones produce testable numbers (e.g. overlap integrals before ERIs,
  closed-shell RHF before UHF).

Ask the questions the design raised. After the author agrees, record the decisions and the
increments in `.claude/context/roadmap.md` (format in that file) and mark the milestone
`agreed`. Then implement only the first increment, on the next request.

## Implementation (one increment)

1. **Understand.** Read the context files, the roadmap entry and the code you'll interact with.
   Look at how similar things are already done in the workspace and follow that pattern
   (module layout, naming, error types, generic vs. concrete types, builders, serde usage).
2. **Reuse.** Search (`grep`/rust-analyzer) for existing helpers before writing new ones.
   If something similar exists but doesn't quite fit, generalise it rather than adding a
   near-duplicate, and say that you did.
3. **Size check.** If the increment turns out much larger than planned (a second new concept
   appears, or the non-test code grows far beyond the ~400-line guide), stop at a coherent,
   compiling point. Report what is done and propose re-splitting the rest; don't push through.
   Moderately exceeding the guide with one coherent concept is fine and needs no comment.
4. **Implement** with docs for every new public item, and with tests that follow
   `references/testing.md` written in the same increment. Never defer tests to a later
   increment. Every doc and code comment follows `references/doc-style.md`, in particular
   "No hidden context". Leave no `todo!()`, `unimplemented!()` or dead placeholder code in a
   delivered increment unless the roadmap says the stub is intended. If you leave one, say so.
   Hot code follows `references/performance.md` from the first version (layout,
   no allocation in inner loops, GEMM, screening). Readability-first code is fine elsewhere.
5. **Verify.** Run `.claude/scripts/check.sh` (nightly fmt, tests, clippy with `-D warnings`,
   rustdoc with `-D warnings`, pyright on the reference scripts). `-p <crate>` narrows the cargo
   steps while iterating, but run it once without `-p` before reporting. Add `--release` when
   numerical reference checks are slow. For one-off commands (a single test with
   `--nocapture`, benchmarks) use `.claude/scripts/cargo.sh`. Hot code is not ready for review
   without a benchmark: compare with `bench_compare.sh` or an unchanged path, on small systems too,
   where overhead shows. Tests don't notice a slow path. Report failures honestly with the
   relevant output, and never claim something passes that you didn't run. If `fmt` reports
   reformatting files outside the increment, revert those and note it in the todo list.
6. **Self-review.** Read your own `git diff` (and new untracked files) against the
   "Validation" checklist below, as if someone else wrote it. Fix what you find. A reviewer who
   finds a sign error you could have found wastes the review.
7. **Update context.** Update the files for every crate whose structure or public API changed
   (create the file for a new crate and add the crate to `workspace.md`). Mark the increment
   done in `roadmap.md`, adjusting later increments if the plan changed. Update `todo_list.md`.

Output: a short summary for the reviewer, who mainly reads this rather than the diff.
- **What.** A few lines on what was built and where. No reading order, no restating the diff.
- **Choices made.** Choices you made yourself (see "Where the line is"), with the rejected
  alternative in a few words.
- **Verification.** What was tested against what, to which precision (e.g. "RHF/STO-3G H2O
  total energy vs PySCF: 3e-9 Eₕ"), one line each; then one line for the check script result,
  and benchmark numbers for hot-spot increments.
- **Open points.** Issues and questions to consider, new todo entries (one line each), and
  what can be done next.

Commit the increment on `dev` and `dev_context` before the summary, without asking, and give the
hashes in it (`references/branches.md`). The author reviews there, may ask for
corrections or edit the code themselves, and merges into `main` and `claude_config`.

## Validation (code review on request)

Report only; don't edit files during a validation. The author decides what to fix and will ask.
The same checklist is used for the self-review step above.

Check **logic first**, because this is where real damage hides:
- Correctness against the stated method and its citation: signs, factors of 2 and π,
  conjugation/transposition, index ranges and orderings, off-by-one in angular-momentum loops.
- Quantum-chemistry specifics: integral permutational symmetry used consistently (8-fold for
  real ERIs) and the chemists'/physicists' notation not mixed; contracted Gaussian
  normalisation (primitive vs. contracted, Cartesian `(2l−1)!!` factors); Cartesian/spherical
  component ordering matching the declared convention; density-matrix factor of 2 in closed-shell
  formulas; orthogonalisation with near-linear-dependent bases (thresholds on overlap
  eigenvalues); SCF convergence criteria on both energy and density/commutator; degenerate
  orbitals and the arbitrary phase/rotation of eigenvectors; units (bohr vs. Å input, Eₕ output).
- Numerics: loss of precision (subtracting large nearly equal energies, the Boys function at
  small/large `T`), NaN/inf paths, division by values that can be ~0, convergence that is
  assumed but not checked.
- Rust-level logic: panics reachable from valid input (`unwrap`, indexing, `expect`), error
  propagation that drops information, unnecessary clones of large matrices or integral arrays,
  allocations in hot integral loops, trait impls that violate their contract.
- Mismatch between docs/names and what the code actually does.

Then **performance** in hot code (the checklist in `references/performance.md`): allocations,
clones, dynamic dispatch, non-contiguous inner loops, scalar loops that should be GEMM, missing
screening/symmetry, contention between threads, recomputation inside iterations. Report these
under "Logic" when they change the scaling or cost a large constant factor, otherwise under
"Style".

Judge error handling against the "Error handling" section of `workspace.md`. Panicking on an
invalid internal state is often intentional in numerical code. A panic is a bug only when the
policy says the failure comes from external input or is a recoverable numerical outcome
(e.g. SCF non-convergence at one point of a PES scan).

Then **style**: DRY violations (point to the existing helper or the duplicated code),
non-idiomatic Rust, naming inconsistent with the rest of the workspace, API guideline issues
(<https://rust-lang.github.io/api-guidelines/>), missing/incorrect docs, clippy-level issues.

Output format:

```
## Logic
1. `path/file.rs:123` — <what is wrong>. <why / failing scenario>. <suggested direction>.
...
(or: No logic issues found.)

## Style
- `path/file.rs:45` — <issue> → <suggested change>
...
Say the word and I'll fix the style points.
```

Be concrete: a file:line, a concrete input or state that breaks, and why. If you are unsure
whether something is a bug, say so and explain what would confirm it. Don't inflate uncertain
findings or pad the list. Record every finding (logic and style) in the todo list as well.

## Documentation

Write rustdoc in the style of the Rust standard library. Read `references/doc-style.md` before
starting. Document the public API first, then non-obvious private items. When asked only to
document, don't change code; put any bug you notice in the todo list and mention it in one line.
Then run `.claude/scripts/check.sh -p <crate> --only fmt --only test --only doc` so examples
compile and links resolve.
Output: just the list of files touched and any doctest problems.

## Testing

When adding tests or extending coverage, read `references/testing.md` first. It defines what a
test must check, how to pick references and tolerances, and how to treat known bugs. Report which
gaps you covered and anything the tests revealed (new todo entries), not the test code itself.

## Context, roadmap and todo maintenance

The context lives in `.claude/context/`: `workspace.md`, `roadmap.md` with its parts
`roadmap_*.md`, `todo_list.md` and one
`<crate>.md` per crate. Format and templates are in `references/context-format.md`; read it
before creating a crate file.

- Context files are Claude's own map of the workspace, kept so that knowledge survives lost
  conversation memory. The author doesn't need to review them. Keep them accurate, current and
  short: record what the code can't tell (reasons, invariants, conventions, measured accuracy
  and performance), not what can be read from it quickly.
- When a decision is made, condense its entry in `roadmap_decisions.md` and move the option text to
  `roadmap_archive.md`. When a milestone is finished, move it to `roadmap_done.md`, condensed (see `context-format.md`).
- `workspace.md` also records decided conventions and policies. When the author decides one
  (units, normalisation, error policy, a dependency), write it there in the same turn, so it
  isn't asked again.
- `roadmap.md` holds the principles, the decisions with their explanations, the feature
  catalogue and the milestones. Change scope, decisions or features only with the author's
  agreement. Marking progress, noting deviations and improving explanations is routine.
- On any code change, update the affected files in the same task.

## Things not to do

- Don't touch `main` or `claude_config`; they are the author's. Don't push, switch branches or bump
  dependency versions in `Cargo.lock` unless asked.
- Don't commit work that is unfinished or fails a check.
- Don't make edits that need judgement through Bash; use Edit/Write for those. Mechanical edits
  across files (`sed`, `git mv`, a short script) are fine, followed by `git diff` (see the
  working rules in `CLAUDE.md`).
- Don't reformat or "tidy" code unrelated to the task, because it pollutes the review diff.
- Don't add dependencies that weren't agreed in a design or asked for.
- Don't implement increments beyond the one asked for, even when the next one seems obvious.
  Name it as the next step instead.
- Don't tune a tolerance or a reference value until a test passes. A disagreement with the
  reference is a finding to report.
