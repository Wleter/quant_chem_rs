# Orchestrated increments

For the main session only. It talks to the author, keeps the overview and delegates each increment to
fresh subagents, so that several increments fit in one session. Subagents see only their prompt, the
files they read and `CLAUDE.md`, but not the memory of the main session: put what they need from it,
such as the path of Python, into the prompt.

Do an increment yourself when a brief would take about as long as the change: small fixes,
documentation, context.

## Steps for one increment

1. **Settle decisions.** Ask the author about everything open that the increment needs. A subagent
   can't ask.
2. **Write the brief** to `.claude/increments/<milestone>.<number>.md` from the template below.
   The files are gitignored; delete them when the milestone is closed.
3. **Implement.** Start `implementer` with the path of the brief, and choose model and effort (below).
   Only one agent writes at a time, because all share one checkout.
4. **Look** at `git diff --stat`, the public API and the references of the tests, not at every line.
5. **Review.** Start `reviewer` with the brief and the checkout, never with the implementer's report or
   your opinion. Hot code is reviewed only when its benchmark numbers exist.
6. **Fix.** Send the findings to the same implementer with SendMessage. Check each one: a reviewer can
   be wrong. After fixes to logic, have those reviewed too.
7. **Verify.** Run `check.sh --parallel` yourself. Never pass on "tests pass" from a report.
8. **Record** the result in `roadmap.md` and commit (see "Branches"), then the summary for the author
   as in `SKILL.md`, including what the review found.

For numerics where a wrong reference would go unnoticed (new integrals, new CC equations), first start
an implementer with a brief for the reference values and tests only, written from the formulas and not
from the code.

## Model and effort

An agent can't change its own model or effort, so choose at the start, by how hard the task is and by
how likely a mistake goes unnoticed. This table is the author's instruction to set `model` and `effort`.

| Task | Model | Effort |
|---|---|---|
| Mechanical, checked by the compiler: renames, moving code, applying a pattern that exists | `sonnet` | `medium` |
| Usual increment: known method, clear brief, good references | as the main session | `high` |
| Hard: new equations, index and symmetry bookkeeping, numerical stability, kernels | as the main session | `xhigh` |
| Review of mechanical changes | `sonnet` | `high` |
| Any other review | as the main session | `high`, `xhigh` for hard increments |

- In doubt take the higher row. Never save on the review of numerics.
- Two failed attempts, or a finding that shows a misunderstanding, mean: improve the brief and start a
  fresh agent one row higher. Don't keep correcting the old one.
- Give the choice and the reason in one line of the summary.

## Branches

| | Code (`quant_chem_rs`) | Context (`quant_chem_rs_claude`) |
|---|---|---|
| Claude commits, without asking | `dev` | `dev_context` |
| Author only: reviewed state | `main` | `claude_config` |

- **One commit per increment**, made with `commit_increment.sh` before the next one starts, so that
  each compiles, passes the checks and can be reviewed alone. The script refuses other branches.
  Changes to the workflow itself have no code, so they are separate commits on `dev_context` with
  plain `git commit`, which the settings let the author confirm. Use it for nothing else.
- **How far to go:** the increments the author asked for, one or several. Free commits don't
  widen the task, and decisions still belong to the author.
- **Stop** and report when a decision is open, a check or an important finding can't be resolved, the
  design turns out wrong, or an increment grows to twice its planned size. Leave unfinished work
  uncommitted and say so.
- **Overview** at the end: one short paragraph per commit with its hash, choices, verification and
  benchmarks, then open points. The author compares with `git diff main...dev` or
  `git log main..dev`, and merges when and how they like.
- **Corrections** from the review are further commits on `dev`. Never amend or rebase: the context
  records the hashes. For the same reason the author's merges should be fast-forwards or merge
  commits; after a squash the hashes are not in `main`, so point that out if it happens.
- **At the start of a session** check `git log --oneline dev..main` and, in the context worktree,
  `dev_context..claude_config`. If the author committed or merged there, bring the dev branch level
  with `git merge`. Ask if that conflicts.

## Template of a brief

About a page. Name files instead of retelling them.

```markdown
# <milestone>.<number> <title>

**Goal:** what exists afterwards, and who will use it.
**Out of scope:** what comes in later increments.
**Decisions:** the agreed ones that matter here, with their ids, each in a line.
**Method:** formulas with the source, index order, signs, factors.
**API sketch:** signatures; which parts are fixed and which may change.
**Read:** context files and source files.
**Reuse:** existing helpers and patterns to follow.
**Verification:** reference values and where they come from, identities, edge cases, tolerances.
**Benchmark:** which systems, compared with what, what is expected. "None" only for code that is not hot.
**Size:** expected lines of non-test code.
```
