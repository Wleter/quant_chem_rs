# Branches

| | Code (`quant_chem_rs`) | Context (`quant_chem_rs_claude`) |
|---|---|---|
| Claude commits, without asking | `dev` | `dev_context` |
| Author only: reviewed state | `main` | `claude_config` |

- **One commit per increment**, made with `commit_increment.sh` before the next one starts, so that
  each compiles, passes the checks and can be reviewed alone. The script refuses other branches.
  Changes to the workflow itself have no code, so they are separate commits on `dev_context` with
  plain `git commit`, which the settings let the author confirm. Use it for nothing else.
- **How far to go:** the increment the author asked for, then stop for the review. Free commits don't
  widen the task, and decisions still belong to the author.
- **Stop** and report when a decision is open, a check or an important finding can't be resolved, the
  design turns out wrong, or an increment grows to twice its planned size. Leave unfinished work
  uncommitted and say so.
- **Summary** at the end as in `SKILL.md`, with the hashes. The author compares with
  `git diff main...dev` or `git log main..dev`, and merges when and how they like.
- **Corrections** from the review are further commits on `dev`. Never amend or rebase: the context
  records the hashes. For the same reason the author's merges should be fast-forwards or merge
  commits; after a squash the hashes are not in `main`, so point that out if it happens.
- **At the start of a session** check `git log --oneline dev..main` and, in the context worktree,
  `dev_context..claude_config`. If the author committed or merged there, bring the dev branch level
  with `git merge`. Ask if that conflicts.
