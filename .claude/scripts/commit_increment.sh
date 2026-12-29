#!/usr/bin/env bash
# Commits a finished increment: the staged code, then its context with the hash of that commit.
#
# Usage: .claude/scripts/commit_increment.sh [--repo PATH] <code message> <context message>
#
# Before: stage the code (`git add`), and write `(done: pending)` behind the increment in roadmap.md.
#   1. Commits what is staged in the code repo. Unstaged or untracked files there are an error.
#   2. Writes the new hash into the sync marker of every changed context file and in place of
#      `pending` in roadmap.md.
#   3. Commits .claude/context in the context worktree, and nothing else from it.
# Works only on the branches `dev` (code) and `dev_context` (context); the others are the author's.

set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

if [[ $# -ne 2 || -z "$1" || -z "$2" ]]; then
    echo "error: expected <code message> <context message>" >&2
    exit 2
fi
config_root="$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)"
context=".claude/context"

require_branch() { # <checkout> <branch>
    local current
    current="$(git -C "$1" branch --show-current)"
    if [[ "$current" != "$2" ]]; then
        echo "error: $1 is on '${current:-a detached HEAD}', expected '$2'" >&2
        exit 1
    fi
}
require_branch "$repo_root" dev
require_branch "$config_root" dev_context

if git diff --cached --quiet; then
    echo "error: nothing is staged in $repo_root" >&2
    exit 1
fi
if [[ -n "$(git diff --name-only)$(git ls-files --others --exclude-standard)" ]]; then
    echo "error: files that are not staged:" >&2
    git status --short >&2
    exit 1
fi
if ! git -C "$config_root" diff --cached --quiet; then
    echo "error: $config_root already has staged files" >&2
    exit 1
fi

git commit --quiet -m "$1"
hash="$(git rev-parse --short HEAD)"
git --no-pager log -1 --stat --format='%h %s'

cd "$config_root"
mapfile -t changed < <(git ls-files --modified --others --exclude-standard -- "$context")
for file in "${changed[@]}"; do
    [[ -f "$file" ]] && sed -i "1s/^<!-- synced: .* -->$/<!-- synced: $hash -->/" "$file"
done
sed -i "s/(done: pending)/(done: $hash)/" "$context/roadmap.md"
# Crates in the commit whose context was not touched may be stale.
while read -r crate; do
    [[ " ${changed[*]} " == *" $context/$crate.md "* ]] || echo "note: $context/$crate.md was not updated"
done < <(git -C "$repo_root" show --name-only --format= HEAD | sed -n 's|^crates/\([^/]*\)/.*|\1|p' | sort -u)

git add -- "$context"
if git diff --cached --quiet; then
    echo "note: no context to commit"
else
    git commit --quiet -m "$2"
    git --no-pager log -1 --stat --format='%h %s'
fi
git status --short
