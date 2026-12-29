#!/usr/bin/env bash
# Compares a criterion benchmark of the working tree with that of an earlier commit, on a machine
# with other load: the two builds run in turns, and the best round of each is compared.
#
# Usage: .claude/scripts/bench_compare.sh <commit> <crate> <bench> <filter> [rounds]
#   <commit>  the code to compare with, e.g. HEAD or main; it must have the benchmark too
#   <filter>  regular expression for the criterion ids; choose few, each takes some seconds
#   [rounds]  how often each build runs (default 3)
# Example: .claude/scripts/bench_compare.sh HEAD qc_tensor contraction 'permutation|ring$'
#
# The commit is built in ../quant_chem_rs_testing, which must have no changed tracked files and is
# moved back afterwards. Prints, for each benchmark, the lowest of the medians of all rounds, their
# spread (highest / lowest), and the ratio new / old. Differences within the spread mean nothing.

set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

if [[ $# -lt 4 || $# -gt 5 || ! "${5:-3}" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: expected <commit> <crate> <bench> <filter> [rounds]" >&2
    exit 2
fi
crate="$2" bench="$3" filter="$4" rounds="${5:-3}"
commit="$(git rev-parse --verify "$1^{commit}")"
testing="$(dirname "$main_root")/quant_chem_rs_testing"
if [[ ! -d "$testing" || "$testing" -ef "$repo_root" ]]; then
    echo "error: needs the worktree $testing beside the compared one" >&2
    exit 2
fi
if [[ -n "$(git -C "$testing" status --porcelain --untracked-files=no)" ]]; then
    echo "error: $testing has changed files" >&2
    exit 1
fi

results="$(mktemp)"
log="$(mktemp)"
previous="$(git -C "$testing" rev-parse HEAD)"
trap 'rm -f "$results" "$log"; git -C "$testing" checkout --quiet --detach "$previous"' EXIT
git -C "$testing" checkout --quiet --detach "$commit"

# Prints the path of the benchmark built in the checkout $1.
build() {
    if ! (cd "$1" && cargo bench -p "$crate" --bench "$bench" --no-run) >"$log" 2>&1; then
        tail -n 30 "$log" >&2
        return 1
    fi
    local path
    path="$(sed -n "s|^ *Executable benches/.*(\(.*\))$|\1|p" "$log" | tail -n 1)"
    [[ -n "$path" ]] || { echo "error: no benchmark executable found" >&2; return 1; }
    echo "$1/$path"
}
old="$(build "$testing")"
new="$(build "$repo_root")"

echo "load before: $(cut -d ' ' -f 1-3 /proc/loadavg)"
for ((round = 0; round < rounds; round++)); do
    # Every second round starts with the other build.
    order=(old new)
    ((round % 2 == 0)) || order=(new old)
    for name in "${order[@]}"; do
        root="$repo_root"
        [[ "$name" == new ]] || root="$testing"
        (cd "$root/crates/$crate" && CRITERION_HOME="$root/target/criterion" "${!name}" --bench --noplot "$filter" 2>/dev/null) >"$log"
        # Long ids are on a line of their own before the times.
        awk -v name="$name" '
            BEGIN { ns["ps"] = 1e-3; ns["ns"] = 1; ns["µs"] = 1e3; ns["ms"] = 1e6; ns["s"] = 1e9 }
            /time: +\[/ {
                if ($1 != "time:") id = $1
                sub(/.*time: +\[/, ""); print name, id, $3 * ns[$4]; next
            }
            /^[^ ]+\/[^ ]*$/ { id = $1 }' "$log" >>"$results"
    done
done
echo "load after:  $(cut -d ' ' -f 1-3 /proc/loadavg)"

awk '
    function show(x) {
        return x < 1e3 ? sprintf("%.1f ns", x) : x < 1e6 ? sprintf("%.1f µs", x / 1e3) \
            : x < 1e9 ? sprintf("%.2f ms", x / 1e6) : sprintf("%.2f s", x / 1e9)
    }
    {
        key = $1 SUBSEP $2
        if (!($2 in seen)) { seen[$2] = 1; ids[++n] = $2 }
        if (!(key in low) || $3 < low[key]) low[key] = $3
        if ($3 > high[key]) high[key] = $3
    }
    END {
        if (!n) { print "error: the filter matches no benchmark"; exit 1 }
        printf "%-52s %10s %7s %10s %7s %8s\n", "benchmark", "old", "spread", "new", "spread", "new/old"
        for (i = 1; i <= n; i++) {
            o = "old" SUBSEP ids[i]; w = "new" SUBSEP ids[i]
            if (!(o in low) || !(w in low)) { printf "%-52s only in %s\n", ids[i], (o in low) ? "old" : "new"; continue }
            printf "%-52s %10s %7.2f %10s %7.2f %8.2f\n", ids[i], show(low[o]), high[o] / low[o], \
                show(low[w]), high[w] / low[w], low[w] / low[o]
        }
    }' "$results"
