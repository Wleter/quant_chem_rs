#!/usr/bin/env bash
# Profiles one criterion benchmark: writes a flamegraph and prints the self time per function.
#
# Usage: .claude/scripts/profile.sh [--repo PATH] <crate> <bench> <filter> [seconds]
#   <crate>    package, e.g. qc_integral
#   <bench>    benchmark target, e.g. eri_tensor
#   <filter>   part of the criterion id that matches one benchmark, e.g. eri_class/pppp/3
#   [seconds]  how long to run it (default 5)
# Example: .claude/scripts/profile.sh qc_integral eri_tensor eri_class/pppp/3
#
# The flamegraph is target/profiles/<bench>_<filter>.svg ('/' becomes '_'); open it in a browser.

set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "error: expected <crate> <bench> <filter> [seconds], see the header of profile.sh" >&2
    exit 2
fi
if ! command -v perf >/dev/null; then
    echo "error: no perf in this shell; if it was started before perf was added to the flake," \
        "run this script with 'env -u IN_NIX_SHELL'" >&2
    exit 2
fi
crate="$1" bench="$2" filter="$3" seconds="${4:-5}"
svg="target/profiles/${bench}_${filter//\//_}.svg"
log="target/profiles/last_run.log"
mkdir -p target/profiles

# `cycles:u` and `--user-callchains` restrict the recording to user space, the only thing allowed
# at the default `kernel.perf_event_paranoid = 2`. cargo flamegraph always uses ./perf.data.
export CARGO_PROFILE_BENCH_DEBUG=true
trap 'rm -f perf.data perf.data.old' EXIT
if ! cargo flamegraph -c "record -e cycles:u -F 997 --call-graph dwarf,16384 --user-callchains" \
    -p "$crate" --bench "$bench" -o "$svg" --title "$bench $filter" \
    -- --bench --profile-time "$seconds" "$filter" >"$log" 2>&1; then
    tail -n 30 "$log" >&2
    exit 1
fi
grep "^Benchmarking.*Complete" "$log"
echo "self time (functions inlined into others count there):"
perf report --no-children --no-inline -g none --percent-limit 1 --stdio -F overhead,symbol 2>/dev/null | grep "%"
echo "flamegraph: $PWD/$svg"
