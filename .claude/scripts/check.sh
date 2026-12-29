#!/usr/bin/env bash
# Formats and checks the workspace, printing one line per passing step and the relevant output of
# failing ones.
#
# Steps, in order:
#   fmt     cargo +nightly fmt --all (lists the files it changed)
#   test    cargo test --all-features
#   clippy  cargo clippy --all-targets --all-features -- -D warnings
#   doc     cargo doc --no-deps --all-features with RUSTDOCFLAGS="-D warnings"
#   py      uvx pyright on reference_scripts/ and example_analysis/ (needs `uv sync --group analysis`)
#   clean   deletes builds in target/debug that no cargo command has used for 2 days
#
# Usage: .claude/scripts/check.sh [--repo PATH] [-p CRATE]... [--release] [--parallel] [--skip STEP]... [--only STEP]...
#   --repo PATH  checkout to check (must come first; default: see common.sh)
#   -p CRATE     restrict the cargo steps to CRATE (repeatable; default: whole workspace)
#   --release    run the tests in release mode
#   --parallel   run test, clippy, doc and py at the same time, after fmt
#   --skip STEP  leave out STEP (repeatable)
#   --only STEP  run only the given steps (repeatable)
#
# Exit status: 0 if every step passed, 1 if any failed, 2 on a usage error.

set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

all_steps=(fmt test clippy doc py clean)
packages=()
release=()
parallel=
skip=()
only=()

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "$(readlink -f "$0")" >&2
    exit 2
}

valid_step() {
    [[ " ${all_steps[*]} " == *" $1 "* ]] || { echo "error: unknown step '$1'" >&2; usage; }
}

while (($#)); do
    case "$1" in
        -p) [[ $# -ge 2 ]] || usage; packages+=(-p "$2"); shift 2 ;;
        --release) release=(--release); shift ;;
        --parallel) parallel=1; shift ;;
        --skip) [[ $# -ge 2 ]] || usage; valid_step "$2"; skip+=("$2"); shift 2 ;;
        --only) [[ $# -ge 2 ]] || usage; valid_step "$2"; only+=("$2"); shift 2 ;;
        -h | --help) usage ;;
        *) echo "error: unknown argument '$1'" >&2; usage ;;
    esac
done

if ((${#packages[@]} == 0)); then
    scope=(--workspace)
else
    scope=("${packages[@]}")
fi

wanted() {
    if ((${#only[@]})); then
        [[ " ${only[*]} " == *" $1 "* ]]
    else
        [[ " ${skip[*]} " != *" $1 "* ]]
    fi
}

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
failed=()

# Prints at most `limit` lines of stdin, noting how many were cut.
clip() {
    local limit="$1"
    awk -v limit="$limit" 'NR <= limit { print } END { if (NR > limit) printf "... (%d more lines)\n", NR - limit }'
}

# Drops cargo's progress lines from compiler output.
without_progress() {
    grep -vE '^ *(Compiling|Checking|Documenting|Finished|Running|Doc-tests|Blocking|Generated|Fresh) '
}

# Runs this script once for each step. The steps wait for each other only while cargo builds in the
# same directory; their output is printed in the usual order.
if [[ -n "$parallel" ]]; then
    self="$(readlink -f "$0")"
    outputs="$(mktemp -d)"
    trap 'rm -f "$log" "$outputs"/*; rmdir "$outputs"' EXIT
    status=0
    run_step() { "$self" "${packages[@]}" "${release[@]}" --only "$1"; }
    if wanted fmt; then run_step fmt || status=1; fi
    declare -A pids=()
    for step in test clippy doc py; do
        if wanted "$step"; then
            run_step "$step" >"$outputs/$step" 2>&1 &
            pids[$step]=$!
        fi
    done
    for step in test clippy doc py; do
        [[ -n "${pids[$step]:-}" ]] || continue
        wait "${pids[$step]}" || status=1
        cat "$outputs/$step"
    done
    if wanted clean; then run_step clean || status=1; fi
    exit "$status"
fi

if wanted fmt; then
    changed="$(cargo +nightly fmt --all -- --check -l 2>&1)"
    if cargo +nightly fmt --all >"$log" 2>&1; then
        if [[ -n "$changed" ]]; then
            echo "fmt     ok, reformatted:"
            sed "s|^$PWD/|  |" <<<"$changed"
        else
            echo "fmt     ok"
        fi
    else
        echo "fmt     FAILED"
        clip 60 <"$log"
        failed+=(fmt)
    fi
fi

if wanted test; then
    if cargo test "${scope[@]}" --all-features "${release[@]}" >"$log" 2>&1; then
        awk '/^test result:/ { passed += $4; ignored += $8 }
             END { printf "test    ok, %d passed, %d ignored\n", passed, ignored }' "$log"
    else
        echo "test    FAILED"
        if grep -q '^failures:$' "$log"; then
            sed -n '/^failures:$/,$p' "$log" | clip 150
        else
            without_progress <"$log" | clip 150
        fi
        failed+=(test)
    fi
fi

if wanted clippy; then
    if cargo clippy "${scope[@]}" --all-targets --all-features -- -D warnings >"$log" 2>&1; then
        echo "clippy  ok"
    else
        echo "clippy  FAILED"
        without_progress <"$log" | clip 150
        failed+=(clippy)
    fi
fi

if wanted doc; then
    if RUSTDOCFLAGS="-D warnings" cargo doc "${scope[@]}" --no-deps --all-features >"$log" 2>&1; then
        echo "doc     ok"
    else
        echo "doc     FAILED"
        without_progress <"$log" | clip 150
        failed+=(doc)
    fi
fi

if wanted py; then
    python=".venv/bin/python"
    [[ -x "$python" ]] || python="$main_root/.venv/bin/python"
    python_dirs=(reference_scripts/)
    # Older checkouts have no examples.
    [[ -d example_analysis ]] && python_dirs+=(example_analysis/)
    if uvx pyright --pythonpath "$python" "${python_dirs[@]}" >"$log" 2>&1; then
        echo "py      ok, $(tail -n 1 "$log")"
    else
        echo "py      FAILED"
        clip 100 <"$log"
        failed+=(py)
    fi
fi

# Prints the builds and the incremental data in target/debug without a file read or written in the
# last 2 days. Cargo never deletes them, and reads those that it reuses without changing them, so
# the access times count (file systems mounted with `relatime` update them once a day).
unused_builds() {
    local minutes=$((2 * 24 * 60)) kind
    declare -A depth=([build]=2 [incremental]=1)
    for kind in build incremental; do
        [[ -d "target/debug/$kind" ]] || continue
        comm -z -23 \
            <(find "target/debug/$kind" -mindepth "${depth[$kind]}" -maxdepth "${depth[$kind]}" -type d \
                -mmin +"$minutes" -print0 | sort -z) \
            <(find "target/debug/$kind" -type f \( -amin -"$minutes" -o -mmin -"$minutes" \) -print0 |
                cut -z -d / -f "1-$((3 + depth[$kind]))" | sort -zu)
    done
}

if wanted clean; then
    unused_builds >"$log"
    count="$(tr -cd '\0' <"$log" | wc -c)"
    if ((count == 0)); then
        echo "clean   ok, no old builds"
    else
        size="$(du -ch --files0-from="$log" | tail -n 1 | cut -f 1)"
        if xargs -0 rm -r -- <"$log" 2>"$log.errors"; then
            echo "clean   ok, deleted $count old builds, $size"
        else
            echo "clean   FAILED"
            clip 20 <"$log.errors"
            failed+=(clean)
        fi
        rm -f "$log.errors"
    fi
fi

if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
    exit 1
fi
