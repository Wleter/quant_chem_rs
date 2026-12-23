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
#
# Usage: .claude/scripts/check.sh [--repo PATH] [-p CRATE]... [--release] [--skip STEP]... [--only STEP]...
#   --repo PATH  checkout to check (must come first; default: see common.sh)
#   -p CRATE     restrict the cargo steps to CRATE (repeatable; default: whole workspace)
#   --release    run the tests in release mode
#   --skip STEP  leave out STEP (repeatable)
#   --only STEP  run only the given steps (repeatable)
#
# Exit status: 0 if every step passed, 1 if any failed, 2 on a usage error.

set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

all_steps=(fmt test clippy doc py)
packages=()
release=()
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

if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
    exit 1
fi
