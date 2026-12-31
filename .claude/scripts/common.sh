# Sourced (without arguments) by the scripts in this directory.
#
# 1. Takes an optional leading `--repo PATH` from the caller's arguments: the checkout to work
#    in (e.g. the `quant_chem_rs_testing` worktree). Without it, the checkout containing the
#    working directory is used, or, if that has no Cargo.toml (the context worktree),
#    the main worktree of the same repository.
# 2. Re-executes the calling script inside the project's Nix dev shell, unless it already runs in
#    one, and hides Nix's own start-up warnings. Override the flake with `QC_NIX_SHELL`.
# 3. Changes to the chosen checkout and sets `main_root` to the main worktree (where the Python
#    `.venv` lives).
#
# `script_path` is the absolute path of the calling script. Use it instead of `$0`, which is no longer
# valid after the change of directory if the script was called by a relative path.

script_path="$(readlink -f "$0")"

if [[ "${1:-}" == "--repo" ]]; then
    if [[ $# -lt 2 || ! -d "$2" ]]; then
        echo "error: --repo needs an existing directory" >&2
        exit 2
    fi
    QC_REPO="$(cd "$2" && pwd)"
    export QC_REPO
    shift 2
fi

if [[ -z "${IN_NIX_SHELL:-}" ]]; then
    exec nix develop "${QC_NIX_SHELL:-$HOME/Documents/nixos#rust}" --command "$script_path" "$@" \
        2> >(grep --line-buffered -vE \
            '^(warning: (Git tree|ignoring)|Using saved setting|Run `man nix.conf`)' >&2)
fi

start="${QC_REPO:-$PWD}"
common_dir="$(git -C "$start" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
main_root="$(dirname "$common_dir")"
repo_root="$(git -C "$start" rev-parse --show-toplevel 2>/dev/null)"
if [[ -n "$repo_root" && ! -f "$repo_root/Cargo.toml" && -z "${QC_REPO:-}" ]]; then
    repo_root="$main_root"
fi
if [[ -z "$repo_root" || ! -f "$repo_root/Cargo.toml" ]]; then
    echo "error: no quant_chem_rs checkout found (from '$start')" >&2
    exit 2
fi
cd "$repo_root" || exit 2
