# Sourced (without arguments) by the scripts in this directory.
#
# 1. Re-executes the calling script inside the project's Nix dev shell, unless it already runs in
#    one, and hides Nix's own start-up warnings. Override the flake with `QC_NIX_SHELL`.
# 2. Changes to the root of the quant_chem_rs code repository (found from the working directory,
#    because the scripts themselves live in the `claude_config` worktree).

if [[ -z "${IN_NIX_SHELL:-}" ]]; then
    exec nix develop "${QC_NIX_SHELL:-$HOME/Documents/nixos#rust}" --command "$0" "$@" \
        2> >(grep --line-buffered -vE \
            '^(warning: (Git tree|ignoring)|Using saved setting|Run `man nix.conf`)' >&2)
fi

repo_root="$(git rev-parse --show-toplevel 2>/dev/null)"
if [[ -z "$repo_root" || ! -f "$repo_root/Cargo.toml" ]]; then
    echo "error: run this from inside the quant_chem_rs code repository" >&2
    exit 2
fi
cd "$repo_root" || exit 2
