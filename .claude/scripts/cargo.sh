#!/usr/bin/env bash
# Runs `cargo <args>` in the project's Nix dev shell, without Nix's start-up noise.
#
# Usage: .claude/scripts/cargo.sh <cargo arguments>
# Example: .claude/scripts/cargo.sh test -p qc_integral eri_tensor -- --nocapture

set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

exec cargo "$@"
