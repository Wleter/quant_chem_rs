#!/usr/bin/env bash
# Runs `cargo <args>` in the project's Nix dev shell, without Nix's start-up noise.
#
# Usage: .claude/scripts/cargo.sh [--repo PATH] <cargo arguments>
# Example: .claude/scripts/cargo.sh --repo ../quant_chem_rs_testing test -p qc_integral eri_tensor

set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"

exec cargo "$@"
