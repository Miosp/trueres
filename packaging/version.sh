#!/usr/bin/env bash
# Prints the workspace version, the single source of truth for release file names.
set -euo pipefail
sed -n 's/^version = "\(.*\)"$/\1/p' "$(dirname "$0")/../Cargo.toml" | head -n 1
