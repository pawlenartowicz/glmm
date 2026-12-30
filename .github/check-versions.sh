#!/usr/bin/env bash
# The eight versions that move together. With no argument they must agree;
# with one (the release tag without its `v`) each must equal it.
set -euo pipefail
cd "$(dirname "$0")/.."
want="${1:-}"
fail=0
for f in glmm-rs/Cargo.toml glmm-py/Cargo.toml glmm-py/pyproject.toml glmm-r/DESCRIPTION \
  glmm-r/rust/Cargo.toml glmm-r/src/rust/Cargo.toml glmm-bind/Cargo.toml validation/Cargo.toml; do
  # `version = "x"`, `version = 'x'` (rextendr's quotes) or `Version: x`.
  v=$(sed -nE "s/^[Vv]ersion(:| =) *[\"']?([^\"' ]+)[\"']?.*/\2/p" "$f" | head -n 1)
  want="${want:-$v}"
  if [ -z "$v" ] || [ "$v" != "$want" ]; then
    echo "::error::$f has version '$v', expected '$want'"
    fail=1
  fi
done
[ "$fail" = 0 ] && echo "All eight at $want."
exit "$fail"
