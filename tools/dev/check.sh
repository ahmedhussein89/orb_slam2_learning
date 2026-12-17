#!/usr/bin/env bash
# Definition of done: build, then tests, then lint on the changed files. Stops at the first failure.
# Usage: tools/dev/check.sh [preset, default gcc-debug]
# Exit code is the one of the failing step (1 failure, 2 usage or missing build dir).
set -uo pipefail

preset=${1:-gcc-debug}
dir=$(cd "$(dirname "$0")" && pwd)

for step in "build.sh $preset" "test.sh $preset" "lint_changed.sh"; do
  # shellcheck disable=SC2086  # the step is "script args", split on purpose
  "$dir"/$step || exit $?
done
echo "check OK: $preset (build, tests, lint)"
