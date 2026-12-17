#!/usr/bin/env bash
# Run ctest for one preset and print a compact result instead of the whole log.
# Usage: tools/dev/test.sh <preset> [regex]
# Prints the summary line, the failing test names and at most 15 lines of output per failure.
# The full log is written to build/<preset>/last_ctest.log. Exit: 0 ok, 1 tests failed, 2 usage or no build dir.
set -uo pipefail

maxPerFailure=15
preset=${1:-}
regex=${2:-}
if [[ -z $preset ]]; then
  echo "usage: $0 <preset> [regex]" >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/../.." && pwd)
build="$root/../build/$preset"
if [[ ! -f $build/CMakeCache.txt ]]; then
  echo "no build dir for '$preset' ($build). Configure it first: cmake --preset $preset" >&2
  exit 2
fi

log="$build/last_ctest.log"
args=(--preset "$preset" --output-on-failure)
[[ -n $regex ]] && args+=(-R "$regex")

cd "$root" || exit 2
ctest "${args[@]}" >"$log" 2>&1
rc=$?

summary=$(grep -E 'tests passed, .* tests failed out of' "$log" | tail -n 1)
if ((rc == 0)); then
  echo "tests OK: $preset${regex:+ -R $regex}: ${summary:-ctest passed} log: $log"
  exit 0
fi

if [[ -z $summary ]]; then
  echo "ctest FAILED before running tests (not built? no match?); last lines follow"
  tail -n 15 "$log"
  echo "full log: $log"
  exit 1
fi

echo "tests FAILED: $preset: $summary"
# Failing names from the ctest footer ("  12 - Suite.Case (Failed)").
sed -n '/^The following tests FAILED:/,$p' "$log" | sed -n 's/^[[:space:]]*[0-9]\+ - /  /p'
# Output of each failure: the lines between its "Test #n: name ***Failed" header and the next test header.
awk -v max="$maxPerFailure" '
  /^ *[0-9]+\/[0-9]+ Test +#[0-9]+:/ {
    inFail = ($0 ~ /\*\*\*|Exception|Timeout|Not Run/)
    n = 0
    if (inFail && match($0, /#[0-9]+: [^ ]+/)) print "--- " substr($0, RSTART, RLENGTH)
    next
  }
  /^The following tests FAILED:/ { inFail = 0 }
  inFail && !/^\[ +(RUN|OK) +\]/ && !/^\[[-=]+\]/ && !/^[[:space:]]*$/ && !/^Test (Passed|Failed)/ {
    if (n < max) print "  " $0
    else if (n == max) print "  ..."
    n++
  }
' "$log"
echo "full log: $log"
exit 1
