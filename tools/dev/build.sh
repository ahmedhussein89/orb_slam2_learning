#!/usr/bin/env bash
# Build one preset and print a compact result instead of the whole log.
# Usage: tools/dev/build.sh <preset> [target]
# Success: one line. Failure: the unique "file:line: error/warning" lines (at most 40) and the log path.
# The full log is always written to build/<preset>/last_build.log. Exit: 0 ok, 1 build failed, 2 usage or no build dir.
set -uo pipefail

maxLines=40
preset=${1:-}
target=${2:-}
if [[ -z $preset ]]; then
  echo "usage: $0 <preset> [target]" >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/../.." && pwd)  # the directory with CMakePresets.json
build="$root/../build/$preset"
if [[ ! -f $build/CMakeCache.txt ]]; then
  echo "no build dir for '$preset' ($build). Configure it first: cmake --preset $preset" >&2
  exit 2
fi

log="$build/last_build.log"
args=(--build --preset "$preset")
[[ -n $target ]] && args+=(--target "$target")

cd "$root" || exit 2
cmake "${args[@]}" >"$log" 2>&1
rc=$?

what="$preset${target:+ $target}"
if ((rc == 0)); then
  warnings=$(grep -cE '^[^ ]+:[0-9]+(:[0-9]+)?: warning:' "$log")
  echo "build OK: $what (${warnings} warnings) log: $log"
  exit 0
fi

# Compiler diagnostics (gcc/clang format, column dropped so repeats collapse), linker and CMake errors.
diag=$(grep -E '^[^ ]+:[0-9]+(:[0-9]+)?: (fatal error|error|warning):|undefined reference to|ld(\.lld)?: error|CMake Error|^ninja: ' "$log" |
  sed -E "s|$root/||g; s|^([^ :]+:[0-9]+):[0-9]+:|\1:|" | awk '!seen[$0]++')
if [[ -z $diag ]]; then
  echo "build FAILED: $what (no diagnostics matched; last lines follow)"
  tail -n 15 "$log"
else
  total=$(wc -l <<<"$diag")
  echo "build FAILED: $what ($total unique diagnostics)"
  head -n "$maxLines" <<<"$diag"
  ((total > maxLines)) && echo "... $((total - maxLines)) more"
fi
echo "full log: $log"
exit 1
