#!/usr/bin/env bash
# Code coverage for one compiler: configure, build and ctest with <compiler>-coverage, then the report.
# Usage: tools/coverage.sh <gcc|clang>
#   gcc:   needs gcovr (pip install gcovr, or apt install gcovr). HTML report plus summary.
#   clang: needs llvm-profdata and llvm-cov (any LLVM; the version matching clang is preferred).
# Output: build/<compiler>-coverage/coverage/ (gcc: index.html; clang: html/index.html), summary.txt in both.
set -euo pipefail

compiler=${1:-}
if [[ $compiler != gcc && $compiler != clang ]]; then
  echo "usage: $0 <gcc|clang>" >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd)  # the directory with CMakePresets.json
preset="$compiler-coverage"
build="$root/../build/$preset"
out="$build/coverage"

# Print the path of an LLVM tool: the version matching clang first, then the unversioned name, then the newest.
llvmTool() {
  local major tool
  major=$(clang -dumpversion | cut -d. -f1)
  for tool in "$1-$major" "$1"; do
    if command -v "$tool" >/dev/null; then
      echo "$tool"
      return 0
    fi
  done
  tool=$(compgen -c "$1-" | sort -V | tail -n 1)
  if [[ -n $tool ]]; then
    echo "$tool"
    return 0
  fi
  echo "$1 not found: install LLVM (e.g. apt install llvm)" >&2
  return 1
}

# Check the tools before the long build.
if [[ $compiler == gcc ]]; then
  command -v gcovr >/dev/null || {
    echo "gcovr not found: install it (pip install gcovr, or apt install gcovr) and rerun" >&2
    exit 1
  }
else
  profData=$(llvmTool llvm-profdata)
  covTool=$(llvmTool llvm-cov)
fi

cd "$root"
cmake --preset "$preset"
cmake --build --preset "$preset"

# Start from zero: gcov counters and profiles from earlier runs would be added to this run.
find "$build" -name '*.gcda' -delete
rm -rf "$out"
mkdir -p "$out"
ctest --preset "$preset"

if [[ $compiler == gcc ]]; then
  gcovr --root "$root" --object-directory "$build" \
    --exclude 'tests/.*' --exclude 'benchmarks/.*' --exclude 'thirdparty/.*' --exclude '.*/build/.*' \
    --html-details "$out/index.html" --print-summary | tee "$out/summary.txt"
  echo "HTML report: $out/index.html"
else
  testBin="$build/tests/orb_slam2_tests"
  ignore='-ignore-filename-regex=(/tests/|/benchmarks/|/thirdparty/|vcpkg_installed/|^/usr/)'
  "$profData" merge -sparse "$out"/*.profraw -o "$out/coverage.profdata"
  "$covTool" report "$testBin" -instr-profile="$out/coverage.profdata" "$ignore" | tee "$out/summary.txt"
  "$covTool" show "$testBin" -instr-profile="$out/coverage.profdata" "$ignore" \
    -format=html -output-dir="$out/html"
  echo "HTML report: $out/html/index.html"
fi
