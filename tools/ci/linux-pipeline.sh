#!/usr/bin/env bash
# Runs configure, build and ctest for the Linux release and sanitizer presets,
# one workflow after another. Stops at the first failing workflow.
set -euo pipefail

cd "$(dirname "$0")/../.."

workflows=(gcc-release clang-release linux-asan clang-asan clang-tsan)
failed=()

for wf in "${workflows[@]}"; do
  echo "==> workflow: ${wf}"
  if ! cmake --workflow --preset "${wf}"; then
    failed+=("${wf}")
    break
  fi
done

if ((${#failed[@]})); then
  echo "FAILED: ${failed[*]}" >&2
  exit 1
fi

# clang-tidy runs over the clang-release compile database (configured by the workflow above). Any finding is an error.
# Prefer the unversioned run-clang-tidy, then the versioned ones from newest down to 18, the oldest Clang the project supports.
tidy_runner=""
for candidate in run-clang-tidy run-clang-tidy-{22..18}; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    tidy_runner="${candidate}"
    break
  fi
done
if [[ -z "${tidy_runner}" ]]; then
  echo "FAILED: run-clang-tidy (Clang 18+) not found on PATH" >&2
  exit 1
fi

tidy_build_dir="../build/clang-release"  # binaryDir in CMakePresets.json is ${sourceDir}/../build/${presetName}
echo "==> clang-tidy: ${tidy_runner} -p ${tidy_build_dir}"
if ! "${tidy_runner}" -quiet -warnings-as-errors='*' -p "${tidy_build_dir}"; then
  echo "FAILED: clang-tidy" >&2
  exit 1
fi

echo "All Linux pipeline workflows and clang-tidy passed: ${workflows[*]}"
