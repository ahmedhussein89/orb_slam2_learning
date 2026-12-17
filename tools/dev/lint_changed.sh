#!/usr/bin/env bash
# clang-format and clang-tidy on the C++ files changed since a base ref (plus untracked ones), not the whole tree.
# Usage: tools/dev/lint_changed.sh [base-ref, default HEAD] [--fix-format]
#   --fix-format  run clang-format -i on those files first, then lint as usual.
# Output: "file:line: [check] message", deduplicated, at most 60 lines, then counts. Full list: <db dir>/last_lint.log.
# Exit: 0 clean, 1 findings, 2 setup problem.
#
# clang-tidy reads the compile database of a clang-* build dir (clang-debug first, then clang-release, then any other
# clang-*). A gcc database carries flags clang does not know (-fconcepts-diagnostics-depth, -fmodules-ts ...) and makes
# clang-tidy report bogus compile errors, so the database must come from a clang build even if you build with gcc.
# Headers are not in the database: each changed header is checked through its sibling .cpp, or else through up to
# three .cpp files that include it. Only findings inside the changed files are reported.
set -uo pipefail

maxLines=60
base=HEAD
fixFormat=0
for arg in "$@"; do
  case $arg in
    --fix-format) fixFormat=1 ;;
    -*) echo "usage: $0 [base-ref] [--fix-format]" >&2; exit 2 ;;
    *) base=$arg ;;
  esac
done

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root" || exit 2
git rev-parse --verify -q "$base^{commit}" >/dev/null || { echo "bad base ref: $base" >&2; exit 2; }

# Changed files: tracked changes against the base (deleted ones dropped) plus untracked, not ignored files.
mapfile -d '' -t files < <(
  {
    git diff -z --name-only --diff-filter=d "$base" -- src tests benchmarks apps tools
    git ls-files -z --others --exclude-standard -- src tests benchmarks apps tools
  } | grep -zE '\.(cpp|hpp|h|cc)$' | grep -zvE '^(thirdparty|external|\.claude)/' | sort -zu
)
if ((${#files[@]} == 0)); then
  echo "lint OK: no changed C++ files against $base"
  exit 0
fi

if ((fixFormat)); then
  clang-format -i "${files[@]}" && echo "clang-format -i applied to ${#files[@]} files"
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
printf '%s\n' "${files[@]}" >"$work/changed.txt"

# clang-format: "path:line:col: error: code should be clang-formatted" -> "path:line: [format] ..."
clang-format --dry-run --Werror "${files[@]}" 2>&1 |
  sed -nE "s|^$root/||; s|^([^ :]+):([0-9]+):[0-9]+: error: .*-Wclang-format-violations.*$|\\1:\\2: [format] not clang-formatted (--fix-format)|p" \
    >"$work/format.txt"

# Compile database: the clang-* build dir that knows the most changed .cpp files (clang-debug wins ties, then
# clang-release, then the rest alphabetically). The viewer files only exist in a *-viewer build dir.
db=""
best=-1
for cand in "$root/../build/clang-debug" "$root/../build/clang-release" "$root"/../build/clang-*; do
  [[ -f $cand/compile_commands.json ]] || continue
  known=0
  for f in "${files[@]}"; do
    case $f in *.cpp | *.cc) grep -qF "\"file\": \"$root/$f\"" "$cand/compile_commands.json" && ((known++)) ;; esac
  done
  if ((known > best)); then
    best=$known
    db=$(cd "$cand" && pwd)
  fi
done
if [[ -z $db ]]; then
  echo "no clang-* build dir with compile_commands.json; configure one: cmake --preset clang-debug" >&2
  exit 2
fi

# Translation units: changed .cpp/.cc files in the database, plus the .cpp files that stand for changed headers.
: >"$work/tus.txt"
skipped=0
for f in "${files[@]}"; do
  abs="$root/$f"
  case $f in
    *.cpp | *.cc)
      if grep -qF "\"file\": \"$abs\"" "$db/compile_commands.json"; then echo "$abs" >>"$work/tus.txt"; else ((skipped++)); fi
      ;;
    *)
      sib="${abs%.*}.cpp"
      if [[ -f $sib ]] && grep -qF "\"file\": \"$sib\"" "$db/compile_commands.json"; then
        echo "$sib" >>"$work/tus.txt"
      else
        # Include paths are relative to src/src, tests/ or benchmarks/: match the path tail after the first folder.
        tail=${f#*/}
        grep -oE '"file": "[^"]+\.(cpp|cc)"' "$db/compile_commands.json" | sed -E 's/"file": "(.*)"/\1/' |
          xargs -r -d '\n' grep -lF "\"$tail\"" 2>/dev/null | grep -v '/thirdparty/' | head -n 3 >>"$work/tus.txt" || true
      fi
      ;;
  esac
done
sort -u -o "$work/tus.txt" "$work/tus.txt"

jobs=$(nproc 2>/dev/null || echo 4)
if [[ -s $work/tus.txt ]]; then
  export work db
  # shellcheck disable=SC2016  # the command string is expanded by the inner bash, on purpose
  xargs -a "$work/tus.txt" -d '\n' -P "$jobs" -I{} bash -c \
    'clang-tidy -p "$db" --quiet "$1" >"$work/$(echo "$1" | tr / _).out" 2>/dev/null' _ {}
fi

# clang-tidy: "path:line:col: warning: message [check]" -> "path:line: [check] message", only for changed files.
cat "$work"/*.out 2>/dev/null |
  sed -nE "s#^$root/##; s#^([^ :]+):([0-9]+):[0-9]+: (warning|error): (.*) \[([^]]+)\]\$#\\1:\\2: [\\5] \\4#p" |
  awk 'NR == FNR { changed[$0] = 1; next } { split($0, p, ":"); if (p[1] in changed) print }' "$work/changed.txt" - \
    >"$work/tidy.txt"

mkdir -p "$db"
awk '!seen[$0]++' "$work/format.txt" "$work/tidy.txt" >"$db/last_lint.log"
nFormat=$(awk '!seen[$0]++' "$work/format.txt" | wc -l)
nTidy=$(awk '!seen[$0]++' "$work/tidy.txt" | wc -l)
total=$((nFormat + nTidy))
tuCount=$(wc -l <"$work/tus.txt")

if ((total == 0)); then
  echo "lint OK: ${#files[@]} files ($tuCount tidy TUs, skipped $skipped not in $(basename "$db")) against $base"
  exit 0
fi

head -n "$maxLines" "$db/last_lint.log"
((total > maxLines)) && echo "... $((total - maxLines)) more in $db/last_lint.log"
echo "lint FAILED: $nFormat format + $nTidy tidy findings in ${#files[@]} files against $base (db: $(basename "$db"))"
exit 1
