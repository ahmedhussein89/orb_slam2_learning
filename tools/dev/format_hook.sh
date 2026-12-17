#!/usr/bin/env bash
# PostToolUse hook (Edit|Write): run clang-format -i on an edited C++ file inside the repo.
# Reads the hook JSON from stdin. Silent, and always exits 0 so it never blocks the agent.
set -uo pipefail

input=$(cat)

if command -v jq >/dev/null 2>&1; then
  file=$(printf '%s' "$input" | jq -r '.tool_input.file_path // empty' 2>/dev/null)
else
  file=$(printf '%s' "$input" | python3 -I -c \
    'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))' 2>/dev/null)
fi
[ -n "${file:-}" ] || exit 0

case "$file" in
  *.cpp | *.hpp | *.h | *.cc) ;;
  *) exit 0 ;;
esac
[ -f "$file" ] || exit 0

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) || exit 0
real=$(realpath -e -- "$file" 2>/dev/null) || exit 0
case "$real" in
  "$root"/thirdparty/* | "$root"/external/* | "$root"/.claude/*) exit 0 ;;
  "$root"/*) ;;
  *) exit 0 ;;
esac

command -v clang-format >/dev/null 2>&1 || exit 0
(cd "$root" && clang-format -i -- "$real") >/dev/null 2>&1
exit 0
