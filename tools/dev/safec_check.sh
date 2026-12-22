#!/usr/bin/env bash
# Run the Safe C++ checker (safec++ -fsyntax-only) over project sources, one file at a time.
# CMake cannot use safec++ as the build compiler, so we reuse compile_commands.json from a clang preset.
# Usage: tools/dev/safec_check.sh [preset] [path-regex]   (default preset: clang-debug, default regex: /src/)
# Files that include Eigen/Sophus/Ceres/OpenCV (directly or via headers) are skipped.
# Env: SAFEC=<binary> (default safec++). Log: build/<preset>/last_safec.log. Exit: 0 ok, 1 findings, 2 usage/setup.
set -uo pipefail

preset=${1:-clang-debug}
filter=${2:-/src/}
export SAFEC=${SAFEC:-safec++}

root=$(cd "$(dirname "$0")/../.." && pwd)
build="$root/../build/$preset"
if ! command -v "$SAFEC" >/dev/null; then
  echo "$SAFEC not found. Install it (see https://github.com/safe-c-project/safe-c) or set SAFEC=<path>" >&2
  exit 2
fi
if [[ ! -f $build/compile_commands.json ]]; then
  echo "no $build/compile_commands.json. Configure it first: cmake --preset $preset" >&2
  exit 2
fi

exec python3 -I - "$build" "$root" "$filter" <<'PY'
import json, os, re, shlex, subprocess, sys

build, root, flt = sys.argv[1:4]
safec = os.environ["SAFEC"]
db = json.load(open(os.path.join(build, "compile_commands.json")))
log = open(os.path.join(build, "last_safec.log"), "w")
seen, total, failed, errs, skipped = set(), 0, [], [], []
third = re.compile(r"/(eigen3?|sophus|ceres|opencv4?)/", re.I)
for e in db:
    f = e["file"]
    if f in seen or not re.search(flt, f) or not f.endswith((".cpp", ".cc")):
        continue
    seen.add(f)
    args = e.get("arguments") or shlex.split(e["command"])
    keep, skip = [], False
    for a in args[1:]:
        if skip:
            skip = False
        elif a in ("-o", "-MF", "-MT", "-MQ"):
            skip = True
        elif a in ("-c", "-MD", "-MMD") or a == f or a.startswith(("-W", "-fcolor", "-fdiagnostics")):
            continue  # checker has its own diagnostics; our warning set is unrelated
        else:
            keep.append(a)
    # Skip files that (transitively) include Eigen, Sophus, Ceres or OpenCV: the checker rejects them.
    deps = subprocess.run([safec, "-M", *keep, f], cwd=e["directory"], capture_output=True, text=True).stdout
    if third.search(deps):
        skipped.append(os.path.relpath(f, root))
        continue
    total += 1
    r = subprocess.run([safec, "-fsyntax-only", *keep, f], cwd=e["directory"], capture_output=True, text=True)
    log.write(f"== {f}\n{r.stdout}{r.stderr}")
    if r.returncode:
        failed.append(os.path.relpath(f, root))
        errs += [l for l in r.stderr.splitlines() if "error:" in l]
logp = os.path.join(build, "last_safec.log")
if not failed:
    print(f"safec OK: {total} files checked, {len(skipped)} skipped (third-party includes). log: {logp}")
    sys.exit(0)
print(f"safec: {len(failed)} of {total} files failed, {len(skipped)} skipped (third-party includes). log: {logp}")
for l in list(dict.fromkeys(errs))[:40]:
    print(l.replace(root + "/", ""))
sys.exit(1)
PY
