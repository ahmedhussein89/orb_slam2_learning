#!/usr/bin/env bash
# Nightly regression benchmark: runs stereo_euroc on V1_01 and V2_01 (single thread, deterministic) and fails if the ATE
# is above its limit. Wraps run_ate_table.py. Never downloads anything: without the sequences it says so and exits 0.
# Usage: tools/eval/nightly_regression.sh [--check-data | run_ate_table.py options, e.g. --exe PATH]
#   --check-data  only print "available=true" or "available=false" (for $GITHUB_OUTPUT), run nothing.
# Environment: EUROC_DIR = directory with EuRoC.yaml, V1_01_easy/ and V2_01_easy/ (ASL format, tools/prepare_euroc.sh).
# Exit: 0 ok or skipped, 1 regression or failed run.
set -euo pipefail

# Limits [m]: about 1.25 times the ATE of 2026-12 (docs/ROADMAP.md, Phase 9: 0.0367 and 0.0547 with --local-mapping).
limits=(--limit V1_01=0.046 --limit V2_01=0.068)

here=$(cd "$(dirname "$0")" && pwd)
data=${EUROC_DIR:-}

missing=""
if [[ -z $data ]]; then
  missing="EUROC_DIR is not set"
else
  for entry in EuRoC.yaml {V1_01,V2_01}_easy/mav0/{cam0,cam1,state_groundtruth_estimate0}/data.csv; do
    [[ -f $data/$entry ]] || missing="$data/$entry not found"
  done
fi

if [[ ${1:-} == --check-data ]]; then
  [[ -z $missing ]] && echo "available=true" || echo "available=false"
  exit 0
fi
if [[ -n $missing ]]; then
  echo "SKIPPED nightly regression: $missing (the EuRoC sequences are not downloaded; point EUROC_DIR at them)"
  exit 0
fi

python3 "$here/run_ate_table.py" --data "$data" --sequences V1_01 V2_01 --runs 1 --extra-args="--local-mapping" \
  "${limits[@]}" "$@"
