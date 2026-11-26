#!/usr/bin/env bash
# Extract the ASL-format sequences from the EuRoC "vicon_roomN.zip" bundles.
# Usage: tools/prepare_euroc.sh <dir with vicon_room*.zip> <output dir>
# Result: <output dir>/<SEQ>/mav0/{cam0,cam1,imu0,state_groundtruth_estimate0}
# The rosbag files in the bundles are skipped.
set -euo pipefail
src=${1:?usage: $0 <zip dir> <out dir>}
out=${2:?usage: $0 <zip dir> <out dir>}
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for bundle in "$src"/vicon_room*.zip; do
  unzip -q -o "$bundle" '*.zip' -x '__MACOSX/*' -d "$tmp"
  for seqzip in "$tmp"/*/*/*.zip; do
    seq=$(basename "$seqzip" .zip)
    if [[ -d "$out/$seq/mav0" ]]; then echo "skip $seq (exists)"; continue; fi
    echo "extract $seq"
    mkdir -p "$out/$seq"
    unzip -q -o "$seqzip" -x '__MACOSX/*' -d "$out/$seq"
    rm -f "$seqzip"
  done
done
