#!/usr/bin/env bash
# Absolute trajectory error of a cam0-frame estimate against EuRoC ground truth.
# Usage: tools/eval/eval_ape.sh [--plot] <sequence dir> <estimate_cam0.tum> [out dir]
#   <sequence dir>  ASL sequence dir that contains mav0/ (e.g. .../MH_01_easy)
#   <estimate>      TUM file in the cam0 frame (world <- cam0)
#   [out dir]       default: the directory of the estimate
# Writes out/gt.tum, out/est_body.tum and out/ape.zip (evo results).
# evo_ape runs with -a (SE3 alignment, no scale); stereo has metric scale, so no -s.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

plot=0
if [[ ${1:-} == --plot ]]; then
  plot=1
  shift
fi
seq=${1:?usage: $0 [--plot] <sequence dir> <estimate_cam0.tum> [out dir]}
est=${2:?usage: $0 [--plot] <sequence dir> <estimate_cam0.tum> [out dir]}
out=${3:-$(dirname "$est")}

if ! command -v evo_ape >/dev/null 2>&1; then
  echo "error: evo_ape not found. Install evo with: pip install evo" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 not found" >&2
  exit 1
fi

gt_csv="$seq/mav0/state_groundtruth_estimate0/data.csv"
sensor="$seq/mav0/cam0/sensor.yaml"
for f in "$gt_csv" "$sensor" "$est"; do
  [[ -f "$f" ]] || { echo "error: missing file: $f" >&2; exit 1; }
done

mkdir -p "$out"
python3 -I "$here/gt_to_tum.py" "$gt_csv" "$out/gt.tum"
python3 -I "$here/cam0_to_body.py" "$sensor" "$est" "$out/est_body.tum"

args=(tum "$out/gt.tum" "$out/est_body.tum" -a --t_max_diff 0.01 --save_results "$out/ape.zip")
if ((plot)); then
  args+=(--plot)
fi
evo_ape "${args[@]}"
