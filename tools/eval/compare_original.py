#!/usr/bin/env python3
"""Compare our stereo_euroc against a separately built ORIGINAL ORB-SLAM2 on one EuRoC sequence. Standard library only.

The original is GPLv3: build it OUTSIDE this repo (see docs/compare_original.md). This script only runs it and reads
its outputs; it does not contain or copy any of its code.

Usage:
  compare_original.py --ours <path/to/stereo_euroc> --settings <EuRoC.yaml> --sequence <seq dir with mav0/>
      --orig-exe <original stereo_euroc example> --orig-voc <ORBvoc.txt> --orig-settings <original EuRoC.yaml>
      --orig-times <V101.txt> --out <work dir> [--runs 3]

The original example is expected to be patched (in your external copy) to print `FINAL_MAP KFs=<n> MPs=<n>`, to write
CameraTrajectory.txt (TUM, seconds) and track_times.txt (seconds per frame) into its working directory, and to run
without a viewer. Ours is run with `--track` and with `--track --local-mapping`.

Output: a table with ATE RMSE (tools/eval/ate.py: cam0 -> body via T_BS, SE3 alignment, no scale), keyframes, map points
and ms per frame (original: whole TrackStereo call; ours: buildFrame + tracking). Median over runs for the original.
"""

import argparse
import os
import re
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ATE = os.path.join(HERE, "ate.py")


def ate_rmse(est, seq):
    gt = os.path.join(seq, "mav0", "state_groundtruth_estimate0", "data.csv")
    sensor = os.path.join(seq, "mav0", "cam0", "sensor.yaml")
    out = subprocess.run([sys.executable, "-I", ATE, est, gt, sensor], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"ATE RMSE ([0-9.]+) m", out).group(1))


def run_original(args, runDir):
    os.makedirs(runDir, exist_ok=True)
    d = os.path.join(args.sequence, "mav0")
    cmd = [args.orig_exe, args.orig_voc, args.orig_settings, os.path.join(d, "cam0", "data"),
           os.path.join(d, "cam1", "data"), args.orig_times]
    log = subprocess.run(cmd, cwd=runDir, capture_output=True, text=True).stdout
    m = re.search(r"FINAL_MAP KFs=(\d+) MPs=(\d+)", log)
    times = [float(x) for x in open(os.path.join(runDir, "track_times.txt")).read().split()]
    return (ate_rmse(os.path.join(runDir, "CameraTrajectory.txt"), args.sequence), int(m.group(1)), int(m.group(2)),
            1000.0 * statistics.fmean(times))


def run_ours(args, runDir, extra):
    os.makedirs(runDir, exist_ok=True)
    traj = os.path.join(runDir, "traj.tum")
    cmd = [args.ours, "-s", args.settings, "-d", args.sequence, "--track", "--trajectory", traj, "--session", os.path.join(runDir, "session.txt")] + extra
    log = subprocess.run(cmd, capture_output=True, text=True)
    text = log.stdout + log.stderr
    m = re.search(r"final map: (\d+) keyframes, (\d+) map points", text)
    t = re.search(r"([0-9.]+) ms buildFrame, ([0-9.]+) ms tracking", text)
    return (ate_rmse(traj, args.sequence), int(m.group(1)), int(m.group(2)), float(t.group(1)) + float(t.group(2)))


def main():
    p = argparse.ArgumentParser()
    for name in ("ours", "settings", "sequence", "orig-exe", "orig-voc", "orig-settings", "orig-times", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()

    rows = []
    res = [run_original(args, os.path.join(args.out, "orig", f"r{i}")) for i in range(args.runs)]
    rows.append((f"original (median of {args.runs})",) + tuple(statistics.median(c) for c in zip(*res)))
    rows.append(("ours --track",) + run_ours(args, os.path.join(args.out, "ours_default"), []))
    rows.append(("ours --track --local-mapping",) + run_ours(args, os.path.join(args.out, "ours_lm"), ["--local-mapping"]))

    print(f"{'':36s} {'ATE [m]':>8s} {'KFs':>6s} {'points':>7s} {'ms/frame':>9s}")
    for n, a, k, mp, ms in rows:
        print(f"{n:36s} {a:8.4f} {k:6.0f} {mp:7.0f} {ms:9.1f}")


if __name__ == "__main__":
    main()
