#!/usr/bin/env python3
"""Compare our stereo_euroc against a separately built ORIGINAL ORB-SLAM2 on EuRoC sequences. Standard library only.

The original is GPLv3: build it OUTSIDE this repo (see docs/compare_original.md). This script only runs it and reads
its outputs; it does not contain or copy any of its code.

Usage:
  compare_original.py --ours <path/to/stereo_euroc> --settings <EuRoC.yaml> --data <dir with V1_01_easy/ ...>
      --sequences V1_01 V1_02 ... --ours-vocab <ORBvoc.txt or .bin>
      --orig-exe <original stereo_euroc example> --orig-voc <ORBvoc.txt> --orig-settings <original EuRoC.yaml>
      --orig-times-dir <dir with V101.txt ...> --out <work dir> [--runs 1]

The original example is expected to be patched (in your external copy) to print `FINAL_MAP KFs=<n> MPs=<n>`, to write
CameraTrajectory.txt (TUM, seconds) and track_times.txt (seconds per frame) into its working directory, and to run
without a viewer. Ours is run with `--track --local-mapping --vocab` without and with `--loop-closing`. With loop closing, two ATEs are
reported: the final trajectory (rebuilt from the keyframes) and the online one (`.online.tum`, per-frame poses).
Our ms/frame is buildFrame + tracking (loop closing time not included).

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


def parseOriginal(args, seq, runDir):
    os.makedirs(runDir, exist_ok=True)
    d = os.path.join(args.data, seq, "mav0")
    timesName = "V" + re.match(r"V(\d)_(\d\d)", seq).expand(r"\1\2") + ".txt"
    cmd = [args.orig_exe, args.orig_voc, args.orig_settings, os.path.join(d, "cam0", "data"),
           os.path.join(d, "cam1", "data"), os.path.join(args.orig_times_dir, timesName)]
    log = subprocess.run(cmd, cwd=runDir, capture_output=True, text=True).stdout
    m = re.search(r"FINAL_MAP KFs=(\d+) MPs=(\d+)", log)
    times = [float(x) for x in open(os.path.join(runDir, "track_times.txt")).read().split()]
    return (ate_rmse(os.path.join(runDir, "CameraTrajectory.txt"), os.path.join(args.data, seq)), int(m.group(1)),
            int(m.group(2)), 1000.0 * statistics.fmean(times), len(re.findall(r"Loop detected", log)))


def runOurs(args, seq, runDir, extra):
    os.makedirs(runDir, exist_ok=True)
    traj = os.path.join(runDir, "traj.tum")
    cmd = [args.ours, "-s", args.settings, "-d", os.path.join(args.data, seq), "--track", "--local-mapping", "--vocab",
           args.ours_vocab, "--trajectory", traj, "--session", os.path.join(runDir, "session.txt")] + extra
    log = subprocess.run(cmd, capture_output=True, text=True)
    text = log.stdout + log.stderr
    m = re.search(r"final map: (\d+) keyframes, (\d+) map points", text)
    t = re.search(r"([0-9.]+) ms buildFrame, ([0-9.]+) ms tracking", text)
    loops = re.search(r"loops closed: (\d+)", text)
    online = os.path.join(runDir, "traj.online.tum")
    return (ate_rmse(traj, os.path.join(args.data, seq)), int(m.group(1)), int(m.group(2)),
            float(t.group(1)) + float(t.group(2)), int(loops.group(1)) if loops else 0,
            ate_rmse(online, os.path.join(args.data, seq)) if os.path.exists(online) else float("nan"))


def main():
    p = argparse.ArgumentParser()
    for name in ("ours", "settings", "data", "ours-vocab", "orig-exe", "orig-voc", "orig-settings", "orig-times-dir", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--sequences", nargs="+", required=True, help="e.g. V1_01 V1_02 (matched by prefix in --data)")
    p.add_argument("--runs", type=int, default=1, help="runs of the original per sequence (median); ours is one run")
    args = p.parse_args()
    for k in ("ours", "settings", "data", "ours_vocab", "orig_exe", "orig_voc", "orig_settings", "orig_times_dir", "out"):
        setattr(args, k, os.path.abspath(getattr(args, k)))

    found = sorted(os.listdir(args.data))
    print(f"| sequence | system | ATE [m] | online ATE [m] | KFs | points | loops | ms/frame |")
    print("|---|---|---|---|---|---|---|---|")
    for name in args.sequences:
        seq = next(d for d in found if d == name or d.startswith(name + "_"))
        res = [parseOriginal(args, seq, os.path.join(args.out, seq, "orig", f"r{i}")) for i in range(args.runs)]
        o = tuple(statistics.median(c) for c in zip(*res))
        rows = [(f"original (median of {args.runs})", o[0], float("nan"), o[1], o[2], o[4], o[3])]
        for label, extra, tag in (("ours no loop closing", [], "nolc"), ("ours --loop-closing", ["--loop-closing"], "lc")):
            a, k, mp, ms, loops, online = runOurs(args, seq, os.path.join(args.out, seq, tag), extra)
            rows.append((label, a, online if extra else float("nan"), k, mp, loops, ms))
        for n, a, on, k, mp, loops, ms in rows:
            print(f"| {seq} | {n} | {a:.4f} | {on:.4f} | {k:.0f} | {mp:.0f} | {loops:.0f} | {ms:.1f} |", flush=True)


if __name__ == "__main__":
    main()
