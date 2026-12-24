#!/usr/bin/env python3
"""Runs stereo_euroc N times per EuRoC sequence and prints a markdown table of median RMSE ATE.

Usage: tools/eval/run_ate_table.py [--exe E] [--data D] [--sequences V1_01 ...] [--runs 5]
                                   [--extra-args "--local-mapping --loop-closing"] [--out DIR] [--dry-run]
                                   [--limit V1_01=0.045 ...]
A run counts as 'fail' (left out of the median) if the app exits non-zero, does not report its tracked-frame count,
tracks fewer than --min-tracked of the frames, writes no trajectory, or the ATE fails.
With --limit the exit code is 1 if a limited sequence is above its limit, has no good run or was not run.
Paper numbers are the stereo column of ORB-SLAM2 Table II (docs/ROADMAP.md section 6).
"""

import argparse
import os
import re
import shlex
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ATE = os.path.join(HERE, "ate.py")
REPO = os.path.dirname(os.path.dirname(HERE))
BUILD = os.path.join(os.path.dirname(REPO), "build")
PAPER = {"MH_01": 0.035, "MH_02": 0.018, "MH_03": 0.028, "MH_04": 0.119, "MH_05": 0.060, "V1_01": 0.035,
         "V1_02": 0.020, "V1_03": 0.048, "V2_01": 0.037, "V2_02": 0.035}


def findSequenceDirs(data, names):
    found = sorted(d for d in os.listdir(data) if os.path.isdir(os.path.join(data, d, "mav0")))
    if not names:
        return found
    out = []
    for n in names:
        match = [d for d in found if d == n or d.startswith(n + "_")]
        out.append(match[0] if match else n)
    return out


def paperKey(seqDir):
    m = re.match(r"([MV][HV]?\d?_\d\d)", seqDir)
    return m.group(1) if m else seqDir


def ateRmse(est, seq):
    gt = os.path.join(seq, "mav0", "state_groundtruth_estimate0", "data.csv")
    sensor = os.path.join(seq, "mav0", "cam0", "sensor.yaml")
    out = subprocess.run([sys.executable, "-I", ATE, est, gt, sensor], capture_output=True, text=True, check=True).stdout
    return float(re.search(r"ATE RMSE ([0-9.]+) m", out).group(1))


def checkRun(proc, minTracked):
    """Raises ValueError unless the run exited cleanly and tracked enough frames."""
    if proc.returncode != 0:
        raise ValueError(f"exit code {proc.returncode}")
    m = re.search(r"tracked (\d+) of (\d+) frames", proc.stdout + proc.stderr)
    if m is None:
        raise ValueError("no tracked-frame count in the output")
    tracked, total = int(m.group(1)), int(m.group(2))
    if total == 0 or tracked < minTracked * total:
        raise ValueError(f"tracked only {tracked} of {total} frames")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exe", default=os.path.join(BUILD, "gcc-release", "src", "app", "stereo_euroc"))
    p.add_argument("--data", default="/home/wow2006/source/orb_slam2/data/euroc")
    p.add_argument("--settings", default=None, help="default: <data>/EuRoC.yaml")
    p.add_argument("--sequences", nargs="*", default=[], help="e.g. V1_01 V1_02 (default: all in --data)")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--extra-args", default="", help='passed to the app, e.g. "--local-mapping --loop-closing"')
    p.add_argument("--min-tracked", type=float, default=0.9, help="fail a run that tracks a smaller fraction of frames")
    p.add_argument("--out", default=os.path.join(BUILD, "ate_runs"))
    p.add_argument("--paper", action="append", default=[], metavar="SEQ=RMSE", help="override a paper value")
    p.add_argument("--limit", action="append", default=[], metavar="SEQ=RMSE",
                   help="exit 1 if the median of this sequence is above RMSE [m] (or it has none)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = p.parse_args()

    paper = dict(PAPER)
    for kv in args.paper:
        k, v = kv.split("=")
        paper[k] = float(v)
    limits = {k: float(v) for k, v in (kv.split("=") for kv in args.limit)}
    settings = args.settings or os.path.join(args.data, "EuRoC.yaml")
    extra = shlex.split(args.extra_args)

    rows = []
    for name in findSequenceDirs(args.data, args.sequences):
        seq = os.path.join(args.data, name)
        errs, fails = [], 0
        for i in range(args.runs):
            runDir = os.path.join(args.out, name, f"r{i}")
            traj = os.path.join(runDir, "traj.tum")
            cmd = [args.exe, "-s", settings, "-d", seq, "--track", "--trajectory", traj,
                   "--session", os.path.join(runDir, "session.txt")] + extra
            if args.dry_run:
                print(shlex.join(cmd))
                continue
            os.makedirs(runDir, exist_ok=True)
            if os.path.exists(traj):
                os.remove(traj)
            try:
                checkRun(subprocess.run(cmd, capture_output=True, text=True), args.min_tracked)
                errs.append(ateRmse(traj, seq))
            except (OSError, subprocess.CalledProcessError, AttributeError, ValueError) as error:
                print(f"{name} run {i + 1}: fail ({error})", file=sys.stderr)
                errs.append(None)
                fails += 1
        if not args.dry_run:
            rows.append((name, errs, fails))
    if args.dry_run:
        return

    print(f"| Sequence | {' | '.join(f'run {i + 1}' for i in range(args.runs))} | median [m] | fails | paper [m] | ratio |")
    print("|" + "---|" * (args.runs + 5))
    medians = {}
    for name, errs, fails in rows:
        ok = [e for e in errs if e is not None]
        med = statistics.median(ok) if ok else None
        medians[paperKey(name)] = med
        ref = paper.get(paperKey(name))
        cells = ["fail" if e is None else f"{e:.4f}" for e in errs]
        print(f"| {name} | {' | '.join(cells)} | {'fail' if med is None else f'{med:.4f}'} | {fails}/{args.runs} | "
              f"{'-' if ref is None else f'{ref:.3f}'} | {'-' if med is None or ref is None else f'{med / ref:.2f}x'} |")

    over = [k for k, limit in limits.items() if medians.get(k) is None or medians[k] > limit]
    for k in over:
        print(f"{k}: median {medians.get(k)} m, limit {limits[k]} m", file=sys.stderr)
    if over:
        sys.exit(1)


if __name__ == "__main__":
    main()
