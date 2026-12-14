#!/usr/bin/env python3
"""Absolute trajectory error (ATE) of a cam0 TUM estimate against EuRoC ground truth. Standard library only.

Usage:
  ate.py [--max-dt SECONDS] <est_cam0.tum> <state_groundtruth_estimate0/data.csv> <cam0/sensor.yaml>
  ate.py --self-test

Steps (the same as `eval_ape.sh`, in one dependency-free script, handy when evo or numpy are not installed):
  1. Convert the estimate from the cam0 frame to the IMU body frame, T_W_B = T_W_C * T_BS^-1 (the ground truth is the
     pose of the body; see cam0_to_body.py for the derivation).
  2. Associate every estimated pose with the nearest ground-truth sample in time (default: at most 20 ms apart).
  3. Align the estimate to the ground truth with a rigid SE(3) transform (Horn's closed form, no scale: stereo has
     metric scale), and report RMSE, mean, median and max of the position error [m]. Also the path lengths.

Only positions enter the error, so the orientation of the ground truth is not read.
Timestamps: ground truth is in nanoseconds, the TUM estimate in seconds; they are compared as integers (ns).
"""

import argparse
import bisect
import math
import os
import sys

sys.dont_write_bytecode = True  # do not leave a __pycache__ next to the scripts
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam0_to_body  # noqa: E402  (needs the path set above, so that it also works with `python3 -I`)

# ------------------------------------------------------------------------------------------------ file readers


def parse_seconds_as_ns(text):
    """'1403636579.763555' -> integer nanoseconds, exactly (no float rounding)."""
    whole, _, frac = text.partition(".")
    return int(whole) * 10**9 + int((frac + "000000000")[:9])


def read_estimate_positions(path, t_bs):
    """Read a TUM file of cam0 poses; return ([timestamp_ns], [body position (x, y, z)])."""
    stamps, positions = [], []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 8:
                raise ValueError(f"{path}: expected 8 TUM fields, got {len(fields)}: {line!r}")
            t_w_c = cam0_to_body.pose_to_mat(*[float(v) for v in fields[1:]])
            t_w_b = cam0_to_body.cam0_to_body_pose(t_w_c, t_bs)
            stamps.append(parse_seconds_as_ns(fields[0]))
            positions.append((t_w_b[0][3], t_w_b[1][3], t_w_b[2][3]))
    return stamps, positions


def read_groundtruth_positions(path):
    """Read EuRoC state_groundtruth_estimate0/data.csv; return ([timestamp_ns], [position (x, y, z)])."""
    stamps, positions = [], []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            if raw.startswith("#") or not raw.strip():
                continue
            fields = raw.strip().split(",")
            stamps.append(int(fields[0]))
            positions.append(tuple(float(v) for v in fields[1:4]))
    return stamps, positions


def associate(est_stamps, gt_stamps, max_dt_ns):
    """Pairs (estimate index, ground-truth index) with the nearest ground-truth sample within `max_dt_ns`."""
    pairs = []
    for i, stamp in enumerate(est_stamps):
        k = bisect.bisect_left(gt_stamps, stamp)
        candidates = [j for j in (k - 1, k) if 0 <= j < len(gt_stamps)]
        if not candidates:
            continue
        best = min(candidates, key=lambda j: abs(gt_stamps[j] - stamp))
        if abs(gt_stamps[best] - stamp) <= max_dt_ns:
            pairs.append((i, best))
    return pairs


# ------------------------------------------------------------------------------------------- Horn alignment


def mean_point(points):
    n = len(points)
    return [sum(p[k] for p in points) / n for k in range(3)]


def rotation_from_quaternion(w, x, y, z):
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def symmetric_eigenvector_max(matrix, sweeps=100):
    """Eigenvector of the largest eigenvalue of a symmetric matrix (cyclic Jacobi rotations)."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        if sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j) < 1e-24:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):  # a <- a * J
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):  # a <- J^T * a
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(n):  # v <- v * J
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    best = max(range(n), key=lambda i: a[i][i])
    return [v[k][best] for k in range(n)]


def align_se3(source, target):
    """Rigid transform (R, t) with target ~ R * source + t that minimises the squared error (Horn 1987).

    The rotation is the quaternion that is the dominant eigenvector of a 4x4 matrix built from the cross-covariance of
    the two centred point sets.
    """
    ms, mt = mean_point(source), mean_point(target)
    s = [[sum((p[a] - ms[a]) * (q[b] - mt[b]) for p, q in zip(source, target)) for b in range(3)] for a in range(3)]
    sxx, sxy, sxz = s[0]
    syx, syy, syz = s[1]
    szx, szy, szz = s[2]
    n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    w, x, y, z = symmetric_eigenvector_max(n)
    r = rotation_from_quaternion(w, x, y, z)
    rm = [sum(r[i][k] * ms[k] for k in range(3)) for i in range(3)]
    return r, [mt[i] - rm[i] for i in range(3)]


def apply_transform(r, t, points):
    return [tuple(sum(r[i][k] * p[k] for k in range(3)) + t[i] for i in range(3)) for p in points]


# --------------------------------------------------------------------------------------------------- errors


def path_length(points):
    return sum(math.dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def ate(est_positions, gt_positions):
    """Align `est_positions` to `gt_positions` (SE3, no scale); return the list of position errors [m]."""
    r, t = align_se3(est_positions, gt_positions)
    aligned = apply_transform(r, t, est_positions)
    return [math.dist(a, g) for a, g in zip(aligned, gt_positions)]


def summarize(errors):
    n = len(errors)
    ordered = sorted(errors)
    median = ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
    return {
        "rmse": math.sqrt(sum(e * e for e in errors) / n),
        "mean": sum(errors) / n,
        "median": median,
        "max": ordered[-1],
    }


# ----------------------------------------------------------------------------------------------- self-test


def self_test():
    """A trajectory moved by a known rigid transform must align back with ~0 error; noise must show up as RMSE."""
    gt = [(math.cos(0.1 * i) * 2.0, math.sin(0.1 * i) * 1.5, 0.05 * i) for i in range(200)]
    r = rotation_from_quaternion(0.8, 0.3, -0.4, 0.2)
    moved = apply_transform(r, [1.0, -2.0, 0.5], gt)  # estimate = gt in another frame
    errors = ate(moved, gt)
    assert max(errors) < 1e-9, f"exact alignment failed: max error {max(errors)}"

    # A constant 0.1 m bump on every other sample cannot be absorbed by a rigid transform.
    bumped = [(p[0], p[1], p[2] + (0.1 if i % 2 else 0.0)) for i, p in enumerate(moved)]
    stats = summarize(ate(bumped, gt))
    assert 0.03 < stats["rmse"] < 0.06, stats
    assert stats["max"] >= stats["median"] > 0.0, stats

    assert parse_seconds_as_ns("1403636579.763555584") == 1403636579763555584
    assert parse_seconds_as_ns("12.5") == 12500000000
    pairs = associate([100, 205, 900], [0, 100, 200, 300], 10)
    assert pairs == [(0, 1), (1, 2)], pairs
    print("ate.py self-test passed")


# -------------------------------------------------------------------------------------------------- main


def main(argv):
    parser = argparse.ArgumentParser(description="ATE of a cam0 TUM estimate against EuRoC ground truth.")
    parser.add_argument("estimate", nargs="?", help="TUM file with cam0 poses (T_W_C), seconds")
    parser.add_argument("groundtruth", nargs="?", help="EuRoC state_groundtruth_estimate0/data.csv")
    parser.add_argument("sensor_yaml", nargs="?", help="EuRoC cam0/sensor.yaml (for T_BS)")
    parser.add_argument("--max-dt", type=float, default=0.02, help="largest time difference of a pair [s] (default 0.02)")
    parser.add_argument("--self-test", action="store_true", help="run the built-in checks and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if not (args.estimate and args.groundtruth and args.sensor_yaml):
        parser.error("estimate, groundtruth and sensor_yaml are required")

    with open(args.sensor_yaml, encoding="utf-8") as f:
        t_bs = cam0_to_body.parse_t_bs(f.read())
    est_stamps, est_positions = read_estimate_positions(args.estimate, t_bs)
    gt_stamps, gt_positions = read_groundtruth_positions(args.groundtruth)

    pairs = associate(est_stamps, gt_stamps, round(args.max_dt * 1e9))
    if len(pairs) < 3:
        print(f"error: only {len(pairs)} poses could be associated with the ground truth", file=sys.stderr)
        return 1
    est = [est_positions[i] for i, _ in pairs]
    gt = [gt_positions[j] for _, j in pairs]

    stats = summarize(ate(est, gt))
    print(f"estimated poses {len(est_stamps)}, associated {len(pairs)}")
    print(
        f"ATE RMSE {stats['rmse']:.4f} m  mean {stats['mean']:.4f}  median {stats['median']:.4f}  max {stats['max']:.4f}"
    )
    print(f"path length: estimate {path_length(est):.2f} m, ground truth {path_length(gt):.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
