#!/usr/bin/env python3
"""Convert EuRoC ground truth to TUM format (body frame, Vicon world).

Usage: gt_to_tum.py <state_groundtruth_estimate0/data.csv> <gt.tum>

EuRoC columns (found by name, so column order changes are tolerated):
  #timestamp [ns], p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m],
  q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z [], ...
The quaternion is w x y z in EuRoC and x y z w in TUM. The timestamp is split as
integer arithmetic so no precision is lost (ns -> "s.nnnnnnnnn").

Alternative with evo:  evo_traj euroc data.csv --save_as_tum
"""

import sys


def find_col(names, prefix):
    matches = [i for i, n in enumerate(names) if n.split(" [")[0].strip() == prefix]
    if len(matches) != 1:
        raise ValueError(f"expected one column named {prefix!r}, found {len(matches)}")
    return matches[0]


def convert(in_path, out_path):
    with open(in_path, encoding="utf-8") as fin:
        header = None
        for line in fin:
            if line.startswith("#"):
                header = line[1:].strip().split(",")
                break
        if header is None:
            raise ValueError("no '#timestamp' header line found")
        names = [h.strip() for h in header]
        ts_i = find_col(names, "timestamp")
        px, py, pz = (find_col(names, f"p_RS_R_{a}") for a in "xyz")
        qw, qx, qy, qz = (find_col(names, f"q_RS_{a}") for a in "wxyz")
        need = max(ts_i, px, py, pz, qw, qx, qy, qz) + 1
        n = 0
        with open(out_path, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                f = line.split(",")
                if len(f) < need:
                    raise ValueError(f"short row: {line!r}")
                ns = int(f[ts_i])
                sec, frac = divmod(ns, 10**9)
                fout.write(
                    f"{sec}.{frac:09d} {float(f[px]):.9f} {float(f[py]):.9f} {float(f[pz]):.9f} "
                    f"{float(f[qx]):.9f} {float(f[qy]):.9f} {float(f[qz]):.9f} {float(f[qw]):.9f}\n"
                )
                n += 1
    return n


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    n = convert(argv[0], argv[1])
    print(f"wrote {n} poses to {argv[1]}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        sys.exit(1)
