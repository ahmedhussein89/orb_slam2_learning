#!/usr/bin/env python3
"""Convert a TUM trajectory estimated in the EuRoC cam0 frame to the IMU body frame.

Usage:
  cam0_to_body.py <cam0/sensor.yaml> <est_cam0.tum> <out_body.tum>
  cam0_to_body.py --self-test

Input : TUM lines "timestamp_s tx ty tz qx qy qz qw", the camera pose in the SLAM
        world (world <- cam0), as written by the estimator.
Output: the same format, the IMU body pose in the same world (world <- body).

Derivation
----------
EuRoC's T_BS (cam0/sensor.yaml) maps cam0 coordinates to body coordinates:
    p_B = T_BS * p_C
Let T_W_C be the estimated camera pose (p_W = T_W_C * p_C) and T_W_B the body pose
we want (p_W = T_W_B * p_B). Substituting p_B = T_BS * p_C:
    T_W_C * p_C = T_W_B * T_BS * p_C     for every p_C
hence
    T_W_B = T_W_C * T_BS^-1
(the translation of T_BS^-1 is -R^T t, not t: do not drop the inverse).

The SLAM world is the first cam0 frame. The ground truth is in the Vicon world,
so the two frames differ by a rigid transform; evo_ape -a (SE3 alignment, no
scale) removes it. Stereo has metric scale, so do not use -s.

Only the standard library is used. The T_BS parser accepts both the ASL style
("T_BS:" followed by "data: [..16 numbers..]") and the OpenCV %YAML:1.0 style
("T_BS: !!opencv-matrix" with rows/cols/dt/data).
"""

import math
import re
import sys

# ---------------------------------------------------------------- T_BS parsing

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_t_bs(text):
    """Return T_BS as a 4x4 nested list (row-major) from the sensor.yaml text."""
    head = re.search(r"T_BS\s*:", text)
    if head is None:
        raise ValueError("no 'T_BS' key found")
    data = re.search(r"data\s*:\s*\[([^\]]*)\]", text[head.end():])
    if data is None:
        raise ValueError("no 'data: [...]' list after 'T_BS'")
    nums = [float(v) for v in _NUM.findall(data.group(1))]
    if len(nums) != 16:
        raise ValueError(f"T_BS needs 16 numbers, found {len(nums)}")
    t = [nums[0:4], nums[4:8], nums[8:12], nums[12:16]]
    check_rigid(t)
    return t


def check_rigid(t):
    """Reject a T_BS that is not a proper rigid transform (catches parse mistakes)."""
    r = [row[:3] for row in t[:3]]
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            want = 1.0 if i == j else 0.0
            if abs(dot - want) > 1e-6:
                raise ValueError("T_BS rotation block is not orthonormal")
    if abs(det3(r) - 1.0) > 1e-6:
        raise ValueError("T_BS rotation block has determinant != 1")
    if [round(v, 12) for v in t[3]] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError("T_BS last row is not [0 0 0 1]")


# ------------------------------------------------------------- small math core


def det3(r):
    return (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def rigid_inverse(t):
    """Inverse of a rigid 4x4 transform: [R t; 0 1]^-1 = [R^T -R^T t; 0 1]."""
    rt = [[t[j][i] for j in range(3)] for i in range(3)]
    p = [-sum(rt[i][k] * t[k][3] for k in range(3)) for i in range(3)]
    return [rt[0] + [p[0]], rt[1] + [p[1]], rt[2] + [p[2]], [0.0, 0.0, 0.0, 1.0]]


def quat_to_mat(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat_to_quat(r):
    """Rotation matrix -> (qx, qy, qz, qw), Shepperd's method, w >= 0."""
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (r[2][1] - r[1][2]) / s
        y = (r[0][2] - r[2][0]) / s
        z = (r[1][0] - r[0][1]) / s
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
        w = (r[2][1] - r[1][2]) / s
        x = 0.25 * s
        y = (r[0][1] + r[1][0]) / s
        z = (r[0][2] + r[2][0]) / s
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
        w = (r[0][2] - r[2][0]) / s
        x = (r[0][1] + r[1][0]) / s
        y = 0.25 * s
        z = (r[1][2] + r[2][1]) / s
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
        w = (r[1][0] - r[0][1]) / s
        x = (r[0][2] + r[2][0]) / s
        y = (r[1][2] + r[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    return x, y, z, w


def pose_to_mat(tx, ty, tz, qx, qy, qz, qw):
    r = quat_to_mat(qx, qy, qz, qw)
    return [r[0] + [tx], r[1] + [ty], r[2] + [tz], [0.0, 0.0, 0.0, 1.0]]


# ----------------------------------------------------------------- conversion


def cam0_to_body_pose(t_w_c, t_bs):
    """T_W_B = T_W_C * T_BS^-1 (see module docstring)."""
    return mat_mul(t_w_c, rigid_inverse(t_bs))


def convert_lines(lines, t_bs):
    """Yield converted TUM lines from an iterable of input lines."""
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError(f"expected 8 TUM fields, got {len(fields)}: {line!r}")
        stamp = fields[0]
        vals = [float(v) for v in fields[1:]]
        t = cam0_to_body_pose(pose_to_mat(*vals), t_bs)
        qx, qy, qz, qw = mat_to_quat([row[:3] for row in t[:3]])
        yield (
            f"{stamp} {t[0][3]:.9f} {t[1][3]:.9f} {t[2][3]:.9f} "
            f"{qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}"
        )


# ------------------------------------------------------------------ self-test


def _near(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def _axis_angle(axis, angle):
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / n, ay / n, az / n
    h = angle / 2
    s = math.sin(h)
    return (ax * s, ay * s, az * s, math.cos(h))


def self_test():
    # 1) Identity T_BS: output equals input.
    ident = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    sample = ["1.0 0.5 -0.2 1.0 0.0 0.0 0.0 1.0", "2.0 1.0 2.0 3.0 0.0 0.0 0.7071067811865476 0.7071067811865476"]
    out = list(convert_lines(sample, ident))
    for src, dst in zip(sample, out):
        a = [float(v) for v in src.split()]
        b = [float(v) for v in dst.split()]
        assert a[0] == b[0] and _near(a[1:], b[1:], 1e-9), (src, dst)

    # 2) Known T_BS: R = Rz(90 deg), t = (0.1, 0, 0). Camera at the world origin
    #    (identity pose). Then T_W_B = T_BS^-1, so body position is -R^T t = (0, 0.1, 0)
    #    and body rotation is R^T = Rz(-90 deg), quaternion (0, 0, -sin45, cos45).
    rz90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    t_bs = [rz90[0] + [0.1], rz90[1] + [0.0], rz90[2] + [0.0], [0.0, 0.0, 0.0, 1.0]]
    out = list(convert_lines(["0.0 0 0 0 0 0 0 1"], t_bs))[0].split()
    got = [float(v) for v in out[1:]]
    s45 = math.sqrt(0.5)
    assert _near(got, [0.0, 0.1, 0.0, 0.0, 0.0, -s45, s45], 1e-8), got

    # 3) Round trip: build cam poses from known body poses, C = B * T_BS, then the
    #    converter must recover B. Also check the naive (wrong) answer C differs.
    bodies = [
        ((1.0, -2.0, 0.5), _axis_angle((0.3, -1.0, 0.2), 0.7)),
        ((-0.4, 0.9, 2.0), _axis_angle((1.0, 1.0, 0.0), -1.3)),
        ((0.0, 0.0, 0.0), _axis_angle((0.0, 0.0, 1.0), 2.9)),
    ]
    t_bs = pose_to_mat(0.05, -0.02, 0.1, *_axis_angle((0.2, 0.4, 1.0), 0.6))
    cam_lines, body_expected = [], []
    for i, (p, q) in enumerate(bodies):
        t_w_b = pose_to_mat(*p, *q)
        t_w_c = mat_mul(t_w_b, t_bs)
        r = [row[:3] for row in t_w_c[:3]]
        qc = mat_to_quat(r)
        cam_lines.append(f"{float(i)} {t_w_c[0][3]} {t_w_c[1][3]} {t_w_c[2][3]} {qc[0]} {qc[1]} {qc[2]} {qc[3]}")
        body_expected.append((p, q))
    got_lines = list(convert_lines(cam_lines, t_bs))
    for line, (p, q) in zip(got_lines, body_expected):
        v = [float(x) for x in line.split()[1:]]
        qg = v[3:]
        # Quaternions q and -q are the same rotation: compare rotation matrices.
        rg = quat_to_mat(*qg)
        rw = quat_to_mat(*q)
        for i in range(3):
            for j in range(3):
                assert abs(rg[i][j] - rw[i][j]) < 1e-8, (line, q)
        assert _near(v[:3], p, 1e-8), (line, p)
    # Naive answer (using the camera pose as the body pose) must differ here.
    naive = [float(x) for x in cam_lines[0].split()[1:4]]
    assert not _near(naive, bodies[0][0], 1e-3), "test is not sensitive to T_BS"

    # 4) Quaternion <-> matrix round trip on a range of rotations.
    for axis, ang in [((1, 0, 0), 3.0), ((0, 1, 0), -2.5), ((0, 0, 1), 0.1), ((1, 2, 3), 3.1)]:
        q = _axis_angle(axis, ang)
        r = quat_to_mat(*q)
        q2 = mat_to_quat(r)
        assert _near(quat_to_mat(*q2)[0] + quat_to_mat(*q2)[1] + quat_to_mat(*q2)[2],
                     r[0] + r[1] + r[2], 1e-9)

    # 5) T_BS parsing: ASL style and OpenCV %YAML style, both must give the same matrix.
    asl = "T_BS:\n  cols: 4\n  rows: 4\n  data: [0.0, -1.0, 0.0, 0.1,\n    1.0, 0.0, 0.0, 0.0,\n    0.0, 0.0, 1.0, 0.0,\n    0.0, 0.0, 0.0, 1.0]\n"
    opencv = "%YAML:1.0\nT_BS: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n   data: [ 0., -1., 0., 1.0e-1,\n      1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1. ]\n"
    assert parse_t_bs(asl) == parse_t_bs(opencv) == rz90_to_t(rz90, 0.1)
    try:
        parse_t_bs("T_BS:\n data: [1, 2, 3]\n")
    except ValueError:
        pass
    else:
        raise AssertionError("short T_BS was accepted")

    print("self-test passed")


def rz90_to_t(r, tx):
    return [r[0] + [tx], r[1] + [0.0], r[2] + [0.0], [0.0, 0.0, 0.0, 1.0]]


# ----------------------------------------------------------------------- main


def main(argv):
    if argv == ["--self-test"]:
        self_test()
        return 0
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    sensor_yaml, est_path, out_path = argv
    with open(sensor_yaml, encoding="utf-8") as f:
        t_bs = parse_t_bs(f.read())
    with open(est_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        n = 0
        for line in convert_lines(fin, t_bs):
            fout.write(line + "\n")
            n += 1
    print(f"wrote {n} poses to {out_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        sys.exit(1)
