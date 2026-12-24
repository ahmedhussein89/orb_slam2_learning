# Evaluation scripts

Trajectory evaluation for EuRoC sequences. Standard library only, except `evo_ape`.

| File | Purpose |
|------|---------|
| `cam0_to_body.py` | Converts a TUM estimate in the cam0 frame to the IMU body frame using `T_BS` from `cam0/sensor.yaml`. |
| `gt_to_tum.py` | Converts EuRoC `state_groundtruth_estimate0/data.csv` to TUM (seconds, x y z w). |
| `ate.py` | Dependency-free ATE: cam0 -> body conversion, time association, SE(3) Horn alignment, prints RMSE / mean / median / max and path lengths. For machines without evo or numpy. |
| `eval_ape.sh` | Runs both conversions, then `evo_ape ... -a`. |

## Usage

```bash
tools/eval/eval_ape.sh <seq dir> <estimate_cam0.tum> [out dir]
tools/eval/eval_ape.sh --plot <seq dir> <estimate_cam0.tum> [out dir]
```

`<seq dir>` is the ASL sequence directory that contains `mav0/` (for example `.../MH_01_easy`). The script writes `gt.tum`, `est_body.tum` and `ape.zip` to the out dir, which defaults to the directory of the estimate.

Individual steps:

```bash
python3 tools/eval/gt_to_tum.py <seq>/mav0/state_groundtruth_estimate0/data.csv gt.tum
python3 tools/eval/cam0_to_body.py <seq>/mav0/cam0/sensor.yaml est_cam0.tum est_body.tum
python3 tools/eval/cam0_to_body.py --self-test
```

Quick ATE without evo (pure Python, no numpy):

```bash
python3 tools/eval/ate.py <estimate_cam0.tum> <seq>/mav0/state_groundtruth_estimate0/data.csv <seq>/mav0/cam0/sensor.yaml
python3 tools/eval/ate.py --self-test
```

It applies the same conversion and an SE(3) alignment without scale, like `evo_ape -a`; the numbers should agree with evo to the printed digits (evo associates with `--t_max_diff 0.01` by default, `ate.py` uses 20 ms: set `--max-dt 0.01` to match).

Alternative for the ground truth, if evo is installed: `evo_traj euroc data.csv --save_as_tum`.

## Median ATE table

```bash
python3 tools/eval/run_ate_table.py --runs 5 --extra-args "--local-mapping --vocab ORBvoc.bin --loop-closing"   # all sequences in --data
python3 tools/eval/run_ate_table.py --sequences V1_01 V1_02 --dry-run                        # print commands only
```

Runs `stereo_euroc` N times per sequence (defaults: `--exe ../build/gcc-release/src/app/stereo_euroc`, `--data /home/wow2006/source/orb_slam2/data/euroc`, `--out ../build/ate_runs`), computes ATE with `ate.py` and prints a markdown table: per-run RMSE, median, fail count, paper value (Table II, override with `--paper V1_01=0.04`) and the ratio. A run with no trajectory is `fail` and left out of the median.

## Nightly regression

```bash
EUROC_DIR=<dir with EuRoC.yaml, V1_01_easy, V2_01_easy> tools/eval/nightly_regression.sh
```

One deterministic run of V1_01 and V2_01 with `--local-mapping` through `run_ate_table.py --limit`; exit code 1 if an ATE is above its limit. Without the data it prints `SKIPPED` and exits 0 (nothing is downloaded). `.github/workflows/nightly.yml` runs it every night.

## The frame gotcha

- Ground truth is in the IMU body frame (Vicon world).
- The estimate is the camera pose, cam0 frame (world <- cam0).

Comparing them directly gives a wrong ATE. Convert first:

    T_W_B = T_W_C * inv(T_BS)

`T_BS` maps cam0 coordinates to body coordinates (`p_B = T_BS p_C`). The derivation is in the docstring of `cam0_to_body.py`.

The SLAM world is the first cam0 frame, and the Vicon world is a different rigid frame. `evo_ape -a` removes that offset with SE(3) alignment. Stereo has metric scale, so the wrapper does not use `-s`.

Timestamps: EuRoC ground truth is in nanoseconds, the TUM files are in seconds. The converter handles the conversion without losing precision.

## Installing evo

```bash
pip install evo
```

`eval_ape.sh` checks for `evo_ape` first and exits with this hint if it is missing. Plots need a display (`--plot`).

## Self-test

`cam0_to_body.py --self-test` checks:

- an identity `T_BS` leaves the trajectory unchanged;
- a known `T_BS` (Rz(90°), t = (0.1, 0, 0)) gives the analytic body pose;
- a round trip (body poses to cam poses to body poses) recovers the original;
- quaternion/matrix conversions and the `T_BS` parser (ASL and OpenCV `%YAML` styles).
