# Comparison with the original ORB-SLAM2 (V1_01_easy, stereo)

Measured 2026-12-22, WSL2, 16 cores, one sequence, single run for ours, median of 3 runs for the original.

| | ATE RMSE [m] | KFs | map points | ms / frame |
|---|---|---|---|---|
| original ORB-SLAM2 (3 runs: 0.0369 / 0.0358 / 0.0367) | 0.0367 | 114 (108 / 114 / 118) | 6760 (7075 / 6066 / 6760) | 25 (tracking call, whole `TrackStereo`) |
| ours `--track` | 0.0390 | 79 | 25967 | 39.8 (36.9 buildFrame + 2.9 tracking) |
| ours `--track --local-mapping` | 0.0367 | 117 | 8432 | 42.9 (37.3 buildFrame + 5.6 tracking) |

ATE: `tools/eval/ate.py` (cam0 -> body with `T_BS`, SE3 alignment, no scale) on the same ground truth for all three.
The original's per-frame time is the wall time of `System::TrackStereo` (left and right extraction run on two threads;
local mapping runs on its own thread and is not included). Ours is single threaded, `buildFrame` is the feature
extraction. The original paces frames at the camera rate (as its example does); ours runs as fast as possible.

## How the original was built (outside this repo, GPLv3, nothing copied)

- Source: `https://github.com/raulmur/ORB_SLAM2` (commit f2e6f51). `UZ-SLAMLab/ORB_SLAM2` is only a README pointer.
- Location: `/home/wow2006/orb_slam2_original/` (`work/` = patched copy, `build*/` = out-of-source builds, `runs/`).
- No system OpenCV/Eigen/Pangolin and no sudo: used the vcpkg OpenCV 4 and Eigen 5 from our `build/gcc-release/vcpkg_installed`.
- Patches in the external copy only: Pangolin removed (stub `MapDrawer`/`Viewer`, viewer off), `-std=c++17`, OpenCV 4 names
  (`cv::COLOR_*`, `cv::REDUCE_SUM`, `core_c.h` for the EPnP `CvMat` code), `<unistd.h>`, `mnFullBAIdx = true` (was `++` on a
  bool), `std::pair<KeyFrame* const, ...>` in the `std::map` allocator, Eigen 3 version checks replaced by `find_package CONFIG`,
  `-march=native` dropped, and a `FINAL_MAP KFs= MPs=` print in `System::Shutdown`.
- Run: `stereo_euroc ORBvoc.txt EuRoC.yaml <seq>/mav0/cam0/data <seq>/mav0/cam1/data EuRoC_TimeStamps/V101.txt`.
  `tools/eval/compare_original.py` automates the comparison.
