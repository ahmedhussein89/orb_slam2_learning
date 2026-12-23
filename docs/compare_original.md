# Comparison with the original ORB-SLAM2 (EuRoC stereo)

Measured 2026-12-23, WSL2, 16 cores, gcc-release, branch `loop-closing`. **One run per sequence** for both the original
and ours (not a median), so differences of a few mm are within run-to-run noise (the original is multi-threaded and
non-deterministic). Ours: `--track --local-mapping --vocab ORBvoc.bin`, without and with `--loop-closing`.
Script: `tools/eval/compare_original.py` (`--sequences V1_01 ... V2_03`).

| Sequence | original ATE [m] | ours no LC | ours + LC (final) | ours + LC (online) | KFs orig / no LC / LC | points orig / no LC / LC | loops orig / ours |
|---|---|---|---|---|---|---|---|
| V1_01_easy | 0.0381 | 0.0367 | 0.0352 | 0.0367 | 112 / 117 / 117 | 5996 / 8432 / 8432 | 0 / 0 |
| V1_02_medium | 0.0229 | 0.0458 | 0.0205 | 0.0242 | 149 / 187 / 164 | 9376 / 15832 / 11321 | 2 / 1 |
| V1_03_difficult | 0.0826 | 0.1028 | 0.0727 | 0.0938 | 247 / 274 / 266 | 14346 / 21373 / 16220 | 3 / 1 |
| V2_01_easy | 0.0264 | 0.0547 | 0.0649 | 0.0548 | 103 / 119 / 119 | 6893 / 8636 / 8214 | 1 / 1 |
| V2_02_medium | 0.0250 | 0.0969 | 0.0231 | 0.0600 | 282 / 294 / 285 | 12353 / 17902 / 15382 | 2 / 2 |
| V2_03_difficult | 0.1911 | 0.8102 | 0.1386 | 0.4384 | 305 / 403 / 383 | 16676 / 24631 / 20449 | 3 / 4 |

Time per frame [ms]: original 28.0 - 33.1 (whole `TrackStereo`, two extraction threads, mapping and loop closing on
other threads, not included); ours no LC 41.5 - 50.8, with LC 42.6 - 57.5 (`buildFrame` + tracking; local mapping runs
inline and is included; loop closing runs inline and is NOT included in the ms/frame, so the real cost is higher).

- "final" is the trajectory rebuilt from the final keyframe poses, "online" the per-frame poses written during the run.
  The original's `CameraTrajectory.txt` is per frame relative to a keyframe, so it is closest to our "final".
- Ours with loop closing is better than the original on V1_01, V1_02, V1_03, V2_02 and V2_03 (V2_02 by 2 mm, within noise), and worse on
  V2_01 (0.065 vs 0.026 m; the loop with 28 Sim3 inliers, see ROADMAP Phase 8). V1_03 closes 1 loop where
  the original closes 3 (and ours closed 2 in an earlier run: 0.0662 m), so the single-run result is not stable.
- V2_03 is a hard sequence (the paper fails on it); the original gives 0.19 m here, ours 0.81 m without and 0.14 m with
  loop closing. Treat this single run with care.
- The table in ROADMAP Phase 8 (V1_01 0.0367 ... ) is from the same binary, except V1_03 which differs (0.0662 vs 0.0727).
- Ours produces more keyframes and map points than the original on every sequence (no LC: +4% to +32% KFs, +25% to
  +69% points; local mapping culling is less aggressive).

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
