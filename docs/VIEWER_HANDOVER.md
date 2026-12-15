# Viewer handover

Checked 2026-12-15 against parent `main` at fd6c883 and glviz at cda2525 (both pushed).
Where this file and `docs/VIEWER_PLAN.md` disagree on task state, the plan's checkboxes win.

## 1. Purpose and reading order

- Goal: Phase 10 viewer for orb_slam2, plus hardening of the glviz library (`thirdparty/glviz`).
- Read in this order:
  - `CLAUDE.md` (rules, YOU vs AGENT, conventions).
  - `docs/ROADMAP.md`, Phase 10.
  - `docs/architecture.md` (module boundaries, map model, threading, section 7 snapshots).
  - `docs/VIEWER_PLAN.md` (task list and done-when criteria).
- Hard rules:
  - The viewer reads snapshots only. It never touches live `Map`, `KeyFrame` or `MapPoint`.
  - SLAM must build with the viewer off.
  - No changes under `src/tracking` without asking the user first.

## 2. Where things stand

Plan tick state:

- Ticked: M2, M3, M4, M7, M8, Q1 to Q6, Q8, Q9, P1, P3, P4.
- Unticked: M1, M5, M6, Q7, P2, P5 to P10.
- P1 is ticked but only partly done: the generic buffer and structs exist. Filling `MapSnapshot` from `Map` is [YOU] and not started.
- Caveats on ticked items (unverified, see the plan notes):
  - Q1: 150% readability on Windows not checked by hand.
  - Q7: ticked in the plan, but per-keypoint inlier flags are not done (blocked on a [YOU] change in `src/tracking`). Overlay not checked on real data. The plan now unticks Q7.
  - Q8: not checked on real data by eye.
  - P4: mouse behaviour (LMB/RMB/wheel) not checked in a real window.
- M5 (viewer CI job): implemented, but the CI run for fd6c883 was still in progress at the check, so it is not green yet. Unticked.
- M6: local tests pass under xvfb. Its done-when also needs the M5 CI job, so it is unticked for now.
- M1 (submodule): registered and pushed. No fresh-clone check has been done, so it stays unticked. A CI run with `submodules: true` would count as a fresh checkout once M5 is green.
- Done since the last check: P3 (RAII wrappers and SceneView, xvfb test), P4 (OrbitCamera, Map panel), the glviz version-gated point upload, keyframe frustum and edge builders (`src/viewer/map_lines.cpp`), map point colouring, and the map point cloud with a Map options panel (fd6c883).
- P2 (threading gate) is implemented but unticked (TSan of the app with the viewer not run, see the plan note). Partly done: P5 (version-gated upload done, capacity check and 50k fps timing not done), P6 (frustum builder and tests exist, app wiring not verified), P7 (edge builder with minWeight exists, no weight slider), P8 (loader and ATE math done, drawing and live ATE not started), P9 (stats text only), P10 (not started).
- Remaining work, in order:
  1. Finish P5: capacity check, and 50k points at 60 fps (or Tracy timing).
  2. Wire P6 and P7 into the app, and add the weight slider.
  3. P8: draw both polylines and the live ATE readout.
  4. P2: threading gate. Ask the user first (`YOU or AGENT`).
  5. P9: panels.
  6. P10: threaded overlay.
  7. P1: fill `MapSnapshot` from `Map` [YOU].
  8. Q7: per-keypoint inlier flags, a [YOU] change in `src/tracking`. Ask first.
- Also pending, not on the list above: confirm M5 CI green (then tick M5, and M1 if the checkout proves it), and check M6 in CI.

Repo state:

- Everything is pushed. Parent `main` is at fd6c883, in sync with `origin/main`. Nothing is ahead or behind.
- glviz `origin/main` is at cda2525, which matches the submodule and `GLVIZ_REF`. All glviz commits are pushed to https://github.com/ahmedhussein89/glviz. The glviz tree is clean.
- Untracked files `docs/TEST.md` and `install.sh` are unrelated. Leave them alone.

## 3. Decisions the user has made

- Q9 camelCase rename: approved and done. New identifiers are camelCase everywhere.
- `ORB_GLVIZ_FROM_SOURCE`: approved and done in M4.
- The glviz repo is public. No CI secret is needed.
- "YOU or AGENT" tasks go to AGENT, with two exceptions that need the user's OK first:
  - Any change under `src/tracking`, such as exposing inlier keypoint indices for Q7.
  - Filling `MapSnapshot` from `Map`.

## 4. Workflow rules in use

- At most two agents at once.
- Each plan task has a suggested model and effort. Keep them unless a task proves harder.
- Per group: Opus (high) review, then Sonnet fixes the findings, then Haiku runs `/commit`.
- Commits are authored as the human user with no Claude trailer (commit skill rule).
- Never commit `docs/TEST.md` or `install.sh`.

## 5. glviz and port workflow (important)

- glviz is the submodule `thirdparty/glviz`.
- After ANY glviz commit:
  1. Commit in `thirdparty/glviz` and push it.
  2. Run `tools/update_glviz_ref.sh`. It rewrites `GLVIZ_REF` in `ports/glviz/portfile.cmake`.
  3. Run `git add thirdparty/glviz ports/glviz/portfile.cmake` and commit both together in the parent.
- `cmake/GlvizPortCheck.cmake` fails configure when `GLVIZ_REF` differs from the glviz HEAD. It warns on a dirty glviz tree. That warning is expected while work is in progress.
- vcpkg rebuilds the port only when files in `ports/glviz/` change. The `GLVIZ_REF` edit in the portfile is that change (the file is hashed into the port ABI), so the workflow above replaces the manual `port-version` bump.
- Presets:
  - Checked in: `gcc-release-viewer` in `CMakePresets.json`.
  - Local only, in the gitignored `CMakeUserPresets.json`: `gcc-debug-viewer`, `clang-release-viewer`, `linux-asan-viewer` (sets `ORB_GLVIZ_FROM_SOURCE=ON`).

## 6. How to build and test

- Use presets only. Build dirs are `build/<preset>`.
- Viewer tests need a display. Run them with:
  `xvfb-run -a ctest --preset gcc-debug-viewer -R Glviz`
  Without a display they `GTEST_SKIP`.
- Serialize concurrent cmake and ctest runs with a lock:
  `flock /tmp/claude-1000/s/331452256931/scratchpad/build.lock <cmd>`
  The scratchpad exists as of this check. If it is gone, use any shared lock file.
- Last reported results (re-run to confirm):
  - At fd6c883, local `gcc-debug-viewer` build passes and ctest is 343/343.
  - Earlier: `gcc-release-viewer` 280/280, viewer off `gcc-debug` 270/270, glviz tests 20/20 (these predate the latest commits).
- Debug builds call `glGetError` after every GL call. This is slow and intended.

## 7. Known issues and gotchas

- GCC `linux-tsan` does not build. It hits `-Werror=null-dereference` in Ceres Jet and Sophus `SE3::log`. `clang-tsan` works, and the SnapshotBuffer tests were verified there.
- Under ASan, LeakSanitizer reports leaks inside the Mesa GL driver. Use `ASAN_OPTIONS=detect_leaks=0` or a suppression. This is needed before an ASan viewer CI job.
- The CI `viewer` job has not been confirmed green on GitHub. The CI run for fd6c883 was still in progress at the last check.
- Editor clang diagnostics on glviz files (for example missing `imgui.h`) are include-path noise, not build errors.
- Agents have hung on `ls` (an eza alias) and on pagers. Use Glob and Read instead of `ls`. Use `GIT_PAGER=cat git --no-pager`.
- `gh repo edit --accept-visibility-change-consequences` is not supported here. Use `gh api -X PATCH repos/OWNER/REPO -f visibility=...`.
- The "Current state" section of `docs/VIEWER_PLAN.md` has been rewritten to match this file.

## 8. Not yet reviewed

- The plan's Opus high review has been done only for Q9, P1 and M1.
- Still needing review: M2, M3, M4, M5, M6, M8.
- M7 is not in the list above. Confirm whether it was reviewed.
- Recommendation: run the review for these before starting Group B.
