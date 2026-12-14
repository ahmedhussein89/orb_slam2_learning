# Viewer handover

Checked 2026-12-14 against parent `main` at 90629b9 and glviz at 82d45e2.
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

- Ticked: M2, M3, M4, M6, M7, M8, P1.
- P1 is ticked but only partly done: the generic buffer and structs exist. Filling `MapSnapshot` from `Map` is [YOU] and not started.
- M6 is ticked, but its done-when includes the M5 CI run, which is not verified yet.
- Unticked but already implemented:
  - M1 (submodule). The remote exists and the submodule is registered (5ca76ee). Needs a fresh-clone check before ticking.
  - M5 (viewer CI job, `gcc-release-viewer` preset). Implemented in 406f51d. Local checks pass. Done-when needs a green CI run after push.
  - Q9 (camelCase rename). Done in glviz (b77d376).
- Not started: Q1 to Q8, P2 to P10. Group C is otherwise untouched.
- Next: Group B, Q1 to Q8. Q9 is already done.

Repo state:

- Parent `main` is 35 commits ahead of `origin/main`, so the viewer work and earlier commits are all unpushed (the plan's range is only part of it). Nothing has been pushed.
- glviz `origin/main` is at 82d45e2. All glviz commits up to 82d45e2 are pushed to https://github.com/ahmedhussein89/glviz. The glviz tree is clean.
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
- Last reported results, before the final commits (re-run to confirm):
  - `gcc-release-viewer`: 280/280.
  - Viewer off, `gcc-debug`: 270/270.
  - Glviz tests: 20/20.
- Debug builds call `glGetError` after every GL call. This is slow and intended.

## 7. Known issues and gotchas

- GCC `linux-tsan` does not build. It hits `-Werror=null-dereference` in Ceres Jet and Sophus `SE3::log`. `clang-tsan` works, and the SnapshotBuffer tests were verified there.
- Under ASan, LeakSanitizer reports leaks inside the Mesa GL driver. Use `ASAN_OPTIONS=detect_leaks=0` or a suppression. This is needed before an ASan viewer CI job.
- The CI `viewer` job has never run on GitHub.
- Editor clang diagnostics on glviz files (for example missing `imgui.h`) are include-path noise, not build errors.
- Agents have hung on `ls` (an eza alias) and on pagers. Use Glob and Read instead of `ls`. Use `GIT_PAGER=cat git --no-pager`.
- `gh repo edit --accept-visibility-change-consequences` is not supported here. Use `gh api -X PATCH repos/OWNER/REPO -f visibility=...`.
- The "Current state" section of `docs/VIEWER_PLAN.md` is stale. It mentions port-version 1, no tests and no submodule. This file is newer.

## 8. Not yet reviewed

- The plan's Opus high review has been done only for Q9, P1 and M1.
- Still needing review: M2, M3, M4, M5, M6, M8.
- M7 is not in the list above. Confirm whether it was reviewed.
- Recommendation: run the review for these before starting Group B.
