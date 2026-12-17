---
name: verify
description: Run the project definition of done (build, tests, lint on changed files) and report only the compact result. Use before saying work is done, fixed or ready, and before any commit or PR.
argument-hint: "[preset, default gcc-debug]"
---

Run `tools/dev/check.sh $ARGUMENTS` from the repo root (src/). It stops at the first failing step
and prints a short result. Do not run cmake, ctest or clang-tidy directly, and do not cat any log.

- Success: report its last line (`check OK: ...`) and nothing else.
- Failure: report the failing step and its listed `file:line` findings (the script already caps them).
  Fix them, or hand them to the lint-fixer agent, then run the check again. Full logs are in
  `build/<preset>/last_build.log`, `last_ctest.log` and `last_lint.log`: read a log only with Grep or
  `sed -n` on a specific range.
- Findings in files the user is editing or in [YOU] modules that need a logic change: list them, do not fix.
- If the script reports a missing build dir (exit 2), tell the user the configure command it printed.
  Never configure on your own: the first configure takes very long.
