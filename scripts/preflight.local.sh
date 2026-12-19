#!/usr/bin/env bash
# scripts/preflight.local.sh — the checks no workflow runs.
#
# scripts/preflight.sh is generated and every step in it is a step CI runs; its
# header names this file as the home for anything else. A check that lives only
# here does not run remotely, so what it guards must be a property of the files
# in the repository rather than of a run.
#
# This file existed before and was removed when its contents became unnecessary
# (CHANGELOG, under the removal of the stub-building feature check). It is back
# because of the first entry below.
#
# usage: scripts/preflight.local.sh
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
ran=0

# scripts/changed_paths.py sync — the trigger lint.
#
# Nothing in CI invokes it: the workflows invoke `decide` and `gate` only. It
# checks four invariants that no run can check, because each is a property of
# how the workflows are written:
#
#   - a workflow's on.pull_request.paths equals its .github/paths/<workflow>.txt,
#     in the same order
#   - exactly one job runs `gate`, and `gate` needs every other job, so a job
#     added later cannot run outside the gate
#   - a pattern file is compared with some workflow (an orphan file is a finding)
#   - no workflow filters on.push by paths unless the push is main-only
#
# The second of those is what makes "a filtered-out run is not a pass" hold for
# .github/workflows/metrics-mutations.yml: the gate asserts that every other job
# was skipped when the filter says no, and succeeded when it says yes. If a job
# were added outside the gate's `needs`, it could fail or be skipped unseen and
# the gate would still report success. Nothing at runtime would say so.
step "scripts/changed_paths.py sync (no workflow runs this)"
python3 scripts/changed_paths.py sync
ran=$((ran + 1))

# A check that compared nothing is not a check that passed.
if [ "$ran" -eq 0 ]; then
  echo "preflight.local: no check ran" >&2
  exit 1
fi

echo
echo "preflight.local OK ($ran check(s) that no workflow runs)"
