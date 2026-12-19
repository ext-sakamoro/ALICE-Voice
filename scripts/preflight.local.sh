# scripts/preflight.local.sh — the checks no workflow runs.
#
# This file is not a script: scripts/preflight.sh is generated, and this file is
# one of the generator's inputs. A `# @quick` block is spliced in before the
# generated file's --quick exit, a `# @full` block before its end, and a command
# outside either block is rejected. The generated header names this file and
# records its blob, so the two cannot drift apart unnoticed.
#
# Every step in scripts/preflight.sh is a step CI runs, and comes from the
# workflow. A check that lives only here does not run remotely, so what it guards
# must be a property of the files in the repository rather than of a run.
#
# This file existed before and was removed when its contents became unnecessary
# (CHANGELOG, under the removal of the stub-building feature check). It is back
# because of the entry below.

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
#
# The subcommand itself exits non-zero when it compared no pattern file at all
# ("no pattern file compared with a workflow"), so the step cannot pass by
# checking nothing.
# @quick
step "scripts/changed_paths.py sync (no workflow runs this)"
python3 scripts/changed_paths.py sync
