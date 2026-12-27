#!/bin/bash
# Decide whether scheduled-release.yml should release the checked out commit
# of main as a patch version. Prints the reason, and "release=true" or
# "release=false" as the last line (also written to $GITHUB_OUTPUT).
#
#   GH_REPO=iory/scikit-robot .github/scripts/patch-release-needed.sh
#
# Only reads. Needs git with the full history and tags, and gh. Anything that
# cannot be looked up ends the script with an error rather than a decision.
set -euo pipefail

decide() {
  echo "$2"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then echo "$2" >> "$GITHUB_STEP_SUMMARY"; fi
  if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "release=$1" >> "$GITHUB_OUTPUT"; fi
  echo "release=$1"
  exit 0
}

cd "$(git rev-parse --show-toplevel)"
head=$(git rev-parse HEAD)
tag=$(git describe --tags --abbrev=0 --match 'v[0-9]*' HEAD)
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml)

# The tag is pushed right after the version bump is merged. If they differ, a
# release stopped half way, and another one on top would hide that.
if [ "v$version" != "$tag" ]; then
  echo "::error::pyproject.toml says $version but the latest tag is $tag; the last release did not finish"
  exit 1
fi

# What ends up in the package. Changes to CI, tests or docs wait for the next
# release that has a reason of its own.
changed=$(git diff --name-only "$tag" HEAD -- skrobot pyproject.toml MANIFEST.in)
if [ -z "$changed" ]; then
  decide false "Nothing in the package changed since $tag."
fi

# Issues and pull requests alike.
hold=$(gh api "repos/{owner}/{repo}/issues?state=open&labels=hold-release" --jq '[.[] | "#\(.number)"] | join(", ")')
if [ -n "$hold" ]; then
  decide false "Held back by the hold-release label on $hold."
fi

pending=$(gh api "repos/{owner}/{repo}/issues?state=open&labels=release" --jq '[.[] | select(.pull_request) | "#\(.number)"] | join(", ")')
if [ -n "$pending" ]; then
  decide false "A release is already on its way in $pending."
fi

# The newest run for exactly this commit. An unfinished one has no conclusion.
ci=$(gh api "repos/{owner}/{repo}/actions/workflows/test.yml/runs?head_sha=$head&branch=main&per_page=1" \
  --jq '.workflow_runs[0] | if . == null then "missing" else .conclusion // .status end')
if [ "$ci" != success ]; then
  decide false "The latest Run Tests run for ${head:0:7} is not successful ($ci)."
fi

decide true "Releasing the changes since $tag:
$(git log --format='- %s' "$tag"..HEAD)"
