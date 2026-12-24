#!/usr/bin/env bash
# Publish this repository to GitHub using the gh CLI.
# Reads GITHUB_TOKEN from the environment; never writes it to disk.
set -euo pipefail

: "${GITHUB_TOKEN:?Set GITHUB_TOKEN in your environment (do not commit it)}"
: "${GITHUB_OWNER:?Set GITHUB_OWNER to your GitHub username or org}"
VISIBILITY="${VISIBILITY:-private}"

if ! command -v gh >/dev/null 2>&1; then
  echo "error: gh CLI is required (https://cli.github.com)" >&2
  exit 1
fi
export GH_TOKEN="$GITHUB_TOKEN"
gh auth status

git branch -M main
if gh repo view "$GITHUB_OWNER/sonicforge" >/dev/null 2>&1; then
  echo "Repository exists; pushing main."
  git remote get-url origin >/dev/null 2>&1 \
    || git remote add origin "https://github.com/$GITHUB_OWNER/sonicforge.git"
  git push -u origin main
  git push origin --tags
else
  gh repo create "$GITHUB_OWNER/sonicforge" --"$VISIBILITY" \
    --source=. --remote=origin --push
fi

echo "Published: https://github.com/$GITHUB_OWNER/sonicforge"
