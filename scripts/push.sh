#!/usr/bin/env bash
# Push the entire SonicForge repo (main + v1.0.0 tag) to GitHub.
# Uses only git + curl. No gh CLI needed. Token is read from the
# GITHUB_TOKEN environment variable at runtime and is never written
# to any file, config or log.
#
# Usage:
#   export GITHUB_TOKEN="github_pat_..."
#   export GITHUB_OWNER="your-username"
#   ./scripts/push.sh
#
# Options:
#   VISIBILITY=public  (default) or VISIBILITY=private
set -euo pipefail

: "${GITHUB_TOKEN:?Set GITHUB_TOKEN in your environment}"
: "${GITHUB_OWNER:?Set GITHUB_OWNER to your GitHub username or org}"
VISIBILITY="${VISIBILITY:-public}"
REPO="sonicforge"
API="https://api.github.com"

echo "==> SonicForge push to github.com/${GITHUB_OWNER}/${REPO} (${VISIBILITY})"

# ------------------------------------------------------------------
# Step 1: Create the repository (skip if it already exists)
# ------------------------------------------------------------------
echo "==> Checking if repository exists..."
STATUS=$(curl -s -o /dev/null -w "%{http_code}" \
  -H "Authorization: Bearer ${GITHUB_TOKEN}" \
  -H "Accept: application/vnd.github+json" \
  "${API}/repos/${GITHUB_OWNER}/${REPO}")

if [ "$STATUS" = "200" ]; then
  echo "    Repository already exists."
elif [ "$STATUS" = "404" ]; then
  echo "    Creating ${VISIBILITY} repository..."
  HTTP=$(curl -s -o /tmp/sf_repo_resp.json -w "%{http_code}" \
    -X POST \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    "${API}/user/repos" \
    -d "{\"name\":\"${REPO}\",\"description\":\"Procedural, sample-free SFX and BGM engine for AI agents, games, films and faceless video. No samples. No AI models. Pure DSP.\",\"private\":$([ "$VISIBILITY" = "private" ] && echo true || echo false),\"has_issues\":true,\"has_wiki\":false,\"auto_init\":false}")
  if [ "$HTTP" != "201" ]; then
    echo "    ERROR: could not create repository (HTTP ${HTTP})"
    cat /tmp/sf_repo_resp.json 2>/dev/null | head -5
    exit 1
  fi
  echo "    Created."
else
  echo "    ERROR: GitHub API returned ${STATUS}. Check your token."
  exit 1
fi
rm -f /tmp/sf_repo_resp.json

# ------------------------------------------------------------------
# Step 2: Configure a remote (without storing the token)
# ------------------------------------------------------------------
REMOTE_URL="https://github.com/${GITHUB_OWNER}/${REPO}.git"
echo "==> Remote: ${REMOTE_URL}"

if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$REMOTE_URL"
else
  git remote add origin "$REMOTE_URL"
fi

# ------------------------------------------------------------------
# Step 3: Push main branch and all tags
# ------------------------------------------------------------------
# The credential helper reads GITHUB_TOKEN from the environment at
# runtime. The token is never written to .git/config or any file.
CRED_HELPER='!f() { echo "username=x-access-token"; echo "password=${GITHUB_TOKEN}"; }; f'

echo "==> Pushing main branch ($(git rev-list --count HEAD) commits, $(git ls-files | wc -l) files)..."
git -c credential.helper="${CRED_HELPER}" push -u origin main

echo "==> Pushing tags..."
git -c credential.helper="${CRED_HELPER}" push origin --tags

echo ""
echo "=============================================="
echo "  DONE"
echo "  https://github.com/${GITHUB_OWNER}/${REPO}"
echo "=============================================="
echo ""
echo "To create a GitHub Release with the build artifacts:"
echo "  GITHUB_TOKEN=... GITHUB_OWNER=... ./scripts/release.sh v1.0.0"
