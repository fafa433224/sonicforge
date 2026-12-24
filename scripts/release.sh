#!/usr/bin/env bash
# Build and publish a GitHub release. Requires gh + GITHUB_TOKEN.
set -euo pipefail
: "${GITHUB_TOKEN:?Set GITHUB_TOKEN in your environment}"
: "${GITHUB_OWNER:?Set GITHUB_OWNER}"
TAG="${1:-v1.0.0}"
export GH_TOKEN="$GITHUB_TOKEN"
python -m pip install --upgrade pip build >/dev/null
python -m build
gh release create "$TAG" \
  --title "SonicForge $TAG" \
  --notes-file CHANGELOG.md \
  dist/* samples/manifest.json
