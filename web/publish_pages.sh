#!/usr/bin/env bash
# Publishes the built browser interpreter (build-wasm/) to the gh-pages branch of the
# GitHub Pages repo. Only the site's files are pushed, never the sources.
#
#   web/publish_pages.sh                       # after `cmake --build build-wasm`
#   PAGES_REPO=owner/name web/publish_pages.sh
#
# Each run adds one commit on top of gh-pages; a file the build no longer produces
# is removed from the branch.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-wasm}"
PAGES_REPO="${PAGES_REPO:-rosetta-bindings/pyw}"
URL="https://github.com/$PAGES_REPO.git"
FILES=(index.html app.js worker.js examples.js highlight.js workspace.js style.css lookup-logo.webp pyw.mjs pyw.wasm pyw.data)

for f in "${FILES[@]}"; do
    [[ -f "$BUILD_DIR/$f" ]] || { echo "missing $BUILD_DIR/$f: build first (README, step 2)" >&2; exit 1; }
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if git ls-remote --exit-code --heads "$URL" gh-pages >/dev/null 2>&1; then
    git clone --quiet --depth 1 --branch gh-pages "$URL" "$WORK"
    git -C "$WORK" rm --quiet -r --ignore-unmatch .
else
    git -C "$WORK" init --quiet -b gh-pages
    git -C "$WORK" remote add origin "$URL"
fi

for f in "${FILES[@]}"; do cp "$BUILD_DIR/$f" "$WORK/"; done
touch "$WORK/.nojekyll" # serve the files as they are, no Jekyll pass

git -C "$WORK" add -A
if git -C "$WORK" diff --cached --quiet; then
    echo "gh-pages already up to date"
    exit 0
fi
SRC="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo "uncommitted sources")"
git -C "$WORK" commit --quiet -m "Publish pyw web interpreter ($SRC)"
git -C "$WORK" push --quiet origin gh-pages
echo "pushed to $PAGES_REPO gh-pages -> https://${PAGES_REPO%%/*}.github.io/${PAGES_REPO#*/}/"
