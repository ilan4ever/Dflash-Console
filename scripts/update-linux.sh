#!/usr/bin/env bash
# Update a Linux checkout of DFlash Console to a release, then restart it.
#   scripts/update-linux.sh v0.3.302
# The Console's "Update now" button runs this outside the server process.
# Progress goes to logs/self-update.json (read by GET /api/self-update) and
# the full output to logs/self-update.log.
#
# Steps: fetch the tag, fast-forward the local "main" branch to it, install
# the Python dependencies, restart. If the code or the dependencies cannot be
# updated, the checkout goes back to where it was and the server keeps running.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
TAG="${1:-}"
mkdir -p "$ROOT/logs"
STATUS="$ROOT/logs/self-update.json"
LOG="$ROOT/logs/self-update.log"
exec >>"$LOG" 2>&1
echo "=== $(date '+%Y-%m-%d %H:%M:%S') update to ${TAG:-?} ==="

status() {
  # status <state> <message>
  python3 - "$STATUS" "$1" "$2" "$TAG" <<'PY'
import json, sys, time
path, state, message, tag = sys.argv[1:5]
with open(path, 'w', encoding='utf-8') as fh:
    json.dump({'state': state, 'message': message, 'version': tag.lstrip('vV'), 'at': time.time()}, fh)
PY
  echo "[$1] $2"
}

fail() {
  status failed "$1"
  exit 1
}

[[ "$TAG" =~ ^v[0-9]+(\.[0-9]+)+$ ]] || fail "Not a release version: '$TAG'."
[[ -d "$ROOT/.git" ]] || fail "This copy was not installed from Git, so it cannot update itself."

status running "Downloading $TAG…"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  fail "This copy has local code changes. Commit or undo them, then update again."
fi
git fetch --quiet --tags origin || fail "Could not reach GitHub to download $TAG."
git rev-parse --verify --quiet "refs/tags/$TAG" >/dev/null || fail "Release $TAG was not found on GitHub."

PREV_BRANCH="$(git symbolic-ref --quiet --short HEAD || true)"
PREV_COMMIT="$(git rev-parse HEAD)"
undo() {
  if [[ -n "$PREV_BRANCH" ]]; then
    git checkout --quiet "$PREV_BRANCH" && git reset --quiet --keep "$PREV_COMMIT"
  else
    git checkout --quiet "$PREV_COMMIT"
  fi
}

# Releases are tagged on main. Fast-forward only: local commits are kept,
# and a main that has moved away from the release is left alone.
if git show-ref --verify --quiet refs/heads/main; then
  git checkout --quiet main || fail "Could not switch to the main branch."
else
  git checkout --quiet -b main "$TAG" || fail "Could not create the main branch."
fi
if ! git merge --quiet --ff-only "$TAG"; then
  undo
  fail "The local main branch has changes that are not in $TAG. Update it with Git."
fi

status running "Installing dependencies…"
PIP="$ROOT/.venv/bin/pip"
[[ -x "$PIP" ]] || PIP="pip3"
if ! "$PIP" install --quiet -e "$ROOT"; then
  undo
  "$PIP" install --quiet -e "$ROOT" || true
  fail "Installing the dependencies for $TAG failed; the previous version is kept. See logs/self-update.log."
fi

# Refresh the icon and menu launcher; ignore failures, they are cosmetic.
ICON_BASE="$HOME/.local/share/icons/hicolor"
for size in 256 64; do
  src="$ROOT/static/icons/dflash-console-${size}.png"
  [[ -f "$src" ]] && mkdir -p "$ICON_BASE/${size}x${size}/apps" && cp "$src" "$ICON_BASE/${size}x${size}/apps/dflash-console.png"
done

status restarting "Restarting DFlash Console…"
if systemctl --user cat dflash-console.service >/dev/null 2>&1; then
  systemctl --user restart dflash-console.service || fail "Restarting the dflash-console service failed."
else
  "$ROOT/server.sh" --restart >/dev/null 2>&1 || fail "Restarting DFlash Console failed."
fi
echo "restart requested"
