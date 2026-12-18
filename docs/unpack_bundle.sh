#!/usr/bin/env bash
# Unpack the transfer bundle made by docs/make_bundle.sh into the repo it belongs to, OVERWRITING files with the same name.
# Usage, from the repo root of the NEW machine (after `git clone`):
#   bash docs/unpack_bundle.sh [BUNDLE.tar.gz] [-n] [--no-claude]
#     BUNDLE      default: ./dsmc_transfer_bundle.tar.gz, else ~/dsmc_transfer_bundle.tar.gz
#     -n          dry run: check the archive and list what it would write, change nothing
#     --no-claude leave the Claude Code memory and plan files out (they go to ~/.claude/projects/<this folder>/memory and ~/.claude/plans)
# What happens: the archive is checked (readable, only the expected top folders, no absolute or `..` paths), its manifest is shown, then
#   data/ and campaign/ files are written into this repo (existing files replaced, other files untouched),
#   claude_memory/ -> ~/.claude/projects/<this repo path with / replaced by ->/memory/, claude_plans/ -> ~/.claude/plans/.
# Refuses to run while a campaign is running (it would overwrite the buffer that campaign is appending to).
set -euo pipefail

bundle=""; dry=""; claude=1
for arg in "$@"; do
  case "$arg" in
    -n|--dry-run) dry=1 ;;
    --no-claude) claude="" ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) bundle="$arg" ;;
  esac
done
[ -f pyproject.toml ] && [ -d docs ] || { echo "run from the repo root (the folder with pyproject.toml)"; exit 1; }
if [ -z "$bundle" ]; then
  for candidate in ./dsmc_transfer_bundle.tar.gz "$HOME/dsmc_transfer_bundle.tar.gz"; do [ -f "$candidate" ] && bundle="$candidate" && break; done
fi
[ -n "$bundle" ] && [ -f "$bundle" ] || { echo "bundle not found: put dsmc_transfer_bundle.tar.gz in the repo root or give its path"; exit 1; }
if pgrep -f "main.run_campaign" > /dev/null; then echo "a campaign is running on this machine: stop it first (its buffer would be overwritten)"; exit 1; fi

echo "bundle: $bundle ($(du -h "$bundle" | cut -f1))"
members=$(mktemp); trap 'rm -f "$members"' EXIT
tar tzf "$bundle" > "$members" || { echo "the archive is damaged or not a tar.gz"; exit 1; }
# only the folders make_bundle.sh writes, nothing absolute, no `..`
bad=$(grep -vE '^(data|campaign|claude_memory|claude_plans)(/|$)|^MANIFEST\.txt$' "$members" | head -n 3 || true)
[ -z "$bad" ] || { echo "unexpected members in the archive (refusing):"; echo "$bad"; exit 1; }
if grep -qE '(^|/)\.\.(/|$)|^/' "$members"; then echo "the archive contains absolute or '..' paths (refusing)"; exit 1; fi

echo "--- manifest"
tar xzf "$bundle" -O MANIFEST.txt 2>/dev/null || echo "(no manifest)"
here=$(git rev-parse HEAD 2>/dev/null || echo unknown)
echo "this checkout: $here"
echo "--- content: $(grep -c '^data/buffers/.*[^/]$' "$members") buffer files, $(grep -c '^campaign/.*[^/]$' "$members") campaign files," \
     "$(grep -c '^data/\(models\|policies\|nets\)/.*[^/]$' "$members") model / policy / net files," \
     "$(grep -c '^claude_memory/.*[^/]$' "$members") Claude memory files, $(grep -c '^claude_plans/.*[^/]$' "$members") plan files"
if [ -n "$dry" ]; then echo "dry run: nothing written"; exit 0; fi

# repo files: replace files of the same name (--overwrite), keep everything else
tar xzf "$bundle" --overwrite --exclude='claude_memory' --exclude='claude_plans' --exclude='MANIFEST.txt'
echo "repo files written into $(pwd)"

if [ -n "$claude" ]; then
  slug=$(pwd | sed 's,/,-,g')
  memory="$HOME/.claude/projects/$slug/memory"; plans="$HOME/.claude/plans"
  if grep -q '^claude_memory/' "$members"; then
    mkdir -p "$memory"
    tar xzf "$bundle" --overwrite --strip-components=1 -C "$memory" --wildcards 'claude_memory/*'
    echo "Claude memory written into $memory"
  fi
  if grep -q '^claude_plans/' "$members"; then
    mkdir -p "$plans"
    tar xzf "$bundle" --overwrite --strip-components=1 -C "$plans" --wildcards 'claude_plans/*'
    echo "Claude plans written into $plans"
  fi
fi
echo "done. Next: docs/SETUP.md (environments, binaries, tests), then docs/HANDOVER.md."
