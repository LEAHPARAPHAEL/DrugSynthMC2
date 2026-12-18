#!/usr/bin/env bash
# Pack what git does NOT carry and is not re-downloadable into ONE archive, for moving to another computer.
# Usage, from the repo root:  bash docs/make_bundle.sh [output.tar.gz] [RUN ...]      (default ~/dsmc_transfer_bundle.tar.gz)
#   RUN ... = campaign runs whose NEWEST model / policy / net version is packed too (needed only to RESUME or extend that run; otherwise retrained).
# Unpack on the new machine, from the NEW repo root:  bash docs/unpack_bundle.sh   (-n = dry run; docs/SETUP.md, section 8).
# In the bundle: data/buffers (every raw oracle label of every run: the expensive part), the per-round folders of campaign runs (resume state; git
# ignores them), the logs / state / rounds.jsonl of the runs (they change after a commit), the Claude Code memory and plans, a manifest.
# NOT in the bundle (in git since 2026-12-17): code, configs, docs, every CLAUDE.md, tests/, data/{drugs,ngrams,proteins,rf}, the summaries of result/.
# Left out on purpose: environments, third-party binaries, Boltz weights, AiZynthFinder data, data/models + policies + nets of finished runs
# (retrained from the buffers), data/targets (PDB entries, re-downloaded), result/ poses, arrays, work folders and logs, .venv.
# Make it AFTER the running campaign has finished (a buffer being appended to can be cut in the middle of a line).
set -euo pipefail
out="${1:-$HOME/dsmc_transfer_bundle.tar.gz}"; shift || true
[ -f pyproject.toml ] || { echo "run from the repo root"; exit 1; }
if pgrep -f "main.run_campaign" > /dev/null; then echo "WARNING: a campaign is running; its buffer may be cut mid-line (stop it or wait)"; fi
list=$(mktemp); trap 'rm -f "$list" MANIFEST.txt' EXIT
{
  find data/buffers -type f 2>/dev/null
  find campaign -type f \( -path '*/round_*' -o -name 'rounds.jsonl' -o -name 'report.md' -o -name 'state.json' -o -name '*.log' \) 2>/dev/null
  # models / policies / nets of the named runs: ONLY the newest version (enough to resume or extend the run; each version is 25 MB or more)
  for run in "$@"; do
    find data/models data/policies data/nets -type d -name "$run" 2>/dev/null | while read -r d; do
      [ -f "$d/latest" ] || continue
      echo "$d/latest"; find "$d/$(printf 'v%06d' "$(cat "$d/latest")")" -type f
    done
  done
} | sort -u > "$list"
{
  echo "DSMC transfer bundle, made $(date -Iseconds) on $(hostname)"
  echo "git commit: $(git rev-parse HEAD 2>/dev/null)  (uncommitted changes: $(git status --short | wc -l) files)"
  echo "files in bundle: $(wc -l < "$list")   models of: ${*:-none}"
} > MANIFEST.txt
echo MANIFEST.txt >> "$list"
mem="$HOME/.claude/projects/-home-raph-dsmc/memory"; plans="$HOME/.claude/plans"
stage=$(mktemp -d); trap 'rm -rf "$stage"; rm -f "$list" MANIFEST.txt' EXIT       # the two Claude folders live outside the repo: staged under clean names
[ -d "$mem" ] && cp -a "$mem" "$stage/claude_memory"
[ -d "$plans" ] && cp -a "$plans" "$stage/claude_plans"
extra=(); for d in claude_memory claude_plans; do [ -d "$stage/$d" ] && extra+=("$d"); done
tar czf "$out" -T "$list" -C "$stage" "${extra[@]}"
echo "wrote $out ($(du -h "$out" | cut -f1)); $(wc -l < "$list") repo files + Claude memory/plans"
