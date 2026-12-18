# docs/

| File | What |
|---|---|
| `HANDOVER.md` | The goal, what has been achieved, current state, pending decisions, first hour on a new machine. **Start here.** |
| `SETUP.md` | Environments, binaries, third-party clones, local data and how to rebuild or copy each; moving to another computer. |
| `make_bundle.sh` | Packs everything local-only (git-ignored `CLAUDE.md` files, `tests/`, raw data, buffers, key results, Claude memory) into one archive. |
| `setup/` | `freeze/` (exact package lists of every environment), `genscore.patch`, `pignet2.patch`, the original env script. |
| `archive/2026-12-16_before_cleanup/` | Verbatim copy of every markdown file before the 2026-12-16 cleanup (the 300 KB root change log with all revert notes, the long folder docs). Read only to find a detail or a revert note. |

Other documents: root `CLAUDE.md` (conventions, layout, current state), `EXPERIMENTS.md` (every run and analysis), `LEADS.md` (open ideas), `ROADMAP.md` (the owner's list of finished work), `README.md` (user-facing configuration reference), and one `CLAUDE.md` per code folder.
