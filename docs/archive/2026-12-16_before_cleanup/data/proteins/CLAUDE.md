# data/proteins/ (was `docking/`)

Data only since 2026-12-04: per-protein docking inputs. The code (the whole Vina / Vina-GPU pipeline) moved to `scoring/vina.py`; this folder is no longer a Python package (data folders are not packages).

```
data/proteins/
  ar/                 androgen receptor inputs      (see ar/CLAUDE.md)
  her2/               HER2 kinase domain inputs      (see her2/CLAUDE.md)
  esr1/               estrogen receptor alpha inputs (see esr1/CLAUDE.md)
```

**Since 2026-12-07 every receptor and box is made by `python -m preprocessing.prepare_receptors` from a PDB entry** (ar = 2AM9, esr1 = 2YJA, her2 = 3PP0; each receptor has a `<receptor>.json` with entry, chain, ligand, residue range, gaps, box and date). The box file `<p>_box.txt` is the one of the current receptor; the previous box is kept as `<p>_box_<old receptor>.txt`. `data/` is gitignored: the new files are untracked (`git add -f data/proteins/...`, about 1 MB) or must be regenerated on the cluster with the command above (needs network and `obabel`).

## Variants (2026-12-07): resistance mutants, antagonist states

Separate protein folders (`data/proteins/<name>/`, same layout), selected with `protein: <name>`; made by `python -m preprocessing.prepare_receptors --protein <name>` or `--all` (the base three are the default of the search; a variant is never used unless named). Each pocket is shaped by ITS crystal ligand (a W741L pocket by bicalutamide, the ER antagonist pocket by a SERM), so a ligand unlike the crystal one may dock worse there; all receptors are rigid. Redocking of the crystal ligand (`validate_receptors`, CPU Vina 1.2.7, exhaustiveness 32, 3 seeds; `result/docking_audit/variants_new/`): all ten succeed (best mode < 2 A in 3 of 3 runs).

| protein (`protein:`) | entry, chain, ligand | what it is | redock: affinity, best-mode RMSD |
|---|---|---|---|
| `ar_t877a` | 2AX6 A HFT | T877A (LNCaP cells), hydroxyflutamide (antiandrogen that acts as agonist here), 1.5 A | -8.78, 0.57 A |
| `ar_w741l` | 1Z95 A 198 | W741L, R-bicalutamide: antagonist-type pocket, 1.8 A | -10.16, 0.57 A |
| `ar_h874y` | 2Q7K A TES | H874Y, testosterone, 1.8 A | -10.89, 0.31 A |
| `ar_f876l_t877a` | 8FH1 A DHT | F876L + T877A (enzalutamide resistance), 1.69 A; entry numbers +1 | -10.85, 0.40 A |
| `ar_l702h_h874y` | 8FH2 A DHT | L702H + H874Y, 1.59 A; numbers +1 | -11.21, 0.30 A |
| `ar_l702h_h874y_f876l_t877a` | 8FGY A DHT | all four, 2.2 A; numbers +1 | -10.90, 0.41 A |
| `esr1_antagonist` | 3ERT A OHT | wild type + 4-hydroxytamoxifen (helix 12 displaced), 1.9 A | -9.73, 1.35 A |
| `esr1_y537s` | 5DXE A EST | Y537S (constitutively active) + estradiol, 1.5 A; 3 S-methylthio-cysteines turned back into cysteines | -11.26, 0.61 A |
| `esr1_y537s_antagonist` | 7UJC A RAL | Y537S + raloxifene, 1.78 A (3 chain gaps) | -11.36, 0.78 A |
| `her2_yvma` | 8U8X A W9N | kinase domain, exon-20 YVMA insertion, 1.69 A (2 chain gaps) | -12.99, 1.59 A |

Not available as structures with a ligand in my 2026-12-07 survey: ESR1 D538G, HER2 point mutants (L755S, V777L; only the exon-20 insertion 8U8X, and 8VB5 which is mmCIF-only and was skipped). Other genes (PIK3CA, CDK4/6, AKT1, PARP1, CYP17A1, CYP19A1, PSMA) are in `data/targets/` but have no recipe. Not measured: enrichment of actives over decoys for any variant, Vina-GPU. The `rf` scorer's default training file `data/rf/{protein}_ligands.csv` exists only for `ar`.

## The docking code now lives in `scoring/vina.py`

Entry point there: `docking_score(protein, smiles, search_depth) -> float` (kcal/mol, lower = better; `FAILED_DOCKING_SCORE` 1000.0 on any failure). NOT memoized any more (the engine's `ScoreCache` does it).

Pipeline: `prepare_ligand` (`scrub.py` SMILES→SDF at pH 7, then `obabel -h --partialcharge eem` SDF→PDBQT, written under `result/<protein>_pdbqt/lig_<sha1[:12] of SMILES>_<pid>_<uuid8>.{sdf,pdbqt}`, unique per call) → `dock_ligand` (formerly `vina_multiprocessing`; in-process, no Pool) → `run_vinagpu(protein, ligand, config, receptor, search_depth)` (Vina-GPU, explicit `--search_depth`, `--thread` 8000) → on failure falls back to CPU `run_vina` → parse best affinity from stdout table (`extract_affinity_table_from_stdout`, `parse_affinity_values_from_table`). Temp ligand files are deleted in `finally`.

Expected input layout per protein `<p>`:
- `data/proteins/<p>/<p>_box.txt` Vina config (center, size, exhaustiveness)
- `data/proteins/<p>/<p>_structures/<receptor>.pdbqt` receptor; `<receptor>` comes from `vina.receptor_files[<p>]` of the config (currently `ar` -> `ar_2am9.pdbqt`, `her2` -> `her2_3pp0.pdbqt`, `esr1` -> `esr1_2yja.pdbqt`), default `<p>.pdbqt` for proteins not in the map.

## Known issues here
- ~~Receptor filename mismatch~~ FIXED 2026-12-02 via `RECEPTOR_FILES` (now `vina.receptor_files` of the config) (see root `CLAUDE.md` change log). An unknown protein, or a mapped file that is missing, still hits the receptor-not-found branch, which returns `None` and therefore a 1000.0 score.
- (FIXED 2026-12-03, step 4.1) `dock_ligand` no longer truncates/rewrites `docking/<protein>.txt` (old layout); the latest log of each process goes to `result/<protein>_pdbqt/last_docking_<pid>.txt`. Ligand temp files are unique per call and short (no race between concurrent docks of the same SMILES, no filename-length problem), so `VinaScorer.parallel_safe` is True. Concurrent Vina-GPU processes still share one GPU: tune `--workers`. `prepare_ligand(protein, smiles, pdbqt_path, sdf_path)` now takes the paths.
- Hard-coded cluster defaults for `vina.gpu_bin` / `vina.opencl_path` (`/scratch/prj/rcmb_drugsynthmc/...`) in `settings/config.py` (override them in the YAML file); `vina`, `scrub.py` must be on `PATH`.
- Failed GPU runs silently retry on CPU Vina, which is far slower and can mask a broken GPU setup (log lines only). A `todo` in `docking_score` (now in `scoring/vina.py`) already questions this.
- (FIXED 2026-12-03) the vestigial `num_files`/cluster loop was removed; temp files are now cleaned even when `prepare_ligand` fails half-way (the PDBQT used to leak).
- Tested against fake executables in `tests/fake_bin/` (`tests/test_docking.py`, which imports `scoring.vina`); real Vina/Vina-GPU/scrub.py/obabel have never been run in the dev environment.
- The 7 MB / 125 KB ChimeraX `.cxs` sessions under the protein folders are binary and tracked in git.
