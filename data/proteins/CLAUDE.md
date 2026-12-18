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

## The docking code lives in `scoring/vina.py`

`docking_score(protein, smiles, search_depth) -> float` (kcal/mol, lower = better; 1000.0 on any failure; not memoized, `ScoreCache` does it). Pipeline: `prepare_ligand` (`scrub.py` at pH 7 -> `obabel -h --partialcharge eem`, unique temp files under `result/<protein>_pdbqt/`) -> `dock_ligand` -> Vina-GPU (`vina.gpu_bin`, cluster default paths in `settings/config.py`; override in the YAML) with CPU `vina` as fallback (silent, slow; it can mask a broken GPU setup). The campaign's binding oracle does not use this pipeline: it prepares ligands with RDKit and docks with Uni-Dock / GNINA using the same receptor, box and the pocket file (`oracles/CLAUDE.md`).

Per protein `<p>`: `<p>_box.txt` (Vina config: center, size, exhaustiveness), `<p>_structures/<receptor>.pdbqt` (from `vina.receptor_files`), `<receptor stem>_pocket.pdb` (GenScore pocket), provenance json; HER2 also `boltz2.a3m` (the Boltz-2 alignment, rebuilt through the ColabFold API, see `evaluation/surrogates/CLAUDE.md`). `data/` is git-ignored: the files are regenerated with `python -m preprocessing.prepare_receptors` (network + `obabel`) or copied from the transfer bundle. The 7 MB / 125 KB ChimeraX `.cxs` sessions under the protein folders are binary and tracked in git.
