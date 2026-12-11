"""The configuration of a DSMC run: one `Config` object, read from a YAML file.

There are no command-line options besides `--config <file>`: every setting
(search, scorers, paths, game rules, backends) is a key of the YAML file. Keys
that the file does not name keep the default of the field below; `configs/default.yml`
lists every key with its default value and is the file to copy for a new experiment.

    python -m main.run_search --config configs/lazy_nmcs.yml

Layout of the YAML file: run / search settings are top-level keys; the settings of
a backend or of a subsystem are sections (`paths`, `game`, `graph`, `vina`, `aizynthfinder`,
`askcos`, `surrogate`, `product`). Unknown keys are an error (a typo never goes unnoticed).

NMCS runs one scorer per level: `level` sets the depth and `level_scorers` names
the scorer of single levels; see `resolve_level_scorers()` for how the unnamed
levels are filled in.

Process-wide state: the code reads paths, backend settings and game rules from the
*active* configuration (`active()`), which an entry point installs with
`activate()` (see `search.base.setup_process`). Pool workers are started with a copy
of it. When nothing was activated the defaults of `Config()` apply.
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import Dict, List, Optional

from graphgame.config import GraphGameConfig
from scoring.registry import SCORER_NAMES

# Valid values of the enumerated keys.
SEARCH_ALGORITHMS = ("nmcs", "nrpa")
GENERATORS = ("tokens", "graph")       # the move generator: the SMILES token game or the graph generator (graphgame)
TIE_BREAKS = ("none", "lipinski")
WIDTH_SAMPLINGS = ("uniform", "prior")
RESULT_MODES = ("best-terminal", "frame-best")

# The scorer of level 1 when `level_scorers` does not name it.
DEFAULT_LEVEL1_SCORER = "lipinski"
DEFAULT_NRPA_SCORER = "vina"
DEFAULT_BATCH_SIZE = 256
DEFAULT_NRPA_ITERATIONS = 100
DEFAULT_NRPA_MAX_MOLECULE_CALLS = 80000

# Keys only meaningful for one algorithm; naming them for the other one is an error.
NMCS_ONLY_FIELDS = (
    "level_scorers", "width", "width_sampling", "prune_ratio", "prune_playouts", "prune_window",
    "tie_break", "result", "best_secondary_scorer", "pool_estimates", "parallel_level", "batch_size", "harvest",
)
NRPA_ONLY_FIELDS = ("scorer", "nrpa_batch", "nrpa_iterations", "nrpa_max_molecule_calls")

# Sections of the YAML file. A section of a preset used by compare_methods is
# process-wide (one n-gram table, one set of folders and binaries for all presets).
SECTION_NAMES = ("paths", "game", "graph", "vina", "aizynthfinder", "askcos", "surrogate", "product", "oracle", "campaign")
PROCESS_WIDE_KEYS = SECTION_NAMES + ("ngrams_file", "generator")


# --------------------------------------------------------------------- sections
@dataclasses.dataclass
class PathsConfig:
    """Folders, relative to the working directory (the repo root) unless absolute."""
    result_dir: str = "result"               # result CSVs, traces, temporary ligand files
    checkpoint_dir: str = "checkpoint"       # --checkpoint files
    score_cache_dir: str = "score_cache"     # persistent score cache (JSONL shards)
    proteins_dir: str = "data/proteins"      # <protein>/<protein>_box.txt + receptor files
    ngrams_dir: str = "data/ngrams"          # folder of `ngrams_file`
    # `{protein}` and `{name}` (the run name: the config file's name) are replaced, so two configs never share these folders
    buffer_dir: str = "data/buffers/{protein}/{name}"   # labelled molecules of the surrogate / campaign (learning/buffer.py)
    model_dir: str = "data/models/{protein}/{name}"     # versions of the surrogate model (learning/store.py)


@dataclasses.dataclass
class GameConfig:
    """Rules of the molecule-building game (game.smiles_gen.State)."""
    ngram_len: int = 3                       # tokens of context of the n-gram heuristic
    pruning_move_tr: float = 0.001           # a move rarer than this (n-gram probability) is never offered
    # Every ring closure forms a cycle of min_ring_len..max_ring_len atoms (the smallest cycle through
    # the closing bond, measured on the molecule), whatever the values: nothing else is hard-coded.
    min_ring_len: int = 5
    max_ring_len: int = 7
    # Log-score of a move whose n-gram context was seen in the data but never followed by
    # that move (= effectively forbidden, not "unknown"). exp() of it must stay far below
    # pruning_move_tr (log 0.001 = -6.9), and it must be finite so that
    # heuristic_weight * score cannot produce +-inf in the softmax.
    unobserved_move_log_score: float = -50.0
    # Token budget: a molecule that has grown past this many tokens switches to finish mode (only the
    # moves that complete it are offered), so it is the size limit of most guided molecules. The Rust
    # original of the generator used 20, the cyanide version 60.
    max_tokens: int = 60
    # Free valence an atom needs for a ring to be opened on it: 3 = a carbon with one bond so far (the
    # generator has always done that), 4 = only the first atom. 2 (N could open rings, as in the Rust
    # original) is refused: the finishability search then runs away in some states (game/CLAUDE.md).
    ring_open_min_valence: int = 3
    # At most this many rings are open at the same time ("to avoid weirdly concatenated rings").
    max_open_rings: int = 2
    # Do the shortcut atoms (U = S(=O)(=O), M = S(=O), L = Cl, W = CF3) obey the bond table
    # (game/rules.py LEGAL_BONDS)? true (owner decision 2026-12-05): the table sees the element they
    # stand for (S, S, Cl, C), before and after them, so there is no S-Cl / S-S / N-Cl / O-Cl bond and
    # U / M can be followed by an atom (sulfonamides, sulfones). false: the behaviour of the original
    # generators: as a new atom they may attach to anything, and only another shortcut atom may follow
    # them (so U / M end a chain). See game/CLAUDE.md.
    shortcuts_use_bond_table: bool = True

    def __post_init__(self):
        if self.max_tokens < 1:
            raise ValueError("game.max_tokens must be >= 1")
        if not 3 <= self.ring_open_min_valence <= 4:
            raise ValueError("game.ring_open_min_valence must be 3 or 4 (a value of 2 was tried: the finishability "
                             "search then does not terminate in some states, see game/CLAUDE.md)")
        if not 1 <= self.max_open_rings <= 4:
            raise ValueError("game.max_open_rings must be between 1 and 4 (the values tested)")


# Prepared from PDB entries by `preprocessing.prepare_receptors` (2026-12-07): ar = 2AM9, esr1 = 2YJA, her2 = 3PP0. The receptors they
# replaced (`ar_ap.pdbqt`, `her2_kd.pdbqt`, of unknown origin) stay in the folders; name them here to use them.
# The variants (resistance mutants, antagonist state; `protein: ar_t877a` etc.) are prepared by the same script, see its TARGETS.
DEFAULT_RECEPTOR_FILES = {
    "ar": "ar_2am9.pdbqt", "her2": "her2_3pp0.pdbqt", "esr1": "esr1_2yja.pdbqt",
    "ar_t877a": "ar_2ax6.pdbqt", "ar_w741l": "ar_1z95.pdbqt", "ar_h874y": "ar_2q7k.pdbqt",
    "ar_f876l_t877a": "ar_8fh1.pdbqt", "ar_l702h_h874y": "ar_8fh2.pdbqt", "ar_l702h_h874y_f876l_t877a": "ar_8fgy.pdbqt",
    "esr1_antagonist": "esr1_3ert.pdbqt", "esr1_y537s": "esr1_5dxe.pdbqt", "esr1_y537s_antagonist": "esr1_7ujc.pdbqt",
    "her2_yvma": "her2_8u8x.pdbqt",
}


@dataclasses.dataclass
class VinaConfig:
    """AutoDock Vina / Vina-GPU docking (scoring.vina). The docking effort per ligand,
    `search_depth`, is a top-level key."""
    gpu_bin: str = (
        "/scratch/prj/rcmb_drugsynthmc/DrugSynthMC2/"
        "Vina-GPU-2.1/AutoDock-Vina-GPU-2.1/AutoDock-Vina-GPU-2-1"
    )
    opencl_path: str = "/scratch/prj/rcmb_drugsynthmc/DrugSynthMC2/Vina-GPU-2.1/AutoDock-Vina-GPU-2.1"
    gpu_threads: int = 8000                  # --thread passed to Vina-GPU
    timeout: float = 600.0                   # seconds per docking call
    # Receptor PDBQT inside <proteins_dir>/<protein>/<protein>_structures/; a protein that is
    # not listed uses "<protein>.pdbqt". Entries given in a YAML file are added to these.
    receptor_files: Dict[str, str] = dataclasses.field(default_factory=lambda: dict(DEFAULT_RECEPTOR_FILES))

    def __post_init__(self):
        if not isinstance(self.receptor_files, dict):
            raise ValueError(f"vina.receptor_files must be a mapping protein -> file, got {self.receptor_files!r}")
        self.receptor_files = {**DEFAULT_RECEPTOR_FILES, **self.receptor_files}
        if self.gpu_threads < 1 or self.timeout <= 0:
            raise ValueError("vina.gpu_threads must be >= 1 and vina.timeout > 0")


@dataclasses.dataclass
class AizynthConfig:
    """AiZynthFinder retrosynthesis (scoring.aizynth). The model and stock files are named
    in the AiZynthFinder config file (`configs/aizynth_config.yml`: `data/aizynth/...`);
    AiZynthFinder uses those paths as written, i.e. relative to the working directory."""
    config_path: str = "configs/aizynth_config.yml"
    stock: str = "zinc"                      # names declared in the AiZynthFinder config file
    policy: str = "uspto"
    iteration_limit: int = 25
    max_transforms: int = 3
    time_limit: float = 10.0                 # seconds of tree search per molecule

    def __post_init__(self):
        if not self.stock or not self.policy:
            raise ValueError("aizynthfinder.stock and aizynthfinder.policy must name entries of the AiZynthFinder config")
        if self.iteration_limit < 1 or self.max_transforms < 1 or self.time_limit <= 0:
            raise ValueError("aizynthfinder.iteration_limit / max_transforms must be >= 1 and time_limit > 0")


@dataclasses.dataclass
class AskcosConfig:
    """Self-hosted ASKCOS v2 server (scoring.askcos). Defaults follow the example script of
    askcos2_core, except the time budget per molecule, which is the main cost knob."""
    url: str = "http://localhost:9100"
    expansion_time: float = 5.0              # seconds of tree search per molecule
    max_depth: int = 6
    max_iterations: int = 500
    retro_model: str = "reaxys"              # template set of the server
    http_margin: float = 30.0                # seconds added to expansion_time for the HTTP timeout

    def __post_init__(self):
        if self.expansion_time <= 0 or self.http_margin < 0 or self.max_depth < 1 or self.max_iterations < 1:
            raise ValueError("askcos: expansion_time must be > 0, max_depth and max_iterations >= 1")


SURROGATE_KINDS = ("rf", "attentivefp", "chemberta")

# Direction of the label columns the oracles write (True: a higher raw value is better). `surrogate.maximize: null` reads it.
COLUMN_DIRECTIONS = {"pchembl": True, "sa_score": False, "unidock_affinity": False, "gnina_affinity": False,
                     "gnina_cnn_affinity": True, "gnina_cnn_score": True, "gnina_cnn_variance": False}
GENSCORE_COLUMN_PREFIXES = ("genscore_", "gnina_genscore_")           # every GenScore column: higher = better


def column_direction(column):
    """True when a higher value of the label column is better, False when lower is, None when the column is unknown."""
    if column in COLUMN_DIRECTIONS:
        return COLUMN_DIRECTIONS[column]
    return True if column.startswith(GENSCORE_COLUMN_PREFIXES) else None


@dataclasses.dataclass
class RfModelConfig:
    """Random forest on Morgan count fingerprints (`surrogate.kind: rf`); the uncertainty is the spread of the trees."""
    n_estimators: int = 300
    min_samples_leaf: int = 1
    # Features tried per split: "sqrt" / "log2" (fast: 0.3 s for 2 000 molecules) or a fraction in (0, 1] of the
    # fingerprint bits (1.0 = all of them, what the 2026-12-06 benchmark used; 40 times slower to fit).
    max_features: object = "sqrt"
    radius: int = 2                          # Morgan radius (2 = ECFP4)
    n_bits: int = 2048                       # fingerprint length (counts are kept)

    def __post_init__(self):
        if self.n_estimators < 1 or self.min_samples_leaf < 1 or self.radius < 0 or self.n_bits < 8:
            raise ValueError("surrogate.rf: n_estimators and min_samples_leaf must be >= 1, radius >= 0, n_bits >= 8")
        if isinstance(self.max_features, bool) or not (
                self.max_features in ("sqrt", "log2")
                or (isinstance(self.max_features, (int, float)) and 0 < self.max_features <= 1)):
            raise ValueError("surrogate.rf.max_features must be a fraction in (0, 1], 'sqrt' or 'log2'")


@dataclasses.dataclass
class NeuralTrainingConfig:
    """Training of ONE member of a neural ensemble (AdamW, Smooth-L1 loss on the standardised target). A share of the
    training molecules (`validation_fraction`, chosen by SMILES hash) picks the epoch with the lowest loss."""
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.2
    batch_size: int = 64
    epochs: int = 200                        # at most
    patience: int = 20                       # epochs without improvement of the validation loss before stopping
    validation_fraction: float = 0.1

    def __post_init__(self):
        if self.learning_rate <= 0 or self.weight_decay < 0 or not 0.0 <= self.dropout < 1.0:
            raise ValueError("surrogate: learning_rate must be > 0, weight_decay >= 0, dropout in [0, 1)")
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 1 or not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("surrogate: batch_size, epochs, patience must be >= 1, validation_fraction in (0, 1)")


@dataclasses.dataclass
class AttentiveFpConfig(NeuralTrainingConfig):
    """AttentiveFP graph network (`surrogate.kind: attentivefp`): attention over atoms and bonds, from scratch.
    Measured 2026-12-10 (2.4 M parameters, 5.6 k molecules): 80-100 s per member on the RTX 4060."""
    hidden_channels: int = 256
    num_layers: int = 4                      # message-passing layers
    num_timesteps: int = 3                   # attention steps of the graph-level readout

    def __post_init__(self):
        super().__post_init__()
        if self.hidden_channels < 1 or self.num_layers < 1 or self.num_timesteps < 1:
            raise ValueError("surrogate.attentivefp: hidden_channels, num_layers, num_timesteps must be >= 1")


@dataclasses.dataclass
class ChembertaConfig(NeuralTrainingConfig):
    """Pretrained SMILES transformer, fine-tuned (`surrogate.kind: chemberta`). The encoder learns at
    `learning_rate * encoder_lr_factor`, the new output head at `learning_rate`. Needs the pretrained weights (downloaded
    once from the Hugging Face hub into its cache)."""
    pretrained: str = "DeepChem/ChemBERTa-77M-MTR"     # 3.4 M parameters
    max_length: int = 256                    # tokens per molecule (longer SMILES are cut)
    encoder_lr_factor: float = 0.03

    def __post_init__(self):
        super().__post_init__()
        if not self.pretrained or self.max_length < 8 or self.encoder_lr_factor <= 0:
            raise ValueError("surrogate.chemberta: pretrained must be a model name, max_length >= 8, encoder_lr_factor > 0")


SURROGATE_DEVICES = ("auto", "cpu", "cuda")


@dataclasses.dataclass
class SurrogateConfig:
    """Learned stand-in for an expensive oracle (scoring.surrogate, learning/), trained on the labelled buffer
    (`paths.buffer_dir`) by `python -m learning.trainer`, stored in versions (`paths.model_dir`). The scorer `surrogate`
    predicts `target` and returns mean -/+ penalty * std. Kinds: `rf` (random forest on fingerprints), `attentivefp` (graph
    network), `chemberta` (fine-tuned transformer); the two networks are ensembles of `ensemble_size` members."""
    kind: str = "rf"                         # rf | attentivefp | chemberta
    target: str = "pchembl"                  # buffer column the model learns (an oracle's raw output)
    maximize: Optional[bool] = None          # True when a higher `target` is better; null = read from the column (COLUMN_DIRECTIONS)
    uncertainty_penalty: float = 0.0         # reward = mean - penalty * std (maximize) / mean + penalty * std (minimize)
    ensemble_size: int = 3                   # members of an attentivefp / chemberta ensemble (the std is their spread)
    rf: RfModelConfig = dataclasses.field(default_factory=RfModelConfig)
    attentivefp: AttentiveFpConfig = dataclasses.field(default_factory=AttentiveFpConfig)
    chemberta: ChembertaConfig = dataclasses.field(default_factory=ChembertaConfig)
    device: str = "auto"                     # where a network is TRAINED: auto (the GPU when there is one) | cpu | cuda
    predict_device: str = "cpu"              # where a network PREDICTS inside a search (cpu: every worker has its own copy)
    predict_threads: int = 1                 # CPU threads of a network prediction (the searches run in parallel processes)
    seed: int = 0                            # random_state of the models
    fit_jobs: int = 0                        # processes of a random-forest fit (0 = every CPU)
    holdout_fraction: float = 0.1            # share of the molecules kept out of training to measure the model (chosen by SMILES hash: stable)
    min_train: int = 20                      # fewest training molecules to fit at all
    version: Optional[int] = None            # model version the scorer uses; None = the newest when the scorer is built
    # Files imported into the buffer as `target` before every fit (idempotent): measured ligands, a first data set.
    # Each is a mapping `path` (`{protein}` allowed), `smiles_column`, `value_column`.
    training_files: list = dataclasses.field(default_factory=list)

    def __post_init__(self):
        for name, cls in (("rf", RfModelConfig), ("attentivefp", AttentiveFpConfig), ("chemberta", ChembertaConfig)):
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, _build(cls, value, f"surrogate.{name}"))
            elif not isinstance(value, cls):
                raise ValueError(f"surrogate.{name} must be a mapping, got {value!r}")
        if self.kind not in SURROGATE_KINDS:
            raise ValueError(f"surrogate.kind must be one of {list(SURROGATE_KINDS)}, got {self.kind!r}")
        if not self.target:
            raise ValueError("surrogate.target must name a column of the buffer")
        if self.maximize is None and column_direction(self.target) is None:
            raise ValueError(f"surrogate.maximize must be set (true: higher is better): the direction of the column "
                             f"{self.target!r} is not known")
        if self.uncertainty_penalty < 0:
            raise ValueError("surrogate.uncertainty_penalty must be >= 0")
        if self.ensemble_size < 1 or self.min_train < 2 or self.fit_jobs < 0 or self.predict_threads < 1:
            raise ValueError("surrogate: ensemble_size >= 1, min_train >= 2, fit_jobs >= 0, predict_threads >= 1")
        if self.device not in SURROGATE_DEVICES or self.predict_device not in SURROGATE_DEVICES:
            raise ValueError(f"surrogate.device and predict_device must be one of {list(SURROGATE_DEVICES)}")
        if not 0.0 <= self.holdout_fraction < 1.0:
            raise ValueError("surrogate.holdout_fraction must be in [0, 1)")
        if self.version is not None and self.version < 1:
            raise ValueError("surrogate.version must be >= 1 (or null for the newest)")
        if not isinstance(self.training_files, list):
            raise ValueError("surrogate.training_files must be a list of mappings")
        for i, entry in enumerate(self.training_files):
            if not isinstance(entry, dict) or set(entry) != {"path", "smiles_column", "value_column"}:
                raise ValueError(f"surrogate.training_files[{i}] must be a mapping with exactly the keys "
                                 "path, smiles_column, value_column")

    @property
    def higher_is_better(self):
        """True when a higher `target` is better (`maximize`, or the direction of the column)."""
        return column_direction(self.target) if self.maximize is None else self.maximize


PRODUCT_COMPONENT_KEYS = ("scorer", "worst", "best", "weight")


@dataclasses.dataclass
class ProductConfig:
    """Product scorer (scoring.product): the product of factors in [0, 1], one per component scorer. A
    component is a mapping `scorer` (any scorer but `product`), `worst` / `best` (the raw values of that scorer
    that give factor 0 and factor 1, linear in between, clipped; optional for the scorers that have a natural
    range: lipinski, aizynthfinder, askcos, sa_score) and `weight` (exponent of the factor, default 1)."""
    components: list = dataclasses.field(default_factory=list)
    # Smallest factor: with 0 (the pure product) one factor at its worst makes the whole product 0, so every
    # such molecule ties (e.g. every molecule AiZynthFinder cannot solve). A small floor keeps the other factors visible.
    floor: float = 0.0

    def __post_init__(self):
        if not isinstance(self.components, list):
            raise ValueError(f"product.components must be a list of mappings, got {self.components!r}")
        if not 0.0 <= self.floor < 1.0:
            raise ValueError("product.floor must be in [0, 1)")
        checked = []
        for i, entry in enumerate(self.components):
            where = f"product.components[{i}]"
            if not isinstance(entry, dict):
                raise ValueError(f"{where} must be a mapping with the keys {list(PRODUCT_COMPONENT_KEYS)}, got {entry!r}")
            unknown = set(entry) - set(PRODUCT_COMPONENT_KEYS)
            if unknown:
                raise ValueError(f"Unknown key(s) in {where}: {sorted(unknown)}")
            name = entry.get("scorer")
            if name not in SCORER_NAMES or name == "product":
                raise ValueError(f"{where}.scorer must be one of {[n for n in SCORER_NAMES if n != 'product']}, got {name!r}")
            worst, best = entry.get("worst"), entry.get("best")
            if (worst is None) != (best is None):
                raise ValueError(f"{where}: give both `worst` and `best`, or neither (the scorer's natural range)")
            if worst is not None and (worst == best or isinstance(worst, bool) or isinstance(best, bool)
                                      or not isinstance(worst, (int, float)) or not isinstance(best, (int, float))):
                raise ValueError(f"{where}: `worst` and `best` must be two different numbers")
            weight = entry.get("weight", 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not weight > 0:
                raise ValueError(f"{where}.weight must be a number > 0")
            checked.append({"scorer": name, "worst": worst, "best": best, "weight": float(weight)})
        self.components = checked


# Binding oracles = a docking engine (unidock | gnina) with or without GenScore on its poses, plus the SA score.
ORACLE_KINDS = ("unidock", "unidock_genscore", "gnina", "gnina_genscore", "sa_score")
GENSCORE_MODELS = ("GT_0.0_1", "GT_0.5_1", "GT_ft_0.5_1", "GT_ft_1.0_1", "GatedGCN_0.5_1", "GatedGCN_ft_0.5_1", "GatedGCN_ft_1.0_1")
UNIDOCK_MODES = ("fast", "balance", "detail")
GNINA_CNN_SCORING = ("none", "rescore", "refinement", "metrorescore", "metrorefine", "all")


@dataclasses.dataclass
class UnidockConfig:
    """Uni-Dock GPU docking (Vina scoring function) of a whole batch (kinds `unidock`, `unidock_genscore`). Column written:
    `unidock_affinity` (kcal/mol, of the best pose, lower = better)."""
    binary: str = "~/.cache/dsmc-benchmark/unidock/unidock"
    search_mode: str = "balance"             # effort: fast | balance | detail
    num_modes: int = 9                       # poses kept per ligand
    seed: int = 0                            # GPU runs are not bit-reproducible anyway
    dock_batch_size: int = 32                # ligands per Uni-Dock call (it segfaults on big batches of large ligands, see oracles/CLAUDE.md)
    large_ligand_atoms: int = 35             # a ligand with at least this many heavy atoms is "large"
    large_dock_batch_size: int = 3           # ligands per call for large ligands (measured 2026-12-10: 3 never crashed)
    # Uni-Dock crashes (exit -11, "exceed max torsion counts") on a ligand with 48 or more torsions: such ligands are
    # not docked (no label). Measured 2026-12-10: 7 of 40 molecules a surrogate-guided search proposed had 48-49 (all
    # others 35 or fewer), and each one cost a crash-halving cascade.
    max_torsions: int = 47

    def __post_init__(self):
        if self.search_mode not in UNIDOCK_MODES:
            raise ValueError(f"oracle.unidock.search_mode must be one of {list(UNIDOCK_MODES)}, got {self.search_mode!r}")
        if min(self.num_modes, self.dock_batch_size, self.large_dock_batch_size, self.large_ligand_atoms, self.max_torsions) < 1:
            raise ValueError("oracle.unidock: num_modes, dock_batch_size, large_dock_batch_size, large_ligand_atoms, max_torsions must be >= 1")


@dataclasses.dataclass
class GninaConfig:
    """GNINA (Vina-type docking + a CNN) in the Vina box of the protein (kinds `gnina`, `gnina_genscore`). It runs on the CPU
    cores and the GPU: about 9 s per molecule at exhaustiveness 8 on this machine (24 molecules, 12 cores), against about 1 s
    for Uni-Dock. Columns written (of the first pose, the one ranked first by `pose_sort_order`): `gnina_cnn_affinity`
    (predicted pK, higher = better), `gnina_cnn_score` (probability that the pose is a good one, higher = better),
    `gnina_cnn_variance`, `gnina_affinity` (Vina-type kcal/mol, lower = better)."""
    binary: str = "~/.cache/dsmc-benchmark/rescoring/gnina"
    exhaustiveness: int = 8                  # effort of the global search (the main cost knob)
    num_modes: int = 9                       # poses kept per ligand
    seed: int = 0
    box_margin: float = 0.0                  # Angstrom added on every side of the protein's Vina box (a large margin let the CNN pick poses outside the pocket)
    cnn_scoring: str = "rescore"             # none | rescore | refinement | metrorescore | metrorefine | all (GNINA's --cnn_scoring)
    cnn: str = ""                            # GNINA's --cnn (a built-in CNN or an ensemble); "" = its default ensemble
    pose_sort_order: str = "CNNscore"        # how GNINA ranks the poses: CNNscore | CNNaffinity | Energy
    dock_batch_size: int = 16                # ligands per GNINA call (one multi-molecule file)
    cpu: int = 0                             # CPU threads of GNINA (0 = all)

    def __post_init__(self):
        if self.cnn_scoring not in GNINA_CNN_SCORING:
            raise ValueError(f"oracle.gnina.cnn_scoring must be one of {list(GNINA_CNN_SCORING)}, got {self.cnn_scoring!r}")
        if self.pose_sort_order not in ("CNNscore", "CNNaffinity", "Energy"):
            raise ValueError("oracle.gnina.pose_sort_order must be CNNscore, CNNaffinity or Energy")
        if min(self.exhaustiveness, self.num_modes, self.dock_batch_size) < 1 or self.cpu < 0 or self.box_margin < 0:
            raise ValueError("oracle.gnina: exhaustiveness, num_modes, dock_batch_size >= 1, cpu >= 0, box_margin >= 0")


@dataclasses.dataclass
class GenscoreConfig:
    """GenScore on the poses of the docking engine (kinds `*_genscore`), in its own Python environment (a worker process
    that stays alive across batches). Columns: `genscore_<model>` / `genscore_mean` (higher = better; with GNINA the prefix is
    `gnina_genscore_`), and `*_best` when `score_poses` > 1. The pocket file comes from `preprocessing.prepare_receptors`."""
    models: list = dataclasses.field(default_factory=lambda: ["GT_0.0_1", "GT_ft_0.5_1", "GT_ft_1.0_1", "GatedGCN_ft_0.5_1"])
    score_poses: int = 1                     # GenScore scores the first N poses; the label uses the first
    python: str = "~/.cache/dsmc-benchmark/env-genscore/bin/python"      # interpreter of the GenScore environment
    repo: str = "~/.cache/dsmc-benchmark/rescoring/GenScore"             # clone of sc8668/GenScore with trained_models/

    def __post_init__(self):
        if not isinstance(self.models, list) or not self.models:
            raise ValueError("oracle.genscore.models must be a non-empty list of model names")
        unknown = [m for m in self.models if m not in GENSCORE_MODELS]
        if unknown:
            raise ValueError(f"oracle.genscore.models: unknown {unknown}; known: {list(GENSCORE_MODELS)}")
        if self.score_poses < 1:
            raise ValueError("oracle.genscore.score_poses must be >= 1")


ORACLE_SECTIONS = {"unidock": UnidockConfig, "gnina": GninaConfig, "genscore": GenscoreConfig}


@dataclasses.dataclass
class OracleConfig:
    """The oracles that label molecules for the surrogate (oracles/). `use` lists the kinds applied to every molecule;
    the keys below it are shared by the binding oracles (ligand preparation, batching) and the sub-sections hold the
    knobs of each tool. A binding kind is an engine with or without GenScore; at most one of `unidock` / `unidock_genscore`
    and one of `gnina` / `gnina_genscore` can be used (two engines side by side are fine)."""
    use: list = dataclasses.field(default_factory=lambda: ["unidock_genscore", "sa_score"])
    batch_size: int = 256                    # molecules labelled per round trip (preparation, docking calls, GenScore call)
    conformer_seed: int = 0                  # RDKit embedding seed of the ligand
    prep_workers: int = 4                    # processes preparing ligands (RDKit embedding + obabel)
    timeout: float = 3600.0                  # seconds per external call (one docking call, one GenScore batch)
    work_dir: str = ""                       # parent of the temporary batch folders ("" = the system temp directory)
    keep_files: bool = False                 # keep the batch folders (poses, logs) for inspection
    unidock: UnidockConfig = dataclasses.field(default_factory=UnidockConfig)
    gnina: GninaConfig = dataclasses.field(default_factory=GninaConfig)
    genscore: GenscoreConfig = dataclasses.field(default_factory=GenscoreConfig)

    def __post_init__(self):
        for name, cls in ORACLE_SECTIONS.items():
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, _build(cls, value, f"oracle.{name}"))
            elif not isinstance(value, cls):
                raise ValueError(f"oracle.{name} must be a mapping, got {value!r}")
        if min(self.batch_size, self.prep_workers) < 1 or self.timeout <= 0:
            raise ValueError("oracle: batch_size and prep_workers must be >= 1, timeout > 0")
        if not isinstance(self.use, list) or not self.use or len(set(self.use)) != len(self.use):
            raise ValueError("oracle.use must be a non-empty list of distinct oracle kinds")
        unknown = [k for k in self.use if k not in ORACLE_KINDS]
        if unknown:
            raise ValueError(f"oracle.use: unknown {unknown}; known: {list(ORACLE_KINDS)}")
        for engine in ("unidock", "gnina"):
            if f"{engine}" in self.use and f"{engine}_genscore" in self.use:
                raise ValueError(f"oracle.use: {engine} and {engine}_genscore write the same columns, use only the second")
        if any(k.endswith("_genscore") for k in self.use):
            for engine in ("unidock", "gnina"):
                if f"{engine}_genscore" in self.use and self.genscore.score_poses > getattr(self, engine).num_modes:
                    raise ValueError(f"oracle.genscore.score_poses cannot exceed oracle.{engine}.num_modes")


@dataclasses.dataclass
class LabelBudget:
    """Molecules labelled per round, by how they are chosen (learning/acquisition.py): `top` = best predicted reward,
    `uncertain` = largest ensemble spread among the rest, `random` = uniform among the rest (the unbiased test of the model)."""
    top: int = 300
    uncertain: int = 150
    random: int = 50

    def __post_init__(self):
        if min(self.top, self.uncertain, self.random) < 0 or self.top + self.uncertain + self.random < 1:
            raise ValueError("campaign.label_per_round: top, uncertain, random must be >= 0 and not all 0")


@dataclasses.dataclass
class CampaignConfig:
    """The active-learning loop (campaign/): rounds of generate (independent NMCS searches with the surrogate as scorer),
    label (acquisition + oracles -> buffer), train (new surrogate version). The searches use the top-level keys (`level`,
    `level_scorers`, `width`, `harvest`, ...); with `harvest` > 0 each search offers its best distinct molecules as
    candidates, not only the one it returns."""
    rounds: int = 10                         # search rounds (a round 0 that labels playouts comes first when there is no model yet)
    molecules_per_round: int = 200           # independent searches per round
    generation_workers: Optional[int] = None  # processes running searches; None = CPU count
    label_per_round: LabelBudget = dataclasses.field(default_factory=LabelBudget)
    bootstrap_molecules: int = 2000          # round 0: random playouts labelled to train the first model
    state_dir: str = "campaign/{protein}/{name}"    # round files, state.json, rounds.jsonl, report.md, <name>.log

    def __post_init__(self):
        if isinstance(self.label_per_round, dict):
            self.label_per_round = _build(LabelBudget, self.label_per_round, "campaign.label_per_round")
        elif not isinstance(self.label_per_round, LabelBudget):
            raise ValueError(f"campaign.label_per_round must be a mapping, got {self.label_per_round!r}")
        if self.rounds < 0 or self.molecules_per_round < 1 or self.bootstrap_molecules < 1:
            raise ValueError("campaign: rounds >= 0, molecules_per_round >= 1, bootstrap_molecules >= 1")
        if self.generation_workers is not None and self.generation_workers < 1:
            raise ValueError("campaign.generation_workers must be >= 1 (or null for the CPU count)")


_SECTION_CLASSES = {
    "paths": PathsConfig,
    "game": GameConfig,
    "graph": GraphGameConfig,
    "vina": VinaConfig,
    "aizynthfinder": AizynthConfig,
    "askcos": AskcosConfig,
    "surrogate": SurrogateConfig,
    "product": ProductConfig,
    "oracle": OracleConfig,
    "campaign": CampaignConfig,
}


def cpu_count() -> int:
    return os.cpu_count() or 1


# Every process that scores with AiZynthFinder holds the models and the ZINC stock: measured
# 2026-12-04 about 2.3 GB resident, 5 GB at the peak while the stock loads (all workers load
# at the same time).
AIZYNTH_PROCESS_GB = 5.0
MEMORY_USABLE = 0.8          # share of the available memory the default worker count may plan for


def available_memory_gb() -> Optional[float]:
    """Memory available to new processes (Linux `MemAvailable`), None when it cannot be read."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError, IndexError):
        pass
    return None


def resolve_level_scorers(level: int, overrides: Optional[Dict[int, str]] = None) -> List[str]:
    """Scorer name of every NMCS level, index 0 = level 1.

    Level 1 is `overrides[1]` or "lipinski"; any other level is `overrides[l]`
    or the scorer of the level below. Examples (level 3):
        {}                        -> lipinski, lipinski, lipinski
        {2: "aizynthfinder"}      -> lipinski, aizynthfinder, aizynthfinder
        {1: "vina", 3: "lipinski"} -> vina, vina, lipinski
    """
    overrides = overrides or {}
    for key, name in overrides.items():
        if not isinstance(key, int) or key < 1:
            raise ValueError(f"level_scorers keys are levels 1..N, got {key!r}")
        if key > level:
            raise ValueError(f"level_scorers names level {key} but the search only has {level} level(s) (level: {level})")
        if name not in SCORER_NAMES:
            raise ValueError(f"unknown scorer {name!r} for level {key}; choose from {', '.join(SCORER_NAMES)}")
    names = []
    for lvl in range(1, level + 1):
        if lvl in overrides:
            names.append(overrides[lvl])
        elif lvl == 1:
            names.append(DEFAULT_LEVEL1_SCORER)
        else:
            names.append(names[-1])
    return names


def _normalise_level_scorers(raw) -> Dict[int, str]:
    """YAML gives `{1: vina}` (int keys) or `{"1": vina}`; accept both."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"level_scorers must be a mapping level -> scorer, got {raw!r}")
    out = {}
    for key, name in raw.items():
        try:
            out[int(key)] = name
        except (TypeError, ValueError):
            raise ValueError(f"level_scorers key {key!r} is not a level number") from None
    return out


# ----------------------------------------------------------------------- Config
@dataclasses.dataclass
class Config:
    # ---- run
    protein: str = "ar"                      # docking target: data/proteins/<protein>/
    algorithm: str = "nmcs"                  # nmcs | nrpa
    generator: str = "tokens"                # tokens (SMILES token game, `game` section) | graph (graph generator, `graph` section)
    level: int = 4                           # nesting depth of the search
    count: int = 1000                        # molecules to generate (run_search) / per preset (compare_methods)
    run: int = 1                             # run number: only labels the result / checkpoint names (not a seed)
    name: Optional[str] = dataclasses.field(default=None, compare=False)   # run name: file stem of the YAML (set by from_yaml); null = "default"
    seed: Optional[int] = None               # seeds the random streams (run_search; campaign: every search and the acquisition); None = unseeded
    checkpoint: bool = False                 # save / resume progress (run_search); off = always start from scratch
    checkpoint_interval: float = 900.0       # seconds between automatic mid-search checkpoints
    max_consecutive_failures: int = 50       # abort after this many molecules in a row without a valid result
    failure_warning_interval: int = 50       # log a warning every this many consecutive failures
    ngrams_file: str = "ngram_db_app_inv.json"  # n-gram statistics, looked up in paths.ngrams_dir
    # ---- search effort and parallelism
    heuristic_weight: float = 1.0            # weight of the n-gram heuristic in playouts (0 = uniform)
    timeout: float = 0.0                     # seconds per molecule, 0 = none
    search_depth: int = 16                   # Vina(-GPU) docking effort per ligand
    persistent_cache: bool = False           # share scores between processes / runs (JSONL shards)
    workers: Optional[int] = None            # worker processes of the shared pool; None = CPU count, 1 = no pool

    # ---- NMCS only (None = not given; __post_init__ fills the NMCS defaults) ----
    level_scorers: Optional[Dict[int, str]] = None  # {level: scorer}, see resolve_level_scorers
    width: Optional[int] = None              # candidates sampled per node, 0 = every legal move
    width_sampling: Optional[str] = None     # uniform (with replacement) | prior (distinct moves, weighted by the playout prior)
    prune_ratio: Optional[float] = None      # None = no pruning; else lazy-NMCS threshold ratio
    prune_playouts: Optional[int] = None     # estimate playouts per candidate (pruning only)
    prune_window: Optional[int] = None       # sliding-mean window, 0 = cumulative (pruning only)
    tie_break: Optional[str] = None          # none | lipinski
    result: Optional[str] = None             # best-terminal | frame-best
    best_secondary_scorer: Optional[str] = None  # best-terminal tie scorer (default: level-1 scorer)
    batch_size: Optional[int] = None         # molecules scored per batch call (BATCH-kind scorers); default 256
    harvest: Optional[int] = None            # keep the best N distinct terminal molecules a search sees (0 = off, default)
    # Opt-in parallel variants (pool workers; RNG streams differ from the serial search):
    pool_estimates: Optional[bool] = None    # pruning estimate playouts of a node's candidates in the pool
    parallel_level: Optional[int] = None     # run the level-K sub-searches of a level K+1 node concurrently (0 = off)

    # ---- NRPA only ----
    scorer: Optional[str] = None             # default vina
    nrpa_batch: Optional[int] = None         # level-1 playouts per pool batch (1 = the original serial algorithm)
    nrpa_iterations: Optional[int] = None    # iterations per nesting level (default 100)
    nrpa_max_molecule_calls: Optional[int] = None  # playout budget of one search (default 80000)

    # ---- sections ----
    paths: PathsConfig = dataclasses.field(default_factory=PathsConfig)
    game: GameConfig = dataclasses.field(default_factory=GameConfig)
    graph: GraphGameConfig = dataclasses.field(default_factory=GraphGameConfig)
    vina: VinaConfig = dataclasses.field(default_factory=VinaConfig)
    aizynthfinder: AizynthConfig = dataclasses.field(default_factory=AizynthConfig)
    askcos: AskcosConfig = dataclasses.field(default_factory=AskcosConfig)
    surrogate: SurrogateConfig = dataclasses.field(default_factory=SurrogateConfig)
    product: ProductConfig = dataclasses.field(default_factory=ProductConfig)
    oracle: OracleConfig = dataclasses.field(default_factory=OracleConfig)
    campaign: CampaignConfig = dataclasses.field(default_factory=CampaignConfig)

    def __post_init__(self):
        # a section given as a plain mapping (Config(vina={"gpu_threads": 1}))
        for name, cls in _SECTION_CLASSES.items():
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, _build(cls, value, name))
            elif not isinstance(value, cls):
                raise ValueError(f"{name} must be a mapping, got {value!r}")
        if self.name is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", str(self.name)):
            raise ValueError(f"name must be letters, digits, '_', '.', '-' (it names folders and files), got {self.name!r}")
        if self.algorithm not in SEARCH_ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm {self.algorithm!r}; expected one of {list(SEARCH_ALGORITHMS)}"
            )
        if self.generator not in GENERATORS:
            raise ValueError(f"Unknown generator {self.generator!r}; expected one of {list(GENERATORS)}")
        if self.level < 1:
            raise ValueError(f"level must be >= 1, got {self.level}")
        if self.count < 1:
            raise ValueError(f"count must be >= 1, got {self.count}")
        if self.workers is not None and self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}")
        if self.max_consecutive_failures < 1 or self.failure_warning_interval < 1:
            raise ValueError("max_consecutive_failures and failure_warning_interval must be >= 1")
        if self.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be > 0")
        if not self.ngrams_file:
            raise ValueError("ngrams_file must name a file of paths.ngrams_dir")
        self.level_scorers = _normalise_level_scorers(self.level_scorers)
        if self.algorithm == "nrpa":
            self._validate_nrpa()
        else:
            self._validate_nmcs()
        if "product" in self.named_scorers() and not self.product.components:
            raise ValueError("the `product` scorer is used but product.components is empty: list the scorers to multiply")

    def _validate_nrpa(self):
        given = [f for f in NMCS_ONLY_FIELDS
                 if getattr(self, f) not in (None, {})]
        if given:
            raise ValueError(f"{', '.join(given)} only apply to algorithm nmcs, not nrpa")
        if self.scorer is None:
            self.scorer = DEFAULT_NRPA_SCORER
        if self.nrpa_batch is None:
            self.nrpa_batch = 1
        if self.nrpa_iterations is None:
            self.nrpa_iterations = DEFAULT_NRPA_ITERATIONS
        if self.nrpa_max_molecule_calls is None:
            self.nrpa_max_molecule_calls = DEFAULT_NRPA_MAX_MOLECULE_CALLS
        if self.nrpa_batch < 1:
            raise ValueError("nrpa_batch must be >= 1")
        if self.nrpa_iterations < 1 or self.nrpa_max_molecule_calls < 1:
            raise ValueError("nrpa_iterations and nrpa_max_molecule_calls must be >= 1")
        if self.scorer not in SCORER_NAMES:
            raise ValueError(f"unknown scorer {self.scorer!r}; choose from {', '.join(SCORER_NAMES)}")
        self.level_scorers = None

    def _validate_nmcs(self):
        given = [f for f in NRPA_ONLY_FIELDS if getattr(self, f) is not None]
        if given:
            raise ValueError(f"{', '.join(given)} only apply to algorithm nrpa"
                             + ("; use level_scorers for nmcs" if "scorer" in given else ""))
        resolve_level_scorers(self.level, self.level_scorers)  # validates keys and names
        if self.prune_ratio is None:
            stray = [f for f in ("prune_playouts", "prune_window") if getattr(self, f) is not None]
            if stray:
                raise ValueError(f"{', '.join(stray)} need prune_ratio (pruning is off without it)")
        else:
            if self.prune_playouts is None:
                self.prune_playouts = 1
            if self.prune_window is None:
                self.prune_window = 0
            if self.prune_playouts < 0 or self.prune_window < 0:
                raise ValueError("prune_playouts and prune_window must be >= 0")
        if self.batch_size is None:
            self.batch_size = DEFAULT_BATCH_SIZE
        if self.harvest is None:
            self.harvest = 0
        if self.batch_size < 1 or self.harvest < 0:
            raise ValueError("batch_size must be >= 1 and harvest >= 0")
        if self.pool_estimates is None:
            self.pool_estimates = False
        if self.pool_estimates and not (self.prune_ratio is not None and self.prune_playouts >= 1):
            raise ValueError("pool_estimates needs prune_ratio and prune_playouts >= 1")
        if self.parallel_level is None:
            self.parallel_level = 0
        if not 0 <= self.parallel_level < self.level:
            raise ValueError(f"parallel_level must be 0 (off) or 1..{self.level - 1} (the search has {self.level} level(s))")
        if self.width is None:
            self.width = 0
        if self.width < 0:
            raise ValueError("width must be >= 0")
        if self.width_sampling is None:
            self.width_sampling = "uniform"
        if self.width_sampling not in WIDTH_SAMPLINGS:
            raise ValueError(f"width_sampling must be one of {list(WIDTH_SAMPLINGS)}, got {self.width_sampling!r}")
        if self.width_sampling == "prior" and self.width == 0:
            raise ValueError("width_sampling: prior needs width > 0 (width 0 tries every legal move)")
        if self.tie_break is None:
            self.tie_break = "none"
        if self.result is None:
            self.result = "best-terminal"
        if self.tie_break not in TIE_BREAKS:
            raise ValueError(f"tie_break must be one of {list(TIE_BREAKS)}, got {self.tie_break!r}")
        if self.result not in RESULT_MODES:
            raise ValueError(f"result must be one of {list(RESULT_MODES)}, got {self.result!r}")
        if self.best_secondary_scorer is not None:
            if self.best_secondary_scorer not in SCORER_NAMES:
                raise ValueError(f"unknown scorer {self.best_secondary_scorer!r} for best_secondary_scorer")
            if self.result != "best-terminal":
                raise ValueError("best_secondary_scorer only applies with result: best-terminal")
        self.level_scorers = {k: v for k, v in sorted(self.level_scorers.items())}

    # ------------------------------------------------------------------ helpers
    @property
    def pruning(self) -> bool:
        return self.prune_ratio is not None

    def named_scorers(self) -> set:
        """The scorers the run names: the level scorers (NMCS) or `scorer` (NRPA), and the best-terminal
        tie scorer. A `product` stands for itself; `used_scorers()` also lists its components."""
        names = set(self.resolved_level_scorers()) if self.algorithm == "nmcs" else {self.scorer}
        if self.algorithm == "nmcs" and self.result == "best-terminal":
            names.add(self.secondary_scorer_name())
        return names

    def used_scorers(self) -> set:
        """`named_scorers()` with every `product` replaced by its components."""
        names = self.named_scorers()
        if "product" in names:
            names = (names - {"product"}) | {c["scorer"] for c in self.product.components}
        return names

    def uses_aizynthfinder(self) -> bool:
        """True when AiZynthFinder scores the search (a level scorer, the NRPA scorer, or a factor of a product)."""
        names = self.resolved_level_scorers() if self.algorithm == "nmcs" else [self.scorer]
        return "aizynthfinder" in names or ("product" in names and "aizynthfinder" in self.used_scorers())

    def memory_worker_cap(self) -> Optional[int]:
        """How many AiZynthFinder processes fit in the available memory (None = no limit known
        or AiZynthFinder is not used). At least 1."""
        available = available_memory_gb()
        if available is None or not self.uses_aizynthfinder():
            return None
        return max(1, int(available * MEMORY_USABLE // AIZYNTH_PROCESS_GB))

    @property
    def run_name(self) -> str:
        """Name of this run = the config file's name (`campaign.yml` -> `campaign`); it keeps models, buffers and logs of different configs apart."""
        return self.name or "default"

    def run_path(self, template: str) -> str:
        """`template` with `{protein}` and `{name}` replaced (paths.buffer_dir, paths.model_dir, campaign.state_dir)."""
        return template.replace("{protein}", self.protein).replace("{name}", self.run_name)

    def pool_size(self) -> int:
        """Worker processes of the shared pool (1 = everything runs in the main process).
        `workers` is used as given; when it is not set the pool has one worker per CPU, but
        no more than the memory allows when AiZynthFinder is a scorer (each worker loads it)."""
        if self.workers is not None:
            return self.workers
        cap = self.memory_worker_cap()
        return min(cpu_count(), cap) if cap is not None else cpu_count()

    def ngrams_path(self) -> str:
        """The n-gram file: `ngrams_file` looked up in `paths.ngrams_dir` (an absolute path is kept)."""
        return os.path.join(self.paths.ngrams_dir, self.ngrams_file)

    def resolved_level_scorers(self) -> List[str]:
        """NMCS: scorer name per level (index 0 = level 1)."""
        return resolve_level_scorers(self.level, self.level_scorers)

    def secondary_scorer_name(self) -> str:
        return self.best_secondary_scorer or self.resolved_level_scorers()[0]

    def describe(self) -> str:
        """Multi-line summary logged at start (includes the per-level table)."""
        lines = [
            f"Run name:   {self.run_name}",
            f"Protein:    {self.protein}",
            f"Algorithm:  {self.algorithm}",
            f"Level:      {self.level}",
            f"Molecules:  {self.count}",
            f"Run:        {self.run}",
            (f"Generator:  graph (reference {self.graph.reference}, min count {self.graph.min_count}, "
             f"weight {self.graph.min_mol_weight:g}-{self.graph.max_mol_weight:g} Da, prior {'on' if self.graph.use_prior else 'off'})"
             if self.generator == "graph" else f"N-grams:    {self.ngrams_path()}"),
            f"Heuristic weight: {self.heuristic_weight}   Timeout: {self.timeout}   Vina search depth: {self.search_depth}",
        ]
        if self.algorithm == "nrpa":
            lines.append(f"Scorer:     {self.scorer} (tie-break: lipinski)   Batch: {self.nrpa_batch}   "
                         f"Iterations/level: {self.nrpa_iterations}   Call limit: {self.nrpa_max_molecule_calls}")
        else:
            names = self.resolved_level_scorers()
            for lvl in range(self.level, 0, -1):
                src = "set" if lvl in self.level_scorers else "inherited" if lvl > 1 else "default"
                lines.append(f"  level {lvl}: {names[lvl - 1]} ({src})")
            lines.append(
                f"Width: {(str(self.width) + (' by prior, distinct' if self.width_sampling == 'prior' else ' uniform, with replacement')) if self.width else 'all legal moves'}   Batch: {self.batch_size}   Harvest: {self.harvest or 'off'}   "
                f"Tie-break: {self.tie_break}   "
                f"Result: {self.result}"
                + (f" (ties on {self.secondary_scorer_name()})" if self.result == "best-terminal" else "")
            )
            if self.pruning:
                lines.append(
                    f"Pruning: ratio {self.prune_ratio}, {self.prune_playouts} estimate playout(s), "
                    f"window {self.prune_window or 'cumulative'}"
                )
            else:
                lines.append("Pruning: off")
            if self.pool_estimates or self.parallel_level:
                lines.append(f"Pool variants: estimates {'on' if self.pool_estimates else 'off'}, "
                             f"parallel level {self.parallel_level or 'off'}")
        if self.workers is not None:
            workers = str(self.workers)
        elif self.pool_size() < cpu_count():
            workers = f"{self.pool_size()} (CPU count {cpu_count()}, limited by memory: AiZynthFinder needs ~{AIZYNTH_PROCESS_GB:g} GB per worker)"
        else:
            workers = f"{self.pool_size()} (CPU count)"
        if "product" in self.named_scorers():
            lines.append("Product scorer: " + " x ".join(
                f"{c['scorer']}" + ("" if c["worst"] is None else f"[{c['worst']:g}->0, {c['best']:g}->1]")
                + ("" if c["weight"] == 1.0 else f"^{c['weight']:g}") for c in self.product.components)
                + (f"   floor {self.product.floor:g}" if self.product.floor else ""))
        if "surrogate" in self.used_scorers():
            sg = self.surrogate
            detail = (f"Morgan r{sg.rf.radius} {sg.rf.n_bits} bits, {sg.rf.n_estimators} trees" if sg.kind == "rf"
                      else f"ensemble of {sg.ensemble_size}, trained on {sg.device}, predicts on {sg.predict_device}")
            lines.append(f"Surrogate: {sg.kind} on {sg.target} ({'higher' if sg.higher_is_better else 'lower'} = better), {detail}, "
                         f"penalty {sg.uncertainty_penalty:g} x std, model {self.run_path(self.paths.model_dir)} "
                         f"version {sg.version or 'newest'}")
        lines.append(f"Persistent score cache: {'on' if self.persistent_cache else 'off'}   Workers: {workers}")
        cap = self.memory_worker_cap()
        if self.workers is not None and cap is not None and self.workers > cap:
            lines.append(f"WARNING: {self.workers} workers with AiZynthFinder need about "
                         f"{self.workers * AIZYNTH_PROCESS_GB:g} GB; only {available_memory_gb():.1f} GB are available "
                         f"(about {cap} workers fit). The system may kill the run: lower `workers`.")
        return "\n".join(lines)

    def fingerprint(self) -> dict:
        """What must be identical for a checkpoint to be resumable (not the
        timeout, run number or anything that only changes logging)."""
        data = {
            "algorithm": self.algorithm,
            "protein": self.protein,
            "level": self.level,
            "search_depth": self.search_depth,
            "heuristic_weight": self.heuristic_weight,
            "generator": self.generator,
            "game": dataclasses.asdict(self.game),      # a search must resume under the same rules of the game
            "ngrams_file": self.ngrams_file,
        }
        if self.generator == "graph":
            data["graph"] = dataclasses.asdict(self.graph)
        if "surrogate" in self.used_scorers():
            # where / how fast a model runs does not change what it computes
            data["surrogate"] = {k: v for k, v in dataclasses.asdict(self.surrogate).items()
                                 if k not in ("device", "predict_device", "predict_threads", "fit_jobs")}
        if "product" in self.named_scorers():
            data["product"] = dataclasses.asdict(self.product)
        if self.algorithm == "nrpa":
            data["scorer"] = self.scorer
            data["nrpa_batch"] = self.nrpa_batch
            data["nrpa_iterations"] = self.nrpa_iterations
            data["nrpa_max_molecule_calls"] = self.nrpa_max_molecule_calls
        else:
            if self.width_sampling != "uniform":
                data["width_sampling"] = self.width_sampling
            data.update(
                level_scorers=self.resolved_level_scorers(),
                width=self.width,
                prune_ratio=self.prune_ratio,
                prune_playouts=self.prune_playouts,
                prune_window=self.prune_window,
                tie_break=self.tie_break,
                result=self.result,
                pool_estimates=self.pool_estimates,
                parallel_level=self.parallel_level,
                harvest=self.harvest,
                secondary=self.secondary_scorer_name() if self.result == "best-terminal" else None,
            )
        return data

    # ----------------------------------------------------------------- loading
    @classmethod
    def from_dict(cls, data: Optional[dict], where: str = "config") -> "Config":
        """Build a Config from a mapping (the contents of a YAML file); keys that are
        missing keep their default, unknown keys are an error."""
        return _build(cls, data or {}, where)

    @classmethod
    def from_yaml(cls, path) -> "Config":
        """Read a YAML file (a path, or the name of a file in `configs/`, see `find_config`)."""
        found = find_config(path)
        data = dict(read_yaml(found) or {})
        if data.get("name") is None:
            data["name"] = os.path.splitext(os.path.basename(found))[0]
        return cls.from_dict(data, where=found)


def _build(cls, data, where):
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be a mapping of keys to values, got {data!r}")
    valid = {field.name for field in dataclasses.fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"Unknown key(s) in {where}: {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        if cls is Config and key in _SECTION_CLASSES:
            kwargs[key] = _build(_SECTION_CLASSES[key], {} if value is None else value, f"{where}.{key}")
        else:
            kwargs[key] = value
    return cls(**kwargs)


def find_config(name) -> str:
    """Path of the config file `name`: the path itself when it exists, else the file of
    that name in `configs/` (with or without the `.yml` suffix)."""
    name = os.fspath(name)
    candidates = [name, os.path.join("configs", name), os.path.join("configs", name + ".yml")]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"config file not found: {name!r} (looked for {', '.join(candidates)})")


def read_yaml(path) -> dict:
    import yaml  # only needed when a config file is actually read

    with open(path) as f:
        loaded = yaml.safe_load(f)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping of keys to values")
    return loaded


# ------------------------------------------------------------- active configuration
_active: Optional[Config] = None


def active() -> Config:
    """The configuration this process runs with (the defaults when none was activated)."""
    global _active
    if _active is None:
        _active = Config()
    return _active


def activate(config: Config) -> Config:
    """Make `config` the process-wide configuration read by the scorers, the result
    writer, the checkpoints and the game. Returns it."""
    global _active
    _active = config
    return config
