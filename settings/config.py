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
SEARCH_ALGORITHMS = ("nmcs", "nrpa", "gnrpa", "puct", "sample")
GENERATORS = ("tokens", "graph")       # the move generator: the SMILES token game or the graph generator (graphgame)
TIE_BREAKS = ("none", "lipinski")
WIDTH_SAMPLINGS = ("uniform", "prior")
RESULT_MODES = ("best-terminal", "frame-best")
GNRPA_ADAPT = ("always", "improvement")
PUCT_ROLLOUTS = ("net", "prior", "none")
PUCT_PLAY = ("tree", "episode")
NET_HEADS = ("single", "per_target")
NET_VALUE_TARGETS = ("best", "mean", "outcome")
NET_OUTCOMES = ("leaf", "oracle")
GNRPA_TABLES = ("global", "coarse", "full", "shape")
GNRPA_RATES = {"global": 0.2, "coarse": 0.3, "full": 0.5, "shape": 0.0}      # default shares of alpha; a table with rate 0 is not used (shape: opt-in, no gain measured)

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
    policy_dir: str = "data/policies/{protein}/{name}"  # versions of the search policy + its replay cache (learning/policy_fit.py)
    net_dir: str = "data/nets/{protein}/{name}"         # versions of the PUCT policy/value network + the search samples it trains on (learning/netpolicy.py)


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
    "egfr": "egfr_1m17.pdbqt", "cdk6": "cdk6_5l2s.pdbqt", "akt1": "akt1_4gv1.pdbqt", "parp1": "parp1_7kk4.pdbqt",   # control proteins of the protein-swap test, never a campaign target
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
COLUMN_DIRECTIONS = {"pchembl": True, "sa_score": False, "qed": True, "unidock_affinity": False, "gnina_affinity": False,
                     "gnina_cnn_affinity": True, "gnina_cnn_score": True, "gnina_cnn_variance": False,
                     "unidock_cnn_affinity": True, "unidock_cnn_score": True, "unidock_cnn_variance": False,
                     "boltz2_prob": True, "boltz2_pic50": True, "binding_consensus": True}
CONSENSUS_COLUMN = "binding_consensus"      # the derived label of `oracle.consensus` (higher = better, 0..1)
# `policy.target: product`: the policy learns the search's own reward (the `product` section) evaluated on the labelled
# molecules. Component scorer -> (buffer column, natural (worst, best)); the surrogate's component is the label itself.
POLICY_PRODUCT = "product"
POLICY_PRODUCT_COLUMNS = {"sa_score": ("sa_score", (10.0, 1.0)), "qed": ("qed", (0.0, 1.0))}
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
    warm_patience: int = 3                   # the same when the member continues from the previous version's weights (`surrogate.warm_start`)
    validation_fraction: float = 0.1

    def __post_init__(self):
        if self.learning_rate <= 0 or self.weight_decay < 0 or not 0.0 <= self.dropout < 1.0:
            raise ValueError("surrogate: learning_rate must be > 0, weight_decay >= 0, dropout in [0, 1)")
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 1 or self.warm_patience < 1 or not 0.0 < self.validation_fraction < 1.0:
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
    baseline: str = "none"                   # none | size: learn target MINUS what the prior's playouts score at that size (learning/baseline.py)
    baseline_window: int = 2                 # size baseline: heavy atoms more or fewer that count as the same size
    baseline_min: int = 10                   # size baseline: fewest reference molecules in a window (it is widened until it has them)
    warm_start: bool = False                 # attentivefp / chemberta: train on from the newest stored version's weights (and its target scale) instead of
                                             # from scratch; the old weights are kept if the retraining does not beat them on the validation molecules
    window_rounds: int = 0                   # fit on the molecules labelled in the newest K rounds only (0 = the whole buffer): a constant cost
                                             # per round, but the model forgets older regions (and the imported / round-0 molecules). The size
                                             # baseline is still fitted on the round-0 reference of the whole buffer.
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
    member_jobs: int = 1                     # attentivefp / chemberta: members trained at the same time, each in its own process on the GPU
                                             # (1 = one after the other, 0 = all members at once)
    member_fraction: float = 1.0             # attentivefp / chemberta: each member trains on its own share of the training molecules (chosen by a
                                             # hash of member and SMILES, so a molecule stays in or out of a member's bag from round to round); 1 = all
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
        if self.baseline not in ("none", "size"):
            raise ValueError("surrogate.baseline must be none or size")
        if self.baseline_window < 0 or self.baseline_min < 2:
            raise ValueError("surrogate: baseline_window >= 0, baseline_min >= 2")
        if self.window_rounds < 0:
            raise ValueError("surrogate.window_rounds must be >= 0")
        if self.kind == "rf" and (self.warm_start or self.member_jobs != 1 or self.member_fraction != 1.0):
            raise ValueError("surrogate.warm_start / member_jobs / member_fraction need a neural kind (attentivefp | chemberta)")
        if self.member_jobs < 0 or not 0.0 < self.member_fraction <= 1.0:
            raise ValueError("surrogate: member_jobs >= 0 and member_fraction in (0, 1]")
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
ORACLE_KINDS = ("unidock", "unidock_genscore", "gnina", "gnina_genscore", "unidock_cnn", "unidock_genscore_cnn", "sa_score", "qed", "boltz2")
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
    `gnina_cnn_variance`, `gnina_affinity` (Vina-type kcal/mol, lower = better). The kinds `unidock_cnn` /
    `unidock_genscore_cnn` instead rescore the first Uni-Dock pose with the CNN (`rescore`, no docking search, about 0.05 s per
    molecule; columns `unidock_cnn_affinity`, `unidock_cnn_score`, `unidock_cnn_variance`)."""
    binary: str = "~/.cache/dsmc-benchmark/rescoring/gnina"
    exhaustiveness: int = 8                  # effort of the global search (the main cost knob)
    num_modes: int = 9                       # poses kept per ligand
    seed: int = 0
    box_margin: float = 0.0                  # Angstrom added on every side of the protein's Vina box (a large margin let the CNN pick poses outside the pocket)
    cnn_scoring: str = "rescore"             # none | rescore | refinement | metrorescore | metrorefine | all (GNINA's --cnn_scoring)
    cnn: str = ""                            # GNINA's --cnn (a built-in CNN or an ensemble); "" = its default ensemble
    pose_sort_order: str = "CNNscore"        # how GNINA ranks the poses: CNNscore | CNNaffinity | Energy
    rescore: str = "score_only"              # CNN rescoring of Uni-Dock poses (kinds `*_cnn`): score_only | minimize (GNINA's flag)
    dock_batch_size: int = 16                # ligands per GNINA call (one multi-molecule file)
    cpu: int = 0                             # CPU threads of GNINA (0 = all)

    def __post_init__(self):
        if self.cnn_scoring not in GNINA_CNN_SCORING:
            raise ValueError(f"oracle.gnina.cnn_scoring must be one of {list(GNINA_CNN_SCORING)}, got {self.cnn_scoring!r}")
        if self.pose_sort_order not in ("CNNscore", "CNNaffinity", "Energy"):
            raise ValueError("oracle.gnina.pose_sort_order must be CNNscore, CNNaffinity or Energy")
        if self.rescore not in ("score_only", "minimize"):
            raise ValueError("oracle.gnina.rescore must be score_only or minimize")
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


AUDIT_ORACLES = ("boltz2",)                   # kinds of the second tier (`audit.oracle`); `boltz2` is also a kind of `oracle.use` (the Boltz-labelled loop)
BOLTZ2_COLUMNS = ("boltz2_prob", "boltz2_pic50")


@dataclasses.dataclass
class Boltz2Config:
    """Boltz-2 co-folding + affinity head (kind `boltz2`: the audit tier `audit.oracle`, or the labeller of the loop in `oracle.use`,
    2026-12-17), run as `boltz predict` in its own environment. About 70-90 s per molecule at the default settings, 25-30 s at the
    reduced ones (`recycling_steps: 1`, `sampling_steps: 50`, `sampling_steps_affinity: 50`, `diffusion_samples_affinity: 1`:
    Spearman 0.97 with the default labels, `EXPERIMENTS.md` 3.22), plus 2-5 minutes of start-up per call. Columns written:
    `boltz2_prob` (probability that the ligand is a binder, 0..1, higher = better) and `boltz2_pic50` (6 - log10 IC50 in
    micromolar, higher = better). The MSA of the protein is built once (the public MSA server can queue for half an hour:
    `evaluation/surrogates/CLAUDE.md`) and passed in the input; its first sequence is the query."""
    binary: str = "~/.cache/dsmc-benchmark/env-boltz/bin/boltz"
    cache: str = "~/.boltz"                  # Boltz's download folder (checkpoints, CCD)
    msa: str = "data/proteins/{protein}/boltz2.a3m"     # the protein's alignment (a3m; {protein} / {name} are replaced)
    sequence: str = ""                       # protein sequence; "" = the first record of the MSA file
    use_msa: bool = True                     # false = `msa: empty` in the input (the benchmark setting of 3.23: HER2 without alignment, AUROC 0.96);
                                             # the MSA file is then only read for the sequence (not needed when `sequence` is given)
    chunk: int = 0                           # molecules per `boltz predict` call AND per write into the buffer when it labels (0 = the whole batch):
                                             # a stopped campaign loses at most one chunk
    recycling_steps: int = 3
    diffusion_samples: int = 1               # structure samples (the affinity head works on the first)
    sampling_steps: Optional[int] = None     # null = Boltz's default
    sampling_steps_affinity: Optional[int] = None
    diffusion_samples_affinity: Optional[int] = None
    no_kernels: bool = True                  # needed here: cuequivariance_torch is not installed
    seed: int = 0
    timeout: float = 7200.0                  # seconds per `boltz predict` call
    persistent: bool = True                  # one worker keeps the checkpoints loaded across calls (saves about 5 min per call)
    worker_python: str = ""                  # interpreter of the worker; "" = the `python` next to `binary`

    def __post_init__(self):
        if min(self.recycling_steps, self.diffusion_samples) < 1 or self.timeout <= 0 or self.chunk < 0:
            raise ValueError("oracle.boltz2: recycling_steps and diffusion_samples must be >= 1, timeout > 0, chunk >= 0")
        for name in ("sampling_steps", "sampling_steps_affinity", "diffusion_samples_affinity"):
            if getattr(self, name) is not None and getattr(self, name) < 1:
                raise ValueError(f"oracle.boltz2.{name} must be >= 1 (or null)")


@dataclasses.dataclass
class ConsensusConfig:
    """A derived label column `binding_consensus` (0..1, higher = better) made when a molecule is labelled: every component
    column is mapped linearly from `worst` (0) to `best` (1), clipped, and the values are combined with `combine`: `min` = the
    molecule is only as good as the oracle that likes it least (two oracles must agree), `mean` = their average. Empty
    `components` = off. Use it as `surrogate.target: binding_consensus` (then one model learns the agreement). Components:
    `{column: genscore_mean, worst: 10, best: 80}`; the columns must be written by the oracles of `use`."""
    components: list = dataclasses.field(default_factory=list)
    combine: str = "min"                     # min | mean

    def __post_init__(self):
        if self.combine not in ("min", "mean"):
            raise ValueError("oracle.consensus.combine must be min or mean")
        if not isinstance(self.components, list):
            raise ValueError("oracle.consensus.components must be a list of {column, worst, best}")
        columns = []
        for entry in self.components:
            if not isinstance(entry, dict) or set(entry) != {"column", "worst", "best"} or not isinstance(entry["column"], str):
                raise ValueError(f"oracle.consensus.components: each entry needs exactly column, worst, best, got {entry!r}")
            if not all(isinstance(entry[k], (int, float)) and not isinstance(entry[k], bool) for k in ("worst", "best")) \
                    or entry["worst"] == entry["best"]:
                raise ValueError(f"oracle.consensus.components: worst and best must be different numbers, got {entry!r}")
            columns.append(entry["column"])
        if len(set(columns)) != len(columns):
            raise ValueError("oracle.consensus.components: a column appears twice")

    @property
    def used(self):
        return bool(self.components)


ORACLE_SECTIONS = {"unidock": UnidockConfig, "gnina": GninaConfig, "genscore": GenscoreConfig, "boltz2": Boltz2Config,
                   "consensus": ConsensusConfig}


@dataclasses.dataclass
class OracleConfig:
    """The oracles that label molecules for the surrogate (oracles/). `use` lists the kinds applied to every molecule;
    the keys below it are shared by the binding oracles (ligand preparation, batching) and the sub-sections hold the
    knobs of each tool. A binding kind is an engine with or without GenScore (and, for Uni-Dock poses, the GNINA CNN
    rescoring); at most one kind per engine (`unidock*`, `gnina*`) can be used (two engines side by side are fine)."""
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
    boltz2: Boltz2Config = dataclasses.field(default_factory=Boltz2Config)       # the audit tier, see `audit`
    consensus: ConsensusConfig = dataclasses.field(default_factory=ConsensusConfig)   # a derived label of several columns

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
            same = [k for k in self.use if k.split("_")[0] == engine and k not in ("sa_score", "qed")]
            if len(same) > 1:
                raise ValueError(f"oracle.use: {same} dock with the same engine and write overlapping columns, use only the last")
        for kind in self.use:
            if "_genscore" in kind and self.genscore.score_poses > getattr(self, kind.split("_")[0]).num_modes:
                raise ValueError(f"oracle.genscore.score_poses cannot exceed oracle.{kind.split('_')[0]}.num_modes")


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
    bootstrap_molecules: int = 2000          # round 0: random playouts labelled to train the first model (0 only with net.outcome: oracle, where
                                             # round 0 trains nothing: its labelled playouts are the reference of `gain vs prior`; 0 = no round 0)
    state_dir: str = "campaign/{protein}/{name}"    # round files, state.json, rounds.jsonl, report.md, <name>.log

    def __post_init__(self):
        if isinstance(self.label_per_round, dict):
            self.label_per_round = _build(LabelBudget, self.label_per_round, "campaign.label_per_round")
        elif not isinstance(self.label_per_round, LabelBudget):
            raise ValueError(f"campaign.label_per_round must be a mapping, got {self.label_per_round!r}")
        if self.rounds < 0 or self.molecules_per_round < 1 or self.bootstrap_molecules < 0:
            raise ValueError("campaign: rounds >= 0, molecules_per_round >= 1, bootstrap_molecules >= 0")
        if self.generation_workers is not None and self.generation_workers < 1:
            raise ValueError("campaign.generation_workers must be >= 1 (or null for the CPU count)")


@dataclasses.dataclass
class GnrpaConfig:
    """Generalized Nested Rollout Policy Adaptation (search/gnrpa.py, algorithm: gnrpa). The nesting depth is the top-level
    `level` (level 1 = `iterations` playouts, level 2 = `iterations` level-1 searches, ...); the playout prior is the
    generator's own, scaled by the top-level `heuristic_weight`; `harvest` (top level) keeps the best distinct molecules."""
    scorer: str = "lipinski"                 # the objective: any scorer (a `product` of several is the usual choice)
    iterations: int = 20                     # N: iterations of every nesting level
    max_playouts: int = 20000                # budget of one search (it returns its best when the budget is spent)
    batch: int = 1                           # level-1 playouts drawn with the same policy and scored together (1 = the exact algorithm)
    alpha: float = 1.0                       # learning rate: the logit step of one adaptation
    rates: dict = dataclasses.field(default_factory=lambda: dict(GNRPA_RATES))   # share of alpha for each table
    clip: Optional[float] = 3.0              # |entry| of every table <= clip: the policy stays within a bounded distance of the prior (null = no bound)
    decay: float = 0.0                       # share of every entry given back towards the prior at each adaptation (0 = none)
    epsilon: float = 0.05                    # share of every draw taken from the prior's own distribution (the exploration floor)
    adapt: str = "always"                    # always (classic NRPA: every iteration) | improvement (only when the best changed)

    def __post_init__(self):
        if self.scorer not in SCORER_NAMES:
            raise ValueError(f"gnrpa.scorer must be one of {', '.join(SCORER_NAMES)}, got {self.scorer!r}")
        if min(self.iterations, self.max_playouts, self.batch) < 1:
            raise ValueError("gnrpa: iterations, max_playouts and batch must be >= 1")
        if not isinstance(self.rates, dict) or set(self.rates) - set(GNRPA_TABLES):
            raise ValueError(f"gnrpa.rates must be a mapping with keys from {list(GNRPA_TABLES)}, got {self.rates!r}")
        self.rates = {name: float(GNRPA_RATES[name] if name not in self.rates else self.rates[name])
                      for name in GNRPA_TABLES}
        if min(self.rates.values()) < 0 or sum(self.rates.values()) <= 0:
            raise ValueError("gnrpa.rates must be >= 0 and not all 0")
        if self.alpha <= 0 or (self.clip is not None and self.clip <= 0):
            raise ValueError("gnrpa: alpha > 0 and clip > 0 (or null)")
        if not 0.0 <= self.decay < 1.0 or not 0.0 <= self.epsilon < 1.0:
            raise ValueError("gnrpa: decay and epsilon must be in [0, 1)")
        if self.adapt not in GNRPA_ADAPT:
            raise ValueError(f"gnrpa.adapt must be one of {list(GNRPA_ADAPT)}, got {self.adapt!r}")


@dataclasses.dataclass
class SampleConfig:
    """Batch sampling (campaign.generate.run_sample, algorithm: sample): no search. Every round draws `playouts` independent playouts
    from the persistent policy (the generator's prior when there is none), scores them in batches with `scorer`, and keeps the best
    `shortlist` distinct molecules plus `pool_random` random ones (the unbiased sample); the campaign's acquisition labels from those."""
    scorer: str = "lipinski"                 # the objective that ranks the pool (a `product` of several is the usual choice)
    playouts: int = 20000                    # playouts per round (the pool)
    chunk: int = 250                         # playouts per pool task, scored together (speed only)
    shortlist: int = 2000                    # best distinct molecules of the pool kept as candidates
    pool_random: int = 300                   # further molecules drawn at random from the rest of the pool (the unbiased slice)
    epsilon: float = 0.05                    # share of every draw taken from the prior's own distribution

    def __post_init__(self):
        if self.scorer not in SCORER_NAMES:
            raise ValueError(f"sample.scorer must be one of {', '.join(SCORER_NAMES)}, got {self.scorer!r}")
        if min(self.playouts, self.chunk, self.shortlist) < 1 or self.pool_random < 0:
            raise ValueError("sample: playouts, chunk and shortlist must be >= 1, pool_random >= 0")
        if self.shortlist > self.playouts:
            raise ValueError("sample.shortlist cannot exceed sample.playouts")
        if not 0.0 <= self.epsilon < 1.0:
            raise ValueError("sample.epsilon must be in [0, 1)")


@dataclasses.dataclass
class PuctConfig:
    """PUCT tree search (search/puct.py, algorithm: puct) with a policy/value network (`net` section) and a leaf evaluator.
    One search = one tree grown from the start state: every simulation walks down the tree by the PUCT rule, expands one new
    node, values it, and backs the value up. The top-level `level` is ignored; `heuristic_weight` scales the generator's prior
    (the prior of the tree and of the rollouts); `harvest` (top level) keeps the best distinct finished molecules seen."""
    scorer: str = "lipinski"                 # the LEAF EVALUATOR: scores finished molecules (a `product` of several scorers is the usual choice)
    simulations: int = 200                   # leaves evaluated per search (the search's budget; `timeout` caps it too)
    batch: int = 8                           # simulations selected together (virtual loss) and evaluated in one batch (one surrogate / network call)
    c_puct: float = 1.5                      # weight of the exploration term  c * P * sqrt(N_parent) / (1 + N_child)
    virtual_loss: int = 1                    # visits a selected-but-unfinished simulation counts for, so the batch spreads over the tree (0 = none)
    backup_max_weight: float = 0.5           # Q = (1 - w) x mean + w x max of the values below a node (single-player: 1 = pure max)
    fpu_reduction: float = 0.0               # Q of an unvisited child = its parent's Q - this (both normalised to [0, 1] over the tree)
    root_noise: float = 0.1                  # share of Dirichlet noise in the root's priors (0 = none)
    root_noise_alpha: float = 0.3            # concentration of that noise
    epsilon: float = 0.05                    # share of the generator's own prior kept in every prior (exploration floor, as in gnrpa)
    rollout: str = "net"                     # how a new leaf is valued: net = a rollout guided by the network's policy, prior = a rollout of the
                                             # generator's prior, none = the network's value only (needs net.use; molecules then only come from
                                             # leaves that are finished). `net` falls back to `prior` while no network is stored (round 1).
    value_mix: float = 0.5                   # a rolled-out leaf's value = (1 - mix) x rollout reward + mix x network value (0 = rollout only; no network: 0)
    record_nodes: int = 64                   # nodes of a search recorded as network training samples (the most visited; 0 = none; only with net.use)
    record_min_visits: int = 2               # a node needs this many visits to be recorded
    target_temperature: float = 1.0          # the policy target is visits ** (1 / T), normalised
    play: str = "tree"                       # tree = ONE tree per search, `simulations` leaves, the best finished molecule is returned;
                                             # episode = AlphaZero self-play: the molecule is built move by move, every position gets `simulations`
                                             # simulations (tree reuse, fresh root noise), the move is drawn from the visit counts (temperature
                                             # below) and the final molecule is the search's result; its reward is the outcome the value heads learn
    temperature: float = 1.0                 # episode: the move is drawn with probability visits ** (1 / T) for the first `temperature_moves` moves
    temperature_moves: int = 20              # episode: moves played at `temperature`; later moves use `temperature_late`
    temperature_late: float = 0.3            # episode: temperature of the later moves (0 = always the most visited)

    def __post_init__(self):
        if self.scorer not in SCORER_NAMES:
            raise ValueError(f"puct.scorer must be one of {', '.join(SCORER_NAMES)}, got {self.scorer!r}")
        if min(self.simulations, self.batch) < 1:
            raise ValueError("puct: simulations and batch must be >= 1")
        if self.c_puct <= 0 or self.target_temperature <= 0 or self.root_noise_alpha <= 0:
            raise ValueError("puct: c_puct, target_temperature and root_noise_alpha must be > 0")
        if self.virtual_loss < 0 or self.record_nodes < 0 or self.record_min_visits < 1:
            raise ValueError("puct: virtual_loss >= 0, record_nodes >= 0, record_min_visits >= 1")
        for name in ("backup_max_weight", "root_noise", "value_mix"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"puct.{name} must be in [0, 1]")
        if not 0.0 <= self.epsilon < 1.0 or self.fpu_reduction < 0:
            raise ValueError("puct: epsilon must be in [0, 1) and fpu_reduction >= 0")
        if self.rollout not in PUCT_ROLLOUTS:
            raise ValueError(f"puct.rollout must be one of {list(PUCT_ROLLOUTS)}, got {self.rollout!r}")
        if self.play not in PUCT_PLAY:
            raise ValueError(f"puct.play must be one of {list(PUCT_PLAY)}, got {self.play!r}")
        if self.temperature < 0 or self.temperature_late < 0 or self.temperature_moves < 0:
            raise ValueError("puct: temperature, temperature_late and temperature_moves must be >= 0")


@dataclasses.dataclass
class NetConfig:
    """The policy/value network of PUCT (learning/netpolicy.py): an AttentiveFP encoder reads the unfinished molecule (as a graph,
    with the focus atom marked); a POLICY head scores every legal move (a logit correction added to the generator's prior
    `hw x log prior`, bounded by `logit_clip`); VALUE heads predict the best reward found below the state (one for the whole
    `product`, or one more per product component with `heads: per_target`). With `use` the searches load the newest stored
    network and the campaign trains a new version after every labelling stage from the nodes the searches recorded
    (`puct.record_nodes`); the labels of the oracle only train the leaf evaluator (the surrogate), as before."""
    use: bool = False
    pretrain: bool = True                    # outcome: leaf -> round 0 bootstraps the network from the labelled random playouts (learning/netpolicy.pretrain_samples);
                                             # must be false with outcome: oracle (that version starts from an untrained network)
    pretrain_nodes: int = 16                 # positions taken from every playout for it (a random subset)
    heads: str = "single"                    # single = one value head (the product) | per_target = also one per product component (signals kept apart)
    value_target: str = "best"               # best = the best reward found below the node | mean = the mean of the values backed up through it
                                             # | outcome = the reward of the episode's final molecule (puct.play: episode)
    outcome: str = "leaf"                    # leaf = the outcome is the leaf evaluator's reward of the final molecule | oracle = the ONE-NETWORK
                                             # version: the outcome of every recorded position is the ORACLE label of the episode's final molecule
                                             # (attached at training time), and the product's `net_label` factor is this network's own head for
                                             # finished molecules (no surrogate). Needs value_target outcome, heads per_target, puct.play episode,
                                             # pretrain false, and exactly one `net_label` component in `product.components`. Starts from an
                                             # untrained network (the first search round is self-play with the prior).
    label_range: list = dataclasses.field(default_factory=lambda: [0.0, 1.0])
                                             # outcome: oracle -> [worst, best]: the oracle label (surrogate.target) that maps to factor 0 / 1 of the
                                             # label head (linear, clipped, at least product.floor)
    window_rounds: int = 0                   # train on the samples of the newest K search rounds only (0 = all); an outcome is trained on in K trainings
    epoch_fraction: float = 1.0              # an epoch draws this fraction of the training samples (< 1: no full pass over the window); with
                                             # outcome: oracle every final molecule gets the same share of the draws (weight 1 / its samples).
                                             # Exposure of one outcome ~ window_rounds x epochs x epoch_fraction x (its samples, <= record_nodes + 1)
    hidden_channels: int = 128
    num_layers: int = 3                      # message-passing layers of the encoder
    num_timesteps: int = 2                   # attention steps of its readout
    dropout: float = 0.0
    move_dim: int = 32                       # size of a move embedding
    hash_buckets: int = 8192                 # buckets of the (signature, coarse, full) move keys, hashed
    head_hidden: int = 128                   # hidden size of the policy and value heads
    logit_clip: float = 3.0                  # |learned logit correction| <= this (tanh bound): a bounded distance from the prior
    value_weight: float = 1.0                # weight of the value loss against the policy loss
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 20                         # most epochs of one training (early stopping on the validation samples)
    batch_size: int = 128
    patience: int = 4                        # epochs without a better validation loss before stopping
    validation_fraction: float = 0.1         # searches held out (by a hash of the search id)
    warm_start: bool = True                  # train on from the previous version's weights (False = from scratch every round)
    window: int = 20000                      # the newest N samples are trained on (0 = all)
    min_samples: int = 500                   # samples needed for a training (fewer: no new version)
    device: str = "auto"                     # training device: auto | cpu | cuda
    predict_device: str = "cpu"              # where the searches run it: cpu | cuda
    predict_threads: int = 1                 # CPU threads of one search process
    seed: int = 0

    def __post_init__(self):
        if self.heads not in NET_HEADS:
            raise ValueError(f"net.heads must be one of {list(NET_HEADS)}, got {self.heads!r}")
        if self.value_target not in NET_VALUE_TARGETS:
            raise ValueError(f"net.value_target must be one of {list(NET_VALUE_TARGETS)}, got {self.value_target!r}")
        if min(self.hidden_channels, self.num_layers, self.num_timesteps, self.move_dim, self.hash_buckets, self.head_hidden,
               self.epochs, self.batch_size, self.patience, self.min_samples, self.predict_threads) < 1:
            raise ValueError("net: sizes, epochs, batch_size, patience, min_samples and predict_threads must be >= 1")
        if self.pretrain_nodes < 1:
            raise ValueError("net.pretrain_nodes must be >= 1")
        if self.outcome not in NET_OUTCOMES:
            raise ValueError(f"net.outcome must be one of {list(NET_OUTCOMES)}, got {self.outcome!r}")
        if (not isinstance(self.label_range, (list, tuple)) or len(self.label_range) != 2 or self.label_range[0] == self.label_range[1]
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in self.label_range)):
            raise ValueError("net.label_range must be [worst, best]: two different numbers")
        self.label_range = [float(v) for v in self.label_range]
        if self.window_rounds < 0 or not 0.0 < self.epoch_fraction <= 1.0:
            raise ValueError("net: window_rounds >= 0 and epoch_fraction in (0, 1]")
        if self.logit_clip <= 0 or self.learning_rate <= 0 or self.value_weight < 0 or self.weight_decay < 0 or self.window < 0:
            raise ValueError("net: logit_clip and learning_rate must be > 0, value_weight / weight_decay / window >= 0")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("net: dropout must be in [0, 1) and validation_fraction in (0, 1)")
        if self.device not in ("auto", "cpu", "cuda") or self.predict_device not in ("cpu", "cuda"):
            raise ValueError("net.device must be auto | cpu | cuda and net.predict_device cpu | cuda")


@dataclasses.dataclass
class PolicyConfig:
    """The persistent search policy of the campaign (learning/policy_fit.py, algorithm: gnrpa, generator: graph).
    With `use`, GNRPA searches start from the newest stored policy and the campaign refits it after every labelling stage
    from the molecules of the buffer whose move sequence was recorded: advantage-weighted likelihood of the three GNRPA
    tables, the advantage being the oracle score minus the mean score of molecules of about the same size."""
    use: bool = False
    target: Optional[str] = None             # buffer column the policy learns from (null = surrogate.target); `product` = the search's own
                                             # reward (the `product` section) on the labelled molecules: the label, SA score, QED ...
    maximize: Optional[bool] = None          # True when a higher target is better; null = read from the column (like surrogate.maximize)
    kl_budget: float = 0.15                  # the fitted policy is scaled to this mean KL (nats per decision, on the buffer's own steps) from the prior
    l2: float = 1.0                          # shrinkage of the fit towards the prior
    iterations: int = 40                     # most Newton iterations of the fit (the best on the held-out molecules is kept)
    size_window: int = 2                     # the baseline of a molecule = mean score of the molecules within +- this many heavy atoms
    max_advantage: float = 3.0               # advantages (in standard deviations) are clipped to +- this
    max_weight: float = 3.0                  # |table entry| of the fit <= this (before the scaling to the KL budget)
    holdout_fraction: float = 0.2            # molecules held out to stop the fit (fixed by a hash of the SMILES)
    min_molecules: int = 300                 # labelled molecules with a sequence needed for a fit (fewer: no new version)
    fit: str = "advantage"                   # advantage = advantage-weighted likelihood, scaled to kl_budget | soft = importance-weighted fit
                                             # to the target prior x exp(advantage / tau) (kl_budget only caps it)
    tau: float = 1.0                         # soft fit: temperature in standard deviations of the size-adjusted score (smaller = sharper)
    max_log_ratio: float = 5.0               # soft fit: the importance log-ratio log p0 - log p of a molecule is clipped to +- this
    model: str = "tables"                    # tables = the GNRPA tables (search/policy.py) | network = the AttentiveFP policy network of the
                                             # `net` section (learning/policy_net.py): playouts run in lockstep, one network call per move step
                                             # for all of them (search/lockstep.py). Needs algorithm: sample and fit: advantage; the
                                             # architecture / training knobs are those of `net`, the fit knobs those of this section.
    nodes: int = 8                           # network: decisions per molecule used by the fit (a random subset, 0 = all)
    window_rounds: int = 0                   # fit on the molecules labelled in the newest K rounds only (0 = the whole buffer): keeps the cost of a
                                             # fit constant and the data closer to the current policy; advantages are computed within the window
    baseline: str = "window"                 # window = a molecule's baseline is the mean score of the fitted molecules of its size (it moves with
                                             # the policy: the signal shrinks as the data come from better policies) | reference = the score the
                                             # buffer's round-0 playouts (the prior's own molecules) reach at that size: a fixed target
    baseline_min: int = 10                   # reference baseline: molecules per size window (widened until it holds this many) and in total

    def __post_init__(self):
        if self.window_rounds < 0:
            raise ValueError("policy.window_rounds must be >= 0")
        if self.baseline not in ("window", "reference"):
            raise ValueError(f"policy.baseline must be window or reference, got {self.baseline!r}")
        if self.baseline_min < 2:
            raise ValueError("policy.baseline_min must be >= 2")
        if self.model not in ("tables", "network"):
            raise ValueError(f"policy.model must be tables or network, got {self.model!r}")
        if self.nodes < 0:
            raise ValueError("policy.nodes must be >= 0")
        if self.fit not in ("advantage", "soft"):
            raise ValueError(f"policy.fit must be advantage or soft, got {self.fit!r}")
        if self.tau <= 0 or self.max_log_ratio <= 0:
            raise ValueError("policy: tau and max_log_ratio must be > 0")
        if self.kl_budget <= 0 or self.l2 < 0 or self.max_advantage <= 0 or self.max_weight <= 0:
            raise ValueError("policy: kl_budget, max_advantage and max_weight must be > 0, l2 >= 0")
        if self.iterations < 1 or self.size_window < 0 or self.min_molecules < 10:
            raise ValueError("policy: iterations >= 1, size_window >= 0, min_molecules >= 10")
        if not 0.0 < self.holdout_fraction < 0.5:
            raise ValueError("policy.holdout_fraction must be in (0, 0.5)")


@dataclasses.dataclass
class AuditConfig:
    """The second tier of the campaign (campaign/driver.py, stage `audit`): a slow, better oracle relabels a few molecules of
    each round, and those labels weigh more in every fit (surrogate and policy). `oracle: null` = off.

    Which molecules: the `top` best of the round's labelled molecules by `surrogate.target` that have no audit label, plus
    `random` more chosen at random among the round's labelled ones (the unbiased sample that shows whether the molecules
    the loop likes are also good for the audit oracle). The column the audit oracle writes (`column`) REPLACES the target
    of those molecules in training, after a linear map of `column_range` onto `target_range` (the scale of the target;
    clipped), and their training weight is `weight` (the others weigh 1): in the surrogate's loss (the forest's
    sample weights) and as a factor on the molecule's advantage in the policy fit. The buffer keeps both labels."""
    oracle: Optional[str] = None             # null (off) | boltz2
    column: str = "boltz2_prob"              # the audit oracle's column that is the label
    top: int = 5                             # molecules per round: the best by the target
    random: int = 0                          # molecules per round: chosen at random (calibration sample)
    first_round: int = 0                     # rounds before this one are not audited (0 = the bootstrap round too)
    weight: float = 5.0                      # training weight of an audited molecule
    column_range: list = dataclasses.field(default_factory=lambda: [0.0, 1.0])     # [worst, best] of `column`
    target_range: list = dataclasses.field(default_factory=lambda: [10.0, 50.0])   # [worst, best] of the target (genscore_mean)

    def __post_init__(self):
        if self.oracle is None:
            return
        if self.oracle not in AUDIT_ORACLES:
            raise ValueError(f"audit.oracle must be null or one of {list(AUDIT_ORACLES)}, got {self.oracle!r}")
        if self.column not in BOLTZ2_COLUMNS:
            raise ValueError(f"audit.column must be a column of {self.oracle}: {list(BOLTZ2_COLUMNS)}, got {self.column!r}")
        if self.top < 0 or self.random < 0 or self.top + self.random < 1 or self.first_round < 0:
            raise ValueError("audit: top and random must be >= 0 and not both 0, first_round >= 0")
        if self.weight <= 0:
            raise ValueError("audit.weight must be > 0")
        for name in ("column_range", "target_range"):
            value = getattr(self, name)
            if (not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, (int, float)) for v in value)
                    or value[0] == value[1]):
                raise ValueError(f"audit.{name} must be [worst, best]: two different numbers")

    @property
    def used(self):
        return self.oracle is not None

    def map_to_target(self, value):
        """The audit value on the scale of the target: linear from `column_range` to `target_range`, clipped."""
        (c0, c1), (t0, t1) = self.column_range, self.target_range
        x = min(1.0, max(0.0, (value - c0) / (c1 - c0)))
        return t0 + x * (t1 - t0)


_SECTION_CLASSES = {
    "gnrpa": GnrpaConfig,
    "sample": SampleConfig,
    "puct": PuctConfig,
    "net": NetConfig,
    "policy": PolicyConfig,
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
    "audit": AuditConfig,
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
    gnrpa: GnrpaConfig = dataclasses.field(default_factory=GnrpaConfig)      # algorithm: gnrpa only
    sample: SampleConfig = dataclasses.field(default_factory=SampleConfig)   # algorithm: sample only
    puct: PuctConfig = dataclasses.field(default_factory=PuctConfig)         # algorithm: puct only
    net: NetConfig = dataclasses.field(default_factory=NetConfig)            # PUCT's policy/value network
    policy: PolicyConfig = dataclasses.field(default_factory=PolicyConfig)   # the campaign's persistent GNRPA policy
    audit: AuditConfig = dataclasses.field(default_factory=AuditConfig)      # the campaign's second tier (Boltz-2)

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
        elif self.algorithm in ("gnrpa", "puct", "sample"):
            self._validate_tree_or_policy_search()
        else:
            self._validate_nmcs()
        if "product" in self.named_scorers() and not self.product.components:
            raise ValueError("the `product` scorer is used but product.components is empty: list the scorers to multiply")
        if self.policy.use and self.policy_target() == POLICY_PRODUCT:
            self._validate_policy_product()
        if self.audit.used and self.policy.use and self.policy_target() not in (self.surrogate.target, POLICY_PRODUCT):
            raise ValueError("audit: the surrogate and the policy must learn the same column (the audit label replaces it on "
                             f"the scale of audit.target_range): surrogate.target {self.surrogate.target!r}, policy target "
                             f"{self.policy_target()!r}")
        if self.net.use:
            if self.algorithm != "puct" or self.generator != "graph":
                raise ValueError("net.use needs algorithm: puct and generator: graph (the network reads the graph generator's states)")
            if self.puct.scorer != "product":
                raise ValueError("net.use needs puct.scorer: product (the value heads are sigmoids on a reward in [0, 1])")
        elif self.algorithm == "puct" and self.puct.rollout == "none":
            raise ValueError("puct.rollout: none values leaves with the network only: set net.use")
        self._validate_single_network()
        if self.campaign.bootstrap_molecules == 0 and not (self.net.use and self.net.outcome == "oracle"):
            raise ValueError("campaign.bootstrap_molecules: 0 (no round 0) is only possible with net.outcome: oracle")
        if self.algorithm == "puct" and self.puct.scorer == "product" and not self.product.components:
            raise ValueError("puct.scorer is product but product.components is empty")
        if self.policy.use and (self.algorithm not in ("gnrpa", "sample") or self.generator != "graph"):
            raise ValueError("policy.use needs algorithm: gnrpa or sample and generator: graph (the policy keys and the stored move "
                             "sequences are those of the graph generator)")
        if self.policy.model == "network" and not (self.policy.use and self.algorithm == "sample" and self.policy.fit == "advantage"):
            raise ValueError("policy.model: network needs policy.use, algorithm: sample and policy.fit: advantage")

    def _validate_single_network(self):
        """`net.outcome: oracle` (one network for unfinished AND finished molecules) and the `net_label` component go together."""
        names = [c["scorer"] for c in self.product.components]
        if "net_label" in names and not (self.net.use and self.net.outcome == "oracle"):
            raise ValueError("the product component `net_label` is the network's own head for finished molecules: needs net.use and "
                             "net.outcome: oracle")
        if not (self.net.use and self.net.outcome == "oracle"):
            return
        net = self.net
        if (net.value_target != "outcome" or net.heads != "per_target" or self.puct.play != "episode" or net.pretrain
                or self.algorithm != "puct"):
            raise ValueError("net.outcome: oracle needs net.value_target: outcome, net.heads: per_target, net.pretrain: false (it starts "
                             "from an untrained network) and puct.play: episode (the oracle label of an episode's final molecule is "
                             "the value of its positions)")
        if names.count("net_label") != 1 or any(n not in ("net_label", *POLICY_PRODUCT_COLUMNS) for n in names):
            raise ValueError("net.outcome: oracle needs product.components made of exactly one `net_label` and any of "
                             f"{list(POLICY_PRODUCT_COLUMNS)} (the others have no stored label), got {names}")
        if self.audit.used:
            raise ValueError("net.outcome: oracle does not support the audit tier")

    def outcome_components(self):
        """`net.outcome: oracle`: [(buffer column, worst, best, weight)] of the product components, in order; the `net_label` component is
        the label column `surrogate.target` mapped by `net.label_range`."""
        found = []
        for entry in self.product.components:
            if entry["scorer"] == "net_label":
                column, (worst, best) = self.surrogate.target, self.net.label_range
            else:
                column, natural = POLICY_PRODUCT_COLUMNS[entry["scorer"]]
                worst, best = (entry["worst"], entry["best"]) if entry["worst"] is not None else natural
            found.append((column, float(worst), float(best), entry["weight"]))
        return found

    def _validate_policy_product(self):
        components = self.product.components
        allowed = ("surrogate", *POLICY_PRODUCT_COLUMNS)
        if not components or any(c["scorer"] not in allowed for c in components):
            raise ValueError(f"policy.target product needs product.components made of {list(allowed)} (the others have no stored "
                             f"label), got {[c['scorer'] for c in components]}")
        if any(c["scorer"] == "surrogate" and c["worst"] is None for c in components):
            raise ValueError("policy.target product: the surrogate component needs `worst` and `best` (on the scale of the label)")
        if self.surrogate.baseline != "none":
            raise ValueError("policy.target product does not support surrogate.baseline (the labels would need the baseline too)")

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

    def _validate_tree_or_policy_search(self):
        """gnrpa and puct: their keys are in their own section; `harvest` is shared with NMCS."""
        given = [f for f in NMCS_ONLY_FIELDS + NRPA_ONLY_FIELDS if f != "harvest" and getattr(self, f) not in (None, {})]
        if given:
            raise ValueError(f"{', '.join(given)} do not apply to algorithm {self.algorithm} (its keys are in the `{self.algorithm}` section)")
        if self.harvest is None:
            self.harvest = 0
        if self.harvest < 0:
            raise ValueError("harvest must be >= 0")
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
        if self.algorithm == "gnrpa":
            return {self.gnrpa.scorer}
        if self.algorithm == "sample":
            return {self.sample.scorer}
        if self.algorithm == "puct":
            return {self.puct.scorer}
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
        names = (self.resolved_level_scorers() if self.algorithm == "nmcs"
                 else [self.gnrpa.scorer] if self.algorithm == "gnrpa" else [self.puct.scorer] if self.algorithm == "puct"
                 else [self.sample.scorer] if self.algorithm == "sample"
                 else [self.scorer])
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

    def policy_target(self) -> str:
        """The buffer column the persistent policy learns from (or `product`: the search's own reward)."""
        return self.policy.target or self.surrogate.target

    def policy_components(self):
        """`policy.target: product`: [(buffer column, worst, best, weight, is_label)] of the `product` components; the
        surrogate's component is the label column `surrogate.target` itself (is_label), the others are exact columns."""
        found = []
        for entry in self.product.components:
            if entry["scorer"] == "surrogate":
                column, natural, label = self.surrogate.target, None, True
            else:
                (column, natural), label = POLICY_PRODUCT_COLUMNS[entry["scorer"]], False
            worst, best = (entry["worst"], entry["best"]) if entry["worst"] is not None else natural
            found.append((column, float(worst), float(best), entry["weight"], label))
        return found

    def policy_higher_is_better(self):
        """True when a higher policy target is better (None: unknown column, set policy.maximize)."""
        if self.policy.maximize is not None:
            return self.policy.maximize
        if self.policy_target() == POLICY_PRODUCT:
            return True
        target = self.policy_target()
        return self.surrogate.higher_is_better if target == self.surrogate.target else column_direction(target)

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
        if self.algorithm == "gnrpa":
            g = self.gnrpa
            lines.append(f"Scorer:     {g.scorer}   Iterations/level: {g.iterations}   Playout budget: {g.max_playouts}   Batch: {g.batch}   "
                         f"Harvest: {self.harvest or 'off'}")
            lines.append(f"Policy:     alpha {g.alpha:g}, table rates " + "/".join(f"{g.rates[n]:g}" for n in GNRPA_TABLES)
                         + f" (global/coarse/full), clip {g.clip if g.clip is not None else 'off'}, decay {g.decay:g}, epsilon {g.epsilon:g}, "
                           f"adapt {g.adapt}")
            if self.policy.use:
                lines.append(f"Persistent policy: on (fit target {self.policy.target or self.surrogate.target}, KL budget {self.policy.kl_budget:g})")
        elif self.algorithm == "sample":
            m = self.sample
            lines.append(f"Scorer:     {m.scorer}   Sampling: {m.playouts} playouts per round (chunks of {m.chunk}), shortlist {m.shortlist} "
                         f"+ {m.pool_random} random, epsilon {m.epsilon:g}")
            if self.policy.use:
                lines.append(f"Persistent policy: on ({self.policy.model}, fit target {self.policy.target or self.surrogate.target}, "
                             f"KL budget {self.policy.kl_budget:g})")
        elif self.algorithm == "puct":
            p = self.puct
            lines.append(f"Leaf evaluator: {p.scorer}   Simulations: {p.simulations}   Batch: {p.batch}   Harvest: {self.harvest or 'off'}")
            lines.append(f"PUCT:       c {p.c_puct:g}, virtual loss {p.virtual_loss}, backup {p.backup_max_weight:g} max + {1 - p.backup_max_weight:g} mean, "
                         f"fpu reduction {p.fpu_reduction:g}, root noise {p.root_noise:g} (alpha {p.root_noise_alpha:g}), epsilon {p.epsilon:g}")
            if p.play == "episode":
                lines.append(f"Play:       episode (AlphaZero self-play: {p.simulations} simulations per move), temperature {p.temperature:g} for "
                             f"{p.temperature_moves} moves then {p.temperature_late:g}")
            lines.append(f"Leaves:     rollout {p.rollout}, value mix {p.value_mix:g}; network {'on' if self.net.use else 'off'}"
                         + (f" ({self.net.heads} value head(s), value target {self.net.value_target}, records {p.record_nodes} nodes per search)"
                            if self.net.use else ""))
        elif self.algorithm == "nrpa":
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
            detail += f", minus the size baseline (window {sg.baseline_window}, min {sg.baseline_min})" if sg.baseline == "size" else ""
            lines.append(f"Surrogate: {sg.kind} on {sg.target} ({'higher' if sg.higher_is_better else 'lower'} = better), {detail}, "
                         f"penalty {sg.uncertainty_penalty:g} x std, model {self.run_path(self.paths.model_dir)} "
                         f"version {sg.version or 'newest'}")
        if self.audit.used:
            a = self.audit
            lines.append(f"Audit tier: {a.oracle} {a.column} on the top {a.top} + {a.random} random molecules of each round "
                         f"(from round {a.first_round}), training weight x{a.weight:g}, {a.column_range} -> {a.target_range}")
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
            data["graph"] = {k: v for k, v in dataclasses.asdict(self.graph).items() if k != "state_cache"}      # speed only
        if "surrogate" in self.used_scorers():
            # where / how fast a model runs does not change what it computes
            data["surrogate"] = {k: v for k, v in dataclasses.asdict(self.surrogate).items()
                                 if k not in ("device", "predict_device", "predict_threads", "fit_jobs", "member_jobs", "window_rounds", "warm_start")}
        if "product" in self.named_scorers():
            data["product"] = dataclasses.asdict(self.product)
        if self.algorithm == "gnrpa":
            data["gnrpa"] = dataclasses.asdict(self.gnrpa)
            data["harvest"] = self.harvest
            if self.policy.use:
                data["policy"] = True       # the fit settings are not part of it: they only change future fits
        elif self.algorithm == "sample":
            data["sample"] = {k: v for k, v in dataclasses.asdict(self.sample).items() if k not in ("playouts", "chunk")}   # effort
            if self.policy.use:
                data["policy"] = "network" if self.policy.model == "network" else True
        elif self.algorithm == "puct":
            data["puct"] = dataclasses.asdict(self.puct)
            data["harvest"] = self.harvest
            if self.net.use:
                data["net"] = True          # architecture and training settings only change future versions
                if self.net.outcome == "oracle":
                    data["net"] = {"outcome": "oracle", "label_range": self.net.label_range}
        elif self.algorithm == "nrpa":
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
