"""Neural surrogate models: deep ensembles of an attention graph network (AttentiveFP) or a fine-tuned SMILES transformer
(ChemBERTa). Needs torch (+ torch_geometric / transformers): `pip install -e .[neural]`.

An ensemble trains `size` members from different seeds on the same molecules; the prediction is the mean of the members
and the uncertainty their spread. Members train on `device` (the GPU when there is one) and are stored as CPU weights;
a worker process predicts on the CPU with one thread by default (`surrogate.predict_device` / `predict_threads`), so
eight searches in parallel do not fight over the cores. Pickling keeps only the weights and the architecture numbers;
the networks are rebuilt on first use. Measured 2026-12-10 on 5.6 k HER2 molecules (evaluation/CLAUDE.md): AttentiveFP
80-100 s per member, ChemBERTa 50 s.
"""

import copy
import hashlib
import logging
import math
import time
from contextlib import contextmanager

import numpy as np
import torch

from learning.models import Model
from utils.smiles_utils import parse_smiles

logger = logging.getLogger(__name__)


def is_validation(smiles, fraction):
    """True for a stable `fraction` of the molecules; salted, so it is independent of the trainer's holdout (same kind of hash)."""
    return int(hashlib.sha1(("validation:" + smiles).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def canonical_smiles(smiles):
    """RDKit canonical SMILES (what the buffer stores, so a model sees the same string for a molecule), None when invalid."""
    from rdkit import Chem

    mol = parse_smiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def resolve_device(name):
    return "cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu"


@contextmanager
def cpu_threads(count):
    old = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(old)


class NeuralEnsemble(Model):
    """Subclasses define `encode`, `prepare`, `build`, `collate` and (optionally) `parameter_groups`, `sort_key`."""

    EVAL_BATCH = 256

    def __init__(self, settings, size, seed):
        """`settings`: SurrogateConfig.attentivefp / .chemberta (architecture + training); `size`: members."""
        self.settings, self.size, self.seed = settings, size, seed
        self.states = []                              # CPU state_dict per member
        self.arch = {}
        self.y_mean, self.y_std = 0.0, 1.0
        self.device, self.predict_device, self.predict_threads = "auto", "cpu", 1
        self._nets = {}

    def set_runtime(self, settings):
        runtime = (settings.device, settings.predict_device, settings.predict_threads)
        if runtime != (self.device, self.predict_device, self.predict_threads):
            self.device, self.predict_device, self.predict_threads = runtime
            self._nets = {}                           # rebuilt on the new device

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_nets"] = {}
        state.pop("_tokenizer", None)
        return state

    # ------------------------------------------------------------------------------------- hooks
    def encode(self, smiles):
        """(items, valid): one model input per VALID molecule (in order) and the boolean mask over `smiles`."""
        raise NotImplementedError

    def prepare(self, items):
        """Fill `self.arch` (the numbers `build` needs) before training."""

    def build(self, pretrained):
        """A new torch module (`pretrained`: with the pretrained weights where there are any, else only the architecture)."""
        raise NotImplementedError

    def collate(self, items, device):
        """The positional inputs of the module for a list of items."""
        raise NotImplementedError

    def parameter_groups(self, net, learning_rate):
        return [{"params": list(net.parameters()), "lr": learning_rate}]

    def sort_key(self, item):
        """Items of similar cost end up in the same prediction batch (less padding)."""
        return 0

    # ------------------------------------------------------------------------------------- training
    def fit(self, smiles, y):
        smiles = list(smiles)
        items, valid = self.encode(smiles)
        y = np.asarray(y, dtype=np.float64)[valid]
        kept = [s for s, ok in zip(smiles, valid) if ok]
        if len(items) < 2:
            raise ValueError("a neural surrogate needs at least 2 valid molecules to train on")
        self.y_mean, self.y_std = float(y.mean()), float(y.std()) or 1.0
        z = ((y - self.y_mean) / self.y_std).astype(np.float32)
        val = np.array([is_validation(s, self.settings.validation_fraction) for s in kept])
        train_idx, val_idx = np.flatnonzero(~val), np.flatnonzero(val)
        if len(val_idx) < 2 or len(train_idx) < 2:
            train_idx = val_idx = np.arange(len(items))        # too few molecules to hold any out: the loss on all of them
        self.prepare(items)
        device = resolve_device(self.device)
        self.states = []
        for member in range(self.size):
            start = time.time()
            state, best, epochs = self._train_member(items, z, train_idx, val_idx, self.seed + member, device)
            self.states.append(state)
            logger.info("%s member %d/%d: %d molecules, %d epochs, validation loss %.4f, %.0f s on %s", self.kind, member + 1,
                        self.size, len(train_idx), epochs, best, time.time() - start, device)
        self._nets = {}
        return self

    def _train_member(self, items, z, train_idx, val_idx, seed, device):
        s = self.settings
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        net = self.build(pretrained=True).to(device)
        groups = [g for g in self.parameter_groups(net, s.learning_rate) if g["params"]]
        optimizer = torch.optim.AdamW(groups, weight_decay=s.weight_decay)
        loss_fn = torch.nn.SmoothL1Loss()
        target = torch.tensor(z)
        best, best_state, stale, epochs = math.inf, None, 0, 0
        for epoch in range(s.epochs):
            net.train()
            order = rng.permutation(train_idx)
            for k in range(0, len(order), s.batch_size):
                part = order[k:k + s.batch_size]
                optimizer.zero_grad()
                out = net(*self.collate([items[i] for i in part], device)).squeeze(-1)
                loss_fn(out, target[part].to(device)).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
            epochs = epoch + 1
            val = float(np.mean((self._forward(net, [items[i] for i in val_idx], device) - z[val_idx]) ** 2))
            if val < best - 1e-5:
                best, stale = val, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
            else:
                stale += 1
                if stale >= s.patience:
                    break
        del net, optimizer
        if device == "cuda":
            torch.cuda.empty_cache()
        return best_state, best, epochs

    # ------------------------------------------------------------------------------------- prediction
    def _forward(self, net, items, device):
        """Raw outputs (standardised units) of `net` for `items`, in order."""
        net.eval()
        out = np.zeros(len(items), dtype=np.float32)
        order = sorted(range(len(items)), key=lambda i: self.sort_key(items[i]))
        with torch.no_grad():
            for k in range(0, len(order), self.EVAL_BATCH):
                part = order[k:k + self.EVAL_BATCH]
                out[part] = net(*self.collate([items[i] for i in part], device)).squeeze(-1).float().cpu().numpy()
        return out

    def _net(self, member, device):
        if (member, device) not in self._nets:
            net = self.build(pretrained=False)
            net.load_state_dict(self.states[member])
            self._nets[(member, device)] = net.to(device)
        return self._nets[(member, device)]

    def predict(self, smiles):
        smiles = list(smiles)
        items, valid = self.encode(smiles)
        mean, std = np.zeros(len(smiles)), np.zeros(len(smiles))
        if not items:
            return mean, std, valid
        device = resolve_device(self.predict_device)
        with cpu_threads(self.predict_threads if device == "cpu" else torch.get_num_threads()):
            per_member = np.stack([self._forward(self._net(m, device), items, device) for m in range(len(self.states))])
        per_member = per_member.astype(np.float64) * self.y_std + self.y_mean
        mean[valid], std[valid] = per_member.mean(axis=0), per_member.std(axis=0)
        return mean, std, valid


class AttentiveFpModel(NeuralEnsemble):
    kind = "attentivefp"

    def encode(self, smiles):
        from learning.graphs import molecule_graph

        graphs = [molecule_graph(s) for s in smiles]
        return [g for g in graphs if g is not None], np.array([g is not None for g in graphs], dtype=bool)

    def prepare(self, items):
        self.arch = {"in_channels": int(items[0].x.shape[1]), "edge_dim": int(items[0].edge_attr.shape[1])}

    def build(self, pretrained):
        from torch_geometric.nn.models import AttentiveFP

        s = self.settings
        return AttentiveFP(in_channels=self.arch["in_channels"], hidden_channels=s.hidden_channels, out_channels=1,
                           edge_dim=self.arch["edge_dim"], num_layers=s.num_layers, num_timesteps=s.num_timesteps,
                           dropout=s.dropout)

    def collate(self, items, device):
        from torch_geometric.data import Batch

        batch = Batch.from_data_list(items).to(device)
        return batch.x, batch.edge_index, batch.edge_attr, batch.batch

    def sort_key(self, item):
        return item.x.shape[0]


class _Transformer(torch.nn.Module):
    """Pretrained encoder + mean pooling over the real tokens + a linear head."""

    def __init__(self, encoder, dropout):
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(encoder.config.hidden_size, 1))

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head((hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))


def _hub(loader, name, **kwargs):
    """From the local Hugging Face cache when the files are there (no network round trip), else from the hub."""
    try:
        return loader(name, local_files_only=True, **kwargs)
    except OSError:
        return loader(name, **kwargs)


class ChembertaModel(NeuralEnsemble):
    kind = "chemberta"

    def _tok(self):
        if getattr(self, "_tokenizer", None) is None:
            from transformers import AutoTokenizer

            self._tokenizer = _hub(AutoTokenizer.from_pretrained, self.settings.pretrained)
        return self._tokenizer

    def encode(self, smiles):
        canonical = [canonical_smiles(s) for s in smiles]
        valid = np.array([c is not None for c in canonical], dtype=bool)
        todo = [c for c in canonical if c is not None]
        ids = self._tok()(todo, truncation=True, max_length=self.settings.max_length)["input_ids"] if todo else []
        return list(ids), valid

    def prepare(self, items):
        from transformers import AutoConfig

        self.arch = {"config": _hub(AutoConfig.from_pretrained, self.settings.pretrained).to_dict(),
                     "pad_id": self._tok().pad_token_id}

    def build(self, pretrained):
        import transformers
        from transformers import AutoModel
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        transformers.logging.set_verbosity_error()          # "pooler weights newly initialized": the pooler is not used
        if pretrained:
            encoder = _hub(AutoModel.from_pretrained, self.settings.pretrained)
        else:
            config = dict(self.arch["config"])
            encoder = AutoModel.from_config(CONFIG_MAPPING[config["model_type"]].from_dict(config))
        return _Transformer(encoder, self.settings.dropout)

    def collate(self, items, device):
        width = max(len(i) for i in items)
        ids = torch.full((len(items), width), self.arch["pad_id"], dtype=torch.long)
        mask = torch.zeros((len(items), width), dtype=torch.float)
        for row, item in enumerate(items):
            ids[row, :len(item)] = torch.tensor(item)
            mask[row, :len(item)] = 1.0
        return ids.to(device), mask.to(device)

    def parameter_groups(self, net, learning_rate):
        return [{"params": list(net.head.parameters()), "lr": learning_rate},
                {"params": list(net.encoder.parameters()), "lr": learning_rate * self.settings.encoder_lr_factor}]

    def sort_key(self, item):
        return len(item)
