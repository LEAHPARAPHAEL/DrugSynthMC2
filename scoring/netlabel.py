"""The `net_label` scorer: the policy/value network's own value head for FINISHED molecules (`net.outcome: oracle`).

In the one-network version of PUCT the network reads unfinished molecules (policy and value heads) and finished ones alike; its
head for the `net_label` component of the `product` is trained on the oracle label of the final molecules, so no separate
surrogate exists. The raw score is the head's sigmoid output, already the factor in [0, 1] (`unit_range` (0, 1)). The head is
the component's position among `product.components` (head 0 is the whole product).
"""

import numpy as np

from scoring.base import BATCH, Scorer
from settings.config import active


class NetLabelScorer(Scorer):
    name = "net_label"
    maximize = True
    kind = BATCH
    failure_value = -1.0
    unit_range = (0.0, 1.0)

    def __init__(self):
        from learning.netpolicy import load_net

        config = active()
        names = [c["scorer"] for c in config.product.components]
        if "net_label" not in names:
            raise ValueError("the net_label scorer needs a `net_label` entry in product.components (it names the network head)")
        self.head = 1 + names.index("net_label")
        self.config = config
        self.model, self.version = load_net(config)
        if self.model is None:
            raise FileNotFoundError(f"no policy/value network in {config.run_path(config.paths.net_dir)}: the net_label scorer needs "
                                    "one (round 0 trains the first, from the labelled playouts; see net.pretrain and net.min_samples)")
        if self.head >= len(self.model.head_names):
            raise ValueError(f"network v{self.version} has {len(self.model.head_names)} heads, the product needs head {self.head}: "
                             "it was trained with other net.heads / product.components")
        self.digest = self._digest()

    def _digest(self):
        from learning.store import ModelStore

        return ModelStore(self.config.run_path(self.config.paths.net_dir)).digest(self.version)

    def cache_key_params(self):
        return (self.version, self.digest, self.head)

    def score_many(self, states):
        if not states:
            return []
        none = np.zeros((0, 3), dtype=np.int64)               # a finished molecule has no move to choose
        _, values = self.model.infer(list(states), [none] * len(states))
        return [float(v) for v in values[:, self.head]]

    def score(self, state):
        return self.score_many([state])[0]
