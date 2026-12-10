"""GenScore worker: runs in the GenScore Python environment (torch, torch_geometric), talks JSON lines on stdin / stdout.

    <env-genscore python> oracles/genscore_worker.py --repo ~/.cache/dsmc-benchmark/rescoring/GenScore

Request:  {"pocket": pdb, "ligands": sdf (one molecule per pose, named), "models": [...], "cutoff": 10.0}
Response: {"ok": true, "scores": {model: {molecule name: score}}} or {"ok": false, "error": "..."}.
Standalone on purpose (no project imports): the environment has no access to the repository's code. The torch import
happens inside `genscore_scorer`, so the protocol loop is testable without it.
"""

import argparse
import importlib.util
import json
import os
import sys

KW = dict(batch_size=128, dist_threhold=5.0, num_workers=0, num_node_featsp=41, num_node_featsl=41, num_edge_featsp=5,
          num_edge_featsl=10, hidden_dim0=128, hidden_dim=128, n_gaussians=10, dropout_rate=0.15)


def serve(score, stdin, stdout):
    """Answer one JSON request per line with `score(request)` until stdin closes."""
    for line in stdin:
        if not line.strip():
            continue
        try:
            response = {"ok": True, **score(json.loads(line))}
        except Exception as error:
            response = {"ok": False, "error": repr(error)[:500]}
        stdout.write(json.dumps(response) + "\n")
        stdout.flush()


def genscore_scorer(repo):
    """The real scoring function (GenScore's example script as a module)."""
    import torch

    repo = os.path.expanduser(repo)
    sys.path.insert(0, repo)
    spec = importlib.util.spec_from_file_location("genscore_cli", os.path.join(repo, "example", "genscore.py"))
    module = importlib.util.module_from_spec(spec)
    sys.argv = ["genscore"]
    spec.loader.exec_module(module)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def score(request):
        out = {}
        for model in request["models"]:
            encoder = "gt" if model.startswith("GT") else "gatedgcn"
            ids, preds = module.scoring(prot=request["pocket"], lig=request["ligands"],
                                        modpath=os.path.join(repo, "trained_models", model + ".pth"),
                                        cut=request["cutoff"], gen_pocket=False, encoder=encoder, explicit_H=False,
                                        use_chirality=True, parallel=False, device=device, **KW)
            # GenScore names a pose "<molecule name>-<position in the file>"; molecules it cannot convert are left out
            out[model] = {str(i).rsplit("-", 1)[0]: float(p) for i, p in zip(ids, preds)}
        return {"scores": out}

    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    reply = os.fdopen(os.dup(1), "w")      # the protocol channel; library prints go to stderr
    os.dup2(2, 1)
    serve(genscore_scorer(args.repo), sys.stdin, reply)


if __name__ == "__main__":
    main()
