"""Clean comparison: every model tuned the same way, selection seed disjoint from evaluation seeds.

Tuning/evaluation harness only (repo code before commit 1a586b1: mu, RBF, uniform eps term).
Models (same weighted layer unless noted; same seeds, split and injected edges for all):
  standard   : StandardGCN (GCNConv), training settings tuned
  uniform    : WeightedGCN with eps = 1 (uniform 1/|N(v)|), training settings tuned on its own
  vae_s0.5   : WeightedGCN, VAE mu with sigma_x^2 = 0.5 (beta = 1, current); tau, eps + training tuned
  vae_s0.002 : same with sigma_x^2 = 0.002 (beta = 0.004)
  aa         : baseline: same softmax/eps weighting, but score = Adamic-Adar on the observed graph
  cos_x      : baseline: same weighting, score = cosine of raw features
Selection: hyperopt TPE, TRIALS per model, VALIDATION accuracy on one graph with injection seed
SELECT_SEED (40% rate) and VAE/model seed SELECT_SEED. Evaluation: seeds 1-5 x 7 rates.
ogbn-arxiv: OGB official time split; injection via arxiv_data.inject_sparse (same distribution,
no dense N x N matrix). Adamic-Adar computed in edge chunks (same values).
Usage: python baselines.py <Dataset> [trials]
"""
from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from hyperopt import STATUS_OK, Trials, fmin, hp, space_eval, tpe
from torch_geometric.utils import softmax

from arxiv_data import inject_sparse, load_arxiv
from hpo import TRAINING_SPACE, WEIGHTING_SPACE, load_data
from models import StandardGCN, WeightedGCN, train_vae
from models.weighted_gcn import WeightedGCNLayer  # noqa: F401  (layer reused via WeightedGCN)
from utils import inject_edges, set_seed, train_and_evaluate

SELECT_SEED = 101
SELECT_RATE = 0.4
EVAL_SEEDS = (1, 2, 3, 4, 5)
EVAL_RATES = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
TPE_SEED = 0
log = logging.getLogger("baselines")


class ScoreWeightedGCN(WeightedGCN):
    """Same layer and weighting as WeightedGCN, but the similarity is a given per-edge score."""

    def forward(self, x, edge_index, scores):
        source, target = edge_index
        n = x.size(0)
        learned = softmax(scores / self.tau, target, num_nodes=n)
        degrees = torch.bincount(target, minlength=n).float()
        uniform = 1.0 / degrees[target].clamp(min=1)
        weights = (1 - self.epsilon) * learned + self.epsilon * uniform
        x = F.relu(self.conv1(x, edge_index, weights))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index, weights)


def adamic_adar(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    src, dst = edge_index.cpu().numpy()
    adj = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(1)).ravel()
    inv_log = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
    chunk = 200_000
    score = np.concatenate([adj[src[i:i + chunk]].multiply(adj[dst[i:i + chunk]]).tocsr() @ inv_log
                            for i in range(0, len(src), chunk)])
    return torch.tensor(score, dtype=torch.float)


def vae_mu(data, seed: int, s2: float, device) -> torch.Tensor:
    set_seed(seed)
    vae, _ = train_vae(features=data.x[data.train_mask], latent_dim=64, epochs=200, beta=2 * s2)
    vae.eval()
    with torch.no_grad():
        mu, _ = vae.encode(data.x)
    return mu.to(device)


MODELS = {
    "standard": {"space": TRAINING_SPACE},
    "uniform": {"space": TRAINING_SPACE},
    "vae_s0.5": {"space": {**TRAINING_SPACE, **WEIGHTING_SPACE}, "s2": 0.5},
    "vae_s0.002": {"space": {**TRAINING_SPACE, **WEIGHTING_SPACE}, "s2": 0.002},
    "aa": {"space": {**TRAINING_SPACE, **WEIGHTING_SPACE}},
    "cos_x": {"space": {**TRAINING_SPACE, **WEIGHTING_SPACE}},
}


class Inputs:
    """Per-(seed, rate) graph plus whatever each model needs as its third forward argument."""

    def __init__(self, data, device, sparse_injection: bool = False):
        self.data, self.device = data, device
        self.inject = inject_sparse if sparse_injection else inject_edges
        self.mu_cache: dict[tuple[int, float], torch.Tensor] = {}
        self.score_cache: dict[tuple, torch.Tensor] = {}

    def mu(self, seed: int, s2: float) -> torch.Tensor:
        if (seed, s2) not in self.mu_cache:
            self.mu_cache[(seed, s2)] = vae_mu(self.data, seed, s2, self.device)
        return self.mu_cache[(seed, s2)]

    def graph(self, seed: int, rate: float):
        edge_index, _ = self.inject(edge_index=self.data.edge_index.cpu(), num_nodes=self.data.num_nodes,
                                     edge_rate=rate, seed=seed)
        return edge_index.to(self.device)

    def third_arg(self, name: str, seed: int, edge_index: torch.Tensor):
        x = self.data.x
        if name == "standard":
            return None
        if name == "uniform":
            return torch.zeros(x.size(0), 1, device=self.device)  # unused at eps = 1
        if name.startswith("vae"):
            return self.mu(seed, MODELS[name]["s2"])
        key = (name, seed, edge_index.size(1), int(edge_index.sum().item()))
        if key not in self.score_cache:
            src, dst = edge_index
            if name == "aa":
                score = adamic_adar(edge_index, x.size(0)).to(self.device)
            else:
                score = F.cosine_similarity(x[src], x[dst], dim=1)
            self.score_cache = {k: v for k, v in self.score_cache.items() if k[0] != name or k[1] == seed}
            self.score_cache[key] = score
        return self.score_cache[key]


def build(name: str, params: dict[str, Any], dims, device):
    if name == "standard":
        return StandardGCN(input_dim=dims[0], hidden_dim=params["hidden_dim"], num_classes=dims[1],
                           dropout=params["dropout"]).to(device)
    tau, eps = (1.0, 1.0) if name == "uniform" else (params["tau"], params["epsilon"])
    cls = ScoreWeightedGCN if name in ("aa", "cos_x") else WeightedGCN
    return cls(input_dim=dims[0], hidden_dim=params["hidden_dim"], num_classes=dims[1],
               tau=tau, epsilon=eps, dropout=params["dropout"]).to(device)


def run(name, params, inputs: Inputs, edge_index, seed, dims) -> tuple[float, float]:
    third = inputs.third_arg(name, seed, edge_index)
    set_seed(seed)
    model = build(name, params, dims, inputs.device)
    test, val = train_and_evaluate(model=model, features=inputs.data.x, edge_index=edge_index,
                                   embeddings=third, data=inputs.data, epochs=200,
                                   learning_rate=params["learning_rate"],
                                   weight_decay=params["weight_decay"], return_val_accuracy=True)
    return float(test), float(val)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    name_ds = sys.argv[1]
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arxiv = name_ds == "ogbn-arxiv"
    data, num_features, num_classes = load_arxiv(device) if arxiv else load_data(name_ds, device)
    dims = (num_features, num_classes)
    inputs = Inputs(data, device, sparse_injection=arxiv)
    started = time.time()

    select_graph = inputs.graph(SELECT_SEED, SELECT_RATE)
    best: dict[str, dict[str, Any]] = {}
    trial_rows = []
    for name, spec in MODELS.items():
        def objective(params, name=name):
            _, val = run(name, params, inputs, select_graph, SELECT_SEED, dims)
            trial_rows.append({"model": name, **params, "val_accuracy": val})
            return {"loss": -val, "status": STATUS_OK}
        found = fmin(fn=objective, space=spec["space"], algo=tpe.suggest, max_evals=trials,
                     trials=Trials(), rstate=np.random.default_rng(TPE_SEED), show_progressbar=False)
        best[name] = space_eval(spec["space"], found)
        log.info("%s %s best %s", name_ds, name, best[name])
    pd.DataFrame(trial_rows).to_csv(f"baselines_{name_ds}_trials.csv", index=False)

    rows = []
    for seed in EVAL_SEEDS:
        for rate in EVAL_RATES:
            edge_index = inputs.graph(seed, rate)
            for name in MODELS:
                test, val = run(name, best[name], inputs, edge_index, seed, dims)
                rows.append({"model": name, "seed": seed, "edge_rate": rate, "test": test, "val": val})
        log.info("%s eval seed %d done", name_ds, seed)
    raw = pd.DataFrame(rows)
    raw.to_csv(f"baselines_{name_ds}_raw.csv", index=False)
    summary = raw.groupby(["model", "edge_rate"])["test"].agg(["mean", "std"]).reset_index()
    summary.to_csv(f"baselines_{name_ds}_summary.csv", index=False)
    meta = {"dataset": name_ds, "trials_per_model": trials, "select_seed": SELECT_SEED,
            "select_rate": SELECT_RATE, "eval_seeds": list(EVAL_SEEDS), "eval_rates": list(EVAL_RATES),
            "best": best, "minutes": round((time.time() - started) / 60, 1)}
    with open(f"baselines_{name_ds}_best.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, default=float)
    log.info("done in %.1f min", meta["minutes"])


if __name__ == "__main__":
    main()
