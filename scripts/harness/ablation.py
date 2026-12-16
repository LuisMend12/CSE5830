"""Ablation of tau and epsilon (harness only; repo code before 1a586b1: mu, RBF, uniform eps-term).

Per dataset, at a fixed 40% injection, seeds 1-5:
  - training settings = the hyperopt-tuned weighted settings (results_hpo_<D>/best_params.json)
  - tau sweep : TAUS, epsilon fixed at its tuned value
  - eps sweep : EPSILONS, tau fixed at its tuned value (eps = 1 is the uniform control)
  - two VAEs  : sigma_x^2 = 0.5 (beta = 1, the reported one) and 0.002 (beta = 0.004)
Records test and validation accuracy, and N_eff/deg of the weights (mean over nodes, deg >= 2).
Caveat: seed 1 at 40% was the hyperopt tuning graph, so the tuned point is favoured on seed 1.
Usage: python ablation.py <Dataset>
"""
from __future__ import annotations

import json
import sys

import pandas as pd
import torch

from hpo import load_data, run_once
from models import train_vae
from models.weighted_gcn import calculate_neighbor_weights
from utils import inject_edges, set_seed

RATE = 0.4
SEEDS = (1, 2, 3, 4, 5)
TAUS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
EPSILONS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
VAES = {"0.5": 1.0, "0.002": 0.004}  # sigma_x^2 -> beta


def neff_ratio(mu, edge_index, tau, eps, n):
    with torch.no_grad():
        _, w = calculate_neighbor_weights(mu, edge_index, tau=tau, epsilon=eps)
    target = edge_index[1]
    deg = torch.bincount(target, minlength=n).double()
    sq = torch.zeros(n, dtype=torch.float64, device=w.device).index_add(0, target, w.double() ** 2)
    keep = deg >= 2
    return float((1.0 / sq[keep] / deg[keep]).mean())


def main() -> None:
    name = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, num_features, num_classes = load_data(name, device)
    dims = (num_features, num_classes)
    with open(f"results_hpo_{name}/best_params.json", encoding="utf-8") as handle:
        tuned = json.load(handle)["best"]["weighted"]
    rows = []
    for seed in SEEDS:
        edge_index, _ = inject_edges(edge_index=data.edge_index, num_nodes=data.num_nodes,
                                     edge_rate=RATE, seed=seed)
        edge_index = edge_index.to(device)
        for s2, beta in VAES.items():
            set_seed(seed)
            vae, _ = train_vae(features=data.x[data.train_mask], latent_dim=64, epochs=200, beta=beta)
            vae.eval()
            with torch.no_grad():
                mu, _ = vae.encode(data.x)
            mu = mu.to(device)
            grid = [("tau", t, tuned["epsilon"]) for t in TAUS] + \
                   [("epsilon", tuned["tau"], e) for e in EPSILONS]
            for sweep, tau, eps in grid:
                params = {**tuned, "tau": tau, "epsilon": eps}
                test, val = run_once("weighted", params, data, edge_index, mu, seed, dims, device)
                rows.append({"dataset": name, "vae_s2": s2, "sweep": sweep, "seed": seed, "tau": tau,
                             "epsilon": eps, "test": test, "val": val,
                             "neff_over_deg": neff_ratio(mu, edge_index, tau, eps, data.num_nodes)})
        print(f"{name} seed {seed} done", flush=True)
    pd.DataFrame(rows).to_csv(f"ablation_{name}.csv", index=False)
    print(f"{name} ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
