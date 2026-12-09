"""Measurement harness for the VGAE (tooling; the model itself is in models/vgae.py).

For each dataset x seed x injection rate it:
  1. builds the noisy graph with utils.inject_edges (real = 0, injected = 1),
  2. calls our train_vgae on it (labels are NOT passed in),
  3. scores every observed edge with our edge_scores and turns them into weights
     with our scores_to_weights,
  4. reports, using the injected labels for EVALUATION ONLY:
       - global and per-node ROC-AUC of the scores (real vs injected; 0.5 = chance),
       - N_eff/deg of the weights (1 = uniform), weight on injected edges vs their share,
       - KL to N(0, I) and active units (Var over nodes of mu_d > 0.01) from encode_nodes,
       - whatever train_vgae returned in `info` (e.g. held-out reconstruction).
Writes vgae_diag_<Dataset>.csv and prints one line per run.

Usage:
    python -m scripts.run_vgae_diagnostics Cora --seeds 1 2 3 --rates 0.4 --tau 0.5 --epsilon 0.1
Comparison bars (per-node AUC at 40%): VAE 0.59 / 0.78 / 0.66, best structural
0.71 / 0.91 / 0.84, raw-feature cosine 0.82 / 0.89 / 0.89 (Cora / WikiCS / PubMed).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from torch_geometric.datasets import Planetoid, WikiCS

from models.vgae import edge_scores, encode_nodes, scores_to_weights, train_vgae
from utils import create_custom_split, inject_edges

ACTIVE_UNIT_VAR = 0.01


def load(name: str, device: torch.device):
    if name == "WikiCS":
        dataset = WikiCS(root=f"./data/{name}", is_undirected=True)
    else:
        dataset = Planetoid(root=f"./data/{name}", name=name)
    data = create_custom_split(dataset[0], train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    return data.to(device)


def per_node_auc(score: np.ndarray, is_real: np.ndarray, target: np.ndarray) -> tuple[float, int]:
    """Mean ROC-AUC within each target node that has both real and injected incoming edges."""
    order = np.argsort(target, kind="stable")
    t, s, y = target[order], score[order], is_real[order]
    bounds = np.flatnonzero(np.diff(t)) + 1
    aucs = []
    for s_g, y_g in zip(np.split(s, bounds), np.split(y, bounds)):
        n_pos, n_neg = y_g.sum(), (~y_g).sum()
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = rankdata(s_g)
        aucs.append((ranks[y_g].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def weight_stats(w: torch.Tensor, target: torch.Tensor, is_injected: torch.Tensor, n: int) -> dict:
    w = w.double()
    deg = torch.bincount(target, minlength=n).double()
    zeros = torch.zeros(n, dtype=torch.float64, device=w.device)
    total = zeros.index_add(0, target, w)
    sq = zeros.index_add(0, target, w * w)
    inj_mass = zeros.index_add(0, target, w * is_injected.double())
    inj_share = zeros.index_add(0, target, is_injected.double()) / deg.clamp(min=1)
    keep = deg >= 2
    return {
        "weights_sum_max_err": float((total[deg > 0] - 1).abs().max()),
        "neff_over_deg": float((1.0 / sq[keep] / deg[keep]).mean()),
        "injected_weight": float(inj_mass[keep].mean()),
        "injected_share": float(inj_share[keep].mean()),
    }


def latent_stats(mu: torch.Tensor, logstd: torch.Tensor) -> dict:
    kl = -0.5 * (1 + 2 * logstd - mu.pow(2) - torch.exp(2 * logstd)).sum(dim=1).mean()
    return {"kl_per_node": float(kl), "active_units": int((mu.var(dim=0) > ACTIVE_UNIT_VAR).sum())}


def run_one(data, name: str, seed: int, rate: float, args, config: dict) -> dict:
    edge_index, labels = inject_edges(edge_index=data.edge_index.cpu(), num_nodes=data.num_nodes,
                                      edge_rate=rate, seed=seed)
    edge_index = edge_index.to(data.x.device)
    is_injected = (labels == 1).to(data.x.device)

    model, info = train_vgae(data.x, edge_index, seed, **config)
    with torch.no_grad():
        scores = edge_scores(model, data.x, edge_index).detach()
        weights = scores_to_weights(scores, edge_index, data.num_nodes, args.tau, args.epsilon)
        try:
            mu, logstd = encode_nodes(model, data.x, edge_index)
            latent = latent_stats(mu, logstd)
        except (ValueError, NotImplementedError) as err:  # report, don't hide: latent stats become NaN
            print(f"WARNING encode_nodes failed ({err}); kl_per_node / active_units set to NaN", flush=True)
            latent = {"kl_per_node": float("nan"), "active_units": float("nan")}
    if scores.shape != (edge_index.size(1),):
        raise ValueError(f"edge_scores must return shape [{edge_index.size(1)}], got {tuple(scores.shape)}")

    row = {"dataset": name, "seed": seed, "rate": rate, "tau": args.tau, "epsilon": args.epsilon}
    if rate > 0:
        s = scores.cpu().numpy()
        real = ~is_injected.cpu().numpy()
        row["global_auc"] = float(roc_auc_score(real, s))
        row["per_node_auc"], row["auc_nodes"] = per_node_auc(s, real, edge_index[1].cpu().numpy())
    row.update(weight_stats(weights, edge_index[1], is_injected, data.num_nodes))
    row.update(latent)
    row.update({f"info_{k}": v for k, v in info.items()})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["Cora", "CiteSeer", "PubMed", "WikiCS"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--rates", type=float, nargs="+", default=[0.4])
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--config", type=str, default="{}", help='JSON passed to train_vgae, e.g. \'{"epochs": 200}\'')
    args = parser.parse_args()
    config = json.loads(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load(args.dataset, device)
    rows = []
    for seed in args.seeds:
        for rate in args.rates:
            row = run_one(data, args.dataset, seed, rate, args, config)
            rows.append(row)
            print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(f"vgae_diag_{args.dataset}.csv", index=False)


if __name__ == "__main__":
    main()
