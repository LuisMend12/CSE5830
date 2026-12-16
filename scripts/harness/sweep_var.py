"""Sweep of the VAE decoder variance sigma_x^2 (Gaussian likelihood), measured by the GCN advantage.

The current loss, summed MSE + beta*KL, is the negative ELBO of a Gaussian decoder with fixed
variance sigma_x^2 = 1/2. With variance s2 the loss is MSE/(2*s2) + KL, which is (1/(2*s2)) times
(MSE + 2*s2*KL): the same minimizer as the existing train_vae(beta=2*s2). Uses only repo code.

Per dataset and s2: train the VAE per seed (frozen mu), then for seeds 1-5 x rates run the weighted
GCN with the hyperopt-tuned settings (results_hpo_<D>/best_params.json) and the eps=1 control
(same settings, eps=1: independent of the VAE, so it is run once per seed/rate).
Advantage = weighted - control, paired by seed. Selection should use VALIDATION advantage.
Also logs: reconstruction of mu (decode(mu)) vs predict-the-average on val nodes, KL proxy
mean ||mu||^2, active units, per-node AUC (cosine and RBF on mu) at 40% injection.
Usage: python sweep_var.py <Dataset>
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from diag_separation import per_node_auc
from hpo import EVAL_RATES, EVAL_SEEDS, load_data, run_once
from models import train_vae
from utils import inject_edges, set_seed

SIGMA2 = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def train_mu(data, seed: int, s2: float, device):
    set_seed(seed)
    vae, _ = train_vae(features=data.x[data.train_mask], latent_dim=64, epochs=200, beta=2 * s2)
    vae.eval()
    with torch.no_grad():
        mu, _ = vae.encode(data.x)
        recon = vae.decode(mu)
    x = data.x
    mean_x = x[data.train_mask].mean(0)
    val = data.val_mask
    stats = {
        "recon_val": ((recon[val] - x[val]) ** 2).sum(1).mean().item(),
        "baseline_val": ((mean_x - x[val]) ** 2).sum(1).mean().item(),
        "mu2": (mu ** 2).sum(1).mean().item(),
        "active_units": int((mu.var(0) > 0.01).sum().item()),
    }
    return mu.to(device), stats


def separation(mu, data, seed: int):
    edge_index, labels = inject_edges(edge_index=data.edge_index, num_nodes=data.num_nodes,
                                      edge_rate=0.4, seed=seed)
    src, dst = edge_index.to(mu.device)
    real = labels.cpu().numpy() == 0
    with torch.no_grad():
        cos = F.cosine_similarity(mu[src], mu[dst], dim=1).cpu().numpy()
        rbf = -(mu[src] - mu[dst]).pow(2).sum(1).cpu().numpy()
    target = dst.cpu().numpy()
    return per_node_auc(cos, real, target)[0], per_node_auc(rbf, real, target)[0]


def main() -> None:
    name = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, num_features, num_classes = load_data(name, device)
    dims = (num_features, num_classes)
    with open(f"results_hpo_{name}/best_params.json", encoding="utf-8") as handle:
        weighted = json.load(handle)["best"]["weighted"]
    control = {**weighted, "epsilon": 1.0}

    graphs = {}
    rows = []
    for seed in EVAL_SEEDS:
        for rate in EVAL_RATES:
            edge_index, _ = inject_edges(edge_index=data.edge_index, num_nodes=data.num_nodes,
                                         edge_rate=rate, seed=seed)
            graphs[(seed, rate)] = edge_index.to(device)
            dummy = torch.zeros(data.num_nodes, 1, device=device)  # unused at eps=1
            test, val = run_once("weighted", control, data, graphs[(seed, rate)], dummy, seed, dims, device)
            rows.append({"s2": "control", "seed": seed, "edge_rate": rate, "test": test, "val": val})
    print(f"{name}: control done", flush=True)

    vae_rows = []
    for s2 in SIGMA2:
        for seed in EVAL_SEEDS:
            mu, stats = train_mu(data, seed, s2, device)
            cos_auc, rbf_auc = separation(mu, data, seed)
            vae_rows.append({"s2": s2, "seed": seed, **stats, "auc_cos": cos_auc, "auc_rbf": rbf_auc})
            for rate in EVAL_RATES:
                test, val = run_once("weighted", weighted, data, graphs[(seed, rate)], mu, seed, dims, device)
                rows.append({"s2": s2, "seed": seed, "edge_rate": rate, "test": test, "val": val})
        print(f"{name}: s2={s2} done", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(f"sweep_var_{name}_raw.csv", index=False)
    pd.DataFrame(vae_rows).to_csv(f"sweep_var_{name}_vae.csv", index=False)

    ctrl = raw[raw.s2 == "control"].set_index(["seed", "edge_rate"])
    out = []
    for s2 in SIGMA2:
        w = raw[raw.s2 == s2].set_index(["seed", "edge_rate"])
        d_val = (w.val - ctrl.val) * 100
        d_test = (w.test - ctrl.test) * 100
        v = pd.DataFrame(vae_rows)
        v = v[v.s2 == s2]
        out.append({
            "sigma_x2": s2, "beta_equiv": 2 * s2,
            "adv_val_mean": d_val.mean(), "adv_test_mean": d_test.mean(),
            "adv_test_ge40": d_test[d_test.index.get_level_values(1) >= 0.4].mean(),
            "test_wins_of_35": int((d_test > 0).sum()),
            "recon_val": v.recon_val.mean(), "baseline_val": v.baseline_val.mean(),
            "active_units": v.active_units.mean(), "mu2": v.mu2.mean(),
            "auc_cos": v.auc_cos.mean(), "auc_rbf": v.auc_rbf.mean(),
        })
    summary = pd.DataFrame(out)
    summary.to_csv(f"sweep_var_{name}_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
