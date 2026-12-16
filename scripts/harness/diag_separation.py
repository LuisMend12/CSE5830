"""Diagnostic: how well do edge similarities separate real from injected edges?

Measurement only. Uses the project's own train_vae (with its existing beta argument),
inject_edges, split and calculate_neighbor_weights; no new model code.

For each dataset, beta, seed (injection rate 0.4) it reports ROC-AUC (real edge = positive):
  global AUC   : over all directed edges
  per-node AUC : within each target node that has both real and injected incoming edges,
                 averaged over those nodes (what a per-node softmax can actually use)
for these scores:
  rbf_x  : -||x_u - x_v||          (RBF is monotone in distance, so AUC is the same)
  cos_x  : cosine(x_u, x_v)
  rbf_mu : -||mu_u - mu_v||
  cos_mu : cosine(mu_u, mu_v)
  exp_mu : -(||mu_u - mu_v||^2 + tr S_u + tr S_v)   (expected squared distance, indep. Gaussians)
Also: weight selectivity of the current p(u|v) (calculate_neighbor_weights, eps=0.1) for several
tau: mean of p(u|v)*deg(v) on real vs injected edges (both = 1 when weights are uniform).
Usage: python diag_separation.py <Dataset> [seeds...]
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from torch_geometric.datasets import Planetoid, WikiCS

from models import train_vae
from models.weighted_gcn import calculate_neighbor_weights
from utils import create_custom_split, inject_edges, set_seed

RATE = 0.4
BETAS = [1.0, 0.1, 0.01, 0.0]
TAUS = [0.5, 0.1, 0.02]


def load(name):
    if name == "WikiCS":
        return WikiCS(root=f"./data/{name}", is_undirected=True)
    return Planetoid(root=f"./data/{name}", name=name)


def per_node_auc(score, is_real, target):
    order = np.argsort(target, kind="stable")
    t, s, y = target[order], score[order], is_real[order]
    bounds = np.flatnonzero(np.diff(t)) + 1
    aucs = []
    for s_g, y_g in zip(np.split(s, bounds), np.split(y, bounds)):
        n_pos, n_neg = y_g.sum(), (~y_g).sum()
        if n_pos == 0 or n_neg == 0:
            continue
        r = rankdata(s_g)
        aucs.append((r[y_g].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(aucs)), len(aucs)


def scores(x, mu, logvar, src, dst):
    tr = logvar.exp().sum(dim=1)
    d_mu = (mu[src] - mu[dst]).pow(2).sum(dim=1)
    return {
        "rbf_x": -(x[src] - x[dst]).pow(2).sum(dim=1),
        "cos_x": F.cosine_similarity(x[src], x[dst], dim=1),
        "rbf_mu": -d_mu,
        "cos_mu": F.cosine_similarity(mu[src], mu[dst], dim=1),
        "exp_mu": -(d_mu + tr[src] + tr[dst]),
    }


def selectivity(mu, edge_index, is_real, tau):
    _, w = calculate_neighbor_weights(mu, edge_index, tau=tau, epsilon=0.1)
    deg = torch.bincount(edge_index[1], minlength=mu.size(0)).float()
    rel = (w * deg[edge_index[1]]).cpu().numpy()
    return rel[is_real].mean(), rel[~is_real].mean()


def main():
    name = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [1, 2, 3]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load(name)[0].to(device)
    data = create_custom_split(data, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    print("dataset,beta,seed,kl_proxy_mu2,score,global_auc,per_node_auc,nodes_used")
    sel_rows = []
    for beta in BETAS:
        for seed in seeds:
            set_seed(seed)
            vae, _ = train_vae(features=data.x[data.train_mask], latent_dim=64, epochs=200, beta=beta)
            vae.eval()
            with torch.no_grad():
                mu, logvar = vae.encode(data.x)
            mu, logvar = mu.to(device), logvar.to(device)
            edge_index, labels = inject_edges(edge_index=data.edge_index, num_nodes=data.num_nodes,
                                              edge_rate=RATE, seed=seed)
            edge_index = edge_index.to(device)
            is_real = (labels.cpu().numpy() == 0)
            src, dst = edge_index
            mu2 = (mu ** 2).sum(dim=1).mean().item()
            with torch.no_grad():
                for key, s in scores(data.x, mu, logvar, src, dst).items():
                    if key.endswith("_x") and beta != BETAS[0]:
                        continue  # raw-feature scores don't depend on beta
                    s = s.cpu().numpy()
                    g = roc_auc_score(is_real, s)
                    p, n = per_node_auc(s, is_real, dst.cpu().numpy())
                    print(f"{name},{beta},{seed},{mu2:.5f},{key},{g:.4f},{p:.4f},{n}", flush=True)
                for tau in TAUS:
                    r, f = selectivity(mu, edge_index, is_real, tau)
                    sel_rows.append(f"{name},{beta},{seed},{tau},{r:.4f},{f:.4f}")
    print("\nSELECTIVITY dataset,beta,seed,tau,mean p*deg real,mean p*deg injected")
    print("\n".join(sel_rows))


if __name__ == "__main__":
    main()
