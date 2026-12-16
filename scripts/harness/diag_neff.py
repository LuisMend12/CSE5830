"""Diagnostic: how far from uniform are the actual neighbor weights p(u|v)?

Measurement only. Uses the project's own train_vae, inject_edges, split and
calculate_neighbor_weights (server copy = code before 1a586b1: mu, RBF, uniform eps-term).

Per target node v with deg(v) >= 2 (incoming edges, 40% injection):
  N_eff(v)   = 1 / sum_u p(u|v)^2        (= deg(v) when uniform)
  ratio(v)   = N_eff(v) / deg(v)          (1 = uniform, small = concentrated)
  Hn(v)      = H(v) / log deg(v)          (normalized entropy, 1 = uniform)
  inj_mass(v)= sum of p(u|v) over injected u, vs injected share of neighbors
Reported as means over nodes, plus median ratio.
Usage: python diag_neff.py <Dataset> [seeds...]
"""
import sys

import numpy as np
import torch
from torch_geometric.datasets import Planetoid, WikiCS

from models import train_vae
from models.weighted_gcn import calculate_neighbor_weights
from utils import create_custom_split, inject_edges, set_seed

RATE = 0.4
TUNED = {"Cora": (0.36, 0.31), "WikiCS": (0.11, 0.43), "PubMed": (0.077, 0.89)}
BETAS = [1.0, 0.004]  # sigma_x^2 = 0.5 and 0.002


def load(name):
    if name == "WikiCS":
        return WikiCS(root=f"./data/{name}", is_undirected=True)
    return Planetoid(root=f"./data/{name}", name=name)


def weight_stats(w, target, is_real, n):
    w = w.double()
    deg = torch.bincount(target, minlength=n).double()
    sq = torch.zeros(n, dtype=torch.float64, device=w.device).index_add(0, target, w * w)
    ent = torch.zeros(n, dtype=torch.float64, device=w.device).index_add(
        0, target, -w * torch.log(w.clamp(min=1e-30)))
    inj = torch.as_tensor(~is_real, device=w.device)
    inj_mass = torch.zeros(n, dtype=torch.float64, device=w.device).index_add(0, target, w * inj)
    inj_share = torch.zeros(n, dtype=torch.float64, device=w.device).index_add(0, target, inj.double()) / deg.clamp(min=1)
    keep = deg >= 2
    neff = 1.0 / sq[keep]
    ratio = (neff / deg[keep]).cpu().numpy()
    hn = (ent[keep] / torch.log(deg[keep])).cpu().numpy()
    return (float(deg[keep].mean()), float(neff.mean()), float(ratio.mean()), float(np.median(ratio)),
            float(hn.mean()), float(inj_share[keep].mean()), float(inj_mass[keep].mean()), int(keep.sum()))


def main():
    name = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [1, 2, 3]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load(name)[0].to(device)
    data = create_custom_split(data, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    settings = [("default", 0.5, 0.1), ("tuned", *TUNED[name])]
    print("dataset,beta,seed,setting,tau,eps,mean_deg,mean_neff,mean_neff_over_deg,"
          "median_neff_over_deg,mean_norm_entropy,injected_share,injected_weight_mass,nodes")
    for beta in BETAS:
        for seed in seeds:
            set_seed(seed)
            vae, _ = train_vae(features=data.x[data.train_mask], latent_dim=64, epochs=200, beta=beta)
            vae.eval()
            with torch.no_grad():
                mu, _ = vae.encode(data.x)
            mu = mu.to(device)
            edge_index, labels = inject_edges(edge_index=data.edge_index, num_nodes=data.num_nodes,
                                              edge_rate=RATE, seed=seed)
            edge_index = edge_index.to(device)
            is_real = labels.cpu().numpy() == 0
            for label, tau, eps in settings:
                with torch.no_grad():
                    _, w = calculate_neighbor_weights(mu, edge_index, tau=tau, epsilon=eps)
                s = weight_stats(w, edge_index[1], is_real, data.num_nodes)
                print(f"{name},{beta},{seed},{label},{tau},{eps},{s[0]:.2f},{s[1]:.2f},{s[2]:.4f},"
                      f"{s[3]:.4f},{s[4]:.4f},{s[5]:.4f},{s[6]:.4f},{s[7]}", flush=True)


if __name__ == "__main__":
    main()
