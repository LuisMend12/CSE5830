"""Diagnostic: do STRUCTURAL scores separate real from injected edges?

Measurement only. Scores are computed on the OBSERVED (noisy) graph, injected edges included,
because a detector never sees the clean graph. For each directed edge (u, v):
  cn   : common neighbors |N(u) & N(v)|
  jac  : Jaccard |N(u) & N(v)| / |N(u) | N(v)|
  aa   : Adamic-Adar sum_{w in N(u)&N(v)} 1 / log(deg w)
  ra   : resource allocation sum_{w in N(u)&N(v)} 1 / deg w
  pa   : preferential attachment deg(u) * deg(v)
  cos_x: cosine of raw features (reference benchmark)
Reports global and per-node ROC-AUC (real = positive), rates 0.1 / 0.4 / 1.0, seeds 1-3.
Usage: python diag_structural.py <Dataset>
"""
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from diag_separation import load, per_node_auc
from utils import inject_edges

RATES = [0.1, 0.4, 1.0]
SEEDS = [1, 2, 3]


def structural_scores(edge_index: np.ndarray, n: int) -> dict:
    src, dst = edge_index
    adj = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    adj.data[:] = 1.0  # guard against duplicates
    deg = np.asarray(adj.sum(1)).ravel()
    common = adj[src].multiply(adj[dst]).tocsr()
    cn = np.asarray(common.sum(1)).ravel()
    union = deg[src] + deg[dst] - cn
    with np.errstate(divide="ignore"):
        inv_log = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)
    return {
        "cn": cn,
        "jac": cn / np.maximum(union, 1),
        "aa": common @ inv_log,
        "ra": common @ inv_deg,
        "pa": deg[src] * deg[dst],
    }


def main() -> None:
    name = sys.argv[1]
    data = load(name)[0]
    n = data.num_nodes
    print("dataset,rate,seed,score,global_auc,per_node_auc")
    for rate in RATES:
        for seed in SEEDS:
            edge_index, labels = inject_edges(edge_index=data.edge_index, num_nodes=n,
                                              edge_rate=rate, seed=seed)
            real = labels.numpy() == 0
            ei = edge_index.numpy()
            scores = structural_scores(ei, n)
            with torch.no_grad():
                scores["cos_x"] = F.cosine_similarity(data.x[ei[0]], data.x[ei[1]], dim=1).numpy()
            for key, s in scores.items():
                g = roc_auc_score(real, s)
                p, _ = per_node_auc(np.asarray(s, dtype=float), real, ei[1])
                print(f"{name},{rate},{seed},{key},{g:.4f},{p:.4f}", flush=True)


if __name__ == "__main__":
    main()
