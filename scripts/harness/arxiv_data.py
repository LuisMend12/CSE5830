"""ogbn-arxiv support for the comparison harness (tooling only, no model code).

load_arxiv   : OGB official time split (train <= 2017, val 2018, test 2019) as boolean masks,
               labels squeezed to shape [N]. Graph left as given; injection makes it undirected.
inject_sparse: same distribution as utils.inject_edges (uniform over unordered non-edge,
               non-self pairs, sampled without replacement, added in both directions,
               label 0 = original, 1 = injected), but without the dense N x N matrix,
               which would need ~29 GB at 169k nodes. Different random stream than
               inject_edges, so injected sets are not identical to what it would draw.
"""
from __future__ import annotations

import numpy as np
import torch

from utils.graph_utils import prepare_graph


def load_arxiv(device: torch.device):
    from ogb.nodeproppred import PygNodePropPredDataset

    dataset = PygNodePropPredDataset(name="ogbn-arxiv", root="./data/ogb")
    data = dataset[0]
    data.y = data.y.view(-1)
    split = dataset.get_idx_split()
    n = data.num_nodes
    for key, mask_name in (("train", "train_mask"), ("valid", "val_mask"), ("test", "test_mask")):
        mask = torch.zeros(n, dtype=torch.bool)
        mask[split[key]] = True
        data[mask_name] = mask
    data.edge_index = prepare_graph(data.edge_index)
    return data.to(device), dataset.num_features, dataset.num_classes


def inject_sparse(edge_index: torch.Tensor, num_nodes: int, edge_rate: float, seed: int):
    edge_index = prepare_graph(edge_index.cpu())
    src, dst = edge_index
    mask = src < dst
    n_orig = int(mask.sum())
    n_new = int(n_orig * edge_rate)
    labels0 = torch.zeros(edge_index.size(1), dtype=torch.long)
    if n_new == 0:
        return edge_index, labels0
    existing = set((src[mask].numpy().astype(np.int64) * num_nodes + dst[mask].numpy()).tolist())
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()
    while len(chosen) < n_new:
        k = int((n_new - len(chosen)) * 1.2) + 16
        a = rng.integers(0, num_nodes, k, dtype=np.int64)
        b = rng.integers(0, num_nodes, k, dtype=np.int64)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        for key in (lo * num_nodes + hi)[lo != hi].tolist():
            if key not in existing and key not in chosen:
                chosen.add(key)
                if len(chosen) == n_new:
                    break
    keys = np.fromiter(sorted(chosen), dtype=np.int64)
    rng.shuffle(keys)
    new = torch.from_numpy(np.stack([keys // num_nodes, keys % num_nodes]))
    new = torch.cat([new, new.flip(0)], dim=1)
    labels = torch.cat([labels0, torch.ones(new.size(1), dtype=torch.long)])
    return torch.cat([edge_index, new], dim=1), labels
