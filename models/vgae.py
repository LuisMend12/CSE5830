"""Standard VGAE for scoring observed edges (skeleton).

STUDENT CODE: every TODO below is ours to implement (course AI policy).
The skeleton only fixes the interfaces that scripts/run_vgae_diagnostics.py calls.
Design notes and API pitfalls: learning/vgae.md ("Writing the VGAE ourselves").

Interfaces the harness relies on:
    VGAEEncoder(in_dim, hidden_dim, latent_dim).forward(x, edge_index) -> (mu, logstd)
    train_vgae(x, edge_index, seed, **config)                          -> (model, info)
    encode_nodes(model, x, edge_index)                                 -> (mu, logstd)
    edge_scores(model, x, edge_index)                                  -> scores  [E]
    scores_to_weights(scores, edge_index, num_nodes, tau, epsilon)     -> weights [E]
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch_geometric.nn import VGAE, GCNConv
from torch_geometric.utils import negative_sampling, softmax

class VGAEEncoder(nn.Module):
    """Graph encoder q(Z | X, A).

    forward(x, edge_index) must return (mu, logstd), each of shape [num_nodes, latent_dim].
    Note: PyG's VGAE expects log sigma (logstd), not log sigma^2 as in models/vae.py.
    """

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv_mu = GCNConv(hidden_dim, latent_dim)
        self.conv_logstd = GCNConv(hidden_dim, latent_dim)
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = torch.relu(self.conv1(x, edge_index))
        mu = self.conv_mu(hidden, edge_index)
        logstd = self.conv_logstd(hidden, edge_index)
        return mu, logstd


def train_vgae(x: torch.Tensor, edge_index: torch.Tensor, seed: int,
               **config: Any) -> tuple[nn.Module, dict[str, float]]:
    """Train a VGAE on the observed (noisy) graph.

    Args:
        x: node features [N, F].
        edge_index: observed graph, injected edges included [2, E]. The injected/real
            labels are never passed in: they must not be used for training or selection.
        seed: random seed (call utils.set_seed(seed) first for reproducibility).
        config: our hyperparameters (hidden/latent size, lr, epochs, ...).

    Returns:
        model: the trained model (in eval mode).
        info: metrics we want logged, e.g. {"recon_loss": ..., "kl": ...,
            "heldout_auc": ..., "heldout_ap": ...}. Any keys; the harness writes them out.
    """
    torch.manual_seed(int(seed))
    device = x.device
    edge_index = edge_index.to(device)
    num_nodes = x.size(0)
    holdout_ratio = float(config.get("val_ratio", config.get("holdout_ratio", 0.1)))
    holdout_ratio = min(max(holdout_ratio, 0.0), 0.5)
    pair_ids = torch.minimum(edge_index[0], edge_index[1]) * num_nodes + torch.maximum(edge_index[0], edge_index[1])
    unique_pairs, inverse = torch.unique(pair_ids, sorted=True, return_inverse=True)
    n_hold = min(int(unique_pairs.numel() * holdout_ratio), max(unique_pairs.numel() - 1, 0))
    if n_hold:
        order = torch.randperm(unique_pairs.numel(), device=device)
        held_pair = torch.zeros(unique_pairs.numel(), dtype=torch.bool, device=device)
        held_pair[order[:n_hold]] = True
        held_mask = held_pair[inverse]
        train_edges = edge_index[:, ~held_mask]
        held_edges = edge_index[:, held_mask]
        # Keep one orientation per held-out pair for evaluation.
        held_edges = held_edges[:, edge_index[0, held_mask] < edge_index[1, held_mask]]
        if held_edges.size(1) == 0:
            held_edges = edge_index[:, held_mask][:, :n_hold]
    else:
        train_edges, held_edges = edge_index, edge_index[:, :0]

    hidden_dim = int(config.get("hidden_dim", 32))
    latent_dim = int(config.get("latent_dim", 16))
    model = VGAE(VGAEEncoder(x.size(1), hidden_dim, latent_dim)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("lr", 0.01)),
                                 weight_decay=float(config.get("weight_decay", 0.0)))
    epochs = int(config.get("epochs", 200))
    patience = int(config.get("patience", 30))
    kl_scale = float(config.get("kl_scale", 1.0 / max(num_nodes, 1)))
    best_loss, best_state, stale = float("inf"), None, 0
    last_recon = last_kl = 0.0
    for _ in range(max(epochs, 1)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        z = model.encode(x, train_edges)
        recon = model.recon_loss(z, train_edges)
        kl = model.kl_loss() / max(num_nodes, 1)
        loss = recon + kl_scale * model.kl_loss()
        loss.backward()
        optimizer.step()
        last_recon, last_kl = float(recon.detach()), float(kl.detach())
        value = float(loss.detach())
        if value < best_loss - float(config.get("min_delta", 1e-4)):
            best_loss, stale = value, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    info: dict[str, float] = {"recon_loss": last_recon, "kl": last_kl,
                              "epochs": float(_ + 1)}
    if held_edges.size(1):
        neg_edges = negative_sampling(train_edges, num_nodes=num_nodes,
                                      num_neg_samples=held_edges.size(1), method="sparse")
        with torch.no_grad():
            z = model.encode(x, train_edges)
            pos = model.decoder(z, held_edges, sigmoid=True)
            neg = model.decoder(z, neg_edges, sigmoid=True)
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score
            labels = torch.cat((torch.ones_like(pos), torch.zeros_like(neg))).cpu().numpy()
            scores = torch.cat((pos, neg)).cpu().numpy()
            info["heldout_auc"] = float(roc_auc_score(labels, scores))
            info["heldout_ap"] = float(average_precision_score(labels, scores))
        except (ImportError, ValueError):
            info["heldout_auc"] = float("nan")
            info["heldout_ap"] = float("nan")
    return model, info


def encode_nodes(model: nn.Module, x: torch.Tensor,
                 edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mu, logstd) for all nodes, without sampling. Used for KL / active units."""
    model.eval()
    with torch.no_grad():
        mu, logstd = model.encoder(x, edge_index)
    return mu, logstd

def edge_scores(model: nn.Module, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """One score per directed edge, in the same order as edge_index (higher = more trusted)."""
    # Use the VGAE decoder's link probability, with the posterior mean for
    # deterministic scores (rather than sampling a new latent vector).
    model.eval()
    with torch.no_grad():
        z, _ = model.encoder(x, edge_index)
        return model.decoder(z, edge_index, sigmoid=True)


def scores_to_weights(scores: torch.Tensor, edge_index: torch.Tensor, num_nodes: int,
                      tau: float, epsilon: float) -> torch.Tensor:
    """Turn edge scores into neighbor weights p(u | v), summing to 1 over each target v.

    edge_index[1] is the target v (the node that aggregates), as in models/weighted_gcn.py.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")

    target = edge_index[1]
    learned = softmax(scores / tau, target, num_nodes=num_nodes)
    degree = torch.bincount(target, minlength=num_nodes).to(dtype=scores.dtype)
    uniform = degree[target].clamp_min(1).reciprocal()
    return (1.0 - epsilon) * learned + epsilon * uniform
