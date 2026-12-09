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
from torch_geometric.nn import VGAE  # noqa: F401  (PyG wrapper: encode, recon_loss, kl_loss, test)


class VGAEEncoder(nn.Module):
    """Graph encoder q(Z | X, A).

    forward(x, edge_index) must return (mu, logstd), each of shape [num_nodes, latent_dim].
    Note: PyG's VGAE expects log sigma (logstd), not log sigma^2 as in models/vae.py.
    """

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        # TODO(us): define the layers.
        raise NotImplementedError("VGAEEncoder.__init__: ours to implement")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO(us): return (mu, logstd).
        raise NotImplementedError("VGAEEncoder.forward: ours to implement")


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
    # TODO(us): which edges the encoder sees, held-out edges, loss, training loop, stopping.
    raise NotImplementedError("train_vgae: ours to implement")


def encode_nodes(model: nn.Module, x: torch.Tensor,
                 edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mu, logstd) for all nodes, without sampling. Used for KL / active units."""
    # TODO(us)
    raise NotImplementedError("encode_nodes: ours to implement")


def edge_scores(model: nn.Module, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """One score per directed edge, in the same order as edge_index (higher = more trusted)."""
    # TODO(us): our choice of score s(v, u).
    raise NotImplementedError("edge_scores: ours to implement")


def scores_to_weights(scores: torch.Tensor, edge_index: torch.Tensor, num_nodes: int,
                      tau: float, epsilon: float) -> torch.Tensor:
    """Turn edge scores into neighbor weights p(u | v), summing to 1 over each target v.

    edge_index[1] is the target v (the node that aggregates), as in models/weighted_gcn.py.
    """
    # TODO(us): our mapping from scores to p(u | v).
    raise NotImplementedError("scores_to_weights: ours to implement")
