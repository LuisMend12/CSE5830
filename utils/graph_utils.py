
import random
import numpy as np
import torch

from torch_geometric.utils import (
    to_undirected,
    remove_self_loops
)


def set_seed(seed):
    """
    Set random seeds for reproducible experiments.

    Args:
        seed: Random seed.
    """

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_graph(edge_index):
    """
    Remove self-loops and convert the graph to an
    undirected graph.

    Args:
        edge_index: Graph connectivity in COO format.

    Returns:
        Preprocessed edge_index.
    """

    # Remove self-loops
    edge_index, _ = remove_self_loops(edge_index)

    # Convert graph to undirected representation
    edge_index = to_undirected(edge_index)

    return edge_index


def inject_edges(
    edge_index,
    num_nodes,
    edge_rate,
    seed=42
):
    # Prepare original graph
    edge_index = prepare_graph(edge_index)

    source, target = edge_index

    # Keep one representation of each undirected edge
    mask = source < target
    existing_edges = torch.stack(
        [source[mask], target[mask]]
    )

    num_original_edges = existing_edges.size(1)

    # Determine number of new edges
    num_new_edges = int(
        num_original_edges * edge_rate
    )

    # Original edges: label 0
    original_labels = torch.zeros(
        edge_index.size(1),
        dtype=torch.long,
        device=edge_index.device
    )

    if num_new_edges == 0:
        return edge_index, original_labels

    # Create adjacency matrix
    adjacency = torch.zeros(
        (num_nodes, num_nodes),
        dtype=torch.bool,
        device=edge_index.device
    )

    adjacency[
        existing_edges[0],
        existing_edges[1]
    ] = True

    candidates = torch.triu(
        torch.ones(
            (num_nodes, num_nodes),
            dtype=torch.bool,
            device=edge_index.device
        ),
        diagonal=1
    )

    candidates &= ~adjacency

    possible_edges = candidates.nonzero(
        as_tuple=False
    )

    if num_new_edges > possible_edges.size(0):
        raise ValueError(
            "Not enough possible non-existing edges."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    permutation = torch.randperm(
        possible_edges.size(0),
        generator=generator
    )[:num_new_edges].to(edge_index.device)

    new_edges = possible_edges[permutation].t()

    # Make injected edges bidirectional
    new_edges = torch.cat(
        [new_edges, new_edges.flip(0)],
        dim=1
    )

    # Fake edges: label 1
    new_labels = torch.ones(
        new_edges.size(1),
        dtype=torch.long,
        device=edge_index.device
    )

    # Combine edges and labels
    noisy_edge_index = torch.cat(
        [edge_index, new_edges],
        dim=1
    )

    edge_labels = torch.cat(
        [original_labels, new_labels],
        dim=0
    )

    return noisy_edge_index, edge_labels