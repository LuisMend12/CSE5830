
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.utils import softmax


def calculate_neighbor_weights(
    embeddings,
    edge_index,
    tau=0.5,
    epsilon=0.1
):
    """
    Calculate probabilistic neighbor weights using
    cosine similarity between VAE latent representations.

    Args:
        embeddings: Latent representations of all nodes.
        edge_index: Graph connectivity in COO format.
        tau: Temperature parameter.
        epsilon: Uniform exploration parameter.

    Returns:
        Probability weight for every edge.
    """

    source, target = edge_index

    # Calculate cosine similarity between connected nodes
    similarities = F.cosine_similarity(
        embeddings[source],
        embeddings[target],
        dim=1
    )

    # Apply temperature-scaled softmax per target node
    learned_weights = softmax(
        similarities / tau,
        target,
        num_nodes=embeddings.size(0)
    )

    # Calculate incoming node degrees
    degrees = torch.bincount(
        target,
        minlength=embeddings.size(0)
    ).float()

    # Calculate uniform neighbor probabilities
    uniform_weights = (
        1.0 / degrees[target].clamp(min=1)
    )

    # Combine learned and uniform probabilities
    weights = (
        (1 - epsilon) * learned_weights
        + epsilon * uniform_weights
    )

    return weights


class WeightedGCNLayer(nn.Module):
    """
    Graph convolution layer with probabilistic
    neighbor weighting.
    """

    def __init__(self, input_dim, output_dim):

        super().__init__()

        # Transformation of self-node features
        self.self_linear = nn.Linear(
            input_dim,
            output_dim,
            bias=False
        )

        # Transformation of neighbor features
        self.neighbor_linear = nn.Linear(
            input_dim,
            output_dim,
            bias=False
        )

    def forward(self, x, edge_index, edge_weights):

        source, target = edge_index

        # Transform node representations
        self_messages = self.self_linear(x)

        neighbor_messages = self.neighbor_linear(x)

        # Select messages from source nodes
        messages = neighbor_messages[source]

        # Apply probabilistic edge weights
        messages = (
            messages * edge_weights.unsqueeze(-1)
        )

        # Aggregate messages at target nodes
        aggregated = torch.zeros_like(self_messages)

        aggregated.index_add_(
            0,
            target,
            messages
        )

        # Combine self-information and neighbor information
        output = self_messages + aggregated

        return output


class WeightedGCN(nn.Module):
    """
    GCN classifier with VAE-guided probabilistic
    neighbor weighting.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_classes,
        tau=0.5,
        epsilon=0.1,
        dropout=0.5
    ):

        super().__init__()

        self.tau = tau
        self.epsilon = epsilon
        self.dropout = dropout

        # First graph convolution layer
        self.conv1 = WeightedGCNLayer(
            input_dim,
            hidden_dim
        )

        # Second graph convolution layer
        self.conv2 = WeightedGCNLayer(
            hidden_dim,
            num_classes
        )

    def forward(
        self,
        x,
        edge_index,
        embeddings
    ):
        """
        Forward pass using VAE-guided edge weights.

        Args:
            x: Original node features.
            edge_index: Graph connectivity.
            embeddings: Frozen VAE latent representations.

        Returns:
            Class logits for every node.
        """

        # Calculate probabilistic neighbor weights
        edge_weights = calculate_neighbor_weights(
            embeddings,
            edge_index,
            tau=self.tau,
            epsilon=self.epsilon
        )

        # First graph convolution
        x = self.conv1(
            x,
            edge_index,
            edge_weights
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        # Second graph convolution
        x = self.conv2(
            x,
            edge_index,
            edge_weights
        )

        return x
