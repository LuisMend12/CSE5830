
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv


class StandardGCN(nn.Module):
    """
    Standard Graph Convolutional Network.

    Uses conventional GCN aggregation without
    learned probabilistic neighbor weighting.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_classes,
        dropout=0.5
    ):

        super().__init__()

        self.dropout = dropout

        # First graph convolution layer
        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        # Second graph convolution layer
        self.conv2 = GCNConv(
            hidden_dim,
            num_classes
        )

    def forward(
        self,
        x,
        edge_index,
        embeddings=None
    ):
        """
        Forward pass of the standard GCN.

        Args:
            x: Original node features.
            edge_index: Graph connectivity.
            embeddings: Optional argument for compatibility
                        with the WeightedGCN interface.

        Returns:
            Class logits for every node.
        """

        # First graph convolution
        x = self.conv1(
            x,
            edge_index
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
            edge_index
        )

        return x
