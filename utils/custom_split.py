
import torch
import numpy as np
from sklearn.model_selection import train_test_split


def create_custom_split(
    data,
    train_ratio=0.6,
    val_ratio=0.2,
    test_ratio=0.2,
    seed=42
):
    """
    Create a stratified train/validation/test split.

    All nodes are assigned to exactly one split.

    Labels are used only for stratification and are
    not exposed to the model during training.
    """

    # Check split ratios
    assert np.isclose(
        train_ratio + val_ratio + test_ratio, 1.0
    ), "Split ratios must sum to 1."

    # All node indices and labels
    indices = np.arange(data.num_nodes)
    labels = data.y.cpu().numpy()

    # First split: training vs. remaining nodes
    train_idx, remaining_idx = train_test_split(
        indices,
        test_size=(1 - train_ratio),
        stratify=labels,
        random_state=seed
    )

    # Split remaining nodes into validation and test
    relative_test_ratio = (
        test_ratio / (val_ratio + test_ratio)
    )

    val_idx, test_idx = train_test_split(
        remaining_idx,
        test_size=relative_test_ratio,
        stratify=labels[remaining_idx],
        random_state=seed
    )

    # Create boolean masks
    data.train_mask = torch.zeros(
        data.num_nodes, dtype=torch.bool
    )

    data.val_mask = torch.zeros(
        data.num_nodes, dtype=torch.bool
    )

    data.test_mask = torch.zeros(
        data.num_nodes, dtype=torch.bool
    )

    data.train_mask[train_idx] = True
    data.val_mask[val_idx] = True
    data.test_mask[test_idx] = True

    # Move masks to the same device as the data
    data.train_mask = data.train_mask.to(data.x.device)
    data.val_mask = data.val_mask.to(data.x.device)
    data.test_mask = data.test_mask.to(data.x.device)

    # Verify complete assignment
    assert (
        data.train_mask.sum()
        + data.val_mask.sum()
        + data.test_mask.sum()
    ).item() == data.num_nodes

    assert not torch.any(
        data.train_mask & data.val_mask
    )

    assert not torch.any(
        data.train_mask & data.test_mask
    )

    assert not torch.any(
        data.val_mask & data.test_mask
    )

    print("\nCustom stratified split:")
    print("Training:", data.train_mask.sum().item())
    print("Validation:", data.val_mask.sum().item())
    print("Test:", data.test_mask.sum().item())
    print("Total:", data.num_nodes)

    return data
