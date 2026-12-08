
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F


def calculate_accuracy(logits, labels, mask):
    """
    Calculate classification accuracy for selected nodes.

    Args:
        logits: Model predictions.
        labels: Ground-truth node labels.
        mask: Boolean mask selecting the nodes.

    Returns:
        Classification accuracy.
    """

    predictions = logits.argmax(dim=1)

    correct = (
        predictions[mask] == labels[mask]
    ).sum().item()

    total = mask.sum().item()

    if total == 0:
        raise ValueError("The evaluation mask is empty.")

    return correct / total


def train_and_evaluate(
    model,
    features,
    edge_index,
    embeddings,
    data,
    epochs=200,
    learning_rate=0.01,
    weight_decay=5e-4,
    patience=50,
    return_val_accuracy=False
):
    """
    Train a semi-supervised node classification model
    and evaluate its performance on the test set.

    The model with the highest validation accuracy
    is selected for final evaluation.

    Args:
        model: GCN model to train.
        features: Node feature matrix.
        edge_index: Graph connectivity.
        embeddings: Frozen VAE embeddings.
        data: PyG dataset containing labels and masks.
        epochs: Maximum number of training epochs.
        learning_rate: Optimizer learning rate.
        weight_decay: L2 regularization parameter.
        patience: Number of epochs without improvement
                  before early stopping.

    Returns:
        Test accuracy of the best validation model, or
        (test accuracy, best validation accuracy) if
        return_val_accuracy is True (for hyperparameter tuning).
    """

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    best_val_accuracy = -1.0
    best_state = None

    epochs_without_improvement = 0

    for epoch in range(epochs):

        # Training phase
        model.train()

        optimizer.zero_grad()

        logits = model(
            features,
            edge_index,
            embeddings
        )

        # Calculate loss using labeled training nodes only
        loss = F.cross_entropy(
            logits[data.train_mask],
            data.y[data.train_mask]
        )

        loss.backward()
        optimizer.step()

        # Validation phase
        model.eval()

        with torch.no_grad():

            logits = model(
                features,
                edge_index,
                embeddings
            )

            val_accuracy = calculate_accuracy(
                logits,
                data.y,
                data.val_mask
            )

        # Save model with the best validation accuracy
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("Model training failed.")

    # Restore the best model
    model.load_state_dict(best_state)

    # Final test evaluation
    model.eval()

    with torch.no_grad():

        logits = model(
            features,
            edge_index,
            embeddings
        )

        test_accuracy = calculate_accuracy(
            logits,
            data.y,
            data.test_mask
        )

    # Hyperparameter tuning must select on validation, never test
    if return_val_accuracy:
        return test_accuracy, best_val_accuracy

    return test_accuracy


def summarize_results(results):
    """
    Calculate mean and standard deviation of test
    accuracy across random seeds.

    Args:
        results: List of experiment result dictionaries.

    Returns:
        DataFrame containing mean and standard deviation.
    """

    results_df = pd.DataFrame(results)

    summary = (
        results_df
        .groupby(["model", "edge_rate"])["accuracy"]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Replace undefined standard deviation
    # when only one seed is available
    summary["std"] = summary["std"].fillna(0.0)

    return summary


def calculate_accuracy_degradation(results):
    """
    Calculate accuracy degradation relative to the
    clean graph for each model and random seed.

    Args:
        results: DataFrame containing seed, model,
                 edge_rate and accuracy columns.

    Returns:
        DataFrame containing accuracy degradation.
    """

    results_df = pd.DataFrame(results).copy()

    # Extract accuracy on the original graph
    clean_results = (
        results_df[results_df["edge_rate"] == 0.0]
        [["seed", "model", "accuracy"]]
        .rename(columns={
            "accuracy": "clean_accuracy"
        })
    )

    # Match each experiment to its clean baseline
    degradation_df = results_df.merge(
        clean_results,
        on=["seed", "model"],
        how="left"
    )

    if degradation_df["clean_accuracy"].isna().any():
        raise ValueError(
            "Every seed and model must have a clean graph result."
        )

    # Calculate absolute accuracy degradation
    degradation_df["degradation"] = (
        degradation_df["clean_accuracy"]
        - degradation_df["accuracy"]
    )

    return degradation_df


def plot_results(summary, metric="accuracy"):
    """
    Plot model performance across different
    injected-edge rates.

    Args:
        summary: Summary DataFrame from summarize_results().
        metric: Either 'accuracy' or 'degradation'.
    """

    if metric not in ["accuracy", "degradation"]:
        raise ValueError(
            "Metric must be 'accuracy' or 'degradation'."
        )

    plt.figure(figsize=(9, 6))

    for model_name in summary["model"].unique():

        model_results = (
            summary[summary["model"] == model_name]
            .sort_values("edge_rate")
        )

        plt.errorbar(
            model_results["edge_rate"],
            model_results["mean"],
            yerr=model_results["std"],
            marker="o",
            capsize=5,
            linewidth=2,
            label=model_name
        )

    plt.xlabel("Injected Edge Rate")

    if metric == "accuracy":
        plt.ylabel("Test Accuracy")
        plt.title("GCN Robustness to Structural Noise")

    else:
        plt.ylabel("Accuracy Degradation")
        plt.title("Accuracy Degradation under Structural Noise")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
