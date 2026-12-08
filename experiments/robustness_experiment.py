
import os
import pandas as pd
import torch

from torch_geometric.datasets import Planetoid

from models import (
    train_vae,
    WeightedGCN,
    StandardGCN
)

from utils import (
    set_seed,
    inject_edges,
    train_and_evaluate,
    summarize_results,
    calculate_accuracy_degradation,
    plot_results,
    create_custom_split,
    plot_edge_similarity
)


def run_experiments(
    dataset_name="Cora",
    edge_rates=None,
    seeds=None,
    latent_dim=64,
    hidden_dim=64,
    tau=0.5,
    epsilon=0.1,
    vae_epochs=200,
    gcn_epochs=200,
    learning_rate=0.01,
    weight_decay=5e-4,
    dropout=0.5,
    results_dir="./results"
):
    """
    Run robustness experiments comparing a standard GCN
    against an autoencoder-guided weighted GCN.

    Args:
        dataset_name: Citation network dataset.
        edge_rates: Artificial edge injection rates.
        seeds: Random seeds for repeated experiments.
        latent_dim: VAE latent dimension.
        hidden_dim: GCN hidden dimension.
        tau: Temperature parameter for neighbor weighting.
        epsilon: Uniform mixture parameter.
        vae_epochs: Number of VAE training epochs.
        gcn_epochs: Maximum number of GCN training epochs.
        learning_rate: GCN learning rate.
        weight_decay: L2 regularization parameter.
        dropout: GCN dropout probability.
        results_dir: Directory for saving experiment results.

    Returns:
        Raw results and summary statistics.
    """

    # Set default experiment configurations
    if edge_rates is None:
        edge_rates = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1]

    if seeds is None:
        seeds = [1, 2, 3, 4, 5]

    # Select computation device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    print("Dataset:", dataset_name)

    # Load citation network dataset
    dataset = Planetoid(
        root=f"./data/{dataset_name}",
        name=dataset_name
    )

    data = dataset[0].to(device)

    data = create_custom_split(
        data,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42
    )

    num_features = dataset.num_features
    num_classes = dataset.num_classes

    print("Number of nodes:", data.num_nodes)
    print("Number of features:", num_features)
    print("Number of classes:", num_classes)

    print("Training nodes:", data.train_mask.sum().item())
    print("Validation nodes:", data.val_mask.sum().item())
    print("Test nodes:", data.test_mask.sum().item())

    # Create output directory
    os.makedirs(results_dir, exist_ok=True)

    results = []

    # Repeat experiments across random seeds
    for seed in seeds:

        print("\n" + "=" * 50)
        print(f"Running experiment with seed {seed}")
        print("=" * 50)

        set_seed(seed)

        # Train the Variational Autoencoder
        print("\nTraining VAE...")

        # Select training node features only
        train_features = data.x[data.train_mask]

        vae, _ = train_vae(
            features=train_features,
            latent_dim=latent_dim,
            epochs=vae_epochs
        )

        # Freeze pretrained VAE
        vae.eval()

        for parameter in vae.parameters():
            parameter.requires_grad = False

        # Generate embeddings for ALL nodes
        with torch.no_grad():
            mu, logvar = vae.encode(data.x)
            embeddings = vae.reparameterize(mu, logvar) #mu

        # Move embeddings to the selected device
        embeddings = embeddings.to(device)

        # Test different edge injection rates
        for edge_rate in edge_rates:

            print(
                f"\nTesting edge injection rate: {edge_rate}"
            )

            # Generate one noisy graph shared by both models
            noisy_edge_index, edge_labels = inject_edges(
                edge_index=data.edge_index,
                num_nodes=data.num_nodes,
                edge_rate=edge_rate,
                seed=seed
            )

            noisy_edge_index = noisy_edge_index.to(device)

            # -----------------------------------------
            # Visualize VAE-guided edge similarities
            # -----------------------------------------

            # Visualize only the first seed to avoid
            # generating redundant visualizations.

            if seed == seeds[0]:
            
                visualization_dir = os.path.join(
                    results_dir,
                    "edge_visualizations",
                    f"edge_rate_{edge_rate}"
                )

                plot_edge_similarity(
                    embeddings=embeddings,
                    edge_index=noisy_edge_index,
                    edge_labels=edge_labels,
                    tau=tau,
                    epsilon=epsilon,
                    save_dir=visualization_dir,
                    title=(
                        f"{dataset_name} | "
                        f"Edge Injection Rate: {edge_rate}"
                    ),
                    max_nodes=300,
                    seed=seed
                )

            # -----------------------------------------
            # Standard GCN
            # -----------------------------------------

            set_seed(seed)

            standard_model = StandardGCN(
                input_dim=num_features,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                dropout=dropout
            ).to(device)

            standard_accuracy = train_and_evaluate(
                model=standard_model,
                features=data.x,
                edge_index=noisy_edge_index,
                embeddings=None,
                data=data,
                epochs=gcn_epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay
            )

            print(
                f"Standard GCN accuracy: "
                f"{standard_accuracy:.4f}"
            )

            # -----------------------------------------
            # VAE-guided Weighted GCN
            # -----------------------------------------

            set_seed(seed)

            weighted_model = WeightedGCN(
                input_dim=num_features,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                tau=tau,
                epsilon=epsilon,
                dropout=dropout
            ).to(device)

            weighted_accuracy = train_and_evaluate(
                model=weighted_model,
                features=data.x,
                edge_index=noisy_edge_index,
                embeddings=embeddings,
                data=data,
                epochs=gcn_epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay
            )

            print(
                f"Weighted GCN accuracy: "
                f"{weighted_accuracy:.4f}"
            )

            # Store experiment results
            results.append({
                "seed": seed,
                "edge_rate": edge_rate,
                "model": "Standard GCN",
                "accuracy": standard_accuracy
            })

            results.append({
                "seed": seed,
                "edge_rate": edge_rate,
                "model": "Weighted GCN",
                "accuracy": weighted_accuracy
            })

    # ---------------------------------------------
    # Result analysis
    # ---------------------------------------------

    print("\nCalculating experiment statistics...")

    results_df = pd.DataFrame(results)

    # Calculate mean and standard deviation
    summary = summarize_results(results)

    # Calculate accuracy degradation per seed
    degradation = calculate_accuracy_degradation(
        results
    )

    # Save raw results
    results_df.to_csv(
        os.path.join(results_dir, "raw_results.csv"),
        index=False
    )

    # Save summary statistics
    summary.to_csv(
        os.path.join(results_dir, "summary.csv"),
        index=False
    )

    # Save accuracy degradation
    degradation.to_csv(
        os.path.join(results_dir, "degradation.csv"),
        index=False
    )

    # Print summary
    print("\nExperiment Summary:")
    print(summary.to_string(index=False))

    # Plot classification accuracy
    plot_results(
        summary,
        metric="accuracy"
    )

    # Plot accuracy degradation
    degradation_summary = (
        degradation
        .groupby(["model", "edge_rate"])["degradation"]
        .agg(["mean", "std"])
        .reset_index()
        .fillna(0.0)
    )

    # Save degradation summary
    degradation_summary.to_csv(
        os.path.join(
            results_dir,
            "degradation_summary.csv"
        ),
        index=False
    )

    plot_results(
        degradation_summary,
        metric="degradation"
    )

    print("\nAll experiments completed.")

    return results_df, summary, degradation
