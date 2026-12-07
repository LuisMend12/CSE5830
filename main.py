
from experiments import run_experiments


def main():

    # Configure the experiment
    results, summary, degradation = run_experiments(

        # Dataset configuration
        dataset_name="Cora",

        # Artificial edge injection rates
        edge_rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],

        # Random seeds for reproducibility
        seeds=[1, 2, 3, 4, 5],

        # VAE configuration
        latent_dim=64,
        vae_epochs=200,

        # GCN configuration
        hidden_dim=64,
        gcn_epochs=200,
        learning_rate=0.01,
        weight_decay=5e-4,
        dropout=0.5,

        # Neighbor weighting configuration
        tau=0.5, #0.5
        epsilon=0.1,

        # Output directory
        results_dir="./results"
    )

    print("\nExperiment finished successfully!")

    print("\nFinal Results:")
    print(summary)

    return results, summary, degradation


if __name__ == "__main__":
    main()
