# Multi-dataset launcher: same settings as main.py, run on Cora, PubMed and WikiCS.
# Repo code is unchanged. The only difference is the dataset loader: the experiment
# hardcodes Planetoid, so WikiCS is swapped in through a loader shim. The model,
# weighting, split and training all come from the repo as-is.
# Usage: python run_multi.py <DatasetName> [epsilon]   (epsilon defaults to 0.1, as in main.py)
import sys

from torch_geometric.datasets import Planetoid, WikiCS

import experiments.robustness_experiment as rexp

PLANETOID = {"Cora", "CiteSeer", "PubMed"}


def load_dataset(root, name):
    if name in PLANETOID:
        return Planetoid(root=root, name=name)
    if name == "WikiCS":
        return WikiCS(root=root, is_undirected=True)
    raise ValueError(f"Unknown dataset: {name}")


rexp.Planetoid = load_dataset  # loader shim only

name = sys.argv[1]
epsilon = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
suffix = "" if epsilon == 0.1 else f"_eps{epsilon:g}"
rexp.run_experiments(
    dataset_name=name,
    edge_rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
    seeds=[1, 2, 3, 4, 5],
    latent_dim=64, vae_epochs=200,
    hidden_dim=64, gcn_epochs=200, learning_rate=0.01, weight_decay=5e-4, dropout=0.5,
    tau=0.5, epsilon=epsilon,
    results_dir=f"./results_{name}{suffix}",
)
