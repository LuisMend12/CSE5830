"""Download a Planetoid dataset and print summary statistics.

Usage: python scripts/download_data.py [--name Cora] [--root data]
"""
import argparse
from pathlib import Path

from torch_geometric.datasets import Planetoid

EXPECTED_CORA = {"nodes": 2708, "undirected_edges": 5429, "features": 1433,
                 "classes": 7, "train": 140, "val": 500, "test": 1000}


def summarize(name: str, root: Path) -> dict:
    dataset = Planetoid(root=str(root), name=name, split="public")
    data = dataset[0]
    return {
        "nodes": data.num_nodes,
        "undirected_edges": data.edge_index.size(1) // 2,
        "features": dataset.num_features,
        "classes": dataset.num_classes,
        "train": int(data.train_mask.sum()),
        "val": int(data.val_mask.sum()),
        "test": int(data.test_mask.sum()),
        "is_undirected": data.is_undirected(),
        "has_self_loops": data.has_self_loops(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="Cora")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()

    stats = summarize(args.name, args.root)
    for key, value in stats.items():
        print(f"{key:>17}: {value}")

    if args.name == "Cora":
        mismatches = {k: (stats[k], v) for k, v in EXPECTED_CORA.items() if stats[k] != v}
        print("\nmatches README" if not mismatches else f"\nMISMATCH (got, expected): {mismatches}")


if __name__ == "__main__":
    main()
