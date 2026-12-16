"""Hyperparameter tuning with hyperopt (TPE, a Bayesian-optimization method) for the existing models.

Tuning harness only: it calls the repo's models, VAE training, edge injection, split and
train_and_evaluate; it does not change any model. Selection uses VALIDATION accuracy only.

Per dataset:
  1. Train the VAE per seed exactly as the experiment does (frozen mu).
  2. Tune on one fixed graph (TUNE_RATE injection, TUNE_SEED):
       - Standard GCN: training settings (lr, weight decay, dropout, hidden size).
       - Weighted GCN: the same training settings + tau, epsilon.
     Each model gets the same number of TPE trials.
  3. Evaluate the best settings on seeds 1-5 at EVAL_RATES (test accuracy), plus the eps=1 control
     (tuned weighted settings with epsilon forced to 1).

Usage: python hpo.py <Dataset> [trials]
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from hyperopt import STATUS_OK, Trials, fmin, hp, space_eval, tpe
from torch_geometric.datasets import Planetoid, WikiCS

from models import StandardGCN, WeightedGCN, train_vae
from utils import create_custom_split, inject_edges, set_seed, train_and_evaluate

TUNE_RATE = 0.4
TUNE_SEED = 1
EVAL_SEEDS = (1, 2, 3, 4, 5)
EVAL_RATES = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
LATENT_DIM = 64
VAE_EPOCHS = 200
GCN_EPOCHS = 200
TPE_SEED = 0

TRAINING_SPACE: dict[str, Any] = {
    "learning_rate": hp.loguniform("learning_rate", np.log(1e-3), np.log(5e-2)),
    "weight_decay": hp.loguniform("weight_decay", np.log(1e-6), np.log(1e-2)),
    "dropout": hp.uniform("dropout", 0.0, 0.8),
    "hidden_dim": hp.choice("hidden_dim", [16, 32, 64, 128]),
}
WEIGHTING_SPACE: dict[str, Any] = {
    "tau": hp.loguniform("tau", np.log(0.01), np.log(10.0)),
    "epsilon": hp.uniform("epsilon", 0.0, 1.0),
}

log = logging.getLogger("hpo")


def load_data(name: str, device: torch.device):
    if name == "WikiCS":
        dataset = WikiCS(root=f"./data/{name}", is_undirected=True)
    else:
        dataset = Planetoid(root=f"./data/{name}", name=name)
    data = dataset[0].to(device)
    data = create_custom_split(data, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    return data, dataset.num_features, dataset.num_classes


def vae_embeddings(data, seed: int, device: torch.device) -> torch.Tensor:
    set_seed(seed)
    vae, _ = train_vae(features=data.x[data.train_mask], latent_dim=LATENT_DIM, epochs=VAE_EPOCHS)
    vae.eval()
    for parameter in vae.parameters():
        parameter.requires_grad = False
    with torch.no_grad():
        mu, _ = vae.encode(data.x)
    return mu.to(device)


def build_model(kind: str, params: dict[str, Any], num_features: int, num_classes: int,
                device: torch.device) -> torch.nn.Module:
    if kind == "standard":
        model = StandardGCN(input_dim=num_features, hidden_dim=params["hidden_dim"],
                            num_classes=num_classes, dropout=params["dropout"])
    else:
        model = WeightedGCN(input_dim=num_features, hidden_dim=params["hidden_dim"],
                            num_classes=num_classes, tau=params["tau"], epsilon=params["epsilon"],
                            dropout=params["dropout"])
    return model.to(device)


def run_once(kind: str, params: dict[str, Any], data, edge_index: torch.Tensor,
             embeddings: torch.Tensor, seed: int, dims: tuple[int, int],
             device: torch.device) -> tuple[float, float]:
    set_seed(seed)
    model = build_model(kind, params, dims[0], dims[1], device)
    test_acc, val_acc = train_and_evaluate(
        model=model, features=data.x, edge_index=edge_index,
        embeddings=embeddings if kind != "standard" else None, data=data,
        epochs=GCN_EPOCHS, learning_rate=params["learning_rate"],
        weight_decay=params["weight_decay"], return_val_accuracy=True,
    )
    return float(test_acc), float(val_acc)


def tune(kind: str, space: dict[str, Any], objective_inputs: dict[str, Any],
         trials_count: int) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []

    def objective(params: dict[str, Any]) -> dict[str, Any]:
        _, val_acc = run_once(kind, params, **objective_inputs)
        rows.append({**params, "val_accuracy": val_acc})
        return {"loss": -val_acc, "status": STATUS_OK}

    trials = Trials()
    best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=trials_count,
                trials=trials, rstate=np.random.default_rng(TPE_SEED), show_progressbar=False)
    return space_eval(space, best), pd.DataFrame(rows)


def evaluate(configs: dict[str, tuple[str, dict[str, Any]]], data, dims: tuple[int, int],
             embeddings_by_seed: dict[int, torch.Tensor], device: torch.device) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seed in EVAL_SEEDS:
        for rate in EVAL_RATES:
            edge_index, _ = inject_edges(edge_index=data.edge_index, num_nodes=data.num_nodes,
                                         edge_rate=rate, seed=seed)
            edge_index = edge_index.to(device)
            for label, (kind, params) in configs.items():
                test_acc, val_acc = run_once(kind, params, data, edge_index,
                                             embeddings_by_seed[seed], seed, dims, device)
                rows.append({"model": label, "seed": seed, "edge_rate": rate,
                             "accuracy": test_acc, "val_accuracy": val_acc})
        log.info("eval seed %d done", seed)
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    name = sys.argv[1]
    trials_count = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    out_dir = f"./results_hpo_{name}"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data, num_features, num_classes = load_data(name, device)
    dims = (num_features, num_classes)
    embeddings_by_seed = {seed: vae_embeddings(data, seed, device) for seed in EVAL_SEEDS}

    tune_edges, _ = inject_edges(edge_index=data.edge_index, num_nodes=data.num_nodes,
                                 edge_rate=TUNE_RATE, seed=TUNE_SEED)
    inputs = {"data": data, "edge_index": tune_edges.to(device),
              "embeddings": embeddings_by_seed[TUNE_SEED], "seed": TUNE_SEED,
              "dims": dims, "device": device}

    started = time.time()
    best: dict[str, dict[str, Any]] = {}
    for kind, space in (("standard", TRAINING_SPACE),
                        ("weighted", {**TRAINING_SPACE, **WEIGHTING_SPACE})):
        best[kind], history = tune(kind, space, inputs, trials_count)
        history.to_csv(f"{out_dir}/trials_{kind}.csv", index=False)
        log.info("%s best (val %.4f): %s", kind, history["val_accuracy"].max(), best[kind])

    control = {**best["weighted"], "epsilon": 1.0}
    configs = {"Standard GCN (tuned)": ("standard", best["standard"]),
               "Weighted GCN (tuned)": ("weighted", best["weighted"]),
               "Same layer, eps=1 (tuned settings)": ("weighted", control)}
    raw = evaluate(configs, data, dims, embeddings_by_seed, device)
    raw.to_csv(f"{out_dir}/raw_results.csv", index=False)
    summary = raw.groupby(["model", "edge_rate"])["accuracy"].agg(["mean", "std"]).reset_index()
    summary.to_csv(f"{out_dir}/summary.csv", index=False)

    meta = {"dataset": name, "trials_per_model": trials_count, "tune_rate": TUNE_RATE,
            "tune_seed": TUNE_SEED, "eval_seeds": list(EVAL_SEEDS), "eval_rates": list(EVAL_RATES),
            "objective": "validation accuracy (maximize)", "algo": "hyperopt TPE",
            "tpe_seed": TPE_SEED, "best": best, "control": control,
            "minutes": round((time.time() - started) / 60, 1)}
    with open(f"{out_dir}/best_params.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, default=float)
    log.info("done in %.1f min", meta["minutes"])


if __name__ == "__main__":
    main()
