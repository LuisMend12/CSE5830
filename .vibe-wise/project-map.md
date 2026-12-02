# Project Map

## Purpose
Test whether autoencoder-guided probabilistic neighbor weighting makes a GCN more robust to artificially injected edges (source: README.md).

## Requirements
From README.md:
- Dataset: Cora (Planetoid public split 140/500/1000); CiteSeer optional.
- Edge injection at 0/10/20/40% of original edge count; no duplicates or self-loops; features and split fixed.
- Models: standard GCN baseline; AE-guided weighted GCN; ablation without importance correction.
- Metrics: test accuracy and drop vs clean; seed variability; train/inference time; weight analysis on clean vs injected edges.
- Ablations: tau, epsilon, correction weights.
- Constraint: graded coursework — learner writes algorithm code.

## Components
All planned per README; none implemented. No code in repo yet.
- Autoencoder on node features (trained first, then frozen) — planned
- Neighbor cosine scores on embeddings — planned
- Mixed softmax/uniform weighting p(u|v) with tau, epsilon — planned
- Weighted GCN aggregation, self-loops handled separately — planned
- Edge injection + evaluation harness — planned

## Main Flow
Planned (README), structure/interfaces unknown:
features x --AE (frozen)--> z --cosine--> s(v,u) --softmax+uniform mix--> p(u|v) --> weighted GCN --> class predictions
graph --edge injection (rate r)--> perturbed graph --> GCN / weighted GCN --> accuracy

## Data and Trust Boundaries
Cora via unknown loader (likely PyG Planetoid — unverified). No external services.

## Build and Deployment
Implemented (AI, approved setup scope, 2026-12-02):
- environment.yml — conda env `cse5830`: Python 3.11, CPU torch 2.5.1, torch_geometric 2.6.1, numpy<2.2, scipy, scikit-learn, pandas, matplotlib. Created and verified locally.
- scripts/download_data.py — `conda run -n cse5830 python scripts/download_data.py`; downloads Planetoid Cora (public split) to data/ and checks stats against README.
- Layout: src/ (learner's algorithm code), scripts/, results/, data/ (ignored).
- .gitignore: data/, results/*, .vibe-wise/, caches.
Verified: 2708 nodes, 1433 features, 7 classes, 140/500/1000 split, undirected, no self-loops. Undirected edges = 5278, not README's 5429.

## Unknowns
- Edge-count baseline for injection: PyG gives 5278 unique undirected edges vs 5429 in README (raw count incl. duplicates). Learner/team to decide which defines "original edge count".
- Code layout, environment/dependency management, framework choice (PyG vs hand-rolled)
- Whether AE embeddings for injection-time edges are computed on the clean or perturbed graph (AE uses only features)
- Meaning of "importance correction" in the ablation
- Experiment config, seeds, logging
