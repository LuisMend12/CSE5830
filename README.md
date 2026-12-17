# Probabilistic Neighbor Weighting for Robust Graph Convolutional Networks

Course project for CSE 5830 (Probabilistic Graphical Models), University of Connecticut, Fall 2026.

**Group members:** Luis Mendez, Laurin Daniel Sauter

- **Report:** [report/report.pdf](report/report.pdf) (IEEE format, source `report/report.tex`)
- **Slides:** [presentation/final_slides.pdf](presentation/final_slides.pdf)

## Research question

> Can variational autoencoder-guided probabilistic neighbor weighting improve the robustness of a GCN to artificially introduced edges?

A standard GCN treats every observed edge as reliable, so injected edges add messages from unrelated nodes. We weight each neighbor by how similar the two nodes are in a VAE's latent space and compare against a standard GCN, a uniform-weight control, and simple edge scores.

## Method (as implemented)

1. **Feature VAE** (`models/vae.py`). Encoder 1433→256→64 (input size depends on the dataset), Gaussian latent, decoder 64→256→input, loss = summed MSE + β·KL. Trained on the training-node features only, then frozen. The posterior mean $\mu_v$ is used as the embedding.
2. **Edge score.** RBF similarity on the embeddings,
   $s(v,u) = \exp\!\big(-\lVert\mu_v-\mu_u\rVert^2 / 2\sigma^2\big)$, with $\sigma$ the mean distance over the current edges.
3. **Neighbor weights** (`models/weighted_gcn.py`, `calculate_neighbor_weights`). A softmax over each node's neighbors mixed with a uniform term:

   $$p(u \mid v) = (1-\epsilon)\,\frac{\exp(s(v,u)/\tau)}{\sum_{w \in \mathcal{N}(v)} \exp(s(v,w)/\tau)} + \frac{\epsilon}{|\mathcal{N}(v)|}$$

   $\epsilon = 1$ gives uniform weights (the control used in all comparisons).
4. **Weighted GCN layer** (`WeightedGCNLayer`). Two layers of
   $h_v' = W_{\text{self}}\,h_v + W_{\text{nbr}} \sum_{u \in \mathcal{N}(v)} p(u \mid v)\, h_u$
   (separate self and neighbor maps, no bias, no self-loop in $\mathcal{N}(v)$).
5. **Baseline** (`models/standard_gcn.py`): two PyG `GCNConv` layers (self-loops, symmetric degree normalization).
6. **VGAE** (`models/vgae.py`, written by us on PyG's `VGAE`): a GCN encoder and inner-product decoder trained on the noisy graph, used as an alternative, structure-aware edge score.

> **Code version.** All reported results come from the model code **before commit `1a586b1`** (last commit before it: `eae844f`), which matches the description above. Commit `1a586b1` changed `main` to sample $z_v$ instead of using $\mu_v$ and to use a degree-weighted $\epsilon$-term, so running current `main` gives different numbers. See [scripts/harness/README.md](scripts/harness/README.md) for how to check out the reported version.

## Data and protocol

| Dataset | Nodes | Features | Classes | Split |
|---|---|---|---|---|
| Cora | 2,708 | 1,433 binary | 7 | stratified 60/20/20 (seed 42) |
| WikiCS | 11,701 | 300 continuous | 10 | stratified 60/20/20 (seed 42) |
| PubMed | 19,717 | 500 TF-IDF | 3 | stratified 60/20/20 (seed 42) |
| ogbn-arxiv | 169,343 | 128 | 40 | official OGB time split |

- **Edge injection** (`utils/graph_utils.py`, `inject_edges`): uniformly random non-edges (no duplicates, no self-loops), added in both directions, at a rate relative to the original edge count (0–100%). The same seed gives the same injected edges for every model. Injected-edge labels are used only for analysis, never for training or model selection.
- **Tuning:** hyperopt TPE on validation accuracy. In the clean comparison every model is tuned on its own on a separate selection seed (101, 40% injection) and evaluated on seeds 1–5 × 7 injection rates.
- **Metrics:** test accuracy and drop vs the clean graph, paired by seed; per-node ROC-AUC of edge scores (real vs injected); effective number of neighbors $N_{\text{eff}} = 1/\sum_u p(u \mid v)^2$.

## Repository layout

```
CSE5830/
├── README.md
├── environment.yml              # conda environment
├── main.py                      # first experiment: Cora, 5 seeds, injection 0–100%
├── models/
│   ├── vae.py                   # feature VAE and its training loop
│   ├── weighted_gcn.py          # neighbor weights p(u|v) and the weighted GCN layer
│   ├── standard_gcn.py          # baseline GCN (PyG GCNConv)
│   └── vgae.py                  # VGAE edge scores
├── utils/                       # data split, edge injection, training/evaluation, plots
├── experiments/                 # robustness_experiment.py (experiment loop used by main.py)
├── scripts/
│   ├── download_data.py         # download a Planetoid dataset and print its statistics
│   ├── run_vgae_diagnostics.py  # VGAE edge-ranking and weight diagnostics
│   └── harness/                 # scripts behind every reported table and figure (own README)
├── report/                      # final report (IEEE LaTeX + PDF)
├── presentation/                # final slides (Beamer LaTeX + PDF) and figures/
├── learning/                    # our study notes and work log
└── results/                     # run outputs (not committed)
```

## Setup

```sh
conda env create -f environment.yml
conda activate cse5830
```

`environment.yml` installs the CPU build of PyTorch. For a GPU, install the matching CUDA build (see the [PyTorch Geometric install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)). Datasets are downloaded automatically by PyTorch Geometric / OGB on first use into `data/`.

## How to run

```sh
# Cora statistics (optional check)
python scripts/download_data.py --name Cora

# First experiment: standard GCN vs VAE-weighted GCN on Cora; CSVs go to ./results
python main.py

# VGAE diagnostics (edge ranking, weights); example for Cora
python -m scripts.run_vgae_diagnostics Cora --seeds 1 2 3 --rates 0.1 0.4 1.0 --tau 0.5 --epsilon 0.1 --config '{}'

# Tuning, clean comparison, separation, ablation and figures
PYTHONPATH=.:scripts/harness python scripts/harness/<script>.py <args>   # see scripts/harness/README.md
```

Build the report and slides:

```sh
cd report && pdflatex report && pdflatex report
cd presentation && pdflatex final_slides
```

## Results

The results, figures and their discussion are in the [report](report/report.pdf) and the [slides](presentation/final_slides.pdf). [scripts/harness/README.md](scripts/harness/README.md) lists which script produced each table and figure.

## Changes from the original proposal

| | Proposal | Implementation |
|---|---|---|
| Embedding model | Autoencoder | VAE, frozen mean $\mu_v$ |
| Similarity | Cosine | RBF on Euclidean distance |
| $\tau$, $\epsilon$ | Tuned on validation | Fixed at 0.5 / 0.1 in the first run; tuned with hyperopt later |
| Split | Public 140/500/1,000 | Stratified 60/20/20 |
| Injection rates | 0, 10, 20, 40% | 0–100% |
| Datasets | Cora (+ CiteSeer) | Cora, WikiCS, PubMed, ogbn-arxiv |
| Ablation | Without importance correction | Not run; uniform control ($\epsilon = 1$), $\tau$/$\epsilon$ sweeps, simple edge scores instead |
| Extra | — | VGAE edge scores |

## References

1. T. N. Kipf and M. Welling. "Semi-Supervised Classification with Graph Convolutional Networks." ICLR, 2017.
2. D. P. Kingma and M. Welling. "Auto-Encoding Variational Bayes." ICLR, 2014.
3. T. N. Kipf and M. Welling. "Variational Graph Auto-Encoders." arXiv:1611.07308, 2016.
4. J. Gilmer et al. "Neural Message Passing for Quantum Chemistry." ICML, 2017.
5. W. Hu et al. "Open Graph Benchmark: Datasets for Machine Learning on Graphs." NeurIPS, 2020.
6. M. Fey and J. E. Lenssen. "Fast Graph Representation Learning with PyTorch Geometric." ICLR Workshop, 2019.

The full reference list is in the report.
