# Probabilistic Neighbor Weighting for Robust Graph Convolutional Networks

Course project for CSE 5830 (Probabilistic Graphical Models).

**Group members:** Luis Mendez, Laurin Daniel Sauter

## Research question

> Can autoencoder-guided probabilistic neighbor weighting improve the robustness of a GCN to artificially introduced edges?

A standard GCN treats every observed edge as reliable, so spurious edges inject irrelevant messages into neighborhood aggregation. This project tests whether weighting each neighbor by the content similarity of the two papers makes a GCN more robust to fake edges.

## Method

1. **Autoencoder.** Train an autoencoder on the paper features $x_v$ to get embeddings $z_v = f_\theta(x_v)$. It is trained first and then frozen during GCN training. A VAE is a possible extension.
2. **Neighbor scores.** For each observed neighbor $u \in \mathcal{N}(v)$, compute the cosine similarity

   $$s(v,u) = \frac{z_v^\top z_u}{\lVert z_v \rVert_2 \, \lVert z_u \rVert_2}.$$

3. **Mixed weighting distribution.** Turn the scores into weights, mixing in a uniform term so no neighbor gets negligible weight:

   $$p(u \mid v) = (1-\epsilon)\frac{\exp(s(v,u)/\tau)}{\sum_{w \in \mathcal{N}(v)} \exp(s(v,w)/\tau)} + \frac{\epsilon}{|\mathcal{N}(v)|}$$

   $\tau$ controls how concentrated the distribution is, and $\epsilon > 0$ keeps every observed neighbor's probability positive.
4. **Weighted GCN.** Aggregate neighbor messages weighted by $p(u \mid v)$. Self-loop messages are handled separately.

> See [Status](#status-as-of-2026-12-07) for how the implementation differs from this plan.

### Models compared

- Standard GCN (Kipf & Welling, 2017), the baseline
- Autoencoder-guided weighted GCN, the proposed method
- Variant without importance correction (ablation)

## Data

**Cora** citation network: 2,708 papers, 5,429 undirected citation links, 1,433 binary bag-of-words features per paper, and 7 topic classes.

- Standard public Planetoid split: 140 train / 500 validation / 1,000 test nodes
- The full graph and features are used for message passing, but only training labels contribute to the loss
- **CiteSeer** is a second dataset if time permits

### Edge injection

Random non-edges are added at rates of 0%, 10%, 20% and 40% of the original edge count. Node features and the split stay fixed. Injected edges are never duplicates or self-loops.

## Evaluation

- **Main metric:** test accuracy, and how much it drops relative to each model's clean-graph accuracy
- **Also tracked:** variability across random seeds, training/inference time, weighting budget, clean-graph performance
- **Analysis:** whether the learned weights favor clean edges over injected ones
- **Ablations:** temperature $\tau$, uniform mixing $\epsilon$, correction weights
- The validation split is used for model selection and for tuning $\epsilon$ and $\tau$; the test split is held out for the final numbers

## Status (as of 2026-12-07)

The plan above is the original proposal. What is implemented and has been run so far differs from it in several places. The details, numbers and open decisions are in [learning/log.md](learning/log.md) and on the slides ([presentation/final_slides.pdf](presentation/final_slides.pdf)).

**Implemented (differs from the plan):**
- **Embeddings:** a VAE (`models/vae.py`, 1433→256→64, MSE + KL). It is trained on the training-node features, and its frozen mean μ is used as $z_v$.
- **Similarity:** RBF on Euclidean distance, $\exp(-d^2/2\sigma^2)$, with σ the mean distance over the current edges, instead of cosine. τ = 0.5 and ε = 0.1 are fixed, not tuned on validation.
- **Weighted layer:** a separate self/neighbor linear layer without degree normalization, compared against PyG `GCNConv`.
- **Protocol:** a stratified 60/20/20 split (seed 42), not the public split; injection rates 0–100% in steps of 10%; 5 seeds. The base graph has 5,278 unique undirected edges (the 5,429 above is the commonly cited figure).
- **Datasets run:** Cora, WikiCS and PubMed (CiteSeer not run).

**Results so far (test accuracy, mean over 5 seeds):**

| Dataset | Standard GCN 0% → 100% | Weighted, ε = 0.1, 0% → 100% | Same layer, ε = 1 (uniform), 0% → 100% |
|---|---|---|---|
| Cora | 88.8 → 78.5 | 88.6 → 82.3 | 88.4 → 81.5 |
| WikiCS | 81.6 → 63.9 | 84.6 → 81.6 | 84.6 → 81.7 |
| PubMed | 88.1 → 79.1 | 89.7 → 88.6 | 89.7 → 88.4 |

Paired by seed, ε = 0.1 minus the ε = 1 control (same layer, uniform weights) is at most 0.4 pp on WikiCS, 0.2 pp on PubMed and 1.2 pp on Cora at any rate, with no consistent sign. In seed 1 at 40% injection, injected edges get a higher mean weight than real ones on all three datasets. What this means for the research question is still being written up.

**Open work:** a fair comparison where only the weighting differs (#3); protocol vs README (#2); VAE collapse check (#4); per-node separation of injected edges (#5); the ablation (#6); housekeeping (#7). The variational edge-weight extension is designed in [learning/variational-weights.md](learning/variational-weights.md) but not yet implemented.

## Repository layout

Main folders and files; package `__init__.py` files, placeholders and tool state are not listed.

```
CSE5830/
├── README.md
├── environment.yml          # conda environment (Python 3.11, PyTorch 2.5.1, PyG 2.6.1)
├── main.py                  # entry point: runs the robustness experiment
├── models/                  # vae.py, weighted_gcn.py, standard_gcn.py
├── utils/                   # graph utils + edge injection, custom split, training/evaluation, plots
├── experiments/             # robustness_experiment.py (experiment loop)
├── scripts/                 # download_data.py
├── learning/                # shared study notes, notation, work log (learning/log.md)
├── presentation/            # final slides (Beamer .tex + PDF) and figures
└── results/                 # run outputs (not committed)
```

## Setup

```sh
conda env create -f environment.yml
conda activate cse5830
python scripts/download_data.py   # downloads Cora and prints its statistics
python main.py                    # runs the experiment; CSVs go to ./results
```

`environment.yml` installs the CPU build of PyTorch. For a GPU, install the matching CUDA build (see the [PyTorch Geometric install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)). Known setup issues are tracked in #7.

## Timeline

| Week | Focus | Work |
|------|-------|------|
| 1 | Literature review | Both: GCNs, autoencoders, probabilistic weighting, graph perturbations; finalize hypotheses and evaluation protocol |
| 2 | Data preparation | Luis: Cora, fixed splits, edge injection. Laurin: evaluation metrics |
| 3 | Baselines | Both: GCN |
| 4 | Proposed method | Luis: autoencoder and embedding scores. Laurin: probabilistic weighting. Both: integration testing |
| 5 | Experiments | Both: clean/noisy runs, multiple seeds, ablations |
| 6 | Presentation | Both: plots, limitations, slides |
| 7 | Final report | Both: report, reproduce key experiments, document code and results |

The division of work is provisional.

## References

1. T. N. Kipf and M. Welling. "Semi-Supervised Classification with Graph Convolutional Networks." ICLR, 2017.
2. D. P. Kingma and M. Welling. "Auto-Encoding Variational Bayes." ICLR, 2014.
3. T. N. Kipf and M. Welling. "Variational Graph Auto-Encoders." arXiv:1611.07308, 2016.
4. J. Gilmer et al. "Neural Message Passing for Quantum Chemistry." ICML, 2017.
