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

## Repository layout

Planned structure, filled in as the project progresses:

```
CSE5830/
├── README.md
├── proposal/        # project proposal (LaTeX + PDF)
├── src/             # models, data loading, edge injection
├── experiments/     # experiment configs and run scripts
├── results/         # logs, tables, plots
└── report/          # final report and presentation
```

## Setup

Python 3.10+ with PyTorch and PyTorch Geometric (which provides the Cora and CiteSeer loaders and the Planetoid split).

```sh
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install torch torch_geometric
```

See the [PyTorch Geometric install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) if you need CUDA builds.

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
