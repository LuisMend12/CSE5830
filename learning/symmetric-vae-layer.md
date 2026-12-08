# Design: a Symmetric (GCNConv-Style) Layer with VAE Edge Weights

> **Status: design open (proposal).** Luis proposed keeping the VAE in every model and replacing the weighted layer with a symmetric, `GCNConv`-style layer, so that the comparison with the standard GCN differs only in the weights (issue #3). This note collects the concepts, the library API and the **open design decisions**. The formula for the edge weights, the layer, and the control are ours to design and write; record decisions in [log.md](log.md). Background on the current layers: [control-analysis.md](control-analysis.md). Symbols: [notation.md](notation.md).

## Concept: down-weighting by degree

In `GCNConv`, the message from $u$ to $v$ is scaled by

$$\frac{1}{\sqrt{d_v+1}} \cdot \frac{1}{\sqrt{d_u+1}}$$

The first factor depends only on the receiver $v$, so it's the same for all of $v$'s neighbors. The second depends on the **sender** $u$: the more connections $u$ has, the smaller its weight. A neighbor with very many connections (a hub) is **down-weighted**: its message counts for less.

**Example** (made up): $v$ has 3 neighbors with degrees 1, 4 and 24, so the first factor is $1/\sqrt 4 = 0.5$.

| Neighbor | $d_u$ | $1/\sqrt{d_u+1}$ | Weight in `GCNConv` | Weight in the mean (control) |
|---|---|---|---|---|
| A | 1 | 0.71 | 0.35 | 0.33 |
| B | 4 | 0.45 | 0.22 | 0.33 |
| C | 24 | 0.20 | 0.10 | 0.33 |

**Why GCN does this (motivation, not a property the formula guarantees):**
- **Specificity:** the intuition is that a node connected to almost everything says little about any single neighbor.
- **Balance:** without it, hubs would push their features at full strength into all their neighbors.

The formula itself only fixes the arithmetic: a neighbor's weight shrinks as $1/\sqrt{d_u+1}$. Whether that helps on a given graph is an empirical question.

The VAE weights are also a form of down-weighting, but by **similarity** instead of degree. The *intended* effects differ: degree-based down-weighting aims to reduce the influence of hubs, and similarity-based down-weighting aims to reduce the influence of suspicious (possibly fake) neighbors. Whether the similarity weights achieve that is what issue #5 measures.

## Concept: what the symmetric form does and doesn't add

- **Stability is not the difference.** For an undirected graph where every node has at least one neighbor (so $D$ is invertible), the mean normalization $D^{-1}A$ (the "random-walk" form) has the same eigenvalues as $D^{-1/2} A D^{-1/2}$, because the two are similar matrices: $D^{-1}A = D^{-1/2}(D^{-1/2} A D^{-1/2})D^{1/2}$. Both have all eigenvalues in $[-1, 1]$. $D^{-1}A$ is also row-stochastic (rows sum to 1), so applying it repeatedly can't grow the $\infty$-norm of the features. This is a statement about the aggregation operator only; with the learned weight matrices in between, feature scale also depends on training. Nodes with no neighbors are a separate case (no neighbor term at all).
- **What actually differs between the current layers:**
  - only `GCNConv` down-weights by the sender's degree;
  - the weighted layer has a separate self term $W_{\text{self}} h_v$;
  - `GCNConv` has a bias.
- **Asymmetry:** the spectral derivation assumes a symmetric weighted adjacency ($e_{u,v} = e_{v,u}$). $p(u \mid v)$ is a distribution over $v$'s neighbors, so in general $p(u \mid v) \neq p(v \mid u)$. Plugging it into a symmetric normalization doesn't carry the spectral justification over directly.

## Library documentation: `GCNConv` with edge weights

From the PyG documentation, with edge weight $e_{u,v}$ on the edge from $u$ to $v$:

$$h_v' = \Theta^{\top} \sum_{u \in \mathcal N(v) \cup \{v\}} \frac{e_{u,v}}{\sqrt{\hat d_u\, \hat d_v}}\; h_u, \qquad \hat d_v = 1 + \sum_{u \in \mathcal N(v)} e_{u,v}$$

- Self-loops get weight 1 by default (`fill_value`; 2 with `improved=True`).
- With no edge weights ($e_{u,v} = 1$), $\hat d_v = d_v + 1$: the standard GCN.
- Call: `conv(x, edge_index, edge_weight)`, where `edge_weight` is a 1-D float tensor of shape `[num_edges]`, in the same order as the columns of `edge_index`.

So in this design, **the VAE enters only through $e_{u,v}$**, and the library applies the symmetric normalization.

## Open design decisions (ours)

1. **Which VAE quantity?** μ only (as now), or also σ²? σ² is what only a VAE provides; e.g. should an edge between nodes with uncertain embeddings get less trust?
2. **Similarity or probability?** Use a similarity $s(v,u)$ directly as $e_{u,v}$, or the per-node distribution $p(u \mid v)$? Work out $\hat d_v$ for each. One consequence follows directly from the formulas above: with $p(u \mid v)$, every node's incoming weights sum to 1, so $\hat d_v = 1 + 1 = 2$ for every node with incoming edges. The symmetric factor then becomes the same constant $1/\sqrt{2 \cdot 2} = 1/2$ everywhere, so the layer no longer down-weights by degree. Is that what we want, and if not, which choice of $e_{u,v}$ keeps a degree effect?
3. **Symmetric or not?** RBF on $\lVert z_v - z_u\rVert$ is symmetric; $p(u \mid v)$ isn't. Which fits this layer?
4. **Self-loop weight:** it stays 1 by default and isn't derived from the VAE. Is that what we want?
5. **The control.** With the VAE in every model, the ε = 1 control (which switches the VAE off) no longer applies. We still need a comparison that shows whether the VAE's *information* helps: keep the VAE in the pipeline and the weight computation identical, but remove what the embeddings mean. What could we do to $z$ after training so the weights are computed the same way but no longer carry information about which edges are real?
6. **Fairness check.** With our choices, list everything that differs between the standard GCN, our model and our control. Is it *only* the weights?

## Implementation: where things connect

The pipeline already delivers the VAE embeddings to the model ([experiments/robustness_experiment.py](../experiments/robustness_experiment.py)):

```
vae.encode(data.x)  →  mu  →  embeddings      (frozen, one row per node)
                                   ↓
train_and_evaluate(model=..., embeddings=embeddings, ...)
                                   ↓
model(x, edge_index, embeddings)              (utils/evaluation.py passes it into forward)
```

Any model with `forward(self, x, edge_index, embeddings)` gets the frozen μ for every node and the current noisy `edge_index`. `WeightedGCN.forward` ([models/weighted_gcn.py](../models/weighted_gcn.py)) already follows this pattern.

**API pieces (documentation):**
- `torch_geometric.nn.GCNConv(in_channels, out_channels)`, as in [models/standard_gcn.py](../models/standard_gcn.py).
- `source, target = edge_index`; then `embeddings[source]` and `embeddings[target]` give each edge's endpoint embeddings, each of shape `[num_edges, latent_dim]`.
- `torch.norm(a - b, dim=1)`: per-edge distance.
- `F.cosine_similarity(a, b, dim=1)`: per-edge cosine similarity.
- `torch_geometric.utils.softmax(values, index)`: per-node softmax, only if a per-node distribution is wanted.
- The embeddings are frozen, so `edge_weight` needs no gradient unless we add learnable parameters to it.

**Pieces to write (ours):**
1. A function `(embeddings, edge_index) → edge_weight`: our $e_{u,v}$ formula.
2. A model class: 2 `GCNConv` layers; `forward(x, edge_index, embeddings)` calls the function and passes `edge_weight` to both layers.
3. Wiring: one more model block in the experiment loop next to the standard and weighted ones, with `set_seed(seed)`, the same `train_and_evaluate` call, and a new `"model"` name in `results.append`.
4. Our control: the same model with embeddings whose information is removed (decision 5).

## How we'll know whether the VAE is doing the work (2026-12-08)

Luis asked whether the VAE is doing the work now.

**Status:** no new evidence yet. Since the ε = 1 control runs (2026-12-07), all commits have been documentation. The model code (`models/`, `utils/`, `experiments/`, `main.py`) is unchanged, the symmetric VAE layer isn't written, and nothing new has been run.

**What the existing runs show:** with the current setup (frozen μ, RBF similarity, τ = 0.5, the weighted layer), the VAE weighting performed close to uniform weights on all three datasets. The difference is at most 0.4 / 0.2 / 1.2 pp (WikiCS / PubMed / Cora), about the size of the run-to-run variation. That doesn't show the VAE doing measurable work; whether it *can* is open ([control-analysis.md](control-analysis.md), H1).

**The comparison that would answer it:**
1. **Write the symmetric model:** our $e_{u,v}$ formula from the VAE embeddings, fed into `GCNConv` (build checkpoint below).
2. **Write the control:** the same model, with the embeddings' information removed (decision 5).
3. **Run both, plus the standard GCN,** with the same seeds, split and injected edges. "VAE model minus its control", paired by seed, measures the VAE's contribution. It needs to be clearly larger than the run-to-run variation (up to about 0.5 pp) before it counts as evidence.

Optionally, the collapse checks (#4) and the per-node separation (#5) help explain the result either way.

## First draft (Luis, 2026-12-08) and review

Luis's first draft, recorded here so both of us can see it:

```python
def compute_edge_weights(mu, edge_index, bandwidth=1.0):
    src, dst = edge_index
    z_src = mu[src]
    z_dst = mu[dst]
    dist_sq = ((z_src - z_dst) ** 2).sum(dim=-1)          # squared Euclidean distance
    edge_weight = torch.exp(-dist_sq / (2 * bandwidth**2)) # nonnegative, symmetric RBF
    return edge_weight

class WeightedGCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index, edge_weight):
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        return F.log_softmax(x, dim=-1)
```

**Answers implied by the draft (build checkpoint):**
- **Q1:** μ only.
- **Q2:** RBF on squared distance. It's non-negative, which `GCNConv` needs: negative weights could make $\hat d_v \le 0$, and the square root breaks.
- **Q3:** symmetric, since swapping `src`/`dst` gives the same distance.
- **Q4:** $\hat d_v$ still varies, because weights don't sum to 1 per node, so the degree down-weighting stays.

**Review (Claude): issues to fix (ours to fix):**
1. **`bandwidth=1.0` may make every weight ≈ 1.** The weight depends on $\lVert\mu_u - \mu_v\rVert^2$ relative to $2\cdot\text{bandwidth}^2$. The VAE's final KL is tiny (Cora 0.035, WikiCS 0.006, PubMed 0.001–0.002), and the KL grows with $\lVert\mu\rVert^2$. If distances are small compared with the bandwidth, all weights are ≈ 1, and the model is effectively the standard GCN. The existing code sets σ = mean distance, which adapts to scale. **Check:** the spread of `dist_sq` and `edge_weight` per dataset (see the diagnostic below).
2. **`forward` doesn't match the experiment.** The training loop calls `model(x, edge_index, embeddings)` and passes μ as the third argument, not edge weights. The edges also change at every injection rate, so the weights must be computed for the current `edge_index`.
3. **Name clash.** `WeightedGCN` already exists in [models/weighted_gcn.py](../models/weighted_gcn.py) and is exported in `models/__init__.py`. The old model still needs to run for comparison.
4. **`log_softmax` at the end.** The loop uses `F.cross_entropy`, which applies log-softmax itself, and the other models return raw scores. A double log-softmax doesn't change the result, but it's inconsistent and breaks if the loss is changed.
5. **Fairness:** dropout is hardcoded at `p=0.5`. The other models take it from the experiment settings, and every model should get its hyperparameters from the same place.
6. **Usage comment:** `vae.encode(x, edge_index)` doesn't match this VAE, which is `encode(self, x)`: features only.
7. **Not yet written:**
   - the control (same model, uninformative embeddings);
   - the wiring in the experiment loop;
   - **design question:** `GCNConv` gives each self-loop weight 1 while these edge weights are ≤ 1. Is that intended?

### Diagnostic: spread of the draft's weights (2026-12-08, nitro)

Luis's `compute_edge_weights` (bandwidth 1.0) was run exactly as drafted on the frozen VAE μ. μ was built as in the experiment: same split, seeds 1–5, VAE settings and injected edges. No GCN was trained. Ranges over the 5 seeds, at 40% injection:

| Dataset | mean $\lVert\mu\rVert^2$ | median $\lVert\mu_u-\mu_v\rVert^2$ | weight p5 / median | share of weights > 0.99 | mean weight real / injected |
|---|---|---|---|---|---|
| Cora | 0.032–0.061 | 0.015–0.017 | 0.973–0.978 / 0.992 | 0.63–0.70 | 0.990 / 0.989 |
| WikiCS | 0.0015–0.0017 | 0.0015–0.0017 | 0.997 / 0.999 | 0.998 | 0.999 / 0.998 |
| PubMed | 0.00055–0.00062 | 0.0008–0.0009 | 0.999 / 0.9996 | 1.000 | 0.9995 / 0.9995 |

**Observed:**
- With bandwidth 1.0, squared distances are tiny compared with $2 \cdot 1^2 = 2$, so 95% of edge weights are within about 3% of 1 on Cora and within 0.3% on WikiCS and PubMed.
- Real and injected edges get almost the same weight. The 0% runs look the same.
- With all $e_{u,v} \approx 1$, the `GCNConv` formula reduces to (almost) the unweighted standard GCN.

So, as drafted, the model can't differ much from the standard GCN. How to set the scale (bandwidth), and whether the small $\lVert\mu\rVert^2$ calls for the collapse checks in #4 first, are our decisions. The diagnostic script is kept locally with the results; it isn't committed.

## ✦ Build checkpoint (pending)

Before writing code, write down the formula for $e_{u,v}$:
- Which VAE quantity, and through what similarity?
- Is it symmetric?
- What does $\hat d_v$ look like with it?

A few lines of reasoning is enough. Claude gives feedback on the reasoning; then we write the function and model, Claude reviews the code and runs it on nitro.
