# VGAE: Bringing Graph Structure into the VAE

Luis asked (2026-12-09) to train the VAE on the graph structure, or else switch to a VGAE. This note covers what's possible, the concepts, the PyG API, the traps, and the **structural baselines** a structure-aware model has to beat. The model itself is ours to design and write. Claude reviews it and runs it. Symbols are in [notation.md](notation.md).

---

## Can the current VAE use structure?

No. [models/vae.py](../models/vae.py) is an MLP over one node's features $x_v$, so it never sees an edge. There are two ways to add structure:

1. **Structure as input.** Feed each node's adjacency row, or adjacency plus features, into the same MLP VAE.
   - This is simple, but the input is huge and sparse (2,708 to 19,717 dimensions).
   - Every edge, injected ones included, becomes an input feature.
2. **VGAE** (Kipf & Welling, 2016). The encoder is a GCN, so it uses features *and* structure. The decoder reconstructs **edges**:
   $$q(z_v \mid X, A) = \mathcal N(\mu_v, \operatorname{diag}\sigma_v^2), \quad \mu = \text{GCN}_\mu(X, A),\ \log\sigma = \text{GCN}_\sigma(X, A)$$
   $$p(A_{uv} = 1 \mid z_u, z_v) = \operatorname{sigmoid}(z_u^\top z_v)$$
   The loss is the BCE on edges vs. sampled non-edges, plus the KL. **The decoder is itself a probability that an edge exists**, so it could serve directly as the edge-trust score.

## PyG API (`torch_geometric.nn`)

| Call | What it does |
|---|---|
| `VGAE(encoder, decoder=None)` | The encoder's `forward` must return `(mu, logstd)`. The default decoder is `InnerProductDecoder`, i.e. sigmoid($z_u \cdot z_v$) |
| `model.encode(x, edge_index)` | Returns $z$: sampled in training, $\mu$ in eval mode |
| `model.recon_loss(z, pos_edge_index, neg_edge_index=None)` | BCE on edges; samples negatives itself if none are given |
| `model.kl_loss()` | KL using the last $\mu$ and logstd, averaged over nodes. The PyG example scales it by `1 / num_nodes`, which is the same β question as in [vae-optimization.md](vae-optimization.md) |
| `model.decoder(z, edge_index, sigmoid=True)` | Scores the given edges |
| `model.test(z, pos_edge_index, neg_edge_index)` | Returns AUC and average precision |
| `torch_geometric.transforms.RandomLinkSplit` | Holds out edges for validation |

## Traps to design around

1. **It trains on the noisy graph.** In reality we don't know which edges are fake, so the honest setup trains on the graph *with* the injected edges. Training on the clean graph would leak the answer. But then injected edges are positives in the reconstruction loss, so the VGAE is rewarded for explaining them.
2. **Memorization.** A flexible model reconstructs every observed edge, fake ones included. Scoring the same edges it trained on can be meaningless. How do we score an edge with a model that didn't fit that exact edge? Options: hold-out folds, early stopping on held-out edges.
3. **Structural baselines are mandatory.** Random injected edges rarely share neighbors, so simple structural scores may already separate them (measured below). If a VGAE doesn't beat them, what does it add?
4. **The GCN encoder smooths over injected edges too.** It pulls the embeddings of a fake edge's two endpoints together.
5. **Same comparison rule as before.** VGAE-weighted vs. a matching uniform control, paired by seed, with settings selected on validation.

---

## Structural baselines (2026-12-09) [run]

Script `diag_structural.py` on nitro; outputs in `results/diag_structural_2026-12-09/` (local).
- **Setup:** seeds 1–3; injection rates 10%, 40%, 100%.
- **Observed graph only:** scores are computed on the graph with injected edges included, because a detector never sees the clean graph.

**Scores for edge $(u, v)$:**

| Score | Formula |
|---|---|
| Common neighbors | $\lvert N(u)\cap N(v)\rvert$ |
| Jaccard | $\lvert N(u)\cap N(v)\rvert / \lvert N(u)\cup N(v)\rvert$ |
| Adamic–Adar | $\sum_{w \in N(u)\cap N(v)} 1/\log \deg w$ |
| Resource allocation | $\sum_{w \in N(u)\cap N(v)} 1/\deg w$ |
| Preferential attachment | $\deg u \cdot \deg v$ |

**Per-node ROC-AUC, real vs injected** (global AUC in brackets), 40% injection, mean over seeds 1–3:

| Score | Cora | WikiCS | PubMed |
|---|---|---|---|
| Common neighbors | 0.71 (0.77) | 0.91 (0.98) | 0.57 (0.67) |
| Jaccard | 0.71 (0.77) | 0.87 (0.96) | 0.57 (0.67) |
| Adamic–Adar | 0.71 (0.77) | **0.91 (0.98)** | 0.57 (0.67) |
| Resource allocation | 0.71 (0.77) | 0.91 (0.98) | 0.57 (0.67) |
| Preferential attachment | 0.58 (0.65) | 0.79 (0.91) | 0.84 (0.84) |
| **Raw features, cosine** | **0.82** (0.81) | 0.89 (0.85) | **0.89** (0.89) |
| Best VAE score so far ([separation-experiments.md](separation-experiments.md)) | 0.67 | 0.87 | 0.72 |

At 10% and 100% injection the numbers are within about 0.01 of these. Random fake edges almost never create common neighbors, so the structural scores don't degrade as more edges are injected.

**Observations** (not conclusions):
- **WikiCS:** structure is the strongest signal. Adamic–Adar and common neighbors reach 0.91 per node and 0.98 globally, above raw features (0.89). WikiCS is also the only dataset where the VAE weighting showed a gain over its control.
- **Cora:** features beat structure (0.82 vs 0.71). Cora is sparse (about 3.9 neighbors per node), so many real edges have no common neighbors and tie with injected ones.
- **PubMed:** neighbor-overlap scores are weak (0.57). Preferential attachment reaches 0.84, but that probably reflects **how we inject edges** (uniformly random endpoints, which tend to have lower degree than real neighbors), not a robust signal. An attacker choosing endpoints differently would defeat it, so it needs that caveat if used.

**The bar for a structure-aware model** (per-node AUC):

| Dataset | Bar | Source |
|---|---|---|
| Cora | 0.82 | features |
| WikiCS | 0.91 | Adamic–Adar |
| PubMed | 0.89 | features |

A structure-only model would start below the feature baseline on Cora and PubMed.

**Limits:** separation only (no GCN accuracy), 3 seeds, random injection only.

---

## Decisions

- ⏳ Features + structure (a standard VGAE), or structure only? See the baseline table above.
- ⏳ Which graph does it train on, and how do we avoid memorizing observed edges?
- ⏳ Is the edge score the decoder probability or a similarity between embeddings?
- ⏳ Does it replace the VAE or sit alongside it? (The research question says "VAE-guided"; a VGAE still qualifies.)
- ⏳ Do we include structural scores (e.g. Jaccard, Adamic–Adar) as baselines in the GCN comparison?
