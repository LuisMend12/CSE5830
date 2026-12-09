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
| `model.kl_loss()` | KL from the last $\mu$ and logstd. In PyG 2.6.1 (the version on nitro) it returns $-\tfrac12\,\text{mean}_v \sum_d (1 + 2\log\sigma_{vd} - \mu_{vd}^2 - \sigma_{vd}^2)$, i.e. the **mean over nodes of the sum over latent dimensions**. The PyG example `autoencoder.py` multiplies it by an **extra** `1 / num_nodes` on top of that mean, which is a choice of β (see [vae-optimization.md](vae-optimization.md)), not a correction. Note: PyG's encoder returns `logstd` (log **standard deviation**), while our VAE uses `logvar` (log **variance**), so $\log\sigma^2 = 2\,\text{logstd}$ |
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

**Best scores so far** (per-node AUC). *(Corrected 2026-12-09 after the Codex review: the earlier "bar for a structure-aware model" mixed feature and structural scores.)*

| Dataset | Best structural score | Best score overall | Source of the overall best |
|---|---|---|---|
| Cora | 0.71 (CN / AA) | 0.82 | raw-feature cosine |
| WikiCS | 0.91 (CN / AA) | 0.91 | Adamic–Adar |
| PubMed | 0.84 (pref. attachment, see caveat above) | 0.89 | raw-feature cosine |

A structure-only model would start below the feature baseline on Cora and PubMed.

**Limits:** separation only (no GCN accuracy), 3 seeds, random injection only.

---

## Training on a noisy graph (2026-12-09)

**Decision (Luis): use graph structure (the VGAE direction).**

**The reframed question (Luis, 2026-12-09).** The project has moved from a simple idea (use VAE embeddings to compute edge similarity) to a more basic question:

> *How can we learn which observed graph edges are trustworthy when some of the observed edges are fake, and we don't know which ones?*

This is a graph-learning problem that combines **noisy labels** (the observed edges are positives, but some are wrong), **latent-variable models** (whether each edge is real is hidden), and **representation learning** (the VGAE embeddings). The five strategies below are possible answers. Some complement each other, and some solve different parts of the problem. Which ones to implement first is still to be evaluated (see Decisions).

**The problem.** The VGAE loss treats every observed edge as true: it pushes $\operatorname{sigmoid}(z_u^\top z_v) \to 1$ for fake edges too. The GCN encoder also passes messages along every edge. So noise enters in two places:
- **through the loss**
- **through the encoder**

Each strategy below blocks one or both.

**1. Underfitting: low capacity + early stopping.**
- Real edges follow a pattern (communities, topics); random edges don't.
- A model with a small latent size, stopped early, learns the pattern before it memorizes the exceptions. Neural networks fit clean examples before noisy ones (Arpit et al., 2017, "A Closer Look at Memorization").
- Knobs: latent size, epochs, stopping signal.
- Catch: the stopping point must be chosen without the injected-edge labels.

**2. Out-of-fold scoring (cross-fitting).**
- Split the observed edges into K folds and train K VGAEs.
- Each VGAE has one fold removed from **both** the loss and the encoder's message passing. Each edge is scored by the model that never saw it.
- This fixes memorization directly. It costs K× training, and each model sees only (K−1)/K of the graph.
- *Question:* why must the edge also leave the encoder, not just the loss?

**3. Noise-aware likelihood (the most PGM option).**
- Add a hidden $r_{uv} \in \{\text{real}, \text{fake}\}$ for each observed edge:
  $$p(A_{uv}=1) = (1-\rho)\,\operatorname{sigmoid}(z_u^\top z_v) + \rho\, q_{\text{noise}}$$
  - $\rho$ = noise rate
  - $q_{\text{noise}}$ = probability of a random edge
- Bayes' rule gives the posterior trust, which can **be** the edge weight. With $s_{uv} = \operatorname{sigmoid}(z_u^\top z_v)$:
  $$p(r_{uv} = \text{real} \mid A_{uv} = 1, z) = \frac{(1-\rho)\, s_{uv}}{(1-\rho)\, s_{uv} + \rho\, q_{\text{noise}}}$$
- **Assumption this formula needs:** both component probabilities must be defined for the same event, "an edge between $u$ and $v$ is observed", and in the same units.
  - A VGAE decoder's sigmoid is a Bernoulli probability for one pair. It is not a normalized distribution over all pairs.
  - Under our injection, the chance that the noise process picks a *particular* pair is about $1/(\text{number of non-edges})$, about $1/3.7$M on Cora.
  - Mixing a per-pair Bernoulli probability with a per-pair selection probability gives a posterior with no consistent meaning. The generative story (how real edges and noise edges are produced, including non-edges and negative sampling) has to be specified first.
- Using the exact $q_{\text{noise}}$ of `inject_edges` (uniform over non-edges) assumes the attacker's strategy is known. That's fine for this study, but it should be stated.
- Training is EM-style: compute the posteriors, then maximize the posterior-weighted likelihood, and repeat.
- This links to [variational-weights.md](variational-weights.md) (#8).
- Catch: $\rho$ is unknown in practice. Learn it, put a prior on it, or choose it on validation.

**4. Iterative reweighting (self-cleaning).**
- Train, score the edges, then down-weight low-scoring edges in the loss and in the encoder graph. Retrain; repeat a few rounds.
- Related methods:
  - the small-loss trick (co-teaching; Han et al., 2018);
  - graph structure learning, e.g. Pro-GNN (Jin et al., 2020).
- Catch: confirmation bias, because early mistakes get reinforced.

**5. Protecting the encoder.**
- An MLP encoder over features, with structure only in the decoder loss. Message passing then can't pull a fake edge's endpoints together, but the loss still sees fake edges.
- **DropEdge:** drop random edges at each step.
- Pass messages over the down-weighted graph from strategy 4.

### Selecting settings without cheating

**The injected/real labels are only for analysis, never for choosing.** A real detector never has them.
- **Selection signals:**
  - validation-node accuracy of the downstream GCN (labels we legitimately have), or
  - reconstruction of held-out observed edges (noisy, but honest).
- **Separation AUC** stays a diagnostic: report it, don't tune on it.
- **Seeds:** use separate injection seeds for selection and for evaluation.

### Experiment outline (choices marked ⏳)

For each dataset × seed × injection rate:

1. **Inject edges.** The model sees only the noisy graph.
2. **Train the VGAE on the noisy graph.** ⏳ Strategy 1–5, or a combination.
3. **Score each observed edge.**
   - ⏳ Score: decoder probability, posterior trust (strategy 3), or embedding similarity.
   - ⏳ Out-of-fold or not.
4. **Diagnostics only.** Separation AUC vs. the best scores so far (structural 0.71 / 0.91 / 0.84; overall 0.82 / 0.91 / 0.89), and VGAE reconstruction.
5. **Scores → weights.** ⏳ Softmax with τ, ε as now, or the posteriors directly. ⏳ Which layer.
6. **Train the GCN.** Record validation and test accuracy.

**Models**, with the same seeds, splits and injected edges for all:
- standard GCN
- uniform control (same layer, ε = 1)
- **structural baseline in the GCN** (Adamic–Adar or Jaccard weights, same layer)
- feature VAE (current)
- VGAE-weighted

**Key comparisons:**
- **VGAE vs. uniform control:** does weighting help?
- **VGAE vs. Adamic–Adar:** does learning add anything beyond counting shared neighbors?

**Metrics:**
- paired Δ with seed wins, against run-to-run noise
- a separate selection seed
- evaluation on 5 seeds × 7 rates

---

## First step: a standard VGAE on the noisy graph (2026-12-09)

Luis chose to start with a **standard VGAE** before any noise handling: first see what it learns under our corruption. A clean negative result is still evidence.

**Model (ours to write):**
- GCN encoder producing μ and log σ (PyG's `VGAE` expects `logstd`, not logvar).
- $z_v \sim \mathcal N(\mu_v, \operatorname{diag}(\sigma_v^2))$.
- Inner-product decoder $p(A_{uv}=1 \mid z_u, z_v) = \sigma(z_u^\top z_v)$.
- Trained on the **observed (noisy) graph**, so injected edges are positives. A standard VGAE has no way to know which edges are fake.

**Measurements** (the harness Claude can build; injected labels for evaluation only, never for training or selection):

| Measurement | What it tells us |
|---|---|
| Reconstruction loss (held-out edges) | whether it learns the observed structure |
| KL | whether the posterior differs from the prior |
| Active latent dimensions | whether the latent space is used |
| Per-node AUC, real vs injected | whether real edges score above injected ones |
| Weight entropy and $N_{\text{eff}}$ | whether the weights are meaningfully non-uniform |
| Accuracy and macro-F1 | whether the weights help classification |

**Comparisons** (same layer, seeds, splits, injected edges): standard GCN; uniform; VAE-weighted; **VGAE-weighted**; Adamic–Adar. The key one is **VGAE vs uniform** with the same layer.

**Possible outcomes:**
- Better ranking and better accuracy: evidence for learned structural weighting.
- Better ranking, same accuracy: edge discrimination doesn't turn into better message passing.
- Better accuracy, same ranking: the weights help through some other effect.
- Same as uniform: the layer explains most of the robustness.

**Known caveat:** the GCN encoder passes messages over the injected edges, so they shape the embeddings before the decoder scores them. The MLP encoder and cross-fitting (strategies 2 and 5 above) are for later.

**Split of work:** Luis and Laurin write the encoder, decoder, training loop and the score → p(u|v) mapping. Claude builds the measurement harness, adds VGAE to the clean comparison (all four datasets, including ogbn-arxiv) and runs it on nitro.

---

## Writing the VGAE ourselves: step by step (2026-12-09)

Luis asked Claude to help write the VGAE. Under the course policy the code is ours; Claude reviews each piece (points out problems, no rewrites), answers API questions and gives hints. No VGAE code exists yet on any branch (checked `main`, `experiments`, `feat/variational-edge-weights`).

**1. Encoder** (GCN → μ, log σ)
- PyG's `VGAE` expects `forward(x, edge_index)` to return `(mu, logstd)`: log σ, **not** log σ² as in `models/vae.py`.
- To decide: number of layers (Kipf & Welling: a shared first `GCNConv`, then two heads), and which `edge_index` the encoder sees: the full noisy graph or only the training edges after a split.

**2. Wrap:** `model = VGAE(encoder)`; the default decoder is the inner product $\sigma(z_u^\top z_v)$.
- `model.encode(x, edge_index)` samples $z$ in training and returns μ in eval mode.
- `model.recon_loss(z, pos_edge_index)` samples negative edges itself unless `neg_edge_index` is given.
- `model.kl_loss()` uses the μ and log σ stored by the last `encode`.

**3. Training loop**
- Loss = `recon_loss + (1/N) * kl_loss()` (the PyG example's 1/num_nodes scaling). Question for us: what does that scaling do to the reconstruction/KL balance, compared with our feature VAE?
- Hold out some observed edges first (`RandomLinkSplit` or `train_test_split_edges`) for an honest reconstruction check that doesn't use the injected labels.

**4. Score → weight**
- Choose $s(v,u)$: decoder probability or a μ distance; then whether it goes through the existing softmax with τ, ε.
- Scores on edges the model trained on are inflated (it learns to score every observed edge high, injected ones included).

**Working loop:** we write a step → Claude reviews → we fix → next step. Once it runs, Claude builds the measurement harness (per-node AUC, N_eff/deg, injected weight vs share, held-out reconstruction, KL, active units) and adds the VGAE to the clean comparison on nitro. Hand-off format for the harness: one score per observed edge per seed and rate, in the edge order `inject_edges` returns (plus μ, logvar if we want KL / active units).

**Comparison bars** for its weighting: separation AUC VAE 0.59 / 0.78 / 0.66, best structural 0.71 / 0.91 / 0.84, raw cosine 0.82 / 0.89 / 0.89; VAE $N_{\text{eff}}/\deg$ 0.59–0.99.

**First open question:** should the encoder see the full noisy graph or only the training edges after a split, and what happens to the injected edges in each case?

---

## Decisions

- ✅ Use graph structure, i.e. the VGAE direction (Luis, 2026-12-09).
- ✅ Start with a standard VGAE on the noisy graph, no noise handling yet (Luis, 2026-12-09).
- ⏳ Which noisy-graph strategy (1–5, or a combination) to implement first, and why it fits random injection. Some strategies complement each other: e.g. 3 gives the edge weight, while 1, 2 and 5 limit how much the fake edges shape the embeddings.
- ⏳ Features + structure (a standard VGAE), or MLP encoder + structural loss? See the baseline table above.
- ⏳ How do we avoid memorizing observed edges? (It trains on the noisy graph; see above.)
- ⏳ The edge score (decoder probability, posterior trust, or embedding similarity), and whether it is computed out-of-fold.
- ⏳ How we select settings without the injected-edge labels.
- ⏳ Does it replace the VAE or sit alongside it? (The research question says "VAE-guided"; a VGAE still qualifies.)
- ⏳ Do we include structural scores (e.g. Jaccard, Adamic–Adar) as baselines in the GCN comparison?
